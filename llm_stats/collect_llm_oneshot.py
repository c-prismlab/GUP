# -*- coding: utf-8 -*-
"""Measure full-raw-history update costs, not prediction profiles."""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_llm_stats import (  # noqa: E402
    CHAT_MAX_TOKENS_PROFILE,
    CHAT_MAX_TOKENS_SESSION,
    EMBED_DIM,
    FLOAT_BYTES,
    OFFLINE_GLOBAL,
    OFFLINE_LOCAL,
    SEP_ENTRY,
    SEP_NAME_REVIEW,
    RequestRunner,
    _mean,
    add_common_arguments,
    build_cumulative_profile_prompt,
    build_session_prompt,
    extrapolate,
    load_offline_proxies,
    load_reviews_for_sessions,
    load_user_sessions,
    request_totals,
    stats_block,
    token_sum,
    validate_arguments,
    validate_live_config,
    write_csv,
)


def build_full_history_prompt(session_entries):
    blocks = []
    for si, entries in enumerate(session_entries, start=1):
        lines = [f"[Session {si}]"]
        for idx, (name, review) in enumerate(entries, start=1):
            lines.append(f'{idx}. {name}: "{review.replace(chr(34), chr(39))}"')
        blocks.append("\n".join(lines))
    return build_cumulative_profile_prompt(blocks)


def raw_history_bytes(session_entries):
    return sum(len(SEP_ENTRY.join(f"{n}{SEP_NAME_REVIEW}{r}" for n, r in entries).encode("utf-8"))
               for entries in session_entries)


def collect_dataset(dataset, data_dir, n_users, seed,
                    mode, args, out_dir):
    validate_live_config(mode, args)
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    user_sessions, total_sessions = load_user_sessions(data_dir)
    all_users = sorted(user_sessions)
    sampled_users = random.Random(seed).sample(all_users, min(n_users, len(all_users)))
    sampled_sids = [sid for uid in sampled_users for sid in user_sessions[uid]]
    reviews = load_reviews_for_sessions(data_dir, set(sampled_sids))
    n_with = sum(bool(reviews.get(sid)) for sid in sampled_sids)
    print(f"[{dataset}] users={len(all_users)} sessions={total_sessions} "
          f"sampled_users={len(sampled_users)} nonempty_sessions={n_with}; "
          f"scheme={args.scheme}, mode={mode}")
    desc_proxy, profile_proxy = load_offline_proxies(data_dir) if mode == "offline" else ({}, {})
    runner = RequestRunner(dataset, mode, args, out_dir, args.scheme + "_")

    def user(uid):
        sids = user_sessions[uid]
        complete_sids = [sid for sid in sids if reviews.get(sid)]
        session_entries = [reviews[sid] for sid in complete_sids]
        calls = []
        indices = ([len(complete_sids) - 1] if complete_sids else []) if args.scheme == "oneshot" else range(len(complete_sids))
        for index in indices:
            sid = complete_sids[index]
            first_local = args.scheme == "prefix" and index == 0
            if first_local:
                prompt = build_session_prompt(session_entries[0])
                proxy, fallback, max_tokens = desc_proxy, OFFLINE_LOCAL, CHAT_MAX_TOKENS_SESSION
            else:
                prompt = build_full_history_prompt(session_entries[:index + 1])
                proxy, fallback, max_tokens = profile_proxy, OFFLINE_GLOBAL, CHAT_MAX_TOKENS_PROFILE
            calls.append(runner.run("local" if first_local else "global", uid, sid, prompt,
                                    max_tokens, proxy.get(sid, fallback),
                                    "existing_proxy" if sid in proxy else "placeholder"))
            if calls[-1]["status"] == "failed":
                break
        records = [call["record"] for call in calls]
        snapshots = [call["text"] for call in calls if call["text"]]
        history_bytes = raw_history_bytes(session_entries)
        vector_bytes = EMBED_DIM * FLOAT_BYTES if snapshots else 0
        snapshot_vector_bytes = len(snapshots) * EMBED_DIM * FLOAT_BYTES
        snapshot_text_bytes = sum(len(text.encode("utf-8")) for text in snapshots)
        latencies = [rec["latency_s"] for rec in records if rec["latency_s"] is not None]
        return {
            "dataset": dataset, "uid": uid, "n_sessions": len(sids),
            "sessions_with_reviews": len(session_entries), "calls": len(calls),
            "pipeline_complete": not any(call['status'] == 'failed' for call in calls),
            **request_totals(records),
            "n_items": sum(len(entries) for entries in session_entries),
            "prompt_chars": sum(rec["prompt_chars"] for rec in records),
            "prompt_tokens": token_sum(records, "prompt_tokens"),
            "max_call_tokens": max((rec["logical_prompt_tokens"] for rec in records
                                    if rec["logical_prompt_tokens"] is not None), default=0),
            "completion_tokens": token_sum(records, "completion_tokens"),
            "logical_input_tokens": token_sum(records, "logical_prompt_tokens"),
            "logical_output_tokens": token_sum(records, "logical_completion_tokens"),
            "actual_input_tokens": token_sum(records, "actual_prompt_tokens"),
            "actual_output_tokens": token_sum(records, "actual_completion_tokens"),
            "latency_s": sum(latencies) if latencies else None,
            "cached": sum(rec["cached"] for rec in records),
            "output_chars": sum(len(text) for text in snapshots),
            "history_kb": history_bytes / 1024,
            "storage_kb": (vector_bytes + history_bytes) / 1024,
            "embedding_kb": vector_bytes / 1024,
            "live_user_cache_kb": (vector_bytes + history_bytes) / 1024,
            "history_snapshot_embedding_kb": snapshot_vector_bytes / 1024,
            "history_snapshot_text_kb": snapshot_text_bytes / 1024,
            "history_snapshot_storage_kb": (snapshot_vector_bytes + snapshot_text_bytes) / 1024,
            "usage_kind": "estimate" if mode == "offline" else "response_usage",
            "storage_kind": "estimate_only_no_vectors_generated",
        }

    by_uid = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(user, uid) for uid in sampled_users]):
            row = future.result()
            by_uid[row["uid"]] = row
    rows = [by_uid[uid] for uid in sampled_users]
    records = sorted(runner.records, key=lambda r: (r["uid"], r["session_id"]))
    total_users = len(all_users)
    full = {name: extrapolate(rows, field, total_users) for name, field in (
        ("total_calls", "calls"), ("actual_api_requests", "actual_api_requests"),
        ("successful_api_requests", "successful_api_requests"),
        ("failed_api_requests", "failed_api_requests"), ("retry_requests", "retry_requests"),
        ("missing_usage_requests", "missing_usage_requests"),
        ("cache_hits", "cache_hits"), ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"), ("logical_input_tokens", "logical_input_tokens"),
        ("logical_output_tokens", "logical_output_tokens"),
        ("actual_input_tokens", "actual_input_tokens"), ("actual_output_tokens", "actual_output_tokens"))}
    full["total_tokens"] = (full["input_tokens"] + full["output_tokens"]
                            if full["input_tokens"] is not None and full["output_tokens"] is not None else None)
    for name, field in (("storage_gb", "storage_kb"), ("embedding_gb", "embedding_kb"),
                        ("live_user_cache_gb", "live_user_cache_kb"),
                        ("history_snapshot_storage_gb", "history_snapshot_storage_kb")):
        value = extrapolate(rows, field, total_users)
        full[name] = value / 1024 ** 2 if value is not None else None
    serial = extrapolate(rows, "latency_s", total_users)
    full.update({"storage_kb_per_session": _mean([r["storage_kb"] / max(1, r["n_sessions"]) for r in rows]),
                 "history_kb": _mean([r["history_kb"] for r in rows]),
                 "serial_hours": serial / 3600 if serial is not None else None,
                 "concurrent_hours_at_workers": serial / args.workers / 3600 if serial is not None else None,
                 "is_estimate": True,
                 "pipeline_complete": all(row['pipeline_complete'] for row in rows),
                 "estimate_note": "Sampled per-user means x total users, including zero-text users. "
                 "Estimates are unavailable if any sampled pipeline fails. Cache/retries are run-specific; "
                 "elapsed_time/workers is idealized, not a measured full run or manuscript value."})
    metrics = {"n_sessions": "n_sessions", "calls": "calls", "input_tokens": "prompt_tokens",
               "output_tokens": "completion_tokens", "storage_kb": "storage_kb",
               "logical_calls": "logical_calls", "actual_api_requests": "actual_api_requests",
               "cache_hits": "cache_hits", "logical_input_tokens": "logical_input_tokens",
               "logical_output_tokens": "logical_output_tokens", "live_user_cache_kb": "live_user_cache_kb",
               "history_snapshot_storage_kb": "history_snapshot_storage_kb",
               "generation_time_s": "latency_s"}
    summary = {
        "dataset": dataset, "mode": mode, "scheme": args.scheme,
        "model": args.model if mode == "live" else "offline-estimate",
        "seed": seed, "workers": args.workers, "temperature": args.temperature,
        "sampled_users": len(rows), "sampled_sessions": len(sampled_sids),
        "sampled_sessions_with_reviews": n_with, "dataset_total_users": total_users,
        "dataset_total_sessions": total_sessions,
        "dataset_avg_sessions_per_user": total_sessions / max(1, total_users),
        "user_metrics": {name: stats_block([r[field] for r in rows]) for name, field in metrics.items()},
        "max_single_call_input_tokens": max((r["max_call_tokens"] for r in rows), default=0),
        "avg_call_input_tokens": _mean([r["logical_prompt_tokens"] for r in records]),
        **request_totals(records), "sample_calls": len(records),
        "pipeline_complete": all(row['pipeline_complete'] for row in rows),
        "incomplete_users": sum(not row['pipeline_complete'] for row in rows),
        "full_estimate": full, "avg_latency_s": _mean([r["latency_s"] for r in records]),
        "sample_wall_seconds": time.perf_counter() - started if mode == "live" else None,
        "usage_kind": "estimate" if mode == "offline" else "response_usage",
        "usage_note": "Live actual tokens sum response usage across all attempts, including HTTP failures; "
        "totals are unknown if any attempt lacks usage. Cached requests have zero new tokens "
        "and no new service latency; their old usage is logical usage only.",
        "scheme_note": "prefix is SglProfile (M calls): shared local first, then full raw-history "
        "global updates; oneshot is an additional final-history-only baseline, not SglProfile.",
        "storage_note": "Sizing only: one latest 768-float32 vector per active user plus complete raw "
        "history. Historical vector/text snapshots and resume cache are separate, not paper live user cache.",
        "cost_scope": "Post-session completed-history updates only; a prompt containing the current "
        "session is NOT valid for predicting that session. No training profiles generated.",
        "session_order": "shared loader order: timestamp when supplied, otherwise chronological sid",
        "offline_note": "All offline token/output/storage values are estimates using existing proxy "
        "texts or 50/60-word sizing placeholders; no API requests or latency.",
    }
    tag = f"{dataset}_{args.scheme}"
    write_csv(out_dir / f"{tag}_per_user.csv", rows, ["dataset", "uid", "calls"])
    write_csv(out_dir / f"{tag}_calls.csv", records, ["dataset", "phase", "uid", "session_id"])
    with open(out_dir / f"{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{dataset}] {args.scheme} logical={summary['logical_calls']} "
          f"cache={summary['cache_hits']} actual_requests={summary['actual_api_requests']} "
          f"failed={summary['failed_api_requests']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Single-layer post-session LLM update-cost statistics.")
    add_common_arguments(parser, 500, 300.0)
    parser.add_argument("--scheme", choices=["oneshot", "prefix"], default="prefix")
    args = parser.parse_args()
    validate_arguments(parser, args)
    root = Path(__file__).resolve().parent.parent
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for dataset in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        data_dir = (root / args.data_root / dataset).resolve()
        if not data_dir.exists():
            print(f"skip {dataset}: data directory not found")
            continue
        summaries.append(collect_dataset(dataset, data_dir, args.users, args.seed,
                                         args.mode, args, out_dir))
    with open(out_dir / f"{args.scheme}_summary_all_{args.mode}.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(json.dumps([{k: s[k] for k in ("dataset", "max_single_call_input_tokens", "sampled_users")}
                      for s in summaries], ensure_ascii=False))


if __name__ == "__main__":
    main()
