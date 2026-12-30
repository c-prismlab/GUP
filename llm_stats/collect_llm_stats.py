# -*- coding: utf-8 -*-
"""Measure completed-session two-stage update costs, not prediction profiles."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SEP_NAME_REVIEW = "<SEP>"
SEP_ENTRY = "||"
EMBED_DIM = 768
FLOAT_BYTES = 4
# Only sizing placeholders, never generated profiles or prediction inputs.
OFFLINE_LOCAL = " ".join(["preference"] * 50)
OFFLINE_GLOBAL = " ".join(["preference"] * 60)

_prompt_module = None
_prompt_lock = threading.Lock()


def _shared_prompts():
    global _prompt_module
    with _prompt_lock:
        if _prompt_module is None:
            path = Path(__file__).resolve().parent.parent / "preprocess/generate_user_profile.py"
            spec = importlib.util.spec_from_file_location("gup_stats_prompts", path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Cannot load local profile prompt module")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(spec.name, None)
                raise
            for name in ("build_session_prompt", "build_cumulative_profile_prompt",
                         "_robust_split_entries", "load_user_sessions"):
                if not callable(getattr(module, name, None)):
                    raise RuntimeError("Local profile module lacks public function: " + name)
            _prompt_module = module
    return _prompt_module


CHAT_MAX_TOKENS_SESSION = _shared_prompts().CHAT_MAX_TOKENS_SESSION
CHAT_MAX_TOKENS_PROFILE = _shared_prompts().CHAT_MAX_TOKENS_PROFILE
CHAT_TEMPERATURE = _shared_prompts().CHAT_TEMPERATURE


def build_session_prompt(entries):
    return _shared_prompts().build_session_prompt(entries)


def build_cumulative_profile_prompt(session_descs):
    return _shared_prompts().build_cumulative_profile_prompt(session_descs)


def _robust_split_entries(blob):
    return _shared_prompts()._robust_split_entries(blob)


def load_user_sessions(data_dir):
    loaded = _shared_prompts().load_user_sessions(data_dir)
    sessions = loaded[0] if isinstance(loaded, tuple) else loaded
    sessions = {uid: list(dict.fromkeys(sids)) for uid, sids in sessions.items()}
    return sessions, sum(len(sids) for sids in sessions.values())


def load_reviews_for_sessions(data_dir, wanted):
    reviews = _shared_prompts().load_session_reviews(str(data_dir), wanted=wanted)
    return {sid: entries for sid, entries in reviews.items()
            if any(review.strip() for _, review in entries)}


class TokenEstimator:
    """Dependency-free estimate; never downloads a tokenizer in offline mode."""
    name = "estimate:chars/4"

    def __call__(self, text):
        return int(math.ceil(len(text) / 4.0)) if text else 0


_thread_local = threading.local()


def _http_session():
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def _usage(data):
    usage = data.get("usage") or {}
    def token(name):
        value = usage.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    return token("prompt_tokens"), token("completion_tokens")


def call_chat(api_base, api_key, model, prompt,
              max_tokens, temperature, timeout,
              retries=6):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": False}
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
    attempts, text = [], ""
    call_started = time.perf_counter()
    for index in range(max(1, retries)):
        started = time.perf_counter()
        attempt = {"attempt": index + 1, "status": "failed", "http_status": None,
                   "prompt_tokens": None, "completion_tokens": None, "error": None}
        retryable = True
        try:
            response = _http_session().post(api_base.rstrip("/") + "/chat/completions",
                                            headers=headers, json=body, timeout=timeout)
            attempt["http_status"] = response.status_code
            retryable = response.status_code < 400 or response.status_code in (429, 500, 502, 503, 504)
            try:
                data = response.json()
            except ValueError:
                data = {}
            attempt["prompt_tokens"], attempt["completion_tokens"] = _usage(data)
            if response.status_code >= 400:
                attempt["error"] = "HTTP " + str(response.status_code)
            else:
                choice = data["choices"][0]
                content = choice["message"].get("content")
                text = content.strip() if isinstance(content, str) else ""
                if (choice.get('finish_reason') in (None, 'stop') and
                        _shared_prompts()._valid_profile_text(text, max_tokens == CHAT_MAX_TOKENS_SESSION)):
                    attempt["status"] = "success"
                else:
                    attempt["error"] = "invalid_profile_output"
        except Exception as exc:
            attempt["error"] = type(exc).__name__
        attempt["latency_s"] = time.perf_counter() - started
        attempts.append(attempt)
        if attempt["status"] == "success" or not retryable:
            break
        if index + 1 < max(1, retries):
            time.sleep(min(60.0, 2 ** index))
    success = attempts[-1]["status"] == "success"
    return {"text": text if success else "", "status": "success" if success else "failed",
            "prompt_tokens": attempts[-1]["prompt_tokens"] if success else None,
            "completion_tokens": attempts[-1]["completion_tokens"] if success else None,
            "latency": time.perf_counter() - call_started,
            "service_time": sum(a["latency_s"] for a in attempts), "attempts": attempts,
            "cached": False}


class CallCache:
    """Statistics-only resume cache. No training image/profile files are written."""
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    if rec.get("version") == 3 and rec.get("text_tail") and rec.get("key"):
                        self.data[rec["key"]] = rec

    @staticmethod
    def make_key(model, max_tokens, temperature, prompt,
                 api_base=""):
        return hashlib.sha256(json.dumps(
            [3, api_base, model, max_tokens, temperature, prompt],
            ensure_ascii=False).encode("utf-8")).hexdigest()

    def get(self, key):
        with self.lock:
            return self.data.get(key)

    def put(self, key, rec):
        if not rec.get("text_tail"):
            return
        rec = dict(rec, key=key, version=3)
        with self.lock:
            self.data[key] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def validate_live_config(mode, args):
    key = os.environ.get("LLM_API_KEY", "").strip()
    if mode == "live":
        missing = []
        if not key:
            missing.append("LLM_API_KEY")
        if not args.api_base:
            missing.append("LLM_API_BASE (or --api-base)")
        if not args.model:
            missing.append("LLM_CHAT_MODEL (or --model)")
        if missing:
            raise SystemExit("Live mode requires: " + ", ".join(missing))
    return key


def token_sum(records, field):
    """Do not silently convert missing live usage to zero."""
    values = [rec[field] for rec in records]
    return None if any(v is None for v in values) else sum(values)


class RequestRunner:
    def __init__(self, dataset, mode, args, out_dir, tag=""):
        self.dataset, self.mode, self.args = dataset, mode, args
        self.api_key = validate_live_config(mode, args)
        self.estimator = TokenEstimator()
        self.records = []
        self.lock = threading.Lock()
        cache_id = hashlib.sha256((args.api_base + "|" + args.model).encode()).hexdigest()[:16]
        self.cache = CallCache(out_dir / f"cache_{tag}{cache_id}.jsonl") if mode == "live" else None

    def run(self, phase, uid, sid, prompt, max_tokens,
            offline_text="", output_source="placeholder"):
        if self.mode == "offline":
            rec = {"text": offline_text, "status": "estimated", "cached": False,
                   "prompt_tokens": self.estimator(prompt),
                   "completion_tokens": self.estimator(offline_text),
                   "latency": None, "service_time": None, "attempts": []}
        else:
            key = CallCache.make_key(self.args.model, max_tokens, self.args.temperature,
                                     prompt, self.args.api_base)
            hit = self.cache.get(key)
            if hit is not None:
                rec = {"text": hit["text_tail"], "status": "cached", "cached": True,
                       "prompt_tokens": hit.get("prompt_tokens"),
                       "completion_tokens": hit.get("completion_tokens"),
                       "latency": None, "service_time": None, "attempts": []}
            else:
                rec = call_chat(self.args.api_base, self.api_key, self.args.model, prompt,
                                max_tokens, self.args.temperature, self.args.timeout,
                                self.args.retries)
                if rec["status"] == "success":
                    self.cache.put(key, {"text_tail": rec["text"],
                                         "prompt_tokens": rec["prompt_tokens"],
                                         "completion_tokens": rec["completion_tokens"]})
        attempts = rec["attempts"]
        actual_input = token_sum(attempts, 'prompt_tokens')
        actual_output = token_sum(attempts, 'completion_tokens')
        missing_usage = sum(a["prompt_tokens"] is None or a["completion_tokens"] is None for a in attempts)
        item = {"dataset": self.dataset, "phase": phase, "uid": uid, "session_id": sid,
                "prompt_chars": len(prompt),
                "prompt_tokens": rec["prompt_tokens"] if self.mode == "offline" else actual_input,
                "completion_tokens": rec["completion_tokens"] if self.mode == "offline" else actual_output,
                "logical_prompt_tokens": rec["prompt_tokens"],
                "logical_completion_tokens": rec["completion_tokens"],
                "actual_prompt_tokens": actual_input, "actual_completion_tokens": actual_output,
                "latency_s": rec["latency"], "service_time_s": rec['service_time'],
                "cached": rec["cached"],
                "output_chars": len(rec["text"]), "status": rec["status"],
                "logical_calls": 1, "actual_api_requests": len(attempts),
                "successful_api_requests": sum(a["status"] == "success" for a in attempts),
                "failed_api_requests": sum(a["status"] != "success" for a in attempts),
                "retry_requests": max(0, len(attempts) - 1),
                "missing_usage_requests": missing_usage, "actual_usage_complete": missing_usage == 0,
                "usage_kind": "estimate" if self.mode == "offline" else "response_usage",
                "output_source": output_source if self.mode == "offline" else rec["status"],
                "attempts": attempts}
        rec["record"] = item
        with self.lock:
            self.records.append(item)
        return rec


def stats_block(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return dict.fromkeys(("mean", "median", "p90", "min", "max", "sum"))
    ordered = sorted(vals)
    return {"mean": statistics.mean(vals), "median": statistics.median(vals),
            "p90": ordered[max(0, math.ceil(0.9 * len(vals)) - 1)],
            "min": min(vals), "max": max(vals), "sum": sum(vals)}


def request_totals(records):
    return {"logical_calls": len(records), "cache_hits": sum(r["cached"] for r in records),
            "successful_logical_calls": sum(r["status"] == "success" for r in records),
            "failed_logical_calls": sum(r["status"] == "failed" for r in records),
            "estimated_logical_calls": sum(r["status"] == "estimated" for r in records),
            **{name: sum(r[name] for r in records) for name in
               ("actual_api_requests", "successful_api_requests", "failed_api_requests", "retry_requests",
                "missing_usage_requests")}}


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def extrapolate(rows, field, total_users):
    # An unknown usage value must not disappear from a full-dataset estimate.
    if not rows or any(row[field] is None or not row.get('pipeline_complete', True) for row in rows):
        return None
    return statistics.mean(row[field] for row in rows) * total_users


def load_offline_proxies(data_dir):
    descriptions, profiles = {}, {}
    path = data_dir / 'session_descriptions.pkl'
    if path.exists():
        with open(path, 'rb') as stream:
            descriptions = {sid: text for sid, text in pickle.load(stream).items()
                            if isinstance(text, str) and text.strip()}
    path = data_dir / _shared_prompts().PROFILE_CHECKPOINT
    if path.exists():
        with open(path, 'rb') as stream:
            checkpoint = pickle.load(stream)
        if checkpoint.get('format') != 'gup-v1-profiles':
            raise ValueError('Invalid completed-profile checkpoint')
        profiles = {sid: record['text'] for sid, record in checkpoint['entries'].items()
                    if isinstance(record.get('text'), str) and record['text'].strip()}
    return descriptions, profiles


def write_csv(path, rows, empty_fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                             for k, v in row.items()})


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
          f"sampled_users={len(sampled_users)} nonempty_sessions={n_with}; mode={mode}")
    desc_proxy, profile_proxy = load_offline_proxies(data_dir) if mode == "offline" else ({}, {})
    runner = RequestRunner(dataset, mode, args, out_dir)
    sid_to_uid = {sid: uid for uid in sampled_users for sid in user_sessions[uid]}
    phase1 = {}

    def local(sid):
        text = desc_proxy.get(sid, OFFLINE_LOCAL)
        return sid, runner.run("phase1", sid_to_uid[sid], sid,
                               build_session_prompt(reviews[sid]), CHAT_MAX_TOKENS_SESSION,
                               text, "existing_proxy" if sid in desc_proxy else "placeholder")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(local, sid) for sid in sampled_sids if reviews.get(sid)]
        for future in as_completed(futures):
            sid, rec = future.result()
            phase1[sid] = rec

    def cumulative(uid):
        descs, calls, snapshots = [], [], []
        if any(phase1[sid]['status'] == 'failed' for sid in user_sessions[uid] if sid in phase1):
            return uid, calls, snapshots
        for sid in user_sessions[uid]:
            rec = phase1.get(sid)
            if rec is None:
                continue
            descs.append(rec["text"])
            if len(descs) == 1:
                snapshots.append(descs[0])  # First NONEMPTY local, not first sid.
                continue
            result = runner.run("phase2", uid, sid, build_cumulative_profile_prompt(descs),
                                CHAT_MAX_TOKENS_PROFILE, profile_proxy.get(sid, OFFLINE_GLOBAL),
                                "existing_proxy" if sid in profile_proxy else "placeholder")
            calls.append(result)
            if result['status'] == 'failed':
                break
            snapshots.append(result["text"])
        return uid, calls, snapshots

    phase2, profiles = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(cumulative, uid) for uid in sampled_users]):
            uid, calls, snapshots = future.result()
            phase2[uid], profiles[uid] = calls, snapshots

    per_user = []
    for uid in sampled_users:
        sids = user_sessions[uid]
        p1 = [phase1[sid] for sid in sids if sid in phase1]
        p2 = phase2[uid]
        r1, r2 = [r["record"] for r in p1], [r["record"] for r in p2]
        records = r1 + r2
        lat1 = [r["latency_s"] for r in r1 if r["latency_s"] is not None]
        lat2 = [r["latency_s"] for r in r2 if r["latency_s"] is not None]
        texts = [r["text"] for r in p1 if r["text"]]
        desc_bytes = sum(len(text.encode("utf-8")) for text in texts)
        snapshots = profiles[uid]
        vector_bytes = EMBED_DIM * FLOAT_BYTES if snapshots else 0
        snapshot_vector_bytes = len(snapshots) * EMBED_DIM * FLOAT_BYTES
        snapshot_text_bytes = sum(len(text.encode("utf-8")) for text in snapshots)
        per_user.append({
            "dataset": dataset, "uid": uid, "n_sessions": len(sids),
            "sessions_with_reviews": sum(bool(reviews.get(sid)) for sid in sids),
            "nonempty_local_summaries": len(texts),
            "phase1_calls": len(r1), "phase2_calls": len(r2), "calls": len(records),
            "pipeline_complete": not any(rec['status'] == 'failed' for rec in records),
            **request_totals(records),
            "phase1_input_tokens": token_sum(r1, "prompt_tokens"),
            "phase1_output_tokens": token_sum(r1, "completion_tokens"),
            "phase2_input_tokens": token_sum(r2, "prompt_tokens"),
            "phase2_output_tokens": token_sum(r2, "completion_tokens"),
            "input_tokens": token_sum(records, "prompt_tokens"),
            "output_tokens": token_sum(records, "completion_tokens"),
            "logical_input_tokens": token_sum(records, "logical_prompt_tokens"),
            "logical_output_tokens": token_sum(records, "logical_completion_tokens"),
            "actual_input_tokens": token_sum(records, "actual_prompt_tokens"),
            "actual_output_tokens": token_sum(records, "actual_completion_tokens"),
            "service_time_s": (sum(rec['service_time_s'] for rec in records
                                   if rec['service_time_s'] is not None) if lat1 or lat2 else None),
            "call_elapsed_time_s": sum(lat1 + lat2) if lat1 or lat2 else None,
            "critical_path_s": max(lat1, default=0) + sum(lat2) if lat1 or lat2 else None,
            "storage_kb": (vector_bytes + desc_bytes) / 1024,
            "embedding_kb": vector_bytes / 1024, "text_kb": desc_bytes / 1024,
            "live_user_cache_kb": (vector_bytes + desc_bytes) / 1024,
            "history_snapshot_embedding_kb": snapshot_vector_bytes / 1024,
            "history_snapshot_text_kb": snapshot_text_bytes / 1024,
            "history_snapshot_storage_kb": (snapshot_vector_bytes + snapshot_text_bytes) / 1024,
            "usage_kind": "estimate" if mode == "offline" else "response_usage",
            "storage_kind": "estimate_only_no_vectors_generated",
        })
    records = sorted(runner.records, key=lambda r: (r["uid"], r["session_id"], r["phase"]))
    p1_records = [r for r in records if r["phase"] == "phase1"]
    p2_records = [r for r in records if r["phase"] == "phase2"]
    total_users = len(all_users)
    full = {name: extrapolate(per_user, field, total_users) for name, field in (
        ("phase1_calls", "phase1_calls"), ("phase2_calls", "phase2_calls"),
        ("total_calls", "calls"), ("actual_api_requests", "actual_api_requests"),
        ("successful_api_requests", "successful_api_requests"),
        ("failed_api_requests", "failed_api_requests"), ("retry_requests", "retry_requests"),
        ("missing_usage_requests", "missing_usage_requests"),
        ("cache_hits", "cache_hits"), ("input_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"), ("logical_input_tokens", "logical_input_tokens"),
        ("logical_output_tokens", "logical_output_tokens"),
        ("actual_input_tokens", "actual_input_tokens"), ("actual_output_tokens", "actual_output_tokens"))}
    full["total_tokens"] = (full["input_tokens"] + full["output_tokens"]
                            if full["input_tokens"] is not None and full["output_tokens"] is not None else None)
    for name, field in (("storage_gb", "storage_kb"), ("embedding_gb", "embedding_kb"),
                        ("live_user_cache_gb", "live_user_cache_kb"),
                        ("history_snapshot_storage_gb", "history_snapshot_storage_kb")):
        value = extrapolate(per_user, field, total_users)
        full[name] = value / 1024 ** 2 if value is not None else None
    serial = extrapolate(per_user, "call_elapsed_time_s", total_users)
    full.update({"serial_hours": serial / 3600 if serial is not None else None,
                 "concurrent_hours_at_workers": serial / args.workers / 3600 if serial is not None else None,
                 "scaled_from_sample_hours": None, "is_estimate": True,
                 "pipeline_complete": all(row['pipeline_complete'] for row in per_user),
                 "estimate_note": "Sampled per-user means x total users, including zero-text users. "
                 "Estimates are unavailable if any sampled pipeline fails. Timing includes retries/backoff; "
                 "elapsed_time/workers is idealized, not a measured full run or manuscript value."})
    metrics = ("n_sessions", "calls", "logical_calls", "actual_api_requests", "cache_hits",
               "input_tokens", "output_tokens", "logical_input_tokens", "logical_output_tokens",
               "storage_kb", "live_user_cache_kb", "history_snapshot_storage_kb",
               "service_time_s", "call_elapsed_time_s", "critical_path_s")
    summary = {"dataset": dataset, "mode": mode, "model": args.model if mode == "live" else "offline-estimate",
               "seed": seed, "workers": args.workers, "temperature": args.temperature,
               "sampled_users": len(per_user), "sampled_sessions": len(sampled_sids),
               "sessions_with_reviews": n_with, "dataset_total_users": total_users,
               "dataset_total_sessions": total_sessions,
               "dataset_avg_sessions_per_user": total_sessions / max(1, total_users),
               "user_metrics": {k: stats_block([r[k] for r in per_user]) for k in metrics},
               **request_totals(records), "sample_calls": len(records),
               "pipeline_complete": all(row['pipeline_complete'] for row in per_user),
               "incomplete_users": sum(not row['pipeline_complete'] for row in per_user),
               "sample_phase1_calls": len(p1_records), "sample_phase2_calls": len(p2_records),
               "avg_tokens": {"phase1_input": _mean([r["prompt_tokens"] for r in p1_records]),
                              "phase1_output": _mean([r["completion_tokens"] for r in p1_records]),
                              "phase2_input": _mean([r["prompt_tokens"] for r in p2_records]),
                              "phase2_output": _mean([r["completion_tokens"] for r in p2_records])},
               "avg_latency_s": {"phase1": _mean([r["latency_s"] for r in p1_records]),
                                 "phase2": _mean([r["latency_s"] for r in p2_records]),
                                 "all": _mean([r["latency_s"] for r in records])},
               "usage_kind": "estimate" if mode == "offline" else "response_usage",
               "usage_note": "Live actual tokens sum response usage across all attempts, including HTTP failures; "
               "totals are unknown if any attempt lacks usage. Cached requests have zero new tokens "
               "and no new service latency; their old usage is logical usage only.",
               "storage_note": "Sizing only: one latest 768-float32 vector per active user plus all local "
               "summaries. Historical vector/text snapshots and resume cache are separate, not paper live user cache.",
               "cost_scope": "Post-session completed-history updates only; a prompt containing the current "
               "session is NOT valid for predicting that session. No training profiles generated.",
               "session_order": "shared loader order: timestamp when supplied, otherwise chronological sid",
               "offline_note": "All offline token/output/storage values are estimates using existing proxy "
               "texts or 50/60-word sizing placeholders; no API requests or latency.",
               "full_estimate": full,
               "sample_wall_seconds": time.perf_counter() - started if mode == "live" else None}
    write_csv(out_dir / f"{dataset}_per_user.csv", per_user, ["dataset", "uid", "calls"])
    write_csv(out_dir / f"{dataset}_calls.csv", records, ["dataset", "phase", "uid", "session_id"])
    with open(out_dir / f"{dataset}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{dataset}] logical={summary['logical_calls']} cache={summary['cache_hits']} "
          f"actual_requests={summary['actual_api_requests']} failed={summary['failed_api_requests']}")
    return summary


def print_table(summaries):
    print("\nPer-user statistics (offline values are estimates; storage is sizing only)")
    print(f"{'dataset':<12}{'users':>8}{'sess/user':>12}{'calls/user':>12}"
          f"{'in_tok/user':>14}{'out_tok/user':>14}{'storage_KB':>14}")
    def fmt(value, digits=1):
        return "-" if value is None else f"{value:,.{digits}f}"
    for summary in summaries:
        metrics = summary["user_metrics"]
        print(f"{summary['dataset']:<12}{summary['sampled_users']:>8}" + "".join(
            f"{fmt(metrics[key]['mean']):>{width}}" for key, width in
            (("n_sessions", 12), ("calls", 12), ("input_tokens", 14),
             ("output_tokens", 14), ("storage_kb", 14))))
    print("\nFull-dataset ESTIMATE (per-user mean extrapolation, not manuscript values)")
    print(f"{'dataset':<12}{'calls':>14}{'in_tokens':>16}{'out_tokens':>16}"
          f"{'serial_h':>12}{'workers_h':>12}{'storage_GB':>14}")
    for summary in summaries:
        full = summary["full_estimate"]
        print(f"{summary['dataset']:<12}" + "".join(f"{fmt(full[key]):>{width}}"
              for key, width in (("total_calls", 14), ("input_tokens", 16),
                                 ("output_tokens", 16), ("serial_hours", 12),
                                 ("concurrent_hours_at_workers", 12), ("storage_gb", 14))))


def add_common_arguments(parser, users, timeout):
    parser.add_argument("--datasets", default="lastfm,yelp")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--users", type=int, default=users)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--model", default=os.environ.get("LLM_CHAT_MODEL", "").strip())
    parser.add_argument("--api-base", default=os.environ.get("LLM_API_BASE", "").strip())
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=CHAT_TEMPERATURE)
    parser.add_argument("--timeout", type=float, default=timeout)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--out-dir", default="outputs/llm_stats")


def validate_arguments(parser, args):
    if args.users < 0 or args.workers < 1 or args.retries < 1 or args.timeout <= 0:
        parser.error("users must be >=0; workers, retries and timeout must be positive")
    validate_live_config(args.mode, args)


def main():
    parser = argparse.ArgumentParser(description="Post-session LLM update-cost statistics.")
    add_common_arguments(parser, 200, 120.0)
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
    with open(out_dir / "summary_all.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print_table(summaries)


if __name__ == "__main__":
    main()
