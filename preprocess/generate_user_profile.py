# -*- coding: utf-8 -*-

import argparse
import hashlib
import inspect
import json
import logging
import os
import pickle
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from urllib.parse import urlsplit

import numpy as np
import requests

SEP_NAME_REVIEW = "<SEP>"
SEP_ENTRY = "||"
EMBED_DIM = 768
MAX_ITEMS_PER_SESSION = 50
CHAT_MAX_TOKENS_SESSION = 256
CHAT_MAX_TOKENS_PROFILE = 384
CHAT_TEMPERATURE = 0.3
MAX_RETRIES = 5
BASE_BACKOFF_SEC = 1.0
FORMAT = "gup-history-v1"
DESC_CHECKPOINT = "checkpoint_session_desc_gup-v1.pkl"
PROFILE_CHECKPOINT = "checkpoint_session_profile_gup-v1.pkl"
EMBED_CHECKPOINT = "checkpoint_user_embeddings_gup-v1.pkl"

logger = logging.getLogger("generate_user_profile")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class RunStats:
    def __init__(self):
        self.success = self.failed = self.skipped = self.total_api_calls = 0
        self.start_time = time.time()
        self.errors = []
        self._lock = threading.Lock()

    def log_success(self):
        with self._lock:
            self.success += 1
            self.total_api_calls += 1

    def log_failure(self, error_msg):
        with self._lock:
            self.failed += 1
            self.total_api_calls += 1
            self.errors = (self.errors + [error_msg])[-10:]

    def log_skip(self):
        with self._lock:
            self.skipped += 1

    def summary(self):
        logger.info("Completed summaries=%d, failed tasks=%d, reused/missing=%d, elapsed=%.1fs",
                    self.success, self.failed, self.skipped, time.time() - self.start_time)


def parse_args():
    parser = argparse.ArgumentParser(description="Offline-precomputed, history-only GUP cache.")
    parser.add_argument("--api_base", default=os.environ.get("LLM_API_BASE"))
    parser.add_argument("--chat_model", default=os.environ.get("LLM_CHAT_MODEL"))
    parser.add_argument("--embed_model_name", required=True,
                        help="Existing local sentence-transformers model directory; output must be 768-d.")
    parser.add_argument("--embed_device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_workers", type=int, default=10)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--data_dir", default=".")
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()
    args.api_key = os.environ.get("LLM_API_KEY")
    if any(getattr(args, name) <= 0 for name in
           ("batch_size", "max_workers", "checkpoint_interval", "log_interval")):
        parser.error("Batch, worker and interval values must be positive.")
    return args


def _timestamp(value):
    try:
        result = float(value)
    except ValueError:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        result = dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()
    if not np.isfinite(result):
        raise ValueError("Invalid session timestamp")
    return result


def _read_interaction_records(path):
    records = []
    if not os.path.exists(path):
        logger.warning("An interaction split is missing.")
        return records
    time_column = None
    time_names = {"timestamp", "time", "date", "first_ts", "start_time",
                  "session_start", "session_time", "session_timestamp"}
    with open(path, "r", encoding="utf-8-sig") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if parts[0].strip().lower() == "sessionid":
                columns = [p.strip().lower() for p in parts]
                time_column = next((i for i, p in enumerate(columns) if p in time_names), None)
                continue
            if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError("Malformed interaction row")
            sid, uid = int(parts[0]), int(parts[1])
            timestamp = None
            if time_column is not None:
                if time_column >= len(parts) or not parts[time_column].strip():
                    raise ValueError("Missing session timestamp")
                timestamp = _timestamp(parts[time_column])
            records.append((sid, uid, timestamp))
    return records


def _read_interaction_file(path):
    return [(sid, uid) for sid, uid, _ in _read_interaction_records(path)]


def load_user_sessions(data_dir):
    owners, times, user_sessions = {}, {}, {}
    for name in ("train.txt", "valid.txt", "test.txt"):
        for sid, uid, timestamp in _read_interaction_records(os.path.join(data_dir, name)):
            if sid in owners:
                if owners[sid] != uid or times[sid] != timestamp:
                    raise ValueError("Conflicting session owner or timestamp")
                continue
            owners[sid], times[sid] = uid, timestamp
            user_sessions.setdefault(uid, []).append(sid)
    for sessions in user_sessions.values():
        timed = [times[sid] is not None for sid in sessions]
        if any(timed):
            if not all(timed):
                raise ValueError("Incomplete chronological timestamps for a user")
            sessions.sort(key=lambda sid: (times[sid], sid))
        else:
            # Preprocessing must assign sid in chronological order when no time column is retained.
            sessions.sort()
    logger.info("Loaded %d users and %d sessions.", len(user_sessions), len(owners))
    return user_sessions, max(owners, default=-1)


def load_num_users(data_dir, user_sessions):
    actual = max(user_sessions, default=-1) + 1
    path = os.path.join(data_dir, "stats.txt")
    if not os.path.exists(path):
        return actual
    with open(path, "r", encoding="utf-8-sig") as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if not lines:
        return actual
    header = lines[0].split()
    if "num_users" in header:
        if len(lines) < 2:
            raise ValueError("Missing stats values")
        count = int(lines[1].split()[header.index("num_users")])
    elif header[0].isdigit():
        count = int(header[0])
    else:
        raise ValueError("Unrecognized stats format")
    if count < 0:
        raise ValueError("Invalid user count")
    return max(count, actual)


def _robust_split_entries(blob):
    merged = []
    for chunk in blob.split(SEP_ENTRY) if blob else []:
        if SEP_NAME_REVIEW in chunk:
            merged.append(chunk)
        elif merged:
            merged[-1] += SEP_ENTRY + chunk
    entries = []
    for chunk in merged:
        name, _, review = chunk.partition(SEP_NAME_REVIEW)
        if name.strip() or review.strip():
            entries.append((name.strip(), review.strip()))
    return entries


def load_session_reviews(data_dir, wanted=None):
    result = {}
    for split in ("train", "valid", "test"):
        path = os.path.join(data_dir, "session_reviews_" + split + ".txt")
        if not os.path.exists(path):
            logger.warning("A review split is missing; those sessions retain previous history.")
            continue
        with open(path, "r", encoding="utf-8-sig") as stream:
            for raw in stream:
                sid_string, separator, blob = raw.rstrip("\r\n").partition("\t")
                if sid_string.lower() == "sessionid" or not raw.strip():
                    continue
                if not separator or not sid_string.isdigit():
                    raise ValueError("Malformed session review row")
                sid = int(sid_string)
                if wanted is not None and sid not in wanted:
                    continue
                entries = _robust_split_entries(blob)
                if sid in result and result[sid] != entries:
                    raise ValueError("Conflicting session reviews")
                result[sid] = entries
    return result


def build_session_prompt(entries):
    if len(entries) > MAX_ITEMS_PER_SESSION:
        raise ValueError("Session exceeds the experimental 50-item limit; no entries were truncated")
    reviews = []
    for index, (name, review) in enumerate(entries, 1):
        safe_review = review.replace('"', "'")
        reviews.append(f'{index}. {name}: "{safe_review}"')
    return (
        "Assume you are a consumer shopping online. "
        "Below are your interaction records in one completed session:\n\n"
        + "\n".join(reviews)
        + "\n\nPlease summarize your overall interests reflected in this session in 1-2 concise sentences "
        "(within 50 English words). Focus on general preference patterns rather than evaluating any single item. "
        "Use only these records; do not invent external facts. Return only the profile, not reasoning."
    )


def build_cumulative_profile_prompt(session_descs):
    history = "\n".join(f"{index}. {desc}" for index, desc in enumerate(session_descs, 1))
    return (
        "Assume you are a consumer shopping online. "
        "Over multiple completed sessions (listed from earliest to most recent), "
        "you have shown the following interests:\n\n"
        + history
        + "\n\nPlease summarize your overall long-term preferences in 2-3 sentences "
        "(within 60 English words), giving slightly more weight to recent sessions. "
        "Consider every listed session and illustrate general preference patterns. "
        "Use only this history; do not invent external facts. Return only the profile, not reasoning."
    )


def _valid_profile_text(text, local):
    if not isinstance(text, str) or not text.strip():
        return False
    text = text.strip()
    if len(text) > (1200 if local else 1600) or len(text.split()) > (50 if local else 60):
        return False
    if not re.search(r"[A-Za-z]", text) or re.search(r"<\s*/?\s*(think|analysis)\b|```", text, re.I):
        return False
    sentences = [part for part in re.split(r'''[.!?]+["')\]]*(?:\s+|$)''', text) if part.strip()]
    return (1 <= len(sentences) <= 2) if local else (2 <= len(sentences) <= 3)


def _sleep_backoff(attempt):
    time.sleep(BASE_BACKOFF_SEC * (2 ** attempt) + random.uniform(0, 1))


def chat_complete(api_key, api_base, model, prompt,
                  max_tokens):
    if not api_key or not api_base or not model:
        raise ValueError("Set LLM_API_KEY, LLM_API_BASE and LLM_CHAT_MODEL (base/model may use CLI overrides)")
    parsed = urlsplit(api_base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Invalid API base configuration")
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": CHAT_TEMPERATURE, "max_tokens": max_tokens}
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(api_base.rstrip("/") + "/chat/completions",
                                     headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            choice = response.json()["choices"][0]
            content = choice["message"].get("content")
            if choice.get("finish_reason") not in (None, "stop") or not _valid_profile_text(
                    content, max_tokens == CHAT_MAX_TOKENS_SESSION):
                raise ValueError("Invalid profile output")
            return content.strip()
        except Exception as exc:
            logger.warning("Chat attempt %d/%d failed (%s).", attempt + 1, MAX_RETRIES, type(exc).__name__)
        if attempt + 1 < MAX_RETRIES:
            _sleep_backoff(attempt)
    return None


def _fingerprint(*values):
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _llm_fingerprint(api_base, chat_model):
    return _fingerprint("gup-v1-prompts", api_base, chat_model, CHAT_TEMPERATURE,
                        build_session_prompt([]), build_cumulative_profile_prompt([]))


def _load_pickle(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "rb") as stream:
        return pickle.load(stream)


def _save_pickle(obj, path):
    temporary = path + ".tmp"
    with open(temporary, "wb") as stream:
        pickle.dump(obj, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def _checkpoint(path, kind):
    cache = _load_pickle(path, {"format": kind, "entries": {}})
    if not isinstance(cache, dict) or cache.get("format") != kind or not isinstance(cache.get("entries"), dict):
        raise ValueError("Invalid gup-v1 checkpoint")
    return cache


def _parallel_results(function, jobs, workers):
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        def fill():
            while len(pending) < workers * 2:
                try:
                    job = next(jobs)
                except StopIteration:
                    return
                pending[pool.submit(function, job)] = job
        fill()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    yield job, future.result(), None
                except Exception as exc:
                    yield job, None, type(exc).__name__
            fill()


def phase1_session_descriptions(args, session2reviews, all_session_ids, stats):
    path = os.path.join(args.output_dir, DESC_CHECKPOINT)
    cache = _checkpoint(path, "gup-v1-descriptions")
    config = _llm_fingerprint(args.api_base, args.chat_model)
    descriptions, pending = {}, []
    for sid in all_session_ids:
        entries = session2reviews.get(sid, [])
        if not any(review.strip() for _, review in entries):
            descriptions[sid] = ""
            stats.log_skip()
            continue
        fingerprint = _fingerprint(config, build_session_prompt(entries))
        record = cache["entries"].get(sid, {})
        if record.get("fingerprint") == fingerprint and _valid_profile_text(record.get("text"), True):
            descriptions[sid] = record["text"]
            stats.log_skip()
        else:
            pending.append((sid, fingerprint))

    def generate(job):
        sid, _ = job
        text = chat_complete(args.api_key, args.api_base, args.chat_model,
                             build_session_prompt(session2reviews[sid]), CHAT_MAX_TOKENS_SESSION)
        if not _valid_profile_text(text, True):
            raise RuntimeError("Local summary failed")
        return text.strip()

    failures = completed = 0
    try:
        for (sid, fingerprint), text, error in _parallel_results(generate, pending, args.max_workers):
            if error:
                failures += 1
                stats.log_failure("local summary failed")
                logger.warning("Local summary failed for session %d (%s).", sid, error)
                continue
            descriptions[sid] = text
            cache["entries"][sid] = {"fingerprint": fingerprint, "text": text}
            stats.log_success()
            completed += 1
            if completed % args.checkpoint_interval == 0:
                _save_pickle(cache, path)
            if completed % args.log_interval == 0:
                stats.summary()
    finally:
        _save_pickle(cache, path)
    if failures:
        raise RuntimeError("Local summaries failed; successful checkpoints retained, no final cache published")
    return descriptions


def _generate_user_profiles_serial(api_key, api_base, chat_model, uid, sessions,
                                   session_desc, existing_profiles, on_profile=None):
    result, descriptions = {}, []
    previous = ""
    prefix = _fingerprint(_llm_fingerprint(api_base, chat_model), uid)
    for sid in sessions:
        if sid not in session_desc:
            raise RuntimeError("Local summary is unavailable")
        desc = session_desc[sid]
        if not desc:
            result[sid] = previous
            continue
        descriptions.append(desc)
        prefix = _fingerprint(prefix, sid, desc)
        record = existing_profiles.get(sid, {})
        if (isinstance(record, dict) and record.get("uid") == uid and
                record.get("fingerprint") == prefix and
                _valid_profile_text(record.get("text"), len(descriptions) == 1)):
            previous = record["text"]
        else:
            if len(descriptions) == 1:
                previous = desc
            else:
                previous = chat_complete(api_key, api_base, chat_model,
                                         build_cumulative_profile_prompt(descriptions), CHAT_MAX_TOKENS_PROFILE)
                if not _valid_profile_text(previous, False):
                    raise RuntimeError("Global summary failed")
                previous = previous.strip()
            record = {"uid": uid, "fingerprint": prefix, "text": previous}
            if on_profile:
                on_profile(sid, record, len(descriptions) > 1)
        result[sid] = previous
    return result


def phase2_cumulative_profiles(args, user_sessions, session_desc, stats):
    path = os.path.join(args.output_dir, PROFILE_CHECKPOINT)
    cache = _checkpoint(path, "gup-v1-profiles")
    existing = dict(cache["entries"])
    lock = threading.Lock()
    completed = 0

    def remember(sid, record, api_call):
        nonlocal completed
        with lock:
            cache["entries"][sid] = record
            completed += 1
            if api_call:
                stats.log_success()
            else:
                stats.log_skip()
            if completed % args.checkpoint_interval == 0:
                _save_pickle(cache, path)
            if completed % args.log_interval == 0:
                stats.summary()

    def generate(uid):
        return _generate_user_profiles_serial(args.api_key, args.api_base, args.chat_model,
                                              uid, user_sessions[uid], session_desc, existing, remember)

    profiles, failures = {}, 0
    try:
        for uid, result, error in _parallel_results(generate, user_sessions, args.max_workers):
            if error:
                failures += 1
                stats.log_failure("global summary failed")
                logger.warning("Global summary failed for user %d (%s).", uid, error)
            else:
                profiles.update(result)
    finally:
        _save_pickle(cache, path)
    if failures:
        raise RuntimeError("Global summaries failed; successful checkpoints retained, no final cache published")
    return profiles


def _encode_batch(model, texts, batch_size):
    vectors = np.asarray(model.encode(texts, batch_size=batch_size, show_progress_bar=False), dtype=np.float32)
    if vectors.shape != (len(texts), EMBED_DIM) or not np.isfinite(vectors).all():
        raise ValueError("Embedding output must be finite float32[N,768]; padding/trimming is forbidden")
    return vectors


def _model_fingerprint(path):
    path = os.path.abspath(path)
    metadata = []
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            file_path = os.path.join(root, name)
            stat = os.stat(file_path)
            metadata.append((os.path.relpath(file_path, path), stat.st_size, stat.st_mtime_ns))
    return _fingerprint("gup-v1-local-embedding", path, metadata)


def vectorize_history_profiles(args, user_sessions, session_desc, session_profile, num_users, local_embed_model):
    path = os.path.join(args.output_dir, EMBED_CHECKPOINT)
    cache = _load_pickle(path, {"format": "gup-v1-embeddings", "versions": [],
                                "text_embeddings": {}, "users": {}})
    if not isinstance(cache, dict) or cache.get("format") != "gup-v1-embeddings":
        raise ValueError("Invalid gup-v1 embedding checkpoint")
    model_fingerprint = _model_fingerprint(args.embed_model_name)
    if cache.get("model_fingerprint") != model_fingerprint:
        cache["text_embeddings"] = {}
        cache["users"] = {}
    cache["model_fingerprint"] = model_fingerprint
    versions, vectors = cache["versions"], cache["text_embeddings"]
    version_rows = {}
    for row, version in enumerate(versions, 1):
        if _fingerprint(version["text"]) != version["text_fingerprint"] or not version["text"].strip():
            raise ValueError("Invalid historical text fingerprint")
        key = (version["uid"], version["sid"], version["text_fingerprint"])
        if key in version_rows:
            raise ValueError("Duplicate historical version")
        version_rows[key] = row
    session_rows, session_users, history_text, latest_rows = {}, {}, {}, {}
    for uid, sessions in user_sessions.items():
        if not 0 <= uid < num_users:
            raise ValueError("User outside embedding range")
        previous_row, previous_text = 0, ""
        for sid in sessions:
            if sid in session_users:
                raise ValueError("Duplicate session owner")
            session_rows[sid], session_users[sid] = previous_row, uid
            history_text[sid] = previous_text
            if sid not in session_desc or sid not in session_profile:
                raise RuntimeError("Incomplete summaries; no final cache may be published")
            if not session_desc[sid]:
                if session_profile[sid] != previous_text:
                    raise ValueError("Missing text must retain previous history")
                continue
            text = session_profile[sid]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Missing completed history profile")
            fingerprint = _fingerprint(text)
            key = (uid, sid, fingerprint)
            if key not in version_rows:
                versions.append({"uid": uid, "sid": sid, "text_fingerprint": fingerprint, "text": text})
                version_rows[key] = len(versions)
            previous_row, previous_text = version_rows[key], text
        latest_rows[uid] = previous_row
    texts = {version["text_fingerprint"]: version["text"] for version in versions}
    for fingerprint, vector in vectors.items():
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (EMBED_DIM,) or not np.isfinite(vector).all():
            raise ValueError("Invalid cached embedding dimension or value")
        vectors[fingerprint] = vector
    pending = [fingerprint for fingerprint in texts if fingerprint not in vectors]
    try:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            encoded = _encode_batch(local_embed_model, [texts[fingerprint] for fingerprint in batch], args.batch_size)
            vectors.update(zip(batch, encoded))
            _save_pickle(cache, path)
    finally:
        _save_pickle(cache, path)
    profile_embeddings = np.zeros((len(versions) + 1, EMBED_DIM), dtype=np.float32)
    for row, version in enumerate(versions, 1):
        profile_embeddings[row] = vectors[version["text_fingerprint"]]
    user_embeddings = np.zeros((num_users, EMBED_DIM), dtype=np.float32)
    users = {}
    for uid, row in latest_rows.items():
        user_embeddings[uid] = profile_embeddings[row]
        users[uid] = {"text_fingerprint": versions[row - 1]["text_fingerprint"] if row else None,
                      "row": row, "vector": user_embeddings[uid].copy()}
    cache["users"] = users
    _save_pickle(cache, path)
    return {"format": FORMAT, "user_embeddings": user_embeddings,
            "profile_embeddings": profile_embeddings, "session_profile_rows": session_rows,
            "session_users": session_users}, history_text


def vectorize_session_profiles(args, session_profile, num_sessions, local_embed_model):
    matrix = np.zeros((num_sessions, EMBED_DIM), dtype=np.float32)
    sids = sorted(sid for sid, text in session_profile.items() if text and 0 <= sid < num_sessions)
    for start in range(0, len(sids), args.batch_size):
        batch = sids[start:start + args.batch_size]
        matrix[batch] = _encode_batch(local_embed_model, [session_profile[sid] for sid in batch], args.batch_size)
    return matrix


def _load_local_model(args):
    if not os.path.isdir(args.embed_model_name):
        raise ValueError("Embedding model must be an existing local directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    options = {"device": args.embed_device}
    if "local_files_only" in inspect.signature(SentenceTransformer).parameters:
        options["local_files_only"] = True
    model = SentenceTransformer(os.path.abspath(args.embed_model_name), **options)
    if model.get_sentence_embedding_dimension() != EMBED_DIM:
        raise ValueError("Local model must output exactly 768 dimensions")
    return model


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    user_sessions, _ = load_user_sessions(args.data_dir)
    num_users = load_num_users(args.data_dir, user_sessions)
    reviews = load_session_reviews(args.data_dir)
    local_model = _load_local_model(args)
    stats = RunStats()
    sids = sorted(sid for sessions in user_sessions.values() for sid in sessions)
    descriptions = phase1_session_descriptions(args, reviews, sids, stats)
    completed_profiles = phase2_cumulative_profiles(args, user_sessions, descriptions, stats)
    contract, history_text = vectorize_history_profiles(args, user_sessions, descriptions,
                                                       completed_profiles, num_users, local_model)
    _save_pickle(descriptions, os.path.join(args.output_dir, "session_descriptions.pkl"))
    _save_pickle(history_text, os.path.join(args.output_dir, "session_profile_text.pkl"))
    _save_pickle(contract, os.path.join(args.output_dir, "user_profile_emb.pkl"))
    logger.info("Saved %d users, %d historical versions and %d session-start snapshots.",
                num_users, len(contract["profile_embeddings"]) - 1, len(sids))
    stats.summary()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Preprocessing aborted (%s); final caches were not regenerated on generation failure.",
                     type(exc).__name__)
        raise SystemExit(1)
