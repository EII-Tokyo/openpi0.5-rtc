"""Align recorded observations with real dispatches and score finite replay jobs."""

from bisect import bisect_left
from collections import Counter, deque
from contextlib import closing
import io
import json
import logging
import socket
import sqlite3
import sys
import time
from pathlib import Path

HORIZON = 50
MAX_ACTION_GAP_NS = 100_000_000


def atomic_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, allow_nan=False))
    staging.replace(path)


def align(samples, rows):
    stamps = [row[1] for row in rows]
    if any(right < left for left, right in zip(stamps, stamps[1:])):
        raise ValueError("Dispatch timestamps are out of order")
    counts = Counter()
    aligned = []
    for sample_id, observed_unix in samples:
        stamp = round(observed_unix * 1e9)
        start = bisect_left(stamps, stamp)
        chunk = rows[start:start + HORIZON]
        if len(chunk) < HORIZON:
            counts["incomplete_tail"] += 1
            continue
        first, last = chunk[0], chunk[-1]
        if first[1] - stamp > MAX_ACTION_GAP_NS:
            counts["observation_gap"] += 1
            continue
        if (any(row[2] is None for row in chunk)
                or any(b[0] != a[0] + 1 or not 0 < b[1] - a[1] <= MAX_ACTION_GAP_NS
                       for a, b in zip(chunk, chunk[1:]))):
            counts["invalid_action_chunk"] += 1
            continue
        aligned.append(({
            "id": sample_id, "first_step": first[0], "last_step": last[0],
            "alignment_ms": (first[1] - stamp) / 1e6,
            "horizon_ms": (last[1] - first[1]) / 1e6,
        }, [row[2] for row in chunk]))
    return aligned, counts


def prepare(archive_path, actions_path, fixture):
    import numpy as np
    from transformers import PreTrainedTokenizerFast
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    capture = json.loads(actions_path.read_text())
    rows = capture["rows"]
    if len(rows) != capture["recorded_steps"]:
        raise ValueError("Unexpected number of recorded steps")
    with closing(sqlite3.connect(f"file:{archive_path}?mode=ro", uri=True)) as db:
        samples = db.execute(
            "SELECT id, observed FROM scored WHERE observed BETWEEN ? AND ? ORDER BY observed, id",
            (rows[0][1] / 1e9, rows[-1][1] / 1e9),
        ).fetchall()
    aligned, omitted = align(samples, rows)
    if not aligned:
        raise ValueError("No observations have a complete recorded action window")
    config = json.loads((fixture / "config.json").read_text())
    summary = json.loads((fixture / "data-summary.json").read_text())
    low = np.asarray(summary["normalization_q01"], dtype=np.float32)
    high = np.asarray(summary["normalization_q99"], dtype=np.float32)
    if low.shape != (14,) or high.shape != (14,) or not np.all(high > low):
        raise ValueError("Invalid Q-model action normalization")
    snapshot = Path("/data/huggingface/hub/models--physical-intelligence--fast/snapshots") / config["fast_revision"]
    params = json.loads((snapshot / "processor_config.json").read_text())
    processor = get_class_from_dynamic_module(params["auto_map"]["AutoProcessor"], str(snapshot), local_files_only=True)
    fast = processor(PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json")),
                     scale=params["scale"], vocab_size=params["vocab_size"], min_token=params["min_token"])
    plan = []
    for start in range(0, len(aligned), 64):
        batch = aligned[start:start + 64]
        unit = 2 * (np.asarray([actions for _, actions in batch], dtype=np.float32) - low) / (high - low) - 1
        if not np.isfinite(unit).all() or unit.shape != (len(batch), HORIZON, 14):
            raise ValueError("Invalid action tensor")
        for (metadata, _), tokens, fraction in zip(
            batch, fast(np.clip(unit, -1, 1)), np.mean(np.abs(unit) > 1, axis=(1, 2)), strict=True
        ):
            if not tokens:
                raise ValueError(f"Empty FAST encoding for frame {metadata['id']}")
            plan.append({**metadata, "tokens": [int(token) for token in tokens], "clip_fraction": float(fraction)})
    payload = {"rollout": capture["rollout"], "eligible": len(plan), "omitted": dict(omitted), "samples": plan}
    atomic_json(actions_path.parent / "plan.json", payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "samples"}))


def robot_waiting():
    # This is a read-only lookup of the local runtime state. Fail closed on a stale heartbeat.
    with socket.create_connection(("127.0.0.1", 6379), timeout=0.1) as conn:
        conn.sendall(b"*2\r\n$3\r\nGET\r\n$21\r\naloha_recording_state\r\n")
        with conn.makefile("rb") as reply:
            length = int(reply.readline()[1:])
            if not 0 < length <= 8192:
                return False
            record = json.loads(reply.read(length))
    return record.get("mode") == "waiting" and 0 <= time.time() - record["timestamp"] < 3


class QJob:
    def __init__(self, archive):
        self.archive = archive
        self.plan_path = archive.path.parent / "q-jobs" / "plan.json"
        self.rollout = None
        self.plan_version = None
        self.pending = deque()
        self.eligible = None
        self.omitted = {}
        self.status = "not_scored"
        self.wait_checked = 0.0
        self.waiting = False
        self.estimate = 0.105

    def status_for(self, rollout, count):
        if rollout != self.rollout:
            return {"status": "complete" if count else "not_scored", "eligible": None, "omitted": {}}
        return {"status": self.status, "eligible": self.eligible, "omitted": self.omitted}

    def step(self, predictor, deadline=None):
        from PIL import Image

        try:
            version = self.plan_path.stat().st_mtime_ns if self.plan_path.exists() else None
            if version is None:
                return False
            if version != self.plan_version:
                self.plan_version = version
                plan = json.loads(self.plan_path.read_text())
                self.rollout = plan["rollout"]
                self.eligible = plan["eligible"]
                self.omitted = plan["omitted"]
                with self.archive.connection() as db:
                    scored = {row[0] for row in db.execute("SELECT id FROM q_results WHERE rollout = ?", (self.rollout,))}
                self.pending = deque(row for row in plan["samples"] if row["id"] not in scored)
                self.status = "queued" if self.pending else "complete"
            if not self.pending:
                return False
            now = time.monotonic()
            if now - self.wait_checked > 0.20:
                self.wait_checked = now
                try:
                    self.waiting = robot_waiting()
                except (OSError, ValueError, KeyError):
                    self.waiting = False
            if not self.waiting:
                self.status = "paused_for_robot"
                return False
            if deadline is not None and deadline - time.monotonic() < self.estimate:
                return False
            self.status = "scoring"
            sample = self.pending[0]
            with self.archive.connection() as db:
                pngs = db.execute("SELECT high, low, left_wrist, right_wrist FROM scored WHERE id = ?",
                                  (sample["id"],)).fetchone()
            images = []
            for png in pngs:
                with Image.open(io.BytesIO(png)) as photo:
                    images.append(photo.convert("RGB"))
            q = predictor.predict(images, sample["tokens"])["value"]
            with self.archive.connection() as db, db:
                db.execute("INSERT INTO q_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (sample["id"], self.rollout, q, sample["first_step"], sample["last_step"],
                            sample["alignment_ms"], sample["horizon_ms"], sample["clip_fraction"]))
            self.pending.popleft()
            self.estimate = max(0.08, 1.12 * (time.monotonic() - now), self.estimate * 0.98)
            if not self.pending:
                self.status = "complete"
                logging.info("Q replay complete for %s (%s aligned frames)", self.rollout, self.eligible)
            return True
        except Exception:
            self.pending.clear()
            self.status = "error"
            logging.exception("Offline Q replay failed")
            return False


if __name__ == "__main__":
    prepare(*(Path(arg) for arg in sys.argv[1:]))
