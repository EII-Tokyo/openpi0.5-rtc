"""Read current camera observations and publish diagnostic-only value estimates."""

import base64
from contextlib import closing
from collections import deque
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
import os
import sqlite3
import struct
from pathlib import Path
from statistics import median, quantiles
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image
import torch
from websockets.sync.client import connect
from q_replay import QJob
import pilot_settings as settings

ROOT = Path.home() / "qwen-vq-no-return-review-20261217"
FIXTURE = ROOT / "run-fixture"
CHECKPOINT = FIXTURE / "run/checkpoint-5000"
CHECKPOINT_SHA256 = "54b6d8c1ff034557589b997d48456eee6217a5726568dc98714669deb2b603c2"
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
BENCHMARK_FRAMES = Path.home() / "qwen-vq-good-bad-20261221/frames"
PREVIEW_URL = "ws://127.0.0.1:8011/ws/cameras"
ARCHIVE_PATH = Path("/data/aloha-photo-rollouts/twist73-value-replay/frames.sqlite3")
MAX_FRAME_AGE = 0.6
MAX_FRAME_SKEW = 0.18


class FramesUnavailable(Exception):
    pass


def timestamps(stamps):
    now = time.time()
    stale = [name for name in CAMERAS
             if not isinstance(stamps.get(name), (float, int))
             or not -0.05 <= now - stamps[name] <= MAX_FRAME_AGE]
    if stale:
        raise FramesUnavailable("stale:" + ",".join(stale))
    first, last = min(stamps.values()), max(stamps.values())
    if last - first > MAX_FRAME_SKEW:
        raise FramesUnavailable("camera_skew")
    return first, last


def decode_packet(packet):
    length, = struct.unpack_from("!I", packet)
    if not 0 < length <= 8192:
        raise ValueError("Invalid camera preview header")
    header = json.loads(packet[4:4 + length])
    cameras = header["cameras"]
    if header["codec"] != "png" or tuple(cam["name"] for cam in cameras) != CAMERAS:
        raise ValueError("Unexpected camera preview format")
    start = 4 + length
    images = []
    for camera in cameras:
        end = start + camera["bytes"]
        if end <= start or end > len(packet):
            raise ValueError("Invalid camera preview length")
        images.append(memoryview(packet)[start:end])
        start = end
    if start != len(packet):
        raise ValueError("Trailing camera preview data")
    return header, images


class Preview:
    def __init__(self):
        self.enabled = threading.Event()
        self.lock = threading.Lock()
        self.packet = None

    def latest(self):
        with self.lock:
            if self.packet is None:
                raise FramesUnavailable("camera_unavailable")
            return self.packet

    def run(self):
        while True:
            self.enabled.wait()
            try:
                with connect(PREVIEW_URL, open_timeout=3, close_timeout=1, compression=None,
                             max_size=16 * 1024**2) as websocket:
                    while self.enabled.is_set():
                        packet = websocket.recv(timeout=2)
                        header, images = decode_packet(packet)
                        with self.lock:
                            self.packet = (header, images)
                        websocket.send(json.dumps({"type": "ack", "sequence": header["sequence"]}))
            except (OSError, TimeoutError, ValueError, KeyError) as exc:
                logging.warning("Could not read camera preview: %s", exc)
            except Exception:
                logging.exception("Camera preview disconnected")
            finally:
                with self.lock:
                    self.packet = None
            time.sleep(0.25)


class Archive:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS scored (
                    id INTEGER PRIMARY KEY,
                    session TEXT NOT NULL,
                    observed REAL NOT NULL,
                    result TEXT NOT NULL,
                    high BLOB NOT NULL, low BLOB NOT NULL,
                    left_wrist BLOB NOT NULL, right_wrist BLOB NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS scored_session ON scored(session, id, observed)")
            db.execute("CREATE INDEX IF NOT EXISTS scored_observed ON scored(observed)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS q_results (
                    id INTEGER PRIMARY KEY, rollout TEXT NOT NULL, q REAL NOT NULL,
                    first_step INTEGER NOT NULL, last_step INTEGER NOT NULL,
                    alignment_ms REAL NOT NULL, horizon_ms REAL NOT NULL, clip_fraction REAL NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS q_results_rollout ON q_results(rollout)")

    def connection(self):
        return closing(sqlite3.connect(self.path, timeout=3))

    def append(self, session, result, images):
        pngs = []
        for image in images:
            data = io.BytesIO()
            image.save(data, format="PNG", compress_level=1)
            pngs.append(data.getvalue())
        with self.connection() as db, db:
            record = db.execute("INSERT INTO scored(session, observed, result, high, low, left_wrist, right_wrist) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (session, result["observed_unix"], json.dumps(result, allow_nan=False), *pngs))
            return record.lastrowid

    def sessions(self):
        with self.connection() as db:
            rows = db.execute("SELECT session, MIN(id), MAX(id), MIN(observed), MAX(observed), COUNT(*) "
                              "FROM scored GROUP BY session ORDER BY MIN(id) DESC").fetchall()
        keys = ("session", "first_id", "last_id", "started_unix", "ended_unix", "count")
        return [dict(zip(keys, row, strict=True)) for row in rows]

    def series(self, session, after):
        with self.connection() as db:
            rows = db.execute("""
                SELECT id, observed, json_extract(result, '$.value'),
                    json_extract(result, '$.model_ms'), json_extract(result, '$.e2e_ms')
                FROM scored WHERE session = ? AND id > ? ORDER BY id
            """, (session, after)).fetchall()
        keys = ("id", "observed_unix", "value", "model_ms", "e2e_ms")
        return [dict(zip(keys, row, strict=True)) for row in rows]

    def frame(self, sample_id):
        with self.connection() as db:
            row = db.execute("SELECT session, result, high, low, left_wrist, right_wrist FROM scored WHERE id = ?",
                             (sample_id,)).fetchone()
        if row is None:
            return None
        session, result, *pngs = row
        photos = {camera: base64.b64encode(png).decode("ascii")
                  for camera, png in zip(CAMERAS, pngs, strict=True)}
        return {**json.loads(result), "id": sample_id, "session": session, "photos": photos}

    def recordings(self):
        catalog = self.path.parent / "q-jobs" / "recordings.json"
        rows = json.loads(catalog.read_text()) if catalog.is_file() else []
        with self.connection() as db:
            # Query the scalar time index for each recording without reading image blobs.
            result = []
            for row in rows:
                count, = db.execute("SELECT COUNT(*) FROM scored WHERE observed BETWEEN ? AND ?",
                                    (row["started_unix"], row["ended_unix"])).fetchone()
                result.append({**row, "value_count": count})
        return result

    def recording(self, rollout):
        entry = next((item for item in self.recordings() if item["id"] == rollout), None)
        if entry is None:
            return None
        with self.connection() as db:
            rows = db.execute("""
                SELECT s.id, observed, json_extract(result, '$.value'), q,
                       first_step, last_step, alignment_ms, horizon_ms, clip_fraction
                FROM scored s LEFT JOIN q_results r ON s.id = r.id AND r.rollout = ?
                WHERE observed BETWEEN ? AND ? ORDER BY observed, s.id
            """, (rollout, entry["started_unix"], entry["ended_unix"])).fetchall()
        keys = ("id", "observed_unix", "value", "q", "first_step", "last_step",
                "alignment_ms", "horizon_ms", "clip_fraction")
        return {"recording": entry, "points": [dict(zip(keys, row, strict=True)) for row in rows],
                "completed": sum(row[3] is not None for row in rows)}


class Predictor:
    def __init__(self):
        sys.path[:0] = [str(FIXTURE), str(ROOT / "review")]
        from evaluate import checkpoint_model
        from train import TransitionCollator

        with (CHECKPOINT / "trainable_model.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise RuntimeError("Value checkpoint SHA-256 mismatch")
        free, total = torch.cuda.mem_get_info()
        cap = 19 * 2**30
        if free < cap + 2 * 2**30:
            raise RuntimeError(f"Need 21 GiB currently free on GPU, have {free / 2**30:.2f} GiB")
        torch.cuda.set_per_process_memory_fraction(cap / total)
        config = json.loads((FIXTURE / "config.json").read_text())
        self.model, processor = checkpoint_model(CHECKPOINT, "cuda", 2, config)
        self.collator = TransitionCollator(processor, "validation")
        self.support = torch.linspace(config["minimum_return"], config["maximum_return"],
                                      config["bins"], device="cuda")

    @torch.inference_mode()
    def predict(self, images, tokens=None):
        start = time.perf_counter()
        conversation = self.collator.observation(0, tokens)
        slots = [part for part in conversation[0]["content"] if part["type"] == "image"]
        for slot, image in zip(slots, images, strict=True):
            slot["image"] = image
        encoded = self.collator.encode([conversation])
        forward = time.perf_counter()
        batch = {name: value.to("cuda") for name, value in encoded.items()}
        value = (self.model(batch).float().softmax(-1) @ self.support).item()
        end = time.perf_counter()
        if not math.isfinite(value):
            raise ValueError("Non-finite value")
        return {"value": value, "model_ms": (end - forward) * 1000, "score_ms": (end - start) * 1000}

    def benchmark(self):
        def frames(index):
            images = []
            for name in CAMERAS:
                with Image.open(BENCHMARK_FRAMES / f"{index}-{name}.jpg") as image:
                    images.append(image.convert("RGB"))
            return images

        warmup = self.predict(frames(0))
        self.collator.root = BENCHMARK_FRAMES
        with torch.inference_mode():
            reference = self.collator.encode([self.collator.observation(0)])
            reference = (self.model({k: v.to("cuda") for k, v in reference.items()})
                         .float().softmax(-1) @ self.support).item()
        if abs(reference - warmup["value"]) > 1e-6:
            raise RuntimeError("Live input formatting disagrees with replay path")
        deltas = [self.predict(frames(index)) for index in range(1, 21)]
        return {
            "samples": len(deltas),
            "warmup_ms": warmup["score_ms"],
            "replay_value_abs_error": abs(reference - warmup["value"]),
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            **{f"{field}_{stat}": fn([x[field] for x in deltas])
               for field in ("model_ms", "score_ms")
               for stat, fn in (("p50", median), ("p95", lambda xs: quantiles(xs, n=20, method="inclusive")[18]))},
        }


class Monitor:
    def __init__(self, archive):
        self.archive = archive
        self.q_job = QJob(archive)
        self.preview = Preview()
        self.lock = threading.Lock()
        self.samples = deque(maxlen=960)
        self.last_view = 0.0
        self.enabled = threading.Event()
        self.wake = threading.Event()
        self.interval_ms = settings.config()["value_ms"]
        self.state = "off"
        self.benchmark = None

    def snapshot(self, after=0):
        now = time.monotonic()
        with self.lock:
            self.last_view = now
            return {"status": self.state, "step": 5000, "points": [p for p in self.samples if p["id"] > after],
                    "target_interval_ms": self.interval_ms,
                    "replay_benchmark": self.benchmark, "server_unix": time.time()}

    def run(self):
        import gc
        while True:
            self.enabled.wait()
            self.state = "loading"
            try:
                self.score_loop()
            except Exception:
                logging.exception("Value worker stopped")
                self.state = "model_error"
            finally:
                self.preview.enabled.clear()
                with self.lock:
                    self.samples.clear()
                    self.benchmark = None
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            if self.state in ("model_error", "gpu_memory"):
                settings.failed(self)
            else:
                self.state = "off"

    def score_loop(self):
        try:
            predictor = Predictor()
            if not self.enabled.is_set():
                return
            bench = predictor.benchmark()
        except Exception:
            logging.exception("Could not initialize the value monitor")
            with self.lock:
                self.state = "model_error"
            return
        with self.lock:
            self.benchmark = bench
            self.state = "ready"
        logging.info("Replay benchmark %s", json.dumps(bench))
        last_stamp = 0.0
        session = None
        while self.enabled.is_set():
            self.wake.clear()
            interval = self.interval_ms / 1000
            cycle = time.monotonic()
            with self.lock:
                wanted = cycle - self.last_view < 8
            if wanted:
                self.preview.enabled.set()
                try:
                    header, pngs = self.preview.latest()
                    stamps = {cam["name"]: cam["received_unix"] for cam in header["cameras"]}
                    first, last = timestamps(stamps)
                    if last > last_stamp:
                        images = []
                        for png in pngs:
                            with Image.open(io.BytesIO(png)) as image:
                                images.append(image.convert("RGB").resize((256, 192), Image.Resampling.LANCZOS))
                        request_unix = time.time()
                        result = predictor.predict(images)
                        done = time.time()
                        result.update(observed_unix=last, requested_unix=request_unix, scored_unix=done,
                                      e2e_ms=(done - first) * 1000, camera_skew_ms=(last - first) * 1000,
                                      camera_timestamps=stamps,
                                      camera_sources={cam["name"]: cam["source_topic"] for cam in header["cameras"]},
                                      checkpoint_step=5000)
                        if session is None:
                            session = str(time.time_ns())
                        result["id"] = self.archive.append(session, result, images)
                        with self.lock:
                            self.samples.append({k: result[k] for k in
                                ("id", "observed_unix", "value", "model_ms", "e2e_ms", "score_ms")})
                            self.state = "live"
                        last_stamp = last
                except FramesUnavailable as exc:
                    with self.lock:
                        self.state = str(exc)
                except torch.OutOfMemoryError:
                    logging.exception("GPU memory exhausted in diagnostic worker; stopping scoring")
                    with self.lock:
                        self.state = "gpu_memory"
                    return
                except (OSError, sqlite3.Error):
                    logging.exception("Value archive write failed")
                    with self.lock:
                        self.state = "archive_error"
                    time.sleep(2)
                except Exception:
                    logging.exception("Value sample failed")
                    with self.lock:
                        self.state = "sample_error"
            else:
                self.preview.enabled.clear()
                session = None
                with self.lock:
                    self.state = "ready"
            scored_q = self.q_job.step(predictor, cycle + interval if wanted else None)
            if not wanted and scored_q:
                time.sleep(0.01)
            else:
                self.wake.wait(max(0, interval - (time.monotonic() - cycle)))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.umask(0o077)
    archive = Archive(ARCHIVE_PATH)
    monitor = Monitor(archive)

    class Handler(BaseHTTPRequestHandler):
        def do_PUT(self):
            settings.put(self, monitor)

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path == settings.ROUTE:
                    response = settings.snapshot(monitor)
                elif url.path == "/api/value-monitor":
                    response = monitor.snapshot(int(query.get("after", ["0"])[0]))
                elif url.path == "/api/value-monitor/sessions":
                    response = archive.sessions()
                elif url.path == "/api/value-monitor/series":
                    session = query.get("session", [""])[0]
                    after = int(query.get("after", ["0"])[0])
                    if not (session.isascii() and session.isdecimal() and len(session) <= 20 and 0 <= after < 2**63):
                        raise ValueError("Invalid scoring session or cursor")
                    response = archive.series(session, after)
                elif url.path == "/api/value-monitor/frame":
                    sample_id = int(query.get("id", ["0"])[0])
                    if not 0 < sample_id < 2**63:
                        raise ValueError("Invalid scoring frame")
                    response = archive.frame(sample_id)
                    if response is None:
                        self.send_error(404)
                        return
                elif url.path == "/api/value-monitor/recordings":
                    response = archive.recordings()
                elif url.path == "/api/value-monitor/recording":
                    rollout = query.get("rollout", [""])[0]
                    response = archive.recording(rollout)
                    if response is None:
                        self.send_error(404)
                        return
                    response.update(monitor.q_job.status_for(rollout, response["completed"]))
                else:
                    self.send_error(404)
                    return
            except (ValueError, OverflowError):
                self.send_error(400)
                return
            body = json.dumps(response, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 8095), Handler) as server:
        threading.Thread(target=settings.watch, args=(monitor, CHECKPOINT / "trainable_model.safetensors"),
                         name="pilot-settings", daemon=True).start()
        threading.Thread(target=monitor.preview.run, name="camera-preview", daemon=True).start()
        threading.Thread(target=monitor.run, name="value-worker", daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
