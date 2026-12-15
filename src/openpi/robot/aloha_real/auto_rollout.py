"""Record action-aligned camera JPEGs without encoding video on the robot host."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np

import logging
import math
import sys
import shutil

CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")


FORMAT = "aloha-rollout-jpeg-v1"


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _json(value):
    return json.dumps(_clean(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class PhotoRecording:
    """One writer owns the ZIPs. A separate process transfers only sealed files."""

    def __init__(self, directory, fps=50.0, *, chunk_seconds=30.0):
        self.directory = Path(directory)
        self.fps = fps
        self.chunk_seconds = chunk_seconds
        self._lock = threading.Lock()
        self._thread = None
        self._state = {"status": "idle", "frames": 0, "path": None, "error": None, "batch_name": None,
                       "format": FORMAT, "chunks_sealed": 0, "dropped_steps": 0}

    def snapshot(self):
        with self._lock:
            return dict(self._state)

    def _update(self, **values):
        with self._lock:
            self._state.update(values)

    def start(self, metadata, batch_name):
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Previous recording is still recording or saving")
        if not isinstance(batch_name, str) or not re.fullmatch(r"\w[\w.-]{0,95}", batch_name):
            raise ValueError("Batch name must be 1–96 letters, numbers, underscores, dots or hyphens; no paths")
        self.directory.mkdir(parents=True, exist_ok=True)
        session_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex}"
        self._queue = queue.Queue(maxsize=2048)
        self._finish = threading.Event()
        self._annotations = dict(metadata.get("annotations", {}))
        self._started = time.monotonic()
        self._next_step = 0
        self._update(status="recording", frames=0, path=str(self.directory / f"{session_id}-*.zip"),
                     batch_name=batch_name, error=None, session_id=session_id, chunks_sealed=0, dropped_steps=0)
        session = {"format": FORMAT, "session_id": session_id, "fps_nominal": self.fps,
                   "chunk_seconds": self.chunk_seconds, "cameras": list(CAMERAS),
                   "camera_time_domain": "ros_header_seconds",
                    "camera_color_contract": "ros-rgb8-v1", "jpeg_quality": 95,
                   "metadata": {**metadata, "batch_name": batch_name}}
        self._thread = threading.Thread(target=self._write, args=(session,))
        self._thread.start()

    def append(self, observation, action, metadata, *, dispatch):
        if self.snapshot()["status"] != "recording":
            return
        with self._lock:
            enqueue_time = time.monotonic()
            step = self._next_step
            self._next_step += 1
            # ROS replaces arrays on receipt, and origin_observation is a per-step snapshot.
            if self._queue.qsize() >= 64:
                observation = {**observation, "images": {}}
                dispatch["images_omitted"] = "encoder_backlog"
            frame = (int((enqueue_time - self._started) / self.chunk_seconds),
                     step, observation, np.asarray(action["actions"]).copy(), metadata, dispatch)
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                self._state["dropped_steps"] += 1
                if self._state["dropped_steps"] % 100 == 1:
                    logging.error("Automatic rollout queue full, dropped step %d", step)

    def finish(self, annotations=None):
        with self._lock:
            if self._state["status"] != "recording":
                return
            if annotations is not None:
                self._annotations = dict(annotations)
            self._state["status"] = "saving"
            self._finish.set()

    def close(self):
        self.finish()
        if self._thread is not None:
            self._thread.join()

    def _write(self, session):
        chunk = None
        sealed = []
        previous = {}
        frames = 0
        try:
            with ThreadPoolExecutor(max_workers=len(CAMERAS)) as encoders:
                while not self._finish.is_set() or not self._queue.empty():
                    try:
                        bucket, step, observation, action, metadata, dispatch = self._queue.get(timeout=0.2)
                    except queue.Empty:
                        with self._lock:
                            elapsed = time.monotonic() - self._started
                            seal = chunk is not None and elapsed >= (chunk.bucket + 1) * self.chunk_seconds
                            seal = seal and self._queue.empty()
                        if seal:
                            sealed.append(chunk.seal())
                            chunk = None
                            self._update(chunks_sealed=len(sealed))
                        continue
                    if chunk is None or chunk.bucket != bucket:
                        if chunk is not None:
                            sealed.append(chunk.seal())
                            self._update(chunks_sealed=len(sealed))
                        chunk = _PhotoChunk(self.directory, session, bucket)
                    chunk.append(step, observation, action, metadata, dispatch, previous, encoders)
                    frames += 1
                    self._update(frames=frames)
            if chunk is not None:
                sealed.append(chunk.seal())
            if not frames:
                self._update(status="error", error="No executed control steps were recorded")
                return
            state = self.snapshot()
            final = {**session, "kind": "session_end", "chunks": sealed, "total_steps": self._next_step,
                     "recorded_steps": frames, "drop_counts": {"queue_full": state["dropped_steps"]},
                     "annotations": self._annotations}
            _publish_zip(self.directory / f"{session['session_id']}-end.zip", final)
            self._update(status="saved", chunks_sealed=len(sealed))
        except Exception as exc:
            logging.exception("Automatic rollout writer failed")
            if chunk is not None:
                chunk.abort()
            self._update(status="error", error=f"{type(exc).__name__}: {exc}")
            self._finish.set()


def _encode(image, encoding):
    """Encode a camera array using its actual input order. OpenCV takes BGR."""
    frame = np.asarray(image)
    if frame.ndim == 4:
        frame = frame[-1]
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected original H×W×3 uint8 camera image")
    if encoding == "rgb8":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    elif encoding != "bgr8":
        raise ValueError(f"Unsupported camera encoding: {encoding}")
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG encode failed")
    return encoded.tobytes(), list(frame.shape[:2])


class _PhotoChunk:
    def __init__(self, directory, session, bucket):
        if shutil.disk_usage(directory).free < 10 * 1024**3:
            raise OSError("Less than 10 GiB available on rollout disk")
        self.bucket = bucket
        self.session = session
        self.path = directory / f"{session['session_id']}-{bucket:010d}.zip"
        self.partial = self.path.with_suffix(".partial")
        self.archive = ZipFile(self.partial, "x", compression=ZIP_STORED)
        self.rows = []
        # A killed process may leave an unsealed ZIP. Keep the action log
        # readable independently until the ZIP is fsynced and renamed.
        self.journal = self.path.with_suffix(".actions.partial").open("x", buffering=1)
        self.last_photos = {}
        self.predictions = set()

    def append(self, step, observation, action, metadata, dispatch, previous, encoders):
        prediction = dispatch.pop("prediction", None)
        if prediction is not None:
            pid = prediction["prediction_id"]
            dispatch["prediction_id"] = pid
            if pid not in self.predictions:
                dispatch["prediction"] = prediction
                self.predictions.add(pid)
        row = {"step_id": step, "observation": {key: np.asarray(observation[key]).tolist()
                                                for key in ("qpos", "qvel", "effort")},
               "joint_snapshot_monotonic": observation.get("joint_snapshot_monotonic"),
               "policy_action": action.tolist(), "dispatch": dispatch, "task": metadata, "cameras": {}}
        self.journal.write(_json(row) + "\n")
        frames = observation.get("recording_camera_frames", {})
        images = observation["images"]
        pending = {}
        for camera in CAMERAS:
            source = frames.get(camera)
            image = images.get(camera)
            if source is None or image is None:
                row["cameras"][camera] = {"status": "missing"}
                continue
            last_id = previous.get(camera)
            frame_id = source["receive_id"]
            ros_seq = source["ros_sequence"]
            last_seq = last_id[1] if last_id is not None else ros_seq
            delta = (ros_seq - last_seq) % (2 ** 32)
            reused = last_id is not None and last_id[0] == frame_id
            age = dispatch["after_publish_monotonic"] - source["received_monotonic"]
            info = {**source, "status": "present", "repeated": reused, "age_at_dispatch_seconds": age,
                    "stale": age > 0.5, "ros_sequence_skipped": delta - 1 if 1 < delta < 2 ** 31 else 0,
                    "ros_sequence_discontinuity": delta >= 2 ** 31}
            previous[camera] = (frame_id, ros_seq)
            row["cameras"][camera] = info
            cached = self.last_photos.get(camera)
            if cached is not None and cached[0] == frame_id:
                info.update(cached[1])
            else:
                pending[camera] = encoders.submit(_encode, image, source["encoding"])
        for camera, future in pending.items():
            try:
                encoded, shape = future.result()
            except Exception as exc:
                row["cameras"][camera] = {"status": "missing", "error": str(exc)}
                continue
            name = f"photos/{camera}/{step:010d}.jpg"
            self.archive.writestr(name, encoded)
            reference = {"jpeg": name, "height": shape[0], "width": shape[1]}
            info = row["cameras"][camera]
            info.update(reference)
            self.last_photos[camera] = (info["receive_id"], reference)
        self.rows.append(_json(row))

    def seal(self):
        self.journal.close()
        count = len(self.rows)
        first = json.loads(self.rows[0])["step_id"]
        last = json.loads(self.rows[-1])["step_id"]
        item = {"name": self.path.name, "bucket": self.bucket, "rows": count,
                "first_step_id": first, "last_step_id": last}
        with self.archive as archive:
            archive.writestr("steps.jsonl", "\n".join(self.rows) + "\n")
            archive.writestr("manifest.json", _json({**self.session, **item, "kind": "chunk"}))
        _seal_file(self.partial, self.path)
        Path(self.journal.name).unlink()
        return item

    def abort(self):
        self.journal.close()
        self.archive.close()


def _publish_zip(path, manifest):
    partial = path.with_suffix(".partial")
    with ZipFile(partial, "x", compression=ZIP_STORED) as archive:
        archive.writestr("manifest.json", _json(manifest))
    _seal_file(partial, path)


def _seal_file(partial, final):
    with partial.open("rb") as source:
        os.fsync(source.fileno())
    os.rename(partial, final)
    directory = os.open(final.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

def infer(owner, obs, *args, **kwargs):
    """Retain the RPC input and result without changing what the policy returns."""
    started = time.monotonic()
    state = obs.get("state")
    result = owner._policy.infer(obs, *args, **kwargs)
    try:
        if "actions" in result:
            record = dict(prediction_id=uuid.uuid4().hex, started_monotonic=started,
                          returned_monotonic=time.monotonic(), mode=kwargs.get("chunking_mode", "sync"),
                          input_state=state, **{key: result[key] for key in
                          ("actions", "origin_actions", "model_actions", "state", "inference_prompt")
                          if key in result})
            owner._rollout_recent = (record,) + getattr(owner, "_rollout_recent", ())[:3]
    except Exception:
        logging.exception("Unable to retain rollout prediction")
    return result


def select(owner):
    # Do this before increment and RTC handoff. The background RPC can finish
    # before the current prediction has been consumed.
    actions = owner._last_results.get("actions")
    prediction = next((p for p in getattr(owner, "_rollout_recent", ()) if p["actions"] is actions), None)
    owner._rollout_selected = (prediction, owner._cur_step)


def finish(runtime, *, wait=False):
    writer = getattr(runtime, "_action_archive", None)
    if writer is not None:
        runtime._action_archive = None
        writer.close() if wait else writer.finish()


def record(runtime, observation, action, *, hold=False):
    """Called only for real policy ticks. Never wait on encoders, disk sync or SSH."""
    try:
        writer = getattr(runtime, "_action_archive", None)
        if writer is None:
            if time.monotonic() < getattr(runtime, "_archive_retry", 0):
                return
            root = Path(os.environ.get("ALOHA_ACTION_ARCHIVE", "/collection-data/.policy-rollouts"))
            if not root.parent.is_dir():
                raise FileNotFoundError(f"Missing persistent parent for {root}")
            writer = PhotoRecording(root, fps=getattr(runtime, "_max_hz", None) or 50)
            model = next((v for k, v in zip(sys.argv, sys.argv[1:]) if k == "--model-dir"), None)
            writer.start({"model_dir": model, "source": "automatic_policy", "container": os.environ.get("HOSTNAME"),
                          "task": dict(runtime._current_task or {})}, "automatic")
            runtime._action_archive = writer
        if writer.snapshot()["status"] == "error":
            raise RuntimeError(writer.snapshot()["error"])
        prediction, offset = (None, None) if hold else getattr(runtime._policy, "_rollout_selected", (None, None))
        dispatch = dict(runtime._environment._env._rollout_dispatch)
        dispatch["kind"] = "hold" if hold else "policy"
        dispatch["prediction"] = prediction
        dispatch["action_index"] = offset
        writer.append(observation.get("origin_observation", observation), action,
                      dict(runtime._current_task or {}), dispatch=dispatch)
    except Exception:
        logging.exception("Automatic action archive unavailable")
        finish(runtime)
        runtime._archive_retry = time.monotonic() + 5
