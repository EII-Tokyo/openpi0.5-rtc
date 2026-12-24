"""Station 103 GPT inference storage. Never archive authorization headers."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

HOST = Path("/home/eii/high-level-datasets")
CONTAINER = Path("/high-level-data")
SOURCE = "10.10.0.200:/gpt"
MARKER = "aloha:gpt:103:200:v1"


def verify_volume(root: Path) -> None:
    """The directory and the server signature must both belong to the live export."""
    path = Path(root).absolute()
    base = next((b for b in (CONTAINER, HOST) if path.is_relative_to(b)), None)
    if base is None or path.resolve() != path:
        raise OSError("Invalid station GPT archive path")
    mounts = []
    for row in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = row.split(" - ", 1)
        fields = left.split()
        where = Path(fields[4])
        if path.is_relative_to(where):
            mounts.append((len(where.parts), where, fields[3], fields[5], right.split()))
    if not mounts:
        raise OSError("Missing 200 GPT mount")
    _, where, subtree, options, fs = max(mounts, key=lambda item: item[0])
    if (where != base or subtree != "/" or fs[:2] != ["nfs4", SOURCE]
            or "rw" not in options.split(",")):
        raise OSError("200 GPT archive is offline, read-only or incorrectly mounted")
    sentinel = base / ".archive-200"
    if sentinel.is_symlink() or sentinel.read_text().strip() != MARKER:
        raise OSError("200 GPT archive marker mismatch")


def verify_deployment(root: Path) -> None:
    # Explicit temporary roots used in offline tests never receive real API traffic.
    if (os.getenv("OPENPI_REQUIRE_GPT_200") == "1" or
            any(Path(root).absolute().is_relative_to(p) for p in (HOST, CONTAINER))):
        verify_volume(root)


def _atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _json(path: Path, value: dict) -> None:
    _atomic(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode())


def observed_stamps(obs, cameras):
    stamps = obs.get("camera_timestamps", obs.get("image_timestamps"))
    if not isinstance(stamps, dict):
        return None
    return {k: float(stamps[k]) for k in cameras if isinstance(stamps.get(k), (float, int))}


def decision(directory, applied, reason):
    if directory:
        verify_volume(Path(directory))
        _json(Path(directory) / "application.json",
              dict(applied=applied, reason=reason, decided_unix=time.time()))


def discard_future(future):
    if future.cancelled() or future.exception() is not None:
        return
    decision(getattr(future.result()[2], "archive_directory", None), False, "reset_or_closed")


class WireSession:
    """One identity per client, across its resets. Never split these across train/eval."""

    def __init__(self):
        self.name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex
        self.epoch = 0
        self.sequence = itertools.count(1)


class ArchivedCall:
    """Older Responses and Chat clients store the exact wire JSON, including data URLs."""

    def __init__(self, request, *, session=None, frames=(), camera_names=(), camera_timestamps=None):
        root = Path(os.getenv("OPENPI_HIGH_LEVEL_DATASET_DIR") or
                    (CONTAINER if CONTAINER.is_dir() else HOST))
        verify_volume(root)
        payload = json.loads(request.data)
        now = time.time()
        session = session or WireSession()
        epoch, seq = session.epoch, next(session.sequence)
        folder = root / "legacy-wire" / "sessions" / session.name
        self.directory = folder / f"e{epoch:04d}-r{seq:08d}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.request_id = None
        self.raw = None
        self.parsed = None
        self.started = None
        self.response_received = None
        self.request = request
        self.meta = dict(session_id=session.name, epoch=epoch, seq=seq, schema_version="gpt-wire-v1",
                         requested_unix=now, model=payload.get("model"), human_verified=False,
                         endpoint="chat/completions" if "messages" in payload else "responses",
                         request_wire_sha256=hashlib.sha256(request.data).hexdigest(),
                         cameras=list(camera_names), camera_timestamps=camera_timestamps,
                         frames=[dict(t=float(t), cameras=list(images)) for t, images in frames])
        if not (folder / "session.json").is_file():
            _json(folder / "session.json", dict(session_id=session.name, schema_version="gpt-wire-v1",
                                                 human_verified=False))
        _atomic(self.directory / "request.json", request.data)
        _json(self.directory / "metadata.json", self.meta)
        decision(self.directory, None, "pending")

    def __enter__(self):
        return self

    def send(self, timeout):
        verify_volume(self.directory)
        self.started = time.monotonic()
        try:
            with urllib.request.urlopen(self.request, timeout=timeout) as response:
                self.raw = response.read()
                self.request_id = getattr(response, "headers", {}).get("x-request-id")
        except urllib.error.HTTPError as exc:
            self.raw = exc.read()
            raise
        finally:
            self.response_received = time.monotonic()
            if self.raw is not None:
                _atomic(self.directory / "response.json", self.raw)
        return self.raw

    def __exit__(self, kind, exc, tb):
        try:
            result = json.loads(self.raw or b"{}")
            if not isinstance(result, dict):
                result = {}
        except (ValueError, UnicodeError):
            result = {}
        latency = None if self.started is None else (self.response_received or time.monotonic()) - self.started
        _json(self.directory / "result.json", dict(
            status="failed" if kind else "returned", error=kind.__name__ if kind else None,
            http_error=getattr(exc, "code", None), latency_seconds=latency,
            request_id=self.request_id, response_id=result.get("id"), model=result.get("model"), usage=result.get("usage"),
            cost_usd=None, parsed=self.parsed))
        if kind:
            decision(self.directory, False, "request_or_validation_failed")
        elif self.meta["cameras"]:
            decision(self.directory, None, "returned_to_caller_without_execution_feedback")
