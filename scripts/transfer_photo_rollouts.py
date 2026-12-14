#!/usr/bin/env python3
"""Transfer sealed robot photo packages to a verified, append-only inbox."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile


NAME = re.compile(r"(\d{8}T\d{6}Z-[0-9a-f]{32})-(\d{10}|end)\.zip")
FORMAT = "aloha-rollout-jpeg-v1"
CAMERAS = {"cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"}
BLOCK_BYTES = 1024 * 1024


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _digest(source, destination=None):
    size = 0
    digest = hashlib.sha256()
    while block := source.read(BLOCK_BYTES):
        size += len(block)
        digest.update(block)
        if destination is not None:
            destination.write(block)
    return size, digest.hexdigest()


def _manifest(archive):
    return json.loads(archive.read("manifest.json"))


def _validate(path, name, directory):
    session, part = NAME.fullmatch(name).groups()
    with ZipFile(path) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Duplicate ZIP entries")
        manifest = _manifest(archive)
        if manifest["format"] != FORMAT or manifest["session_id"] != session:
            raise ValueError("Package does not match session")
        if set(manifest["cameras"]) != CAMERAS:
            raise ValueError("Camera set differs from expected four cameras")
        if part == "end":
            if manifest["kind"] != "session_end" or archive.namelist() != ["manifest.json"]:
                raise ValueError("Invalid end manifest")
            count = 0
            last_step = -1
            for chunk in manifest["chunks"]:
                chunk_path = directory / chunk["name"]
                match = NAME.fullmatch(chunk["name"])
                if match is None or match.group(1) != session or match.group(2) == "end":
                    raise ValueError("Foreign chunk in end manifest")
                with ZipFile(chunk_path) as saved:
                    chunk_manifest = _manifest(saved)
                    if any(chunk_manifest[key] != value for key, value in chunk.items()):
                        raise ValueError("End manifest differs from received chunk")
                if chunk["first_step_id"] <= last_step:
                    raise ValueError("Overlapping or unordered chunks")
                last_step = chunk["last_step_id"]
                count += chunk["rows"]
            if (count <= 0 or count != manifest["recorded_steps"] or last_step >= manifest["total_steps"]
                    or manifest["total_steps"] - count != manifest["drop_counts"]["queue_full"]):
                raise ValueError("Final executed-step counts do not match received chunks")
            return
        if manifest["kind"] != "chunk" or manifest["bucket"] != int(part) or manifest["name"] != name:
            raise ValueError("Chunk number does not match filename")
        photos = set()
        first = last = None
        count = 0
        with archive.open("steps.jsonl") as rows:
            for line in rows:
                row = json.loads(line)
                step = row["step_id"]
                if step < 0 or (last is not None and step <= last):
                    raise ValueError("Out-of-order steps")
                first = step if first is None else first
                last = step
                count += 1
                if set(row["cameras"]) != CAMERAS:
                    raise ValueError("Missing camera status in step index")
                for camera, frame in row["cameras"].items():
                    if frame["status"] == "missing":
                        continue
                    photo = frame["jpeg"]
                    if frame["status"] != "present" or not re.fullmatch(fr"photos/{camera}/\d{{10}}\.jpg", photo):
                        raise ValueError("Invalid JPEG reference")
                    photos.add(photo)
        if (count <= 0 or count != manifest["rows"] or first != manifest["first_step_id"]
                or last != manifest["last_step_id"]):
            raise ValueError("Step index differs from manifest")
        if set(archive.namelist()) != photos | {"manifest.json", "steps.jsonl"}:
            raise ValueError("Photo references differ from ZIP contents")
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt ZIP entry: {corrupt}")


def receive(directory, name, size, digest):
    match = NAME.fullmatch(name)
    if match is None or size <= 0 or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid transfer identity")
    session = directory / match.group(1)
    session.mkdir(parents=True, exist_ok=True)
    _sync_directory(directory)
    final = session / name
    fd, temporary = tempfile.mkstemp(dir=session, prefix=f".{name}.", suffix=".partial")
    staged = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            actual = _digest(sys.stdin.buffer, stream)
            if actual != (size, digest):
                raise ValueError("Uploaded byte count or SHA-256 did not match")
            stream.flush()
            os.fsync(stream.fileno())
        _validate(staged, name, session)
        try:
            os.link(staged, final)
        except FileExistsError:
            with final.open("rb") as source:
                if _digest(source) != (size, digest):
                    raise ValueError("Inbox already contains a different package with this name") from None
        _sync_directory(session)
        print(json.dumps({"name": name, "bytes": size, "sha256": digest, "path": str(final)}), flush=True)
    finally:
        staged.unlink(missing_ok=True)


def send(directory, remote, receiver, destination):
    skipped_sessions = set()
    for path in sorted(directory.glob("*.zip")):
        match = NAME.fullmatch(path.name)
        if match is None or match.group(1) in skipped_sessions:
            continue
        try:
            with path.open("rb") as stream:
                size, digest = _digest(stream)
                stream.seek(0)
                command = shlex.join(["python3", receiver, "receive", str(destination), path.name, str(size), digest])
                result = subprocess.run(
                    ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=5",
                     "-oServerAliveInterval=10", "-oServerAliveCountMax=3", remote, command],
                    stdin=stream, capture_output=True, text=True, check=True, timeout=120,
                )
            receipt = json.loads(result.stdout)
            if (receipt["name"], receipt["bytes"], receipt["sha256"]) != (path.name, size, digest):
                raise ValueError("Host 200 receipt differs from the local package")
            receipt_path = path.with_suffix(".receipt.json")
            temporary = receipt_path.with_suffix(".partial")
            with temporary.open("w") as stream:
                json.dump(receipt, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, receipt_path)
            _sync_directory(directory)
            path.unlink()
            _sync_directory(directory)
            print(f"Received on Host 200: {path.name} ({size} bytes)", flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            skipped_sessions.add(match.group(1))
            reason = getattr(exc, "stderr", None) or str(exc)
            print(f"Retained {path.name} for retry: {reason.strip()}", file=sys.stderr)
    return bool(skipped_sessions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sender = modes.add_parser("send")
    sender.add_argument("directory", type=Path)
    sender.add_argument("remote")
    sender.add_argument("receiver")
    sender.add_argument("destination", type=Path)
    receiver = modes.add_parser("receive")
    receiver.add_argument("directory", type=Path)
    receiver.add_argument("name")
    receiver.add_argument("bytes", type=int)
    receiver.add_argument("sha256")
    args = parser.parse_args()
    if args.mode == "send":
        return send(args.directory, args.remote, args.receiver, args.destination)
    receive(args.directory, args.name, args.bytes, args.sha256)
    return 0


if __name__ == "__main__":
    sys.exit(main())
