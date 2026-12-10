#!/usr/bin/env python3
"""Encode a reviewed inclusive step range from the Host 200 photo inbox."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile


def _encode(staging, camera, fps, rows):
    target = staging / f"{camera}.mp4"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps),
        "-c:v", "mjpeg", "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for archive, row in rows:
                process.stdin.write(archive.read(row["cameras"][camera]["jpeg"]))
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"ffmpeg failed for {camera}")
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(target),
    ], text=True)
    if int(result.strip()) != len(rows):
        raise ValueError(f"{camera} video and action index differ in frame count")


def export(session, destination, first, last):
    if first < 0 or last < first:
        raise ValueError("Provide a non-empty inclusive step range")
    if destination.exists():
        raise FileExistsError(destination)
    with ZipFile(session / f"{session.name}-end.zip") as final:
        manifest = json.loads(final.read("manifest.json"))
    if manifest["kind"] != "session_end" or manifest["session_id"] != session.name:
        raise ValueError("Expected a complete, verified source session")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".photo-episode-") as temporary:
        staging = Path(temporary) / "episode"
        staging.mkdir()
        with ExitStack() as stack:
            rows = []
            for chunk in manifest["chunks"]:
                if chunk["first_step_id"] > last or chunk["last_step_id"] < first:
                    continue
                archive = stack.enter_context(ZipFile(session / chunk["name"]))
                with archive.open("steps.jsonl") as index:
                    for line in index:
                        row = json.loads(line)
                        if first <= row["step_id"] <= last:
                            rows.append((archive, row))
            if [row["step_id"] for _, row in rows] != list(range(first, last + 1)):
                raise ValueError("Range crosses a missing executed step; split at the gap")
            for camera in manifest["cameras"]:
                shape = None
                for _, row in rows:
                    image = row["cameras"][camera]
                    if image["status"] != "present" or image["stale"]:
                        raise ValueError(f"{camera} is missing or stale at step {row['step_id']}")
                    size = (image["width"], image["height"])
                    if shape is not None and size != shape:
                        raise ValueError(f"{camera} changed resolution inside the episode")
                    shape = size
                _encode(staging, camera, manifest["fps_nominal"], rows)
            with (staging / "steps.jsonl").open("w") as stream:
                for _, row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staging / "manifest.json").write_text(json.dumps({
            **manifest, "kind": "reviewed_episode", "first_step_id": first, "last_step_id": last,
            "video_frame_count": len(rows), "video_fps": manifest["fps_nominal"],
            "timing": "constant FPS playback; original capture and dispatch clocks are in steps.jsonl",
        }, ensure_ascii=False, indent=2) + "\n")
        # An existing completed episode is non-empty, so rename refuses to replace it.
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    args = parser.parse_args()
    export(args.session, args.destination, args.first, args.last)
