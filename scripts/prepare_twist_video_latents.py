"""Prepare the revision-bound Wan2.2 video targets for the native twist training config."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from openpi.data.future_video import CAMERAS
from openpi.data.future_video import FPS
from openpi.data.future_video import FRAME_OFFSETS
from openpi.data.future_video import LatentCache
from openpi.data.future_video import MOSAIC_480
from openpi.data.future_video import WAN22_VAE_SHA256
from openpi.data.future_video import target_frames
from openpi.data.future_video import twist_cache_identity
from openpi.data.future_video import video_latent_shape
from openpi.data.parquet_dataset import ParquetRepo


def verify_source_files(repo):
    """Verify the platform's pinned metadata, data and video files before encoding."""
    manifest = json.loads((repo.root / ".platform-dataset.json").read_text())
    for entry in manifest["files"]:
        relpath = Path(entry["path"])
        if relpath.is_absolute() or ".." in relpath.parts:
            raise ValueError(f"Invalid verified dataset path: {relpath}")
        path = repo.root / relpath
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Source size mismatch: {path}")
        with path.open("rb") as stream:
            match entry["algorithm"]:
                case "sha256":
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                case "git-sha1":
                    sha = hashlib.sha1(f"blob {entry['size']}\0".encode())
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        sha.update(block)
                    digest = sha.hexdigest()
                case unknown:
                    raise ValueError(f"Unknown dataset hash algorithm: {unknown}")
        if digest != entry["digest"]:
            raise ValueError(f"Source digest mismatch: {path}")


def read_mosaic(repo, episode, start, stop):
    from openpi.data.wan_video_vae import resize_frame

    height, width = 240, 320
    mosaic = np.empty((stop - start, height * 2, width * 2, 3), dtype=np.uint8)
    for camera_index, camera in enumerate(CAMERAS):
        top, left = (camera_index // 2) * height, (camera_index % 2) * width
        key = f"observation.images.{camera}"
        frames = repo.read_camera_frames(episode, key, start, stop)
        for i, frame in enumerate(frames):
            mosaic[i, top : top + height, left : left + width] = resize_frame(frame, size=(height, width))
    return mosaic


def encode_episode(repo, episode_id, start, stop, vae, path, batch_size):
    timestamps = repo.hf_dataset["timestamp"][start:stop]
    expected = np.arange(stop - start) / FPS
    if not np.allclose(timestamps - timestamps[0], expected, rtol=0, atol=0.005):
        raise ValueError(f"{repo.repo_id} EP{episode_id}: frames are outside the 50 Hz timestamp grid")
    shape = (stop - start, 1, *video_latent_shape(MOSAIC_480))
    partial = path.with_suffix(".partial")
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)
    anchors = max(0, stop - start - FRAME_OFFSETS[0])
    episode = repo.episodes[episode_id]
    # Bound decoded frames even for long episodes. A block extends just far enough for its targets.
    for block_start in range(0, anchors, 128):
        block_stop = min(block_start + 128, anchors)
        plans = [target_frames(start + index, start, stop) for index in range(block_start, block_stop)]
        indices = np.stack([plan.indices for plan in plans])
        first, end = int(indices[0, 0]), int(indices[-1, -1]) + 1
        frames = read_mosaic(repo, episode, first, end)
        for i in range(0, len(plans), batch_size):
            batch_end = min(i + batch_size, len(plans))
            out[block_start + i : block_start + batch_end, 0] = vae.encode(frames[indices[i:batch_end] - first])
    out[anchors:] = 0
    out.flush()
    del out
    with partial.open("rb") as stream:
        os.fsync(stream.fileno())
    partial.replace(path)


def build_repo(repo, revision, cache_root, vae, batch_size):
    identity = twist_cache_identity(repo, revision)
    dest = cache_root / repo.repo_id / revision
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / f".{revision}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            LatentCache(cache_root, identity)
            return
        verify_source_files(repo)
        work = dest.with_name(f".{revision}.building")
        work.mkdir(exist_ok=True)
        manifest = work / "manifest.json"
        if manifest.is_file():
            if json.loads(manifest.read_text()) != identity:
                raise ValueError(f"Incomplete cache belongs to another recipe: {work}")
        else:
            partial = manifest.with_suffix(".partial")
            partial.write_text(json.dumps(identity, indent=2) + "\n")
            partial.replace(manifest)
        for episode_id, (start, stop) in identity["clips"].items():
            path = work / f"{episode_id}.npy"
            if path.exists():
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.shape != (stop - start, 1, *video_latent_shape(MOSAIC_480)) or array.dtype != np.float16:
                    raise ValueError(f"Invalid partial cache episode: {path}")
            else:
                encode_episode(repo, int(episode_id), start, stop, vae, path, batch_size)
            print(f"{repo.repo_id} EP{episode_id}: {stop - start} rows", flush=True)
        if twist_cache_identity(repo, revision) != identity:
            raise ValueError(f"Dataset changed during encoding: {repo.repo_id}")
        work.rename(dest)


def main():
    from openpi.data.wan_video_vae import FrozenWanVideoVAE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--revision-manifest", type=Path, required=True)
    parser.add_argument("--repo-id", action="append", help="Encode only these repos from the manifest")
    parser.add_argument("--vae-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    revisions = json.loads(args.revision_manifest.read_text())
    selected = dict.fromkeys(args.repo_id or revisions)
    if selected.keys() - revisions.keys():
        parser.error("Requested repo is outside the pinned manifest")
    with (args.vae_path / "diffusion_pytorch_model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WAN22_VAE_SHA256:
            raise ValueError("Local Wan2.2 VAE weights do not match the pinned codec")
    vae = FrozenWanVideoVAE(args.device, local_path=args.vae_path, layout=MOSAIC_480)
    for repo_id in selected:
        repo = ParquetRepo(args.dataset_root, repo_id, CAMERAS, mistake_only=True)
        build_repo(repo, revisions[repo_id], args.cache_root, vae, args.batch_size)


if __name__ == "__main__":
    main()
