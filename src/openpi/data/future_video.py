"""Future video targets and revision-bound latent caches."""

from collections import OrderedDict
import dataclasses
import json
from pathlib import Path
from typing import Literal

import numpy as np

FPS = 50
FRAME_OFFSETS = (10, 20, 30, 40, 50)
CAMERAS = ("cam_right_wrist", "cam_left_wrist", "cam_high", "cam_low")
HEIGHT, WIDTH = 192, 256
# Causal Wan VAE (1 + 4 frames per pair), followed by 2x2 spatial packing.
LATENT_SHAPE = (2, HEIGHT // 16, WIDTH // 16, 16 * 4)
VAE_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
VAE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
WAN22_VAE_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN22_VAE_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
WAN22_VAE_SHA256 = "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"
MOSAIC_720 = "wan22_mosaic_720"
MOSAIC_480 = "wan22_mosaic_480"
MOSAIC_CANVASES = {MOSAIC_720: (720, 1280), MOSAIC_480: (480, 640)}
FutureVideoLayout = Literal["wan21_separate", "wan22_mosaic_720", "wan22_mosaic_480"]


def video_latent_shape(layout: FutureVideoLayout) -> tuple[int, int, int, int]:
    if layout not in MOSAIC_CANVASES:
        return LATENT_SHAPE
    height, width = MOSAIC_CANVASES[layout]
    return (2, (height // 16 + 1) // 2, width // 32, 48 * 4)


def video_target_views(cameras: tuple[str, ...], layout: FutureVideoLayout) -> int:
    if layout in MOSAIC_CANVASES:
        if cameras != CAMERAS:
            raise ValueError("The Wan2.2 mosaic requires the four ordered source cameras")
        return 1
    return len(cameras)


def mosaic_feature_mask() -> np.ndarray:
    """The final packed row has one real and one padded latent row."""
    _, height, _, features = video_latent_shape(MOSAIC_720)
    valid = np.ones((height, 1, features), dtype=bool)
    valid[-1, :, features // 2 :] = False
    return valid


@dataclasses.dataclass(frozen=True)
class FutureVideoTarget:
    indices: np.ndarray
    frame_valid: np.ndarray
    latent_valid: np.ndarray


def target_frames(anchor: int, start: int, stop: int) -> FutureVideoTarget:
    """Return dataset row indices, with stop exclusive and invalid slots clamped."""
    if not start <= anchor < stop:
        raise IndexError("Future video anchor is outside the retained clip")
    desired = anchor + np.asarray(FRAME_OFFSETS)
    frame_valid = desired < stop
    return FutureVideoTarget(
        np.minimum(desired, stop - 1),
        frame_valid,
        np.array([frame_valid[0], frame_valid.all()], dtype=bool),
    )


def cache_identity(
    repo,
    revision: str,
    cameras: tuple[str, ...],
    *,
    vae_revision: str,
    clips: dict[int, tuple[int, int]],
    layout: FutureVideoLayout = "wan21_separate",
) -> dict:
    identity = {
        "schema": 1,
        "repo": repo.repo_id,
        "revision": revision,
        "camera_order": list(cameras),
        "fps": FPS,
        "frame_offsets": list(FRAME_OFFSETS),
        "latent_shape": list(LATENT_SHAPE),
        "vae": VAE_ID,
        "vae_revision": vae_revision,
        "clips": {str(key): list(span) for key, span in clips.items()},
    }
    if layout in MOSAIC_CANVASES:
        identity.update(
            layout=layout,
            vae=WAN22_VAE_ID,
            target_views=video_target_views(cameras, layout),
            latent_shape=list(video_latent_shape(layout)),
            resolution_hw=list(MOSAIC_CANVASES[layout]),
        )
    return identity


class LatentCache:
    """Read pre-encoded FP16 clips with a bounded per-worker mmap working set."""

    def __init__(self, root: Path, identity: dict):
        self.path = root / identity["repo"] / identity["revision"]
        if json.loads((self.path / "manifest.json").read_text()) != identity:
            raise ValueError(f"Future video cache does not match source and recipe: {self.path}")
        self.shape = identity.get("target_views", len(identity["camera_order"])), *identity["latent_shape"]
        self.clips = identity["clips"]
        self._arrays = OrderedDict()
        for episode in self.clips:
            self._open_array(episode)

    def _open_array(self, episode: str):
        path = self.path / f"{episode}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        start, stop = self.clips[episode]
        if array.shape != (stop - start, *self.shape) or array.dtype != np.float16:
            raise ValueError(f"Invalid future video cache array: {path}")
        return array

    def __getstate__(self):
        return {**self.__dict__, "_arrays": OrderedDict()}

    def sample(self, episode_id: int, anchor: int, *, target_stop: int | None = None):
        episode = str(episode_id)
        start, stop = self.clips[episode]
        effective_stop = stop if target_stop is None else min(stop, target_stop)
        target = target_frames(anchor, start, effective_stop)
        if not target.latent_valid[0]:
            return np.zeros(self.shape, dtype=np.float16), np.zeros(self.shape[:2], dtype=bool)
        array = self._arrays.pop(episode, None)
        if array is None:
            array = self._open_array(episode)
        self._arrays[episode] = array
        if len(self._arrays) > 8:
            self._arrays.popitem(last=False)
        # The mask is freshly derived from the reviewed boundary, independent of cached data.
        return np.array(array[anchor - start]), np.broadcast_to(target.latent_valid, self.shape[:2]).copy()


def twist_cache_identity(repo, expected_revision: str) -> dict:
    if repo.fps != FPS:
        raise ValueError(f"Future video requires {FPS} Hz: {repo.repo_id}")
    marker = json.loads((repo.root / ".platform-dataset.json").read_text())
    if marker["repo"] != repo.repo_id or marker["revision"] != expected_revision:
        raise ValueError(f"Future video source revision mismatch: {repo.repo_id}")
    clips = {episode_id: (meta["dataset_from_index"], meta["dataset_to_index"])
             for episode_id, meta in repo.episodes.items()}
    return cache_identity(repo, expected_revision, CAMERAS, clips=clips,
                          vae_revision=WAN22_VAE_REVISION, layout=MOSAIC_480)
