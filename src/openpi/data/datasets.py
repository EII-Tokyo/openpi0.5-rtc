from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
from pathlib import Path
from typing import Protocol, SupportsIndex, TypeVar

import jax
import numpy as np
import pyarrow.parquet as pq
import torch

import openpi.training.config as _config
from openpi.data import transforms as _transforms
from openpi.data.episode_metadata import install_episode_metadata_reader
from openpi.data.episode_split import training_episode_mask
from openpi.data.temporal_mosaic import pack_high_history, uint8_hwc

T_co = TypeVar("T_co", covariant=True)


def _patch_lerobot_numpy_bool_compat() -> None:
    """Make LeRobot padding masks robust to numpy bool scalars under numpy 2.x."""

    original = getattr(lerobot_dataset.LeRobotDataset, "_get_query_indices", None)
    if original is None or getattr(original, "_openpi_numpy_bool_compat", False):
        return

    def _patched_get_query_indices(self, idx: int, ep_idx: int):
        ep = self.meta.episodes[ep_idx]
        ep_start = int(ep["dataset_from_index"])
        ep_end = int(ep["dataset_to_index"])
        idx = int(idx)
        query_indices = {
            key: [max(ep_start, min(ep_end - 1, idx + int(delta))) for delta in delta_idx]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {
            f"{key}_is_pad": torch.tensor(
                [bool((idx + int(delta) < ep_start) or (idx + int(delta) >= ep_end)) for delta in delta_idx],
                dtype=torch.bool,
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding

    _patched_get_query_indices._openpi_numpy_bool_compat = True
    lerobot_dataset.LeRobotDataset._get_query_indices = _patched_get_query_indices


def _load_legacy_reader():
    global lerobot_dataset
    import lerobot.datasets.lerobot_dataset as lerobot_dataset

    _patch_lerobot_numpy_bool_compat()
    install_episode_metadata_reader(lerobot_dataset)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class _LegacyStartFilter(Dataset[T_co]):
    """Redirect indices marked as not-for-training to random trainable samples."""

    def __init__(self, dataset: Dataset, trainable_mask=None):
        self._dataset = dataset
        self._trainable_mask = self._build_trainable_mask(dataset) if trainable_mask is None else trainable_mask
        self._trainable_indices = np.flatnonzero(self._trainable_mask)
        if len(self._trainable_indices) == 0:
            raise ValueError("Dataset has no samples with is_for_training=true.")

    def __getitem__(self, index: SupportsIndex) -> T_co:
        idx = index.__index__()
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds for dataset of length {len(self)}.")
        if not self._trainable_mask[idx]:
            idx = int(self._trainable_indices[torch.randint(len(self._trainable_indices), (1,)).item()])
        return self._dataset[idx]

    def __len__(self) -> int:
        return len(self._dataset)

    @classmethod
    def _build_trainable_mask(cls, dataset: Dataset) -> np.ndarray:
        if isinstance(dataset, lerobot_dataset.MultiLeRobotDataset):
            masks = [cls._build_lerobot_mask(ds) for ds in dataset._datasets]
            return np.concatenate(masks, axis=0) if masks else np.zeros(0, dtype=bool)
        if isinstance(dataset, lerobot_dataset.LeRobotDataset):
            return cls._build_lerobot_mask(dataset)
        return np.ones(len(dataset), dtype=bool)

    @staticmethod
    def _build_lerobot_mask(dataset: lerobot_dataset.LeRobotDataset) -> np.ndarray:
        mask = np.ones(len(dataset), dtype=bool)
        found_column = False
        parquet_files = sorted(Path(dataset.root).glob("data/**/*.parquet"))
        for parquet_file in parquet_files:
            pf = pq.ParquetFile(parquet_file)
            if "is_for_training" not in pf.schema.names:
                continue
            found_column = True
            table = pf.read(columns=["index", "is_for_training"])
            indices = np.asarray(table.column("index").to_pylist(), dtype=np.int64)
            values = np.asarray(table.column("is_for_training").to_pylist(), dtype=bool)
            mask[indices] = values
        if found_column:
            logging.info(
                "Loaded is_for_training mask for %s: %d/%d trainable",
                dataset.repo_id,
                int(mask.sum()),
                len(mask),
            )
        else:
            logging.info(
                "Dataset %s has no is_for_training column locally; treating all %d samples as trainable",
                dataset.repo_id,
                len(mask),
            )
        return mask


class TemporalFrameStackDataset(Dataset[dict]):
    """Stacks image observations from earlier timesteps in the same episode."""

    IMAGE_PREFIX = "observation.images."

    def __init__(
        self,
        dataset: Dataset,
        *,
        fps: float,
        num_frames: int,
        stride_seconds: float,
        trainable_mask: np.ndarray | None = None,
    ):
        self._dataset = dataset
        self._fps = fps
        self._num_frames = num_frames
        self._stride_seconds = stride_seconds
        self._stride_frames = max(1, int(round(fps * stride_seconds)))
        self._trainable_mask = trainable_mask
        self._trainable_indices = None if trainable_mask is None else np.flatnonzero(trainable_mask)
        self._episode_indices, self._frame_indices, self._timestamps, self._dataset_indices = self._load_temporal_metadata(
            dataset
        )

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: SupportsIndex) -> dict:
        idx = index.__index__()
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds for dataset of length {len(self)}.")
        if self._trainable_mask is not None and not self._trainable_mask[idx]:
            idx = int(self._trainable_indices[torch.randint(len(self._trainable_indices), (1,)).item()])
        current = self._dataset[idx]
        if self._num_frames <= 1:
            return current

        episode_index = self._episode_indices[idx]
        frame_index = self._frame_indices[idx]
        episode_start_idx = idx - frame_index
        history_indices: list[int] = []
        for offset in reversed(range(self._num_frames)):
            target_frame = max(frame_index - offset * self._stride_frames, 0)
            candidate_idx = episode_start_idx + target_frame
            if candidate_idx < 0 or candidate_idx >= len(self._dataset):
                raise AssertionError(
                    f"Temporal history index {candidate_idx} out of bounds for dataset length {len(self._dataset)} "
                    f"(idx={idx}, episode_index={episode_index}, frame_index={frame_index}, "
                    f"offset={offset}, stride_frames={self._stride_frames})"
                )
            if self._episode_indices[candidate_idx] != episode_index:
                raise AssertionError(
                    f"Temporal history crossed episode boundary: current episode {episode_index}, "
                    f"candidate episode {self._episode_indices[candidate_idx]} "
                    f"(idx={idx}, candidate_idx={candidate_idx}, frame_index={frame_index}, "
                    f"offset={offset}, stride_frames={self._stride_frames})"
                )
            if self._dataset_indices is not None and self._dataset_indices[candidate_idx] != self._dataset_indices[idx]:
                raise AssertionError(
                    f"Temporal history crossed dataset boundary: current dataset {self._dataset_indices[idx]}, "
                    f"candidate dataset {self._dataset_indices[candidate_idx]} "
                    f"(idx={idx}, candidate_idx={candidate_idx}, frame_index={frame_index}, "
                    f"offset={offset}, stride_frames={self._stride_frames})"
                )
            history_indices.append(candidate_idx)

        result = dict(current)
        frame_cache = {idx: current}
        frames = []
        for hist_idx in history_indices:
            frame = frame_cache.get(hist_idx)
            if frame is None:
                frame = self._dataset[hist_idx]
                frame_cache[hist_idx] = frame
            frames.append(frame)
        for key in current:
            if key.startswith(self.IMAGE_PREFIX):
                stacked = [np.asarray(frame[key]) for frame in frames]
                result[key] = np.stack(stacked, axis=0)
        return result

    @staticmethod
    def _to_int(value) -> int:
        if hasattr(value, "item"):
            return int(value.item())
        return int(value)

    @classmethod
    def _load_temporal_metadata(
        cls, dataset: Dataset
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        episode_indices = cls._get_column(dataset, "episode_index")
        frame_indices = cls._get_column(dataset, "frame_index")
        timestamps = cls._get_column(dataset, "timestamp", dtype=np.float64)
        dataset_indices = cls._get_index_maps(dataset)
        return episode_indices, frame_indices, timestamps, dataset_indices

    @classmethod
    def _get_column(cls, dataset: Dataset, column: str, dtype=np.int64) -> np.ndarray:
        if isinstance(dataset, lerobot_dataset.MultiLeRobotDataset):
            parts = [cls._get_column(ds, column, dtype=dtype) for ds in dataset._datasets]
            return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=dtype)
        if isinstance(dataset, lerobot_dataset.LeRobotDataset):
            values = dataset.hf_dataset[column]
            if np.issubdtype(np.dtype(dtype), np.floating):
                return np.asarray([float(value.item() if hasattr(value, "item") else value) for value in values], dtype=dtype)
            return np.asarray([cls._to_int(value) for value in values], dtype=dtype)
        if np.issubdtype(np.dtype(dtype), np.floating):
            return np.asarray(
                [float(dataset[i][column].item() if hasattr(dataset[i][column], "item") else dataset[i][column]) for i in range(len(dataset))],
                dtype=dtype,
            )
        return np.asarray([cls._to_int(dataset[i][column]) for i in range(len(dataset))], dtype=dtype)

    @staticmethod
    def _get_index_maps(dataset: Dataset) -> np.ndarray | None:
        if isinstance(dataset, lerobot_dataset.MultiLeRobotDataset):
            dataset_indices = []
            for dataset_index, subdataset in enumerate(dataset._datasets):
                dataset_indices.append(np.full(len(subdataset), dataset_index, dtype=np.int32))
            return np.concatenate(dataset_indices, axis=0)
        if isinstance(dataset, lerobot_dataset.LeRobotDataset):
            return np.zeros(len(dataset), dtype=np.int32)
        return None


class HighCameraMosaicDataset(TemporalFrameStackDataset):
    """Build historical mosaics for selected cameras while retaining current views."""

    def __init__(self, dataset, *, fps, settings, trainable_mask=None):
        super().__init__(dataset, fps=fps, num_frames=settings.history_seconds + 1,
                         stride_seconds=1.0, trainable_mask=trainable_mask)
        self.settings = settings

    def history_indices(self, idx):
        start = idx - int(self._frame_indices[idx])
        if start < 0 or self._episode_indices[start] != self._episode_indices[idx]:
            raise AssertionError("Invalid episode start for mosaic history.")
        timestamps = self._timestamps[start:idx + 1]
        if np.any(np.diff(timestamps) < 0):
            raise AssertionError("Episode timestamps must be sorted.")
        targets = self._timestamps[idx] + self.settings.offsets_seconds
        right = np.clip(np.searchsorted(timestamps, targets), 0, len(timestamps) - 1)
        left = np.maximum(right - 1, 0)
        # Use exact per-target nearest timestamps, avoiding accumulated round(fps/4) drift.
        nearest = np.where(np.abs(timestamps[left] - targets) <= np.abs(timestamps[right] - targets), left, right)
        indices = nearest + start
        if np.any(self._episode_indices[indices] != self._episode_indices[idx]):
            raise AssertionError("Mosaic history crossed an episode boundary.")
        if self._dataset_indices is not None and np.any(self._dataset_indices[indices] != self._dataset_indices[idx]):
            raise AssertionError("Mosaic history crossed a dataset boundary.")
        return indices

    def _read_camera_histories(self, idx, indices, current):
        """Decode all selected cameras at the same episode-relative timestamps."""
        keys = tuple(self.IMAGE_PREFIX + camera for camera in self.settings.cameras)
        cache = {idx: {key: uint8_hwc(current[key]) for key in keys}}
        missing = sorted(set(map(int, indices)) - {idx})
        base = self._dataset
        if isinstance(base, lerobot_dataset.MultiLeRobotDataset):
            base = base._datasets[int(self._dataset_indices[idx])]
        if isinstance(base, lerobot_dataset.LeRobotDataset) and missing:
            if base.image_transforms is not None:
                raise ValueError("Mosaic history requires unaugmented source video frames.")
            if not set(keys) <= set(base.meta.video_keys):
                raise ValueError("Every selected mosaic camera must have a video feature.")
            # Query only selected camera videos, bypassing training-origin redirection for memory frames.
            timestamps = self._timestamps[missing].tolist()
            videos = base._query_videos({key: timestamps for key in keys}, int(self._episode_indices[idx]))
            for key in keys:
                frames = videos[key]
                if frames.ndim == 3:
                    frames = frames[None]
                if len(frames) != len(missing):
                    raise AssertionError(f"Decoded history frame count mismatch for {key}.")
                for i, frame in zip(missing, frames, strict=True):
                    cache.setdefault(i, {})[key] = uint8_hwc(frame)
        else:
            for i in missing:
                sample = self._dataset[i]
                cache[i] = {key: uint8_hwc(sample[key]) for key in keys}
        return {key: [cache[int(i)][key] for i in indices] for key in keys}

    def __getitem__(self, index):
        idx = index.__index__()
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        if self._trainable_mask is not None and not self._trainable_mask[idx]:
            idx = int(self._trainable_indices[torch.randint(len(self._trainable_indices), (1,)).item()])
        current = self._dataset[idx]
        histories = self._read_camera_histories(idx, self.history_indices(idx), current)
        result = dict(current)
        for key, history in histories.items():
            result[key] = pack_high_history(history, current[key], self.settings)
        return result


class JointPositionHistoryDataset(Dataset[dict]):
    """Attach measured qpos without invoking old-frame __getitem__ or decoding videos."""

    def __init__(self, dataset, *, raw_dataset, settings, trainable_mask):
        self._dataset = dataset
        self.settings = settings
        self._valid = np.asarray(trainable_mask, dtype=bool)
        self._trainable_indices = np.flatnonzero(self._valid)
        if not len(self._trainable_indices):
            raise ValueError("No trainable samples for joint history")
        self._episodes, self._frames, self._timestamps, self._datasets = TemporalFrameStackDataset._load_temporal_metadata(raw_dataset)
        def positions(base):
            # Read only the compact state column; never trigger historical action/video queries.
            if isinstance(base, lerobot_dataset.MultiLeRobotDataset):
                return np.concatenate([positions(ds) for ds in base._datasets])
            if isinstance(base, lerobot_dataset.LeRobotDataset):
                return np.asarray(base.hf_dataset["observation.state"], dtype=np.float32)
            return np.asarray([base[i]["observation.state"] for i in range(len(base))], dtype=np.float32)
        self._positions = positions(raw_dataset)
        if self._positions.shape != (len(dataset), 14):
            raise ValueError("Joint history requires 14 measured ALOHA positions")

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        from openpi.data.joint_position_history import sample_positions
        idx = index.__index__()
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        if not self._valid[idx]:
            idx = int(self._trainable_indices[torch.randint(len(self._trainable_indices), (1,)).item()])
        start = idx - int(self._frames[idx])
        if (start < 0 or np.any(self._episodes[start:idx+1] != self._episodes[idx])
                or (self._datasets is not None and np.any(self._datasets[start:idx+1] != self._datasets[idx]))):
            raise ValueError("Joint position history crossed an episode or dataset boundary")
        history = sample_positions(self._timestamps[start:idx+1], self._positions[start:idx+1],
                                   self._timestamps[idx], self.settings)
        return {**self._dataset[idx], "joint_position_history": history}


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


def unscrew_tail_mask(episodes, labels, count: int) -> np.ndarray:
    """Mark the final starts in each contiguous human-annotated unscrew segment."""
    from openpi.shared.completed_step_memory import SUBTASKS
    from openpi.shared.long_memory import parse_annotation

    if count < 0:
        raise ValueError("Unscrew tail exclusion must be nonnegative")
    if len(episodes) != len(labels):
        raise ValueError("Episode indices and subtask labels must align")
    stage = next(stage for stage in SUBTASKS if stage["id"] == "uncap")
    names = {stage["current_task"], *stage["aliases"]}
    excluded = np.zeros(len(episodes), dtype=bool)
    if not count:
        return excluded
    start = None
    for i, (episode, label) in enumerate(zip(episodes, labels, strict=True)):
        annotation = parse_annotation(label)
        unscrew = annotation is not None and annotation[1] in names
        if start is not None and (not unscrew or episode != episodes[i - 1]):
            excluded[max(start, i - count):i] = True
            start = None
        if unscrew and start is None:
            start = i
    if start is not None:
        excluded[max(start, len(episodes) - count):] = True
    return excluded


def create_torch_dataset(data_config: _config.LeRobotAlohaDataConfig, action_horizon: int) -> Dataset:
    """Create a dataset for training."""
    if data_config.dataset_backend == "parquet":
        from openpi.data.parquet_dataset import ParquetDataset
        from openpi.data.long_memory import LongMemoryDataset

        pipeline = data_config.transform_pipeline
        if pipeline.high_camera_mosaic or pipeline.video_memory_num_frames != 1 or pipeline.joint_position_history:
            raise ValueError("The native Parquet reader requires single-frame observations")
        dataset = ParquetDataset(data_config.repo_ids, pipeline.raw_image_keys, action_horizon,
                                 mask_subtask_boundaries=data_config.mask_subtask_boundaries)
        eligible = np.concatenate([
            repo.eligible & training_episode_mask(repo.repo_id, repo.hf_dataset["episode_index"],
                                                  data_config.train_episode_indices)
            if data_config.train_episode_indices is not None else repo.eligible
            for repo in dataset._datasets
        ])
        if pipeline.long_memory is not None:
            dataset = LongMemoryDataset(dataset, raw_dataset=dataset, settings=pipeline.long_memory,
                                        frame_eligibility=eligible)
            eligible = dataset.train_mask
        return torch.utils.data.Subset(dataset, np.flatnonzero(eligible))

    _load_legacy_reader()
    if data_config.include_episode_tail_starts and not data_config.use_action_loss_mask:
        raise ValueError("Tail-start restoration requires per-action loss masking")
    repo_ids = data_config.repo_ids
    if not repo_ids:
        raise ValueError("repo_ids must be non-empty. Cannot create dataset.")
    fps_meta: lerobot_dataset.LeRobotDatasetMetadata | None = None
    fps_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_ids[0], force_cache_sync=False)
    delta_timestamps = {"action": [t / fps_meta.fps for t in range(action_horizon)]}
    dataset = lerobot_dataset.MultiLeRobotDataset(repo_ids, delta_timestamps=delta_timestamps)
    raw_dataset = dataset
    trainable_mask = _LegacyStartFilter._build_trainable_mask(dataset)
    if data_config.include_episode_tail_starts:
        from openpi.data.action_loss_mask import segment_ends
        tail_masks = []
        for base in raw_dataset._datasets:
            episodes = base.hf_dataset["episode_index"]
            ends, _ = segment_ends(episodes, [""] * len(episodes))
            tail_masks.append(ends - np.arange(len(ends)) <= action_horizon)
        trainable_mask |= np.concatenate(tail_masks)
    if data_config.train_episode_indices is not None:
        episode_mask = np.concatenate([
            training_episode_mask(ds.repo_id, ds.hf_dataset["episode_index"], data_config.train_episode_indices)
            for ds in raw_dataset._datasets
        ])
        trainable_mask &= episode_mask
    if data_config.use_action_loss_mask and data_config.unscrew_tail_start_exclusion:
        raise ValueError("Per-action masking replaces unscrew tail start exclusion; set it to zero")
    tail_exclusion = data_config.unscrew_tail_start_exclusion
    if tail_exclusion:
        allowed_starts = {}
        for base in raw_dataset._datasets:
            if base.repo_id not in allowed_starts:
                table = base.hf_dataset
                allowed_starts[base.repo_id] = ~unscrew_tail_mask(table["episode_index"], table["subtask"], tail_exclusion)
        trainable_mask &= np.concatenate([allowed_starts[base.repo_id] for base in raw_dataset._datasets])
    transform_pipeline = data_config.transform_pipeline
    if transform_pipeline.high_camera_mosaic is not None:
        dataset = HighCameraMosaicDataset(
            dataset, fps=float(fps_meta.fps), settings=transform_pipeline.high_camera_mosaic,
            trainable_mask=trainable_mask,
        )
    elif transform_pipeline.video_memory_num_frames > 1:
        dataset = TemporalFrameStackDataset(
            dataset,
            fps=float(fps_meta.fps),
            num_frames=transform_pipeline.video_memory_num_frames,
            stride_seconds=transform_pipeline.video_memory_stride_seconds,
            trainable_mask=trainable_mask,
        )
    else:
        dataset = _LegacyStartFilter(dataset, trainable_mask=trainable_mask)

    if transform_pipeline.joint_position_history is not None:
        dataset = JointPositionHistoryDataset(dataset, raw_dataset=raw_dataset,
            settings=transform_pipeline.joint_position_history, trainable_mask=trainable_mask)
    if transform_pipeline.long_memory is not None:
        from openpi.data.long_memory import LongMemoryDataset
        dataset = LongMemoryDataset(
            dataset, raw_dataset=raw_dataset, settings=transform_pipeline.long_memory,
            allowed_starts=trainable_mask if tail_exclusion else None,
            frame_eligibility=trainable_mask if data_config.include_episode_tail_starts else None,
        )
    if tail_exclusion:
        return torch.utils.data.Subset(dataset, np.flatnonzero(
            dataset.train_mask if transform_pipeline.long_memory is not None else trainable_mask
        ).tolist())
    if data_config.train_episode_indices is not None:
        # Preserve original indices inside temporal/history wrappers; expose only eligible training starts.
        dataset = torch.utils.data.Subset(dataset, np.flatnonzero(trainable_mask).tolist())
    if data_config.use_action_loss_mask:
        from openpi.data.action_loss_mask import ActionLossMaskDataset
        dataset = ActionLossMaskDataset(dataset, raw_dataset, action_horizon,
            mask_subtask_boundaries=data_config.mask_subtask_boundaries,
            train_on_padding=data_config.train_on_padded_actions)
    return dataset


def transform_dataset(dataset: Dataset, data_config: _config.LeRobotAlohaDataConfig) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    if data_config.transform_pipeline is None:
        raise ValueError("A transform pipeline is required for ALOHA training data.")

    return TransformedDataset(
        dataset,
        data_config.transform_pipeline.training_input_transforms(),
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.LeRobotAlohaDataConfig,
    *,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    if data_config.transform_pipeline is None:
        raise ValueError("A transform pipeline is required for ALOHA training data.")

    return IterableTransformedDataset(
        dataset,
        data_config.transform_pipeline.training_input_transforms(),
        is_batched=is_batched,
    )
