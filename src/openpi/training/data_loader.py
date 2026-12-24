from openpi import hf_snapshot
from collections.abc import Iterator, Sequence
import logging
import multiprocessing
import os
from pathlib import Path
import queue
import typing
import warnings
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import pandas as pd
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.fastumi_two_phase import FastUMIEpisodes
from openpi.training.fastumi_two_phase import GroupSampler
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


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


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")

    def skipped_items_report(self) -> str | None:
        """Get a summary of skipped dataset items, if any."""
        raise NotImplementedError("Subclasses of DataLoader should implement skipped_items_report.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


def _is_skippable_lerobot_video_tolerance_error(exc: Exception) -> bool:
    if not isinstance(exc, AssertionError):
        return False
    message = str(exc)
    return "unexpectedly violate the tolerance" in message and "ignore this item during training" in message


def _to_int(value) -> int | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _extract_lerobot_sample_context(dataset, index: int) -> dict[str, typing.Any] | None:
    if hasattr(dataset, "_dataset"):
        inner_context = _extract_lerobot_sample_context(dataset._dataset, index)
        if inner_context is not None:
            return inner_context

    if hasattr(dataset, "get_sample_context"):
        return dataset.get_sample_context(index)

    if isinstance(dataset, torch.utils.data.ConcatDataset):
        dataset_idx = int(np.searchsorted(dataset.cumulative_sizes, index, side="right"))
        start_idx = 0 if dataset_idx == 0 else dataset.cumulative_sizes[dataset_idx - 1]
        return _extract_lerobot_sample_context(dataset.datasets[dataset_idx], index - start_idx)

    if hasattr(dataset, "_datasets") and hasattr(dataset, "_cumulative_len"):
        dataset_idx = int(np.searchsorted(dataset._cumulative_len, index, side="right") - 1)
        start_idx = int(dataset._cumulative_len[dataset_idx])
        return _extract_lerobot_sample_context(dataset._datasets[dataset_idx], index - start_idx)

    return None


class SkippedItemTracker:
    """Aggregates skipped sample counts across workers."""

    def __init__(self, event_queue=None):
        self._counts: dict[tuple[str, str], int] = {}
        self._event_queue = event_queue

    def record_skip(self, context: dict[str, typing.Any] | None) -> None:
        if context is None:
            key = ("<unknown>", "<unknown>")
        else:
            key = (str(context.get("repo_id", "<unknown>")), str(context.get("episode_index", "<unknown>")))

        if self._event_queue is None:
            self._counts[key] = self._counts.get(key, 0) + 1
            return

        self._event_queue.put(key)

    def _drain_events(self) -> None:
        if self._event_queue is None:
            return
        while True:
            try:
                key = self._event_queue.get_nowait()
            except queue.Empty:
                return
            self._counts[key] = self._counts.get(key, 0) + 1

    def report(self) -> str | None:
        self._drain_events()
        counts = dict(self._counts)
        if not counts:
            return None

        total = sum(counts.values())
        lines = [f"Skipped {total} frame(s) due to recoverable video timestamp mismatches:"]
        for (repo_id, episode_index), count in sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])):
            lines.append(f"  - dataset={repo_id}, episode={episode_index}, skipped_frames={count}")
        return "\n".join(lines)


def _find_retry_dataset(dataset):
    current = dataset
    while current is not None:
        if isinstance(current, RetryOnErrorDataset):
            return current
        current = getattr(current, "_dataset", None)
    return None


def _load_subtask_mapping(dataset_root: str | Path) -> dict[int, str]:
    subtasks_path = Path(dataset_root) / "meta" / "subtasks.parquet"
    if not subtasks_path.exists():
        return {}

    subtasks = pd.read_parquet(subtasks_path)
    if "subtask_index" not in subtasks.columns:
        logging.warning("Ignoring %s because it is missing the subtask_index column", subtasks_path)
        return {}

    if "subtask" in subtasks.columns:
        labels = subtasks["subtask"]
    else:
        labels = subtasks.index

    mapping = {}
    for label, index in zip(labels, subtasks["subtask_index"], strict=False):
        if pd.isna(label) or pd.isna(index):
            continue
        mapping[int(index)] = str(label)
    return mapping


class RetryOnErrorDataset(Dataset[T_co]):
    """Retries nearby samples when a known recoverable dataset item fails to load."""

    def __init__(self, dataset: Dataset[T_co], *, max_retries: int = 32, tracker: SkippedItemTracker | None = None):
        self._dataset = dataset
        self._max_retries = max_retries
        self._tracker = tracker

    def __getitem__(self, index: SupportsIndex) -> T_co:
        dataset_len = len(self._dataset)
        start_index = index.__index__()

        for attempt in range(self._max_retries + 1):
            current_index = (start_index + attempt) % dataset_len
            try:
                return self._dataset[current_index]
            except Exception as exc:
                if not _is_skippable_lerobot_video_tolerance_error(exc):
                    raise
                sample_context = _extract_lerobot_sample_context(self._dataset, current_index)
                if self._tracker is not None:
                    self._tracker.record_skip(sample_context)
                context_str = ""
                if sample_context is not None:
                    context_str = (
                        ", "
                        f"dataset={sample_context.get('repo_id', '<unknown>')}, "
                        f"episode={sample_context.get('episode_index', '<unknown>')}, "
                        f"frame_index={sample_context.get('frame_index', '<unknown>')}"
                    )
                warnings.warn(
                    (
                        "Skipping dataset item due to recoverable LeRobot video timestamp mismatch "
                        f"(requested index={current_index}, retry={attempt + 1}/{self._max_retries + 1}{context_str})."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )

        raise RuntimeError(
            "Exceeded retry budget while skipping recoverable LeRobot video timestamp mismatches. "
            f"Tried {self._max_retries + 1} items starting from index {start_index}."
        )

    def __len__(self) -> int:
        return len(self._dataset)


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


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


class SchemaRemappingLeRobotDataset:
    """Wrapper around LeRobotDataset that remaps cadene DROID schema to michios schema.

    This allows MultiLeRobotDataset to see a unified schema across all datasets.
    """

    SUBTASK_FEATURE = {"dtype": "string", "shape": (1,), "names": None}

    # Schema mapping from cadene to michios format
    CADENE_TO_MICHIOS_MAPPING = {
        "action.joint_velocity": "actions",
        "observation.images.exterior_1_left": "exterior_image_1_left",
        "observation.images.exterior_2_left": "exterior_image_2_left",
        "observation.images.wrist_left": "wrist_image_left",
        "observation.state.joint_position": "joint_position",
        "action.gripper_position": "gripper_position",
        "language_instruction": "prompt",
    }

    def __init__(self, repo_id: str, **kwargs):
        """Initialize the dataset with schema remapping.

        Args:
            repo_id: The HuggingFace repo ID
            **kwargs: Additional arguments to pass to LeRobotDataset
        """
        self.repo_id = repo_id
        self._is_cadene = "cadene" in repo_id.lower()

        # If cadene, we need to remap delta_timestamps keys
        if self._is_cadene and "delta_timestamps" in kwargs and kwargs["delta_timestamps"]:
            # Reverse map the delta_timestamps keys from michios to cadene
            original_delta_timestamps = kwargs["delta_timestamps"]
            remapped_delta_timestamps = {}

            reverse_mapping = {v: k for k, v in self.CADENE_TO_MICHIOS_MAPPING.items()}

            # Group image keys together to ensure they use the same timestamps
            image_timestamps = None
            image_keys_cadene = []

            for key, timestamps in original_delta_timestamps.items():
                # Map michios key to cadene key
                cadene_key = reverse_mapping.get(key, key)

                # Check if this is an image key
                is_image_key = any(img_key in cadene_key for img_key in ["exterior_1_left", "exterior_2_left", "wrist_left"])

                if is_image_key:
                    # Store image timestamps (should be the same for all cameras)
                    if image_timestamps is None:
                        image_timestamps = timestamps
                    elif image_timestamps != timestamps:
                        logging.warning(f"Different timestamps for image keys! {key}: {timestamps} vs {image_timestamps}")
                    image_keys_cadene.append(cadene_key)
                    remapped_delta_timestamps[cadene_key] = image_timestamps
                else:
                    remapped_delta_timestamps[cadene_key] = timestamps

            logging.info(f"Remapped {len(image_keys_cadene)} cadene image keys to use synchronized timestamps")
            kwargs["delta_timestamps"] = remapped_delta_timestamps

        # Create the underlying dataset
        self._dataset = hf_snapshot.open_dataset(lerobot_dataset.LeRobotDataset, repo_id, **kwargs)
        from openpi.recording_cuts import check_legacy_recordings
        check_legacy_recordings(self._dataset)
        self._subtasks = _load_subtask_mapping(self._dataset.meta.root)

        # Remap features if cadene
        if self._is_cadene:
            self._features = {}
            for cadene_key, michios_key in self.CADENE_TO_MICHIOS_MAPPING.items():
                if cadene_key in self._dataset.features:
                    self._features[michios_key] = self._dataset.features[cadene_key]
            # Also include other common features
            for key in ["episode_index", "frame_index", "index", "timestamp", "task_index", "task"]:
                if key in self._dataset.features:
                    self._features[key] = self._dataset.features[key]
        else:
            self._features = dict(self._dataset.features)
        self._features["subtask"] = self.SUBTASK_FEATURE

    @property
    def features(self):
        return self._features

    @property
    def meta(self):
        return self._dataset.meta

    @property
    def hf_dataset(self):
        return self._dataset.hf_dataset

    @property
    def num_frames(self):
        return self._dataset.num_frames

    def __len__(self):
        return len(self._dataset)

    def get_sample_context(self, index: int) -> dict[str, typing.Any]:
        self._dataset._ensure_hf_dataset_loaded()
        item = self._dataset.hf_dataset[index]
        return {
            "repo_id": self.repo_id,
            "episode_index": _to_int(item.get("episode_index")),
            "frame_index": _to_int(item.get("frame_index")),
            "index": _to_int(item.get("index")),
            "timestamp": float(item["timestamp"].item()) if "timestamp" in item else None,
        }

    def __getitem__(self, index):
        item = self._dataset[index]
        subtask = self._resolve_subtask(item)

        if not self._is_cadene:
            return {**item, "subtask": subtask}

        # Remap cadene keys to michios keys
        remapped_item = {}
        for cadene_key, michios_key in self.CADENE_TO_MICHIOS_MAPPING.items():
            if cadene_key in item:
                remapped_item[michios_key] = item[cadene_key]

        # Copy over other keys that don't need remapping
        for key in ["episode_index", "frame_index", "index", "timestamp", "task_index", "task"]:
            if key in item:
                remapped_item[key] = item[key]
        remapped_item["subtask"] = subtask

        return remapped_item

    def _resolve_subtask(self, item: dict) -> str:
        if not self._subtasks:
            return ""

        subtask_index = item.get("subtask_index")
        if subtask_index is None:
            return ""
        if hasattr(subtask_index, "item"):
            subtask_index = subtask_index.item()

        try:
            return self._subtasks.get(int(subtask_index), "")
        except (TypeError, ValueError):
            return ""


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    if data_config.fastumi_phase is not None:
        return FastUMIEpisodes(data_config.fastumi_root, data_config.fastumi_phase, action_horizon)
    repo_id = data_config.repo_id
    repo_ids = data_config.repo_ids
    if repo_id is None and repo_ids is None:
        raise ValueError("Repo ID or repo IDs is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    if repo_ids is not None and data_config.concatenate_datasets:
        if not repo_ids or len(set(repo_ids)) != len(repo_ids):
            raise ValueError("Provide a nonempty list of distinct dataset repo IDs")
        datasets = []
        for dataset_id in repo_ids:
            meta = hf_snapshot.open_dataset(lerobot_dataset.LeRobotDatasetMetadata, dataset_id)
            if meta.fps != 20:
                raise ValueError(f"FastUMI mixture requires 20 Hz, got {meta.fps} for {dataset_id}")
            # Only actions get a time axis. Current state/image must retain the
            # single-dataset shapes (7,) and (C,H,W), not (1,7)/(1,C,H,W).
            datasets.append(
                SchemaRemappingLeRobotDataset(
                    dataset_id,
                    delta_timestamps={
                        key: [(t + data_config.action_sequence_offset) / meta.fps for t in range(action_horizon)]
                        for key in data_config.action_sequence_keys
                    },
                )
            )
        return torch.utils.data.ConcatDataset(datasets)
    if repo_ids is not None:
        # Get FPS from first dataset (assume all datasets in multi-dataset have same FPS)
        first_dataset_meta = hf_snapshot.open_dataset(lerobot_dataset.LeRobotDatasetMetadata, repo_ids[0])

        # Create delta_timestamps for actions
        delta_timestamps = {
            key: [(t + data_config.action_sequence_offset) / first_dataset_meta.fps for t in range(action_horizon)]
            for key in data_config.action_sequence_keys
        }

        # IMPORTANT: Also add delta_timestamps for images (all at [0.0] for current frame)
        # This ensures all cameras are fetched from the same frame
        # We need to check which keys actually exist in each dataset to avoid KeyError
        common_image_keys = set()
        common_state_keys = set()

        for repo_id in repo_ids:
            meta = hf_snapshot.open_dataset(lerobot_dataset.LeRobotDatasetMetadata, repo_id)
            features = meta.features

            # Find image keys in this dataset
            for key in features.keys():
                if 'image' in key.lower():
                    # Normalize the key to michios format if it's cadene
                    if "cadene" in repo_id.lower():
                        # Map cadene key to michios key
                        for cadene_key, michios_key in SchemaRemappingLeRobotDataset.CADENE_TO_MICHIOS_MAPPING.items():
                            if cadene_key == key:
                                common_image_keys.add(michios_key)
                                break
                    else:
                        # Already michios format
                        common_image_keys.add(key)

            # Find state keys in this dataset
            for key in features.keys():
                if any(state_word in key.lower() for state_word in ['joint_position', 'gripper_position', 'state']):
                    # Normalize the key to michios format if it's cadene
                    if "cadene" in repo_id.lower():
                        for cadene_key, michios_key in SchemaRemappingLeRobotDataset.CADENE_TO_MICHIOS_MAPPING.items():
                            if cadene_key == key:
                                common_state_keys.add(michios_key)
                                break
                    else:
                        common_state_keys.add(key)

        # Add delta_timestamps for all found image and state keys
        for img_key in common_image_keys:
            if img_key not in delta_timestamps:
                delta_timestamps[img_key] = [0.0]  # Current frame only

        for state_key in common_state_keys:
            if state_key not in delta_timestamps:
                delta_timestamps[state_key] = [0.0]  # Current state only

        logging.info(f"Added delta_timestamps for image keys: {common_image_keys}")
        logging.info(f"Added delta_timestamps for state keys: {common_state_keys}")

        # Create wrapped datasets that handle schema remapping
        wrapped_datasets = [
            SchemaRemappingLeRobotDataset(
                repo_id,
                delta_timestamps=delta_timestamps,
            )
            for repo_id in repo_ids
        ]

        # Create a custom MultiLeRobotDataset using our wrapped datasets
        dataset = lerobot_dataset.MultiLeRobotDataset.__new__(lerobot_dataset.MultiLeRobotDataset)
        dataset.repo_ids = repo_ids
        dataset.root = lerobot_dataset.HF_LEROBOT_HOME
        dataset.tolerances_s = dict.fromkeys(repo_ids, 0.0001)
        dataset._datasets = wrapped_datasets
        dataset.disabled_features = set()

        # Find common features across wrapped datasets
        intersection_features = set(wrapped_datasets[0].features)
        for ds in wrapped_datasets:
            intersection_features.intersection_update(ds.features)

        if len(intersection_features) == 0:
            raise RuntimeError(
                "Multiple datasets were provided but they had no keys common to all of them. "
                "The multi-dataset functionality currently only keeps common keys."
            )

        for repo_id, ds in zip(repo_ids, wrapped_datasets, strict=True):
            extra_keys = set(ds.features).difference(intersection_features)
            if extra_keys:
                logging.warning(
                    f"keys {extra_keys} of {repo_id} were disabled as they are not contained in all the "
                    "other datasets."
                )
            dataset.disabled_features.update(extra_keys)

        dataset.image_transforms = None
        dataset.delta_timestamps = delta_timestamps
        dataset.stats = lerobot_dataset.aggregate_stats([ds.meta.stats for ds in wrapped_datasets])

        # Set up dataset indexing
        dataset._len_by_dataset = [len(ds) for ds in wrapped_datasets]
        dataset._cumulative_len = np.cumsum([0] + dataset._len_by_dataset)

    elif repo_id is not None:
        dataset_meta = hf_snapshot.open_dataset(lerobot_dataset.LeRobotDatasetMetadata, repo_id)
        dataset = SchemaRemappingLeRobotDataset(
            data_config.repo_id,
            delta_timestamps={
                key: [(t + data_config.action_sequence_offset) / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
            },
        )
    # print(data_config)
    # if data_config.prompt_from_task:
    #     # dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])
    #     dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask()])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        filter_dict_path=data_config.filter_dict_path,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    training_only_transforms = []
    if data_config.drop_wrist_camera > 0:
        training_only_transforms.append(_transforms.DropWristCamera(dropout=data_config.drop_wrist_camera))

    prompt_transforms = [] if data_config.repo_id == "fake" else [_transforms.PromptFromLeRobotTask()]

    tracker = SkippedItemTracker() if data_config.repo_id != "fake" else None

    transformed = TransformedDataset(
        dataset,
        [
            *prompt_transforms,
            *data_config.repack_transforms.inputs,
            *training_only_transforms,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )
    # A retry at a group boundary could silently change the requested mixture.
    if data_config.fastumi_phase is not None:
        return transformed
    return RetryOnErrorDataset(transformed, tracker=tracker)


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    training_only_transforms = []
    if data_config.drop_wrist_camera > 0:
        training_only_transforms.append(_transforms.DropWristCamera(dropout=data_config.drop_wrist_camera))

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *training_only_transforms,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    raw_dataset = dataset
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    if data_config.fastumi_phase is not None:
        if sampler is not None or jax.process_count() != 1:
            raise ValueError("FastUMI balanced sampling supports one process with multiple GPUs")
        sampler = GroupSampler(raw_dataset.fan_frames, raw_dataset.public_frames, local_batch_size,
                               data_config.fan_fraction, seed=seed)

    logging.info(f"dataset length: {len(dataset)}")
    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")
            retry_dataset = _find_retry_dataset(dataset)
            if retry_dataset is not None:
                retry_dataset._tracker = SkippedItemTracker(mp_context.Queue())

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def skipped_items_report(self) -> str | None:
        retry_dataset = _find_retry_dataset(self._data_loader.dataset)
        if retry_dataset is None or retry_dataset._tracker is None:
            return None
        return retry_dataset._tracker.report()

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)

    def skipped_items_report(self) -> str | None:
        return None


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]

    def skipped_items_report(self) -> str | None:
        if hasattr(self._data_loader, "skipped_items_report"):
            return self._data_loader.skipped_items_report()
        return None
