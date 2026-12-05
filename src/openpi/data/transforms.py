from collections.abc import Callable, Mapping, Sequence
import dataclasses
import logging
import random
import re
from typing import ClassVar, Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

from PIL import Image, ImageDraw

import augmax
import einops
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.data import tokenizer as _tokenizer
from openpi.data.temporal_mosaic import HighCameraMosaicConfig
from openpi.data.joint_position_history import JointPositionHistoryConfig
from openpi.shared.completed_step_memory import INSERT_AND_RINSE
from openpi.shared.long_memory import LongMemoryConfig, decode_memory
import openpi.shared.download as _download
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize_lib

DataDict: TypeAlias = at.PyTree
NormStats: TypeAlias = _normalize_lib.NormStats


T = TypeVar("T")
S = TypeVar("S")
ALOHA_DELTA_ACTION_MASK = (True, True, True, True, True, True, False, True, True, True, True, True, True, False)
ALOHA_MODEL_ACTION_DIM = 32


def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape
    flat_images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(image), height, width, method) for image in flat_images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image

    resized_height, resized_width, pad_height, pad_width = _resize_with_pad_geometry(
        cur_height, cur_width, height, width
    )
    resized_image = image.resize((resized_width, resized_height), resample=method)

    padded_image = Image.new(resized_image.mode, (width, height), 0)
    padded_image.paste(resized_image, (pad_width, pad_height))
    assert padded_image.size == (width, height)
    return padded_image


def _resize_with_pad_geometry(source_height, source_width, height, width):
    ratio = max(source_width / width, source_height / height)
    resized_height = int(source_height / ratio)
    resized_width = int(source_width / ratio)
    return resized_height, resized_width, (height - resized_height) // 2, (width - resized_width) // 2


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary using explicit source paths."""

    structure: at.PyTree[str]
    optional_keys: tuple[str, ...] = ()

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)
        result = jax.tree.map(lambda key: _lookup_repack_key(flat_item, key), self.structure)
        for key in self.optional_keys:
            if key in flat_item:
                result[key] = flat_item[key]
        return result


@dataclasses.dataclass(frozen=True)
class FilterImages(DataTransformFn):
    """Keep only the image keys used by the policy's training config."""

    image_keys: tuple[str, ...]
    strict: bool = True

    def __call__(self, data: DataDict) -> DataDict:
        images = data.get("images")
        if not isinstance(images, Mapping):
            return data

        missing = [key for key in self.image_keys if key not in images]
        if missing and self.strict:
            raise ValueError(
                f"Missing required images from training config: {tuple(missing)}. "
                f"Available images: {tuple(images)}"
            )

        allowed = set(self.image_keys)
        data["images"] = {key: value for key, value in images.items() if key in allowed}
        return data


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int
    nozzle_conditioning: bool = False
    nozzle_dropout_probability: float = 0.0

    def __call__(self, data: DataDict) -> DataDict:
        images = data["image"]
        resized_images = {key: resize_with_pad(image, self.height, self.width) for key, image in images.items()}
        tips = data.pop("nozzle_tips", None)
        if self.nozzle_conditioning and tips is not None:
            memory = decode_memory(str(data["long_memory"]))
            # Drop the marks and the pixels together. Both tokenizer lines depend on these pixels.
            if memory.current_task != INSERT_AND_RINSE or (
                self.nozzle_dropout_probability > 0 and random.random() < self.nozzle_dropout_probability
            ):
                data["image"] = resized_images
                return data
            points = np.asarray(tips, dtype=np.float64)
            if points.shape != (2, 2) or not np.all(np.isfinite(points) & (points >= 0) & (points <= 1)):
                raise ValueError("nozzle_tips must contain two normalized [x, y] pairs")
            pixels = []
            for camera, (x, y) in zip(("cam_high", "cam_low"), points, strict=True):
                image = images[camera]
                src_h, src_w = image.shape[-3:-1]
                resized_h, resized_w, pad_y, pad_x = _resize_with_pad_geometry(src_h, src_w, self.height, self.width)
                # PIL maps pixel centers. Keep edge labels inside the resized image.
                xy = np.rint([
                    (min(x * src_w, src_w - 1) + 0.5) * resized_w / src_w - 0.5,
                    (min(y * src_h, src_h - 1) + 0.5) * resized_h / src_h - 0.5,
                ]).astype(int)
                pixel = tuple(np.clip(xy, 0, [resized_w - 1, resized_h - 1]) + [pad_x, pad_y])
                pixels.append(pixel)
                # Draw at the exact pixel included in the prompt, with an open center.
                marked = Image.fromarray(resized_images[camera])
                draw = ImageDraw.Draw(marked)
                px, py = pixel
                draw.ellipse((px - 9, py - 9, px + 9, py + 9), outline="#181818", width=5)
                draw.ellipse((px - 8, py - 8, px + 8, py + 8), outline="#ffcd44", width=3)
                resized_images[camera] = np.asarray(marked)
            data["nozzle_tip_pixels"] = pixels
        data["image"] = resized_images
        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class PrepareJointPositionHistory(DataTransformFn):
    """Normalize measured positions using checkpoint state quantiles, then pad 14 to 32."""

    settings: JointPositionHistoryConfig
    norm_stats: dict
    adapt_to_pi: bool

    def __call__(self, data):
        """Training and serving both consume the same raw, timestamp-selected positions."""
        values = np.asarray(data.get("joint_position_history"), dtype=np.float32)
        if values.shape != (self.settings.num_samples, 14) or not np.isfinite(values).all():
            raise ValueError("Missing or invalid joint position history")
        values = _decode_state(values, adapt_to_pi=self.adapt_to_pi)
        stats = self.norm_stats["state"]
        if stats.q01 is None or stats.q99 is None:
            raise ValueError("FAST position history requires checkpoint state quantiles")
        values = (values - stats.q01[..., :14]) / (stats.q99[..., :14] - stats.q01[..., :14] + 1e-6) * 2 - 1
        values = pad_to_dim(values, self.settings.model_dim)
        return {**data, "joint_position_history": values.astype(np.float32)}


@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False
    joint_position_history: JointPositionHistoryConfig | None = None
    long_memory: LongMemoryConfig | None = None
    insert_action_quality_prompt: bool = False
    colored_tube_task_prompts: bool = False
    global_task_only: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        data.pop("subtask", None)  # Ignore historical good/bad action annotations.
        metadata = {key: data.pop(key) for key in ("operator", "rating", "rating_is_valid", "camera_low_position") if key in data}
        if "nozzle_tip_pixels" in data:
            metadata["nozzle_tip_pixels"] = data.pop("nozzle_tip_pixels")
        memory = data.pop("long_memory", None)
        action_quality = data.pop("insert_action_quality", None)
        if self.global_task_only:
            # The quality cue distinguishes negative demonstrations. Other text is the global Task.
            metadata = {"camera_low_position": ""}
            if self.insert_action_quality_prompt and action_quality is not None:
                metadata["insert_action_quality"] = action_quality
            prompt = prompt.strip().removeprefix("Task:").strip().rstrip(";.").rstrip() + "."
        elif self.long_memory is not None:
            if memory is None:
                raise ValueError("This checkpoint requires explicit long_memory, including an empty memory at reset")
            from openpi.shared.completed_step_memory import INSERT_AND_RINSE, validate_rinse_memory
            parsed_memory = decode_memory(str(memory), max_chars=self.long_memory.max_memory_chars)
            validate_rinse_memory(parsed_memory.current_task, parsed_memory.memory)
            tube_color = None
            if self.colored_tube_task_prompts:
                tube_color = re.search(r"\b(pink|blue) tube\b", prompt, re.IGNORECASE)
                if tube_color:
                    metadata["tube_description"] = tube_color.group(0).capitalize()
                elif "fixed rinse nozzle" in prompt.lower():
                    metadata["tube_description"] = "Fixed rinse nozzle"
                else:
                    metadata["tube_description"] = "Rinse nozzle"
            if tube_color:
                from openpi.shared.completed_step_memory import (
                    COMPLETED_FACTS, DISCARD_BOTTLE_PUT_DOWN_TUBE, HOME_RESET,
                    PICK_UP_BOTTLE_AND_TUBE, WITHDRAW_BOTTLE,
                )
                from openpi.shared.long_memory import encode_memory

                tube = tube_color.group(0).lower()
                stage = {
                    INSERT_AND_RINSE: f"Align the bottle opening with the {tube} tip and insert the tube into the bottle.",
                    WITHDRAW_BOTTLE: f"Withdraw the bottle until its opening clears the {tube}.",
                    PICK_UP_BOTTLE_AND_TUBE: PICK_UP_BOTTLE_AND_TUBE.replace("the tube", f"the {tube}"),
                    DISCARD_BOTTLE_PUT_DOWN_TUBE: DISCARD_BOTTLE_PUT_DOWN_TUBE.replace("the tube", f"the {tube}"),
                }.get(parsed_memory.current_task, parsed_memory.current_task)
                if parsed_memory.current_task == HOME_RESET and "back on the table" in prompt.lower():
                    stage = "Return both arms to the initial pose."
                completed = parsed_memory.memory.replace(
                    COMPLETED_FACTS["rinse"], f"I inserted the {tube} into the bottle."
                ).replace(
                    COMPLETED_FACTS["withdraw"], f"I withdrew the bottle from the {tube}."
                )
                for key in ("pickup_bottle_and_tube", "discard_bottle_put_down_tube"):
                    fact = COMPLETED_FACTS[key]
                    completed = completed.replace(fact, fact.replace("the tube", f"the {tube}"))
                memory = encode_memory(dataclasses.replace(parsed_memory, current_task=stage, memory=completed))
                metadata.pop("nozzle_tip_pixels", None)
            metadata["long_memory"] = str(memory)
            if (self.insert_action_quality_prompt and action_quality is not None
                    and parsed_memory.current_task in ("", INSERT_AND_RINSE)):
                # Explicit quality survives current-task dropout for Insert.
                metadata["insert_action_quality"] = action_quality
        history = data.pop("joint_position_history", None)
        if self.joint_position_history is not None:
            if history is None:
                raise ValueError("Checkpoint requires joint position history")
            metadata.update(joint_position_history=history, joint_history_settings=self.joint_position_history)
        tokens, token_masks = self.tokenizer.tokenize(prompt, state, **metadata)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    def __call__(self, data: DataDict) -> DataDict:
        if "task" not in data:
            raise ValueError('Cannot extract prompt without "task"')

        data = dict(data)
        prompt = data.pop("task")
        data["prompt"] = prompt
        return data


@dataclasses.dataclass(frozen=True)
class PromptFromSubtaskInstruction(DataTransformFn):
    """Use the annotated stage instruction; never fall back to the global task."""

    def __call__(self, data: DataDict) -> DataDict:
        data = dict(data)
        instruction = data.pop("subtask_instruction", None)
        if isinstance(instruction, np.ndarray) and instruction.size == 1:
            instruction = instruction.item()
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A non-empty subtask_instruction is required for low-level training")
        data.pop("task", None)
        data["prompt"] = instruction.strip()
        return data


@dataclasses.dataclass(frozen=True)
class ValidateAlohaSample(DataTransformFn):
    """Fail early when a raw ALOHA sample is missing fields required by this pipeline."""

    image_keys: tuple[str, ...]
    require_action: bool
    require_task: bool = False
    require_subtask: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        flat = flatten_dict(data)
        missing: list[str] = []

        for image_key in self.image_keys:
            if not _has_any_key(data, flat, (f"observation.images.{image_key}", f"images.{image_key}")):
                missing.append(f"observation.images.{image_key}")
        if not _has_any_key(data, flat, ("observation.state", "state")):
            missing.append("observation.state")
        if self.require_action and not _has_any_key(data, flat, ("action", "actions")):
            missing.append("action")
        if self.require_task and "task" not in data and "task" not in flat:
            missing.append("task")
        if self.require_subtask and "subtask" not in data and "subtask" not in flat:
            missing.append("subtask")

        if missing:
            raise ValueError(f"Missing required ALOHA sample fields: {tuple(missing)}")
        return data


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data


@dataclasses.dataclass(frozen=True)
class AlohaInputs(DataTransformFn):
    """Converts raw ALOHA observations/actions to the model-facing dictionary."""

    adapt_to_pi: bool = True
    image_keys: tuple[str, ...] | None = None
    # Deprecated configuration field retained for old config compatibility.
    use_good_bad_action_prompt: bool = False
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        data.pop("subtask", None)
        data = _decode_aloha(data, adapt_to_pi=self.adapt_to_pi)

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        source_image_masks = data.get("image_masks", {})

        def _to_scalar_bool(value: object, default: bool = True) -> np.ndarray:
            arr = np.asarray(default if value is None else value, dtype=bool)
            return np.asarray(arr.reshape(-1)[0], dtype=bool)

        image_keys = self.image_keys or self.EXPECTED_CAMERAS
        images = {key: in_images[key] for key in image_keys if key in in_images}
        image_masks = {key: _to_scalar_bool(source_image_masks.get(key, True)) for key in images}

        inputs = {k: v for k, v in data.items() if k != "images"}
        inputs["image"] = images
        inputs["image_mask"] = image_masks
        inputs["state"] = data["state"]

        if "actions" in data:
            actions = np.asarray(data["actions"])
            inputs["actions"] = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
        if "actions_mask" in data:
            inputs["actions_mask"] = _to_scalar_bool(data["actions_mask"])

        return inputs


@dataclasses.dataclass(frozen=True)
class AlohaOutputs(DataTransformFn):
    """Converts model actions back to ALOHA robot action space."""

    adapt_to_pi: bool = True

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :14])
        return {
            "actions": _encode_actions(actions, adapt_to_pi=self.adapt_to_pi),
            "state": data["state"],
            "origin_actions": data["origin_actions"],
        }


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    assets_dir: str
    asset_id: str


@dataclasses.dataclass(frozen=True)
class AlohaTransformPipeline:
    """The single transform pipeline used by this ALOHA-real-only branch."""

    include_low: bool
    use_good_bad_action_prompt: bool
    image_resolution: tuple[int, int]
    max_token_len: int
    discrete_state_input: bool
    assets: AssetsConfig
    use_quantile_norm: bool = True
    video_memory_num_frames: int = 1
    video_memory_stride_seconds: float = 1.0
    high_camera_mosaic: HighCameraMosaicConfig | None = None
    joint_position_history: JointPositionHistoryConfig | None = None
    long_memory: LongMemoryConfig | None = None
    nozzle_conditioning: bool = False
    nozzle_dropout_probability: float = 0.2
    adapt_to_pi: bool = True
    use_delta_joint_actions: bool = True
    action_dim: int = ALOHA_MODEL_ACTION_DIM
    language_source: Literal["task", "subtask_instruction"] = "task"
    norm_stats: dict[str, NormStats] | None = dataclasses.field(init=False, repr=False, compare=False)
    norm_stats_error: FileNotFoundError | None = dataclasses.field(init=False, repr=False, compare=False)

    insert_action_quality_prompt: bool = False
    colored_tube_task_prompts: bool = False
    global_task_only: bool = False

    def __post_init__(self) -> None:
        if self.global_task_only and (
            self.language_source != "task" or self.nozzle_conditioning or self.colored_tube_task_prompts
            or self.joint_position_history is not None
        ):
            raise ValueError("Global Task conditioning cannot be combined with other task text or markers")
        if self.insert_action_quality_prompt and (self.long_memory is None or not self.discrete_state_input):
            raise ValueError("Insertion action quality requires long memory and a discrete-state prompt")
        if self.language_source not in ("task", "subtask_instruction"):
            raise ValueError(f"Unsupported language_source: {self.language_source}")
        if not 0 <= self.nozzle_dropout_probability <= 1:
            raise ValueError("Invalid nozzle dropout probability")
        if self.nozzle_conditioning and (
            self.long_memory is None or not self.include_low or self.image_resolution != (448, 448)
            or self.high_camera_mosaic is not None or self.video_memory_num_frames != 1
        ):
            raise ValueError("Stereo nozzle conditioning requires long memory and original high and low frames at 448×448")
        if self.joint_position_history is not None and self.max_token_len < self.joint_position_history.max_tokens + 128:
            raise ValueError("Prompt budget must reserve 128 text tokens beyond joint history budget")
        if self.high_camera_mosaic is not None:
            mosaic = self.high_camera_mosaic
            if self.video_memory_num_frames != mosaic.history_seconds + 1 or self.video_memory_stride_seconds != 1.0:
                raise ValueError("Mosaic output requires one composite per second plus current.")
            if self.image_resolution != (2 * mosaic.tile_size, 2 * mosaic.tile_size):
                raise ValueError("Mosaic resolution must equal a 2x2 tile grid.")
        try:
            norm_stats = self._load_norm_stats()
            norm_stats_error = None
        except FileNotFoundError as exc:
            norm_stats = None
            norm_stats_error = exc
        object.__setattr__(self, "norm_stats", norm_stats)
        object.__setattr__(self, "norm_stats_error", norm_stats_error)

    @property
    def raw_image_keys(self) -> tuple[str, ...]:
        keys = ["cam_high"]
        if self.include_low:
            keys.append("cam_low")
        keys.extend(["cam_left_wrist", "cam_right_wrist"])
        return tuple(keys)

    def _image_structure(self, prefix: str) -> dict[str, str]:
        return {key: f"{prefix}.{key}" for key in self.raw_image_keys}

    def _load_norm_stats(self) -> dict[str, NormStats]:
        data_assets_dir = f"{self.assets.assets_dir.rstrip('/')}/{self.assets.asset_id}"
        try:
            norm_stats = _normalize_lib.load(_download.maybe_download(data_assets_dir))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Normalization stats not found at {data_assets_dir}. "
                "Run scripts/compute_norm_stats.py for this config before training or inference."
            ) from exc
        logging.info("Loaded norm stats from %s", data_assets_dir)
        return norm_stats

    def _require_norm_stats(self) -> dict[str, NormStats]:
        if self.norm_stats is None:
            if self.norm_stats_error is not None:
                raise self.norm_stats_error
            raise FileNotFoundError("Normalization stats were not loaded.")
        return self.norm_stats

    def training_repack_transform(self, *, include_actions: bool = True, include_language: bool = True) -> RepackTransform:
        structure = {
            "images": self._image_structure("observation.images"),
            "state": "observation.state",
            "task": "task",
        }
        if include_actions:
            structure["actions"] = "action"
        if include_language and self.language_source == "subtask_instruction":
            structure["subtask_instruction"] = "subtask_instruction"
        optional_keys = ("operator", "rating", "rating_is_valid", "camera_low_position", "joint_position_history", "long_memory")
        if self.nozzle_conditioning:
            optional_keys += ("nozzle_tips",)
        if self.insert_action_quality_prompt:
            optional_keys += ("insert_action_quality",)
        return RepackTransform(structure, optional_keys=optional_keys)

    def _model_input_transforms(self, *, training: bool = False) -> list[DataTransformFn]:
        transforms: list[DataTransformFn] = [
            AlohaInputs(
                adapt_to_pi=self.adapt_to_pi,
                image_keys=self.raw_image_keys,
                use_good_bad_action_prompt=self.use_good_bad_action_prompt,
            ),
        ]
        if self.use_delta_joint_actions:
            transforms.append(DeltaActions(ALOHA_DELTA_ACTION_MASK))
        if self.joint_position_history is not None:
            transforms.append(PrepareJointPositionHistory(self.joint_position_history, self._require_norm_stats(), self.adapt_to_pi))
        transforms.extend(
            [
                Normalize(self._require_norm_stats(), use_quantiles=self.use_quantile_norm),
                ResizeImages(
                    *self.image_resolution,
                    nozzle_conditioning=self.nozzle_conditioning,
                    nozzle_dropout_probability=self.nozzle_dropout_probability if training else 0.0,
                ),
                TokenizePrompt(
                    _tokenizer.PaligemmaTokenizer(self.max_token_len),
                    discrete_state_input=self.discrete_state_input,
                    joint_position_history=self.joint_position_history,
                    long_memory=self.long_memory,
                    insert_action_quality_prompt=self.insert_action_quality_prompt,
                    colored_tube_task_prompts=self.colored_tube_task_prompts,
                    global_task_only=self.global_task_only,
                ),
                PadStatesAndActions(self.action_dim),
            ]
        )
        return transforms

    def _validate_input_transform(self, *, require_action: bool, require_task: bool) -> ValidateAlohaSample:
        return ValidateAlohaSample(
            image_keys=self.raw_image_keys,
            require_action=require_action,
            require_task=require_task,
            require_subtask=False,
        )

    def training_input_transforms(self) -> list[DataTransformFn]:
        return [
            self._validate_input_transform(
                require_action=True,
                require_task=True,
            ),
            self.training_repack_transform(include_actions=True),
            PromptFromSubtaskInstruction() if self.language_source == "subtask_instruction" else PromptFromLeRobotTask(),
            *self._model_input_transforms(training=True),
        ]

    def stats_input_transforms(self) -> list[DataTransformFn]:
        return [
            self._validate_input_transform(
                require_action=True,
                require_task=True,
            ),
            *self.raw_state_action_transforms(),
        ]

    def raw_state_action_transforms(self) -> list[DataTransformFn]:
        transforms: list[DataTransformFn] = [
            self.training_repack_transform(include_actions=True, include_language=False),
            AlohaInputs(
                adapt_to_pi=self.adapt_to_pi,
                image_keys=self.raw_image_keys,
                use_good_bad_action_prompt=self.use_good_bad_action_prompt,
            )
        ]
        if self.use_delta_joint_actions:
            transforms.append(DeltaActions(ALOHA_DELTA_ACTION_MASK))
        return transforms

    def policy_input_transforms(self) -> list[DataTransformFn]:
        return [
            self._validate_input_transform(
                require_action=False,
                require_task=True,
            ),
            FilterImages(self.raw_image_keys),
            PromptFromLeRobotTask(),
            *self._model_input_transforms(),
        ]

    def policy_output_transforms(self) -> list[DataTransformFn]:
        transforms: list[DataTransformFn] = [
            Unnormalize(self._require_norm_stats(), use_quantiles=self.use_quantile_norm),
        ]
        if self.use_delta_joint_actions:
            transforms.append(AbsoluteActions(ALOHA_DELTA_ACTION_MASK))
        transforms.append(AlohaOutputs(adapt_to_pi=self.adapt_to_pi))
        return transforms

    @staticmethod
    def preprocess_observation(
        rng: at.KeyArrayLike | None,
        observation,
        *,
        train: bool = False,
        image_keys: Sequence[str] | None = None,
        image_resolution: tuple[int, int] = (224, 224),
        nozzle_conditioning: bool = False,
    ):
        """Preprocess images and masks before model execution."""

        if image_keys is None:
            image_keys = tuple(observation.images.keys())

        if not set(image_keys).issubset(observation.images):
            raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

        batch_shape = observation.state.shape[:-1]

        out_images = {}
        for key in image_keys:
            image = observation.images[key]
            had_time_dim = image.ndim == 5
            if had_time_dim:
                batch_size, time_size, height, width, channels = image.shape
                flat_image = image.reshape(batch_size * time_size, height, width, channels)
            else:
                flat_image = image

            if flat_image.shape[1:3] != image_resolution:
                logging.getLogger("openpi").info("Resizing image %s from %s to %s", key, flat_image.shape[1:3], image_resolution)
                flat_image = resize_with_pad(flat_image, *image_resolution)

            if train:
                flat_image = flat_image / 2.0 + 0.5

                image_transforms = []
                # A crop or rotation would move the point after its coordinates were tokenized.
                if "wrist" not in key and not (nozzle_conditioning and key in ("cam_high", "cam_low")):
                    height, width = flat_image.shape[1:3]
                    image_transforms += [
                        augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                        augmax.Resize(width, height),
                        augmax.Rotate((-5, 5)),
                    ]
                image_transforms += [
                    augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
                ]
                sub_rngs = jax.random.split(rng, flat_image.shape[0])
                flat_image = jax.vmap(augmax.Chain(*image_transforms))(sub_rngs, flat_image)
                flat_image = flat_image * 2.0 - 1.0

            if had_time_dim:
                image = flat_image.reshape(batch_size, time_size, *image_resolution, channels)
            else:
                image = flat_image

            out_images[key] = image

        out_masks = {}
        for key in out_images:
            if key not in observation.image_masks:
                out_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
            else:
                out_masks[key] = jnp.asarray(observation.image_masks[key])

        return observation.__class__(
            images=out_images,
            image_masks=out_masks,
            state=observation.state,
            tokenized_prompt=observation.tokenized_prompt,
            tokenized_prompt_mask=observation.tokenized_prompt_mask,
            token_ar_mask=observation.token_ar_mask,
            token_loss_mask=observation.token_loss_mask,
        )


def make_aloha_example() -> dict:
    """Creates a random input example for the ALOHA policy."""
    return {
        "state": np.ones((14,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_low": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "task": "do something",
        "subtask": "do something",
    }


def _has_any_key(data: Mapping, flat: Mapping, keys: Sequence[str]) -> bool:
    for key in keys:
        if key in data or key in flat:
            return True
        parts = key.split(".")
        value = data
        for part in parts:
            if not isinstance(value, Mapping) or part not in value:
                break
            value = value[part]
        else:
            return True
    return False


def _lookup_repack_key(flat: Mapping, key: str):
    if key in flat:
        return flat[key]
    raise KeyError(f"Missing repack source key {key!r}. Available keys include: {tuple(sorted(flat))[:20]}")


def _joint_flip_mask() -> np.ndarray:
    return np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1])


def _normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def _gripper_to_angular(value):
    value = _unnormalize(value, min_val=0.01844, max_val=0.05800)

    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return np.arcsin(np.clip(value, -1.0, 1.0))

    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)
    return _normalize(value, min_val=0.5476, max_val=1.6296)


def _gripper_from_angular(value):
    value = value + 0.5476
    return _normalize(value, min_val=-0.6213, max_val=1.4910)


def _gripper_from_angular_inv(value):
    value = _unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return value - 0.5476


def _decode_aloha(data: dict, *, adapt_to_pi: bool = False) -> dict:
    state = np.asarray(data["state"])
    state = _decode_state(state, adapt_to_pi=adapt_to_pi)

    def convert_image(img):
        img = np.asarray(img)
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        if img.ndim == 4 and img.shape[-1] in (1, 3, 4):
            return img
        if img.ndim == 4 and img.shape[1] in (1, 3, 4):
            return einops.rearrange(img, "t c h w -> t h w c")
        if img.ndim == 3 and img.shape[-1] in (1, 3, 4):
            return img
        if img.ndim == 3 and img.shape[0] in (1, 3, 4):
            return einops.rearrange(img, "c h w -> h w c")
        return img

    data["images"] = {name: convert_image(img) for name, img in data["images"].items()}
    data["state"] = state
    return data


def _decode_state(state: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        state = _joint_flip_mask() * state
    return state


def _encode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        actions = _joint_flip_mask() * actions
    return actions


def _encode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        actions = _joint_flip_mask() * actions
    return actions


def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '.' as the separator."""
    return traverse_util.flatten_dict(tree, sep=".")


def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '.' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep=".")


def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
