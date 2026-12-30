import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.data.future_video import FutureVideoLayout
from openpi.data.future_video import video_target_views
from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # PI05 puts state in the discrete language tokens and uses adaRMSNorm for the action expert.
    discrete_state_input: bool = None  # type: ignore
    image_resolution: tuple[int, int] = (224, 224)
    image_tokens_per_image: int | None = None
    image_keys: tuple[str, ...] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
    training_time_rtc: bool = False
    rtc_max_delay: int = 10
    video_flow_cameras: tuple[str, ...] = ()
    video_flow_weight: float = 0.1
    video_flow_layout: FutureVideoLayout = "wan21_separate"
    video_flow_beta_alpha: float = 2.0

    # Keep historical checkpoints on their original flat positions.
    use_mrope: bool = False
    mrope_action_ttt: bool = False
    # Training-only optimizations. Keep the original tokenizer capacity.
    short_prompt_len: int | None = None
    cudnn_spatial_attention: bool = False
    split_video_attention: bool = False
    cache_prefix_gate: bool = False
    fa3_prefix_attention: bool = False

    def __post_init__(self):
        if self.fa3_prefix_attention and not self.split_video_attention:
            raise ValueError("FA3 prefix attention requires split video attention")
        if self.split_video_attention and not self.video_flow_cameras:
            raise ValueError("Split video attention requires a video flow training suffix")
        if self.short_prompt_len is not None and not (0 < self.short_prompt_len < (self.max_token_len or 256)):
            raise ValueError("Short prompt bucket must fit inside the tokenizer capacity")
        if self.mrope_action_ttt and not self.use_mrope:
            raise ValueError("Three-axis action positions require mRoPE")
        if self.use_mrope:
            if len(set(self.image_keys)) != len(self.image_keys) or not self.image_keys:
                raise ValueError("mRoPE requires unique camera keys")
            if self.video_flow_cameras and self.video_flow_layout != "wan22_mosaic_480":
                raise ValueError("mRoPE future targets require a single Wan 640x480 mosaic")
            h, w = self.image_resolution
            if self.image_tokens_per_image is None:
                supported_grid = (h // 14, w // 14) == (16, 16)
            else:
                supported_grid = self.image_tokens_per_image == 256 and min(h, w) >= 224
            if not supported_grid:
                raise ValueError("mRoPE requires a 16x16 visual grid")
        if self.video_flow_cameras:
            if len(set(self.video_flow_cameras)) != len(self.video_flow_cameras) or not set(
                self.video_flow_cameras
            ).issubset(self.image_keys):
                raise ValueError("Video targets must be unique configured input cameras")
            video_target_views(self.video_flow_cameras, self.video_flow_layout)
            if self.video_flow_weight <= 0:
                raise ValueError("Video flow loss weight must be positive")
            if not self.video_flow_beta_alpha > 0:
                raise ValueError("Video flow beta alpha must be positive")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", True)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI05

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *self.image_resolution, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={key: image_spec for key in self.image_keys},
                image_masks={key: image_mask_spec for key in self.image_keys},
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
