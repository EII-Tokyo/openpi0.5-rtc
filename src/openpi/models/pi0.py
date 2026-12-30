import logging
import math

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.data.future_video import MOSAIC_720
from openpi.data.future_video import mosaic_feature_mask
from openpi.data.future_video import video_latent_shape
from openpi.data.future_video import video_target_views
from openpi.models import model as _model
from openpi.models import mrope
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, "..."], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "..."]:
    """Computes sine-cosine positional embedding vectors for scalar or tokenwise positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    scale = 1.0 / period * 2 * jnp.pi
    if pos.ndim == 1:
        sinusoid_input = jnp.einsum("i,j->ij", pos, scale, precision=jax.lax.Precision.HIGHEST)
    else:
        sinusoid_input = pos[..., None] * scale
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.image_resolution = config.image_resolution
        self.use_mrope = config.use_mrope
        self.mrope_action_ttt = config.mrope_action_ttt
        self.image_keys = config.image_keys
        self.image_tokens_per_image = config.image_tokens_per_image
        self.training_time_rtc = config.training_time_rtc
        self.rtc_max_delay = config.rtc_max_delay
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=True,
                cache_prefix_gate=config.cache_prefix_gate,
                fa3_prefix_attention=config.fa3_prefix_attention,
                training_suffix_sizes=(
                    (config.action_horizon, math.prod(video_latent_shape(config.video_flow_layout)[:-1])
                     * video_target_views(config.video_flow_cameras, config.video_flow_layout))
                    if config.split_video_attention else None
                ),
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                cudnn_spatial_attention=config.cudnn_spatial_attention,
                pool_type="none",
                image_tokens_per_image=config.image_tokens_per_image,
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        self.video_flow_cameras = config.video_flow_cameras
        self.video_flow_weight = config.video_flow_weight
        self.video_flow_layout = config.video_flow_layout
        self.video_flow_beta_alpha = config.video_flow_beta_alpha
        if self.video_flow_cameras:
            self.video_latent_shape = video_latent_shape(self.video_flow_layout)
            self.video_views = video_target_views(self.video_flow_cameras, self.video_flow_layout)
            width = action_expert_config.width
            self.video_in_proj = nnx.Linear(self.video_latent_shape[-1], width, rngs=rngs)
            self.video_out_proj = nnx.Linear(width, self.video_latent_shape[-1], rngs=rngs)
            self.video_camera_embedding = nnx.Embed(self.video_views, width, rngs=rngs)

        if self.use_mrope:
            self.view_embedding = nnx.Param(jnp.zeros((len(self.image_keys), paligemma_config.width), jnp.float32))

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _with_view(self, tokens, name):
        if not self.use_mrope:
            return tokens
        return tokens + self.view_embedding.value[self.image_keys.index(name)].astype(tokens.dtype)

    def _prefix_positions(self, obs, mask):
        if not self.use_mrope:
            return jnp.cumsum(mask, axis=1) - 1
        length = 0 if obs.tokenized_prompt is None else obs.tokenized_prompt.shape[1]
        return mrope.prefix(mask, length, len(obs.images))

    def _mrope_suffix(self, batch, horizon, video_shape=None):
        return mrope.suffix(batch, horizon, video_shape, action_ttt=self.mrope_action_ttt)

    def _action_positions(self, prefix_mask, suffix_mask):
        if not self.use_mrope:
            return jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        return self._mrope_suffix(*suffix_mask.shape)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        image_token_shapes = {}
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            image_token_shapes[name] = {
                "image_shape": tuple(obs.images[name].shape),
                "token_shape": tuple(image_tokens.shape),
            }

            tokens.append(self._with_view(image_tokens, name))
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]
        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        # Static shapes are logged during JAX tracing, not on every inference.
        logger.info(
            "PREFIX_TOKEN_PROBE cameras=%s text_shape=%s prefix_shape=%s",
            image_token_shapes,
            None if obs.tokenized_prompt is None else tuple(obs.tokenized_prompt.shape),
            tuple(tokens.shape),
        )
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, "..."]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "..."] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = self.embed_flow_time(timestep)
        action_expert_tokens = action_tokens
        adarms_cond = time_emb
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def embed_flow_time(self, time):
        emb = posemb_sincos(time, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        return nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(emb))))

    def embed_future_video(self, observation, rng):
        latents = observation.future_video_latents
        valid = observation.future_video_mask
        if latents is None or valid is None:
            raise ValueError("Video flow training requires cached latents and a validity mask")
        if latents.shape[1:] != (self.video_views, *self.video_latent_shape) or valid.shape != latents.shape[:3]:
            raise ValueError("Video flow targets do not match the configured camera and latent shapes")
        latents = jax.lax.stop_gradient(latents.astype(jnp.float32))
        latents = jnp.where(valid[..., None, None, None], latents, 0)
        noise_rng, time_rng = jax.random.split(rng)
        noise = jax.random.normal(noise_rng, latents.shape)
        # Independent, high-noise-biased sampling keeps video denoising reliant on the action context.
        batch, views, frames, height, width, channels = latents.shape
        time = jax.random.beta(time_rng, self.video_flow_beta_alpha, 1.0, (batch,)) * 0.999 + 0.001
        expanded_time = time[:, None, None, None, None, None]
        noisy = expanded_time * noise + (1 - expanded_time) * latents
        feature_mask = None
        if self.video_flow_layout == MOSAIC_720:
            valid_features = jnp.asarray(mosaic_feature_mask())
            noisy = jnp.where(valid_features, noisy, 0)
            feature_mask = jnp.broadcast_to(valid_features, (views, frames, height, width, channels)).reshape(
                -1, channels
            )
        camera_emb = self.video_camera_embedding(jnp.arange(views))[None, :, None, None, None, :]
        tokens = self.video_in_proj(noisy) + camera_emb
        token_count = views * frames * height * width
        mask = jnp.broadcast_to(valid[..., None, None], (batch, views, frames, height, width))
        return (
            tokens.reshape(batch, token_count, -1),
            mask.reshape(batch, token_count),
            self.embed_flow_time(time),
            (noise - latents).reshape(batch, token_count, channels),
            feature_mask,
        )

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        loss, _ = self.compute_loss_with_metrics(rng, observation, actions, train=train)
        return loss

    def compute_loss_with_metrics(self, rng, observation, actions, *, train=False):
        action_loss, video_loss = self.compute_loss_components(rng, observation, actions, train=train)
        if video_loss is None:
            return action_loss, {}
        return action_loss + self.video_flow_weight * video_loss[:, None], {
            "action_loss": jnp.mean(action_loss),
            "video_loss": jnp.mean(video_loss),
        }

    def compute_loss_components(self, rng, observation, actions, *, train=False):
        batch_shape = actions.shape[:-2]
        _, noise_rng, time_rng = jax.random.split(rng, 3)
        delay_rng = jax.random.fold_in(rng, 0)

        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        u_t = noise - actions

        if self.training_time_rtc and train:
            max_delay = jnp.minimum(self.rtc_max_delay, self.action_horizon - 1)
            delay = jax.random.randint(delay_rng, batch_shape, minval=0, maxval=max_delay + 1)
            rtc_prefix_mask = jnp.arange(self.action_horizon) < delay[..., None]
            token_time = jnp.broadcast_to(time[..., None], actions.shape[:-1])
            # This repo uses t=1 as noise and t=0 as clean action. Setting prefix time to 0
            # makes the prefix exactly clean without a second explicit replacement.
            token_time = jnp.where(rtc_prefix_mask, 0.0, token_time)
            x_t = token_time[..., None] * noise + (1 - token_time[..., None]) * actions
            timestep = token_time
        else:
            rtc_prefix_mask = None
            time_expanded = time[..., None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            timestep = time

        if observation.split_window_scale is not None:
            if rtc_prefix_mask is not None or observation.action_loss_mask is None:
                raise ValueError("Split Mistake supervision requires a mask and no RTC prefix")
            # Prevent bidirectional attention from seeing other labels' clean targets.
            x_t = jnp.where(observation.action_loss_mask[..., None], x_t, noise)

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, timestep)
        action_count = suffix_tokens.shape[1]
        video_mask = video_velocity = feature_mask = None
        if self.video_flow_cameras and train:
            video_tokens, video_mask, video_cond, video_velocity, feature_mask = self.embed_future_video(
                observation, jax.random.fold_in(rng, 1)
            )
            suffix_tokens = jnp.concatenate([suffix_tokens, video_tokens], axis=1)
            suffix_mask = jnp.concatenate([suffix_mask, video_mask], axis=1)
            # Appending a new block allows video -> action attention, but blocks action -> video.
            suffix_ar_mask = jnp.pad(suffix_ar_mask, (0, video_tokens.shape[1])).at[action_count].set(True)
            if adarms_cond.ndim == 2:
                adarms_cond = jnp.broadcast_to(adarms_cond[:, None, :], suffix_tokens[:, :action_count].shape)
            video_cond = jnp.broadcast_to(video_cond[:, None, :], video_tokens.shape)
            adarms_cond = jnp.concatenate([adarms_cond, video_cond], axis=1)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        if self.use_mrope:
            # Split windows mask losses, never renumber actions or move the video timeline.
            shape = self.video_latent_shape if video_velocity is not None else None
            positions = jnp.concatenate(
                (self._prefix_positions(observation, prefix_mask), self._mrope_suffix(input_mask.shape[0], action_count, shape)),
                axis=1,
            )
        else:
            positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, action_count - self.action_horizon : action_count])

        video_loss = None
        if video_velocity is not None:
            pred = self.video_out_proj(suffix_out[:, action_count:]).astype(jnp.float32)
            error = jnp.square(pred - video_velocity)
            if feature_mask is None:
                per_token = jnp.mean(error, axis=-1)
                video_loss = jnp.sum(jnp.where(video_mask, per_token, 0), axis=-1)
                video_loss /= jnp.maximum(jnp.sum(video_mask, axis=-1), 1)
            else:
                valid_values = video_mask[..., None] & feature_mask
                video_loss = jnp.sum(jnp.where(valid_values, error, 0), axis=(-2, -1))
                video_loss /= jnp.maximum(jnp.sum(valid_values, axis=(-2, -1)), 1)

        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        valid = observation.action_loss_mask
        if valid is not None and valid.shape != loss.shape:
            raise ValueError("Action loss mask must match the action horizon")
        if rtc_prefix_mask is not None:
            valid = ~rtc_prefix_mask if valid is None else valid & ~rtc_prefix_mask
        if valid is not None:
            # The trainer means over the full [batch, horizon] tensor. Compensate
            # per sample so that this mean divides by its number of valid tokens.
            # Keep excluded positions zero and a fully masked row gradient-free.
            count = jnp.sum(valid, axis=-1, keepdims=True)
            loss = jnp.where(valid, loss, 0.0) * (loss.shape[-1] / jnp.maximum(count, 1))
        if observation.split_window_scale is not None:
            # Same dataset-wide multiplier for both heads, independent of mask length.
            loss *= observation.split_window_scale[..., None]
            if video_loss is not None:
                video_loss *= observation.split_window_scale
        return loss, video_loss

    @override
    def sample_action_chunk(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        denoising_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        layer_mask: at.Bool[at.Array, "l e"] | None = None,
    ) -> _model.Actions:
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / denoising_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = self._prefix_positions(observation, prefix_mask)
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=positions,
            layer_mask=layer_mask,
        )

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            positions = self._action_positions(prefix_mask, suffix_mask)

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
                layer_mask=layer_mask,
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    def compute_action_attention(
        self,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        timestep: float = 0.0,
    ) -> dict[str, at.Float[at.Array, "l b a ph pw"]]:
        """Return action-query attention over each camera's visual patch grid.

        This is a diagnostic clean-action probe. It reuses the generated action
        chunk as the action-expert input and captures the real transformer
        attention probabilities from every language/action layer. Query heads
        are averaged in ``gemma.Attention`` while layers and future action
        queries remain separate for visualization.
        """
        patch_size = 14
        patch_rows = self.image_resolution[0] // patch_size
        patch_cols = self.image_resolution[1] // patch_size
        if self.image_tokens_per_image is not None:
            patch_rows = patch_cols = int(self.image_tokens_per_image ** 0.5)
        tokens_per_image = patch_rows * patch_cols

        if any(image.ndim != 4 for image in observation.images.values()):
            raise ValueError("Attention capture currently requires one frame per camera.")

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = self._prefix_positions(observation, prefix_mask)
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=positions,
        )

        batch_size = observation.state.shape[0]
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation,
            actions,
            jnp.full((batch_size,), timestep, dtype=jnp.float32),
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        suffix_to_prefix_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([suffix_to_prefix_mask, suffix_attn_mask], axis=-1)
        suffix_positions = self._action_positions(prefix_mask, suffix_mask)
        (_, suffix_out), _, layer_attention = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
            capture_attention=True,
        )
        assert suffix_out is not None

        camera_maps = {}
        token_start = 0
        for camera_name in observation.images:
            token_end = token_start + tokens_per_image
            camera_maps[camera_name] = layer_attention[..., token_start:token_end].reshape(
                layer_attention.shape[0],
                batch_size,
                suffix_tokens.shape[1],
                patch_rows,
                patch_cols,
            )
            token_start = token_end
        return camera_maps

    def compute_layer_features(
        self,
        observation: _model.Observation,
        noisy_actions: _model.Actions,
        *,
        timestep: float = 1.0,
        layer_mask: at.Bool[at.Array, "l e"] | None = None,
    ) -> dict[str, object]:
        """Capture per-layer residual-stream features for an offline probe.

        Expert 0 is the PaliGemma vision/language stream and expert 1 is the
        action stream. The method also returns every SigLIP block output.
        """
        image_tokens = []
        image_mask_parts = []
        prefix_ar_mask = []
        vision_hidden = {}
        for name, image in observation.images.items():
            tokens, intermediates = self.PaliGemma.img(image, train=False)
            encoder_intermediates = intermediates["encoder"]
            block_keys = sorted(key for key in encoder_intermediates if key.startswith("block"))
            vision_hidden[name] = jnp.stack(
                [encoder_intermediates[key]["+mlp"] for key in block_keys],
                axis=0,
            )
            image_tokens.append(self._with_view(tokens, name))
            image_mask_parts.append(
                einops.repeat(observation.image_masks[name], "b -> b s", s=tokens.shape[1])
            )
            prefix_ar_mask += [False] * tokens.shape[1]

        if observation.tokenized_prompt is not None:
            text_tokens = self.PaliGemma.llm(observation.tokenized_prompt, method="embed")
            image_tokens.append(text_tokens)
            image_mask_parts.append(observation.tokenized_prompt_mask)
            prefix_ar_mask += [False] * text_tokens.shape[1]

        prefix_tokens = jnp.concatenate(image_tokens, axis=1)
        prefix_mask = jnp.concatenate(image_mask_parts, axis=1)
        prefix_ar_mask = jnp.asarray(prefix_ar_mask)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = self._prefix_positions(observation, prefix_mask)
        (_, _), kv_cache, prefix_hidden = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=prefix_positions,
            layer_mask=layer_mask,
            capture_hidden=True,
        )

        batch_size = observation.state.shape[0]
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation,
            noisy_actions,
            jnp.full((batch_size,), timestep, dtype=jnp.float32),
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        suffix_to_prefix_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([suffix_to_prefix_mask, suffix_attn_mask], axis=-1)
        suffix_positions = self._action_positions(prefix_mask, suffix_mask)
        (_, suffix_out), _, suffix_hidden = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=suffix_positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
            layer_mask=layer_mask,
            capture_hidden=True,
        )
        assert suffix_out is not None
        return {
            "vision": vision_hidden,
            "vlm_input": prefix_tokens,
            "vlm_layers": prefix_hidden[0],
            "action_input": suffix_tokens,
            "action_layers": suffix_hidden[1],
            "velocity": self.action_out_proj(suffix_out[:, -self.action_horizon :]),
        }

    def sample_action_chunk_with_training_time_rtc(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        action_prefix: _model.Actions,
        handoff_delay_steps: int | at.Int[at.Array, ""],
        denoising_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        # Hard-prefix sampling used by training-time RTC. The prefix is already in model action space.
        dt = -1.0 / denoising_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        action_prefix = jnp.asarray(action_prefix)
        prefix_mask = (jnp.arange(self.action_horizon) < handoff_delay_steps)[None, :, None]

        def preserve_prefix(actions):
            return jnp.where(prefix_mask, action_prefix, actions)

        prefix_tokens, prefix_mask_tokens, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask_tokens, prefix_ar_mask)
        positions = self._prefix_positions(observation, prefix_mask_tokens)
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            token_time = jnp.broadcast_to(time, (batch_size, self.action_horizon))
            token_time = jnp.where(prefix_mask[..., 0], 0.0, token_time)
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, token_time)
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask_tokens, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            positions = self._action_positions(prefix_mask_tokens, suffix_mask)

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return preserve_prefix(x_t + dt * v_t), time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (preserve_prefix(noise), 1.0))
        return x_0

    def sample_action_chunk_with_inference_time_rtc(
        self,
        rng: at.KeyArrayLike,
        prev_action_chunk: _model.Actions,
        observation: _model.Observation,
        *,
        denoising_steps: int | at.Int[at.Array, ""] = 10,
        replan_start_step: int = 25,
        handoff_delay_steps: int = 10,
        guidance_scale: float = 8.0,
    ) -> _model.Actions:
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / denoising_steps
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        guidance_indices = jnp.arange(self.action_horizon) + replan_start_step
        guidance_mask = guidance_indices < self.action_horizon
        guidance_indices = jnp.minimum(guidance_indices, self.action_horizon - 1)
        prev_action_guidance = jnp.take(prev_action_chunk, guidance_indices, axis=1)
        prev_action_guidance = jnp.where(guidance_mask[None, :, None], prev_action_guidance, 0.0)

        def make_W(handoff_delay_steps: int, replan_start_step: int) -> jnp.ndarray:
            """Generate the inference-time RTC weighting matrix."""
            H = self.action_horizon
            i = jnp.arange(H)
            cond_1 = i < handoff_delay_steps
            cond_2 = (i >= handoff_delay_steps) & (i < H - replan_start_step)
            w1 = jnp.ones_like(i, dtype=float)
            c_i = (H - replan_start_step - i) / (H - replan_start_step - handoff_delay_steps + 1)
            w2 = jnp.exp(c_i) - 1
            w2 = c_i * w2 / (jnp.e - 1)
            w3 = jnp.zeros_like(i, dtype=float)
            W = jnp.where(cond_1, w1, jnp.where(cond_2, w2, w3))
            D = jnp.diag(W)
            return jnp.stack([D] * 1, axis=0)

        diag_W = make_W(handoff_delay_steps, replan_start_step)

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = self._prefix_positions(observation, prefix_mask)
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def func_a_1_prime(x_t, time):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            positions = self._action_positions(prefix_mask, suffix_mask)

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t - time * v_t, v_t

        def step(carry):
            x_t, time = carry
            (a_1_prime, v_t), f_vjp = jax.vjp(func_a_1_prime, x_t, time)
            e = prev_action_guidance - a_1_prime
            e = jnp.matmul(diag_W, e)
            grad_a_1_prime_x_t = f_vjp((e, jnp.zeros_like(v_t)))
            r_t = time * time / (time * time + (1 - time) * (1 - time))
            a_2_prime = x_t + dt * (
                v_t
                - jax.lax.min(guidance_scale, time / ((1 - time) * r_t * r_t + 1e-6)) * grad_a_1_prime_x_t[0]
            )
            return a_2_prime, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
