"""Shared-origin position IDs for four-view policies. No token compaction across modalities."""
import jax.numpy as jnp

from openpi.data.future_video import FRAME_OFFSETS


def grid(t, height, width):
    y, x = jnp.indices((height, width), dtype=jnp.int32)
    return jnp.stack((jnp.full_like(y, t), y, x), axis=-1).reshape(-1, 3)


def prefix(mask, text_length, n_views):
    # Each view has its own 16x16 grid. Named embeddings distinguish the views.
    batch, length = mask.shape
    image_len = n_views * 256
    if image_len + text_length != length:
        raise ValueError("mRoPE needs 256 tokens per camera after pooling")
    image = jnp.tile(grid(0, 16, 16), (n_views, 1))
    visible_text = mask[:, image_len:]
    p = jnp.where(visible_text, jnp.cumsum(visible_text, axis=1, dtype=jnp.int32) - 1, 0)
    return jnp.concatenate(
        (jnp.broadcast_to(image, (batch, image_len, 3)), jnp.repeat(p[..., None], 3, axis=-1)), axis=1
    )


def suffix(batch, horizon, video_shape=None, *, action_ttt=False):
    # The current action has index zero. Use 50 Hz observation offsets, never diffusion time.
    t = jnp.arange(horizon, dtype=jnp.int32)
    # Replicating the action offset preserves 1-D RoPE on every rotary pair.
    # The earlier mRoPE recipe uses time-only action coordinates.
    result = jnp.stack((t, t, t), axis=-1) if action_ttt else jnp.stack((t, t * 0, t * 0), axis=-1)
    if video_shape is not None:
        frames, height, width, _ = video_shape
        if frames != 2:
            raise ValueError("Expected two causal Wan latent slices")
        result = jnp.concatenate(
            (result, grid(FRAME_OFFSETS[0], height, width), grid(FRAME_OFFSETS[-1], height, width))
        )
    return jnp.broadcast_to(result, (batch, *result.shape))
