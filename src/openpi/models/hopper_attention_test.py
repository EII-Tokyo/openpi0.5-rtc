"""Test opt-in training attention on CPU and, when explicitly requested, Hopper."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma
from openpi.models.pi0_config import Pi0Config


def test_invalid_attention_config():
    with pytest.raises(ValueError, match="split video"):
        Pi0Config(fa3_prefix_attention=True)
    with pytest.raises(ValueError, match="video flow"):
        Pi0Config(split_video_attention=True)
    with pytest.raises(ValueError, match="bucket"):
        Pi0Config(short_prompt_len=384, max_token_len=384)


def test_shared_parameters_and_gradients():
    if jax.default_backend() != "cpu" and os.environ.get("OPENPI_TEST_FA3") != "1":
        pytest.skip("Run on CPU or explicitly enable the Hopper extension test")
    config = gemma.Config(
        width=64, depth=1, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=256
    )
    dense = gemma.Attention(configs=[config, config])
    fast = gemma.Attention(
        configs=[config, config],
        training_suffix_sizes=(2, 4),
        fa3_prefix_attention=True,
    )
    key = jax.random.key(3)
    x = jax.random.normal(key, (2, 12, 64), dtype=jnp.bfloat16)
    xs = [x[:, :6], x[:, 6:]]
    positions = jnp.tile(jnp.arange(12), (2, 1))
    # Interior padding, two action queries, and a partially or fully masked video block.
    valid = (
        jnp.ones((2, 12), bool)
        .at[:, 4:6]
        .set(False)
        .at[0, 8:]
        .set(False)
        .at[1, 10:]
        .set(False)
    )
    blocks = jnp.repeat(jnp.arange(3), np.array([6, 2, 4]))
    visible = (
        valid[:, :, None] & valid[:, None, :] & (blocks[:, None] >= blocks[None, :])
    )
    args = (xs, positions, visible[:, None], None)
    params = dense.init(key, *args)

    def evaluate(layer):
        def objective(variables):
            outputs, _ = layer.apply(variables, *args)
            y = jnp.concatenate(outputs, axis=1).astype(jnp.float32)
            return jnp.sum(jnp.where(valid[:, :, None], y**2, 0))

        return jax.value_and_grad(objective)(params)

    expected, actual = evaluate(dense), evaluate(fast)
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        if jax.default_backend() == "cpu":
            np.testing.assert_array_equal(left, right)
        else:
            a, b = np.asarray(left, np.float32), np.asarray(right, np.float32)
            relative = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-6)
            assert relative < 0.03, relative
