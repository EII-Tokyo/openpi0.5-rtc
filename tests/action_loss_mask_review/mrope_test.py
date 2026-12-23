"""Position, supervision and KV-cache checks for the 73-repo controlled experiment."""
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.data.future_video import MOSAIC_480
from openpi.data.future_video import video_latent_shape
from openpi.models import gemma
from openpi.models import mrope
from openpi.models.pi0 import Pi0
from openpi.models.pi0 import make_attn_mask
from openpi.training.config import get_config

NAME = "eii_twist_cam4_448_pool256_73repo_mrope_split_video_flow_20k_20261223"
BASELINE = "eii_twist_cam4_448_pool256_73repo_split_mistake_video_flow_20k_20261221"


def test_recipe_preserves_existing_run():
    new, old = get_config(NAME), get_config(BASELINE)
    assert new.model.use_mrope and not old.model.use_mrope
    assert new.weight_loader.initialize_view_embedding and new.weight_loader.initialize_video_flow
    assert new.exp_name != old.exp_name and new.checkpoint_base_dir != old.checkpoint_base_dir
    assert len(set(new.data.repo_ids)) == 73 and new.data.repo_ids == old.data.repo_ids
    assert new.data.split_mistake_windows and new.data.use_action_loss_mask
    assert new.data.future_video_cache == old.data.future_video_cache
    a, b = (json.loads(Path(run.data.future_video_revisions).read_text()) for run in (new, old))
    assert a == b and set(a) == set(new.data.repo_ids)
    assert new.model.image_resolution == (448, 448)
    assert new.model.image_tokens_per_image == 256
    assert new.model.video_flow_weight == 0.1
    assert new.batch_size * new.gradient_accumulation_steps == 256
    assert not new.resume and not new.model.training_time_rtc


def test_prefix_suffix_positions_and_camera_masks():
    mask = jnp.ones((2, 1408), bool).at[1, 1026:].set(False)
    prefix = mrope.prefix(mask, 384, 4)
    assert prefix.shape == (2, 1408, 3)
    for n in range(4):
        np.testing.assert_array_equal(prefix[0, n*256+47], [0, 2, 15])
        no_cam = mask.at[:, n*256:(n+1)*256].set(False)
        np.testing.assert_array_equal(mrope.prefix(no_cam, 384, 4), prefix)
    np.testing.assert_array_equal(prefix[0, [1024, 1407]], [[0]*3, [383]*3])
    np.testing.assert_array_equal(prefix[1, 1026:], 0)
    suf = mrope.suffix(2, 50, video_latent_shape(MOSAIC_480))
    assert suf.shape == (2, 650, 3)
    np.testing.assert_array_equal(suf[:, :50], mrope.suffix(2, 50))
    np.testing.assert_array_equal(suf[0, [0, 49, 50, 349, 350, 649]],
                                  [[0,0,0],[49,0,0],[10,0,0],[10,14,19],[50,0,0],[50,14,19]])
    np.testing.assert_array_equal(suf[:, 50:], mrope.suffix(2, 25, video_latent_shape(MOSAIC_480))[:, 25:])
    with pytest.raises(ValueError):
        mrope.prefix(mask, 383, 4)


def test_rotary_pairs_and_camera_gradient():
    x = jax.random.normal(jax.random.key(5), (1, 4, 2, 256))
    i = jnp.arange(4)[None]
    np.testing.assert_array_equal(gemma._apply_rope(x, positions=i),
                                  gemma._apply_rope(x, positions=jnp.repeat(i[..., None], 3, -1)))
    rotated = gemma._apply_rope(x, positions=jnp.array([[[1, 0, 0]]*4]))
    stable = np.tile(np.arange(128) % 3 != 0, 2)
    np.testing.assert_array_equal(rotated[..., stable], x[..., stable])
    assert not np.allclose(rotated[..., ~stable], x[..., ~stable])
    keys = get_config(NAME).model.image_keys

    def project(table):
        model = SimpleNamespace(use_mrope=True, image_keys=keys, view_embedding=SimpleNamespace(value=table))
        return Pi0._with_view(model, x, "cam_right_wrist").sum()

    grad = jax.grad(project)(jnp.zeros((4, 256)))
    np.testing.assert_array_equal(grad[:, 0], [0, 0, 0, 8])


@pytest.mark.parametrize("action_ttt", [False, True])
def test_gemma_joint_training_matches_cached_action_without_video(action_ttt):
    c = gemma.Config(width=32, depth=2, mlp_dim=48, num_heads=2, num_kv_heads=1, head_dim=16)
    llm = gemma.Module(configs=[c, c], embed_dtype="float32", adarms=True)
    rng = jax.random.key(9)
    prefix = jax.random.normal(rng, (1, 8, 32))
    # Select visual and textual positions. The last prompt slot is padding.
    p = mrope.prefix(jnp.ones((1, 260), bool).at[:, -1].set(False), 4, 1)[:, [0, 15, 16, 255, 256, 257, 258, 259]]
    suf = mrope.suffix(1, 5, (2, 1, 2, 4), action_ttt=action_ttt)
    tokens = jax.random.normal(jax.random.key(7), (1, 9, 32))
    pos = jnp.concatenate([p, suf], axis=1)
    full = make_attn_mask(jnp.ones((1, 17), bool).at[:, 7].set(False),
                          jnp.zeros(17, bool).at[8].set(True).at[13].set(True))
    assert not full[:, :13, 13:].any()
    cond = jnp.ones_like(tokens)
    args = ([prefix, tokens], pos, full, [None, cond])
    params = nn.Module.init(llm, rng, *args)
    (_, joint), _ = llm.apply(params, *args)
    _, cache = llm.apply(params, [prefix, None], p, full[:, :8, :8])
    (_, out), _ = llm.apply(params, [None, tokens[:, :5]], mrope.suffix(1, 5, action_ttt=action_ttt),
                            full[:, 8:13, :13], [None, cond[:, :5]], kv_cache=cache)
    np.testing.assert_allclose(out, joint[:, :5], rtol=2e-5, atol=2e-5)
    print("KV max absolute difference", float(jnp.max(jnp.abs(out - joint[:, :5]))))
    # Changing the future must not leak through any layer into the action expert.
    (_, changed), _ = llm.apply(params, [prefix, tokens.at[:, 5:].set(-100.)], pos, full, [None, cond])
    np.testing.assert_array_equal(changed[:, :5], joint[:, :5])


NAME85 = NAME.replace("73repo", "85repo")


def test_action_ttt_uses_all_rotary_pairs_and_keeps_video_grid():
    cfg = get_config(NAME85).model
    assert cfg.use_mrope and cfg.mrope_action_ttt and not get_config(NAME).model.mrope_action_ttt
    shape = video_latent_shape(MOSAIC_480)
    train = mrope.suffix(2, 50, shape, action_ttt=cfg.mrope_action_ttt)
    infer = mrope.suffix(2, 50, action_ttt=cfg.mrope_action_ttt)
    t = jnp.broadcast_to(jnp.arange(50), (2, 50))
    np.testing.assert_array_equal(infer, jnp.repeat(t[..., None], 3, axis=-1))
    np.testing.assert_array_equal(train[:, :50], infer)
    np.testing.assert_array_equal(train[:, 50:], mrope.suffix(2, 50, shape)[:, 50:])
    x = jax.random.normal(jax.random.key(77), (2, 50, 2, 256))
    np.testing.assert_array_equal(gemma._apply_rope(x, positions=infer), gemma._apply_rope(x, positions=t))


@pytest.mark.parametrize("name", [NAME, NAME85])
def test_full_policy_shapes(name):
    cfg = get_config(name).model

    def trace(rng):
        model = cfg.create(rng)
        obs = cfg.fake_obs()
        actions = cfg.fake_act()
        data = dataclasses.replace(obs, future_video_latents=jnp.ones((1, 1, 2, 15, 20, 192), jnp.float16),
                                   future_video_mask=jnp.array([[[True, False]]]),
                                   action_loss_mask=jnp.arange(50)[None] >= 20, split_window_scale=jnp.ones(1))
        loss, stats = model.compute_loss_with_metrics(rng, data, actions, train=True)
        sample = model.sample_action_chunk(rng, obs)
        hard = model.sample_action_chunk_with_training_time_rtc(rng, obs, action_prefix=actions, handoff_delay_steps=3)
        soft = model.sample_action_chunk_with_inference_time_rtc(rng, actions, obs)
        maps = model.compute_action_attention(obs, actions)
        return model.view_embedding.value, loss, stats, maps, sample, hard, soft

    table, loss, stats, maps, *chunks = jax.eval_shape(trace, jax.random.key(0))
    assert table.shape == (4, 2048) and loss.shape == (1, 50)
    assert stats["action_loss"].shape == stats["video_loss"].shape == ()
    assert len(maps) == 4 and all(x.shape[-2:] == (16, 16) for x in maps.values())
    assert all(x.shape == (1, 50, 32) for x in chunks)
