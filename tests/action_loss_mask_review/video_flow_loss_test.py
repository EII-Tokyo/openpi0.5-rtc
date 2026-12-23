from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from openpi.data.future_video import MOSAIC_480
from openpi.models.model import Observation
from openpi.models.pi0 import Pi0


class TinyVideoPolicy:
    use_mrope = False
    action_horizon = 50
    training_time_rtc = False
    video_flow_cameras = ("fixture",)
    video_flow_layout = MOSAIC_480
    video_flow_weight = 0.1
    video_flow_beta_alpha = 5.0
    video_views = 1
    video_latent_shape = (2, 1, 1, 4)
    compute_loss_components = Pi0.compute_loss_components
    compute_loss_with_metrics = Pi0.compute_loss_with_metrics
    embed_future_video = Pi0.embed_future_video

    def __init__(self):
        self.PaliGemma = SimpleNamespace(llm=self.llm)

    def llm(self, tokens, *, mask, positions, adarms_cond):
        np.testing.assert_array_equal(mask[0, :51, 51:], False)
        assert bool(mask[0, 51, 50]) == getattr(self, "first_latent_valid", True)
        assert adarms_cond[1].shape == (1, 52, 4)
        return (None, jnp.zeros_like(tokens[1])), None

    def embed_prefix(self, observation):
        return jnp.zeros((1, 1, 4)), jnp.ones((1, 1), bool), jnp.zeros((1,), bool)

    def embed_suffix(self, observation, actions, timestep):
        return actions, jnp.ones((1, 50), bool), jnp.ones((50,), bool), jnp.zeros((1, 4))

    def embed_flow_time(self, time):
        return jnp.broadcast_to(time[:, None], (1, 4))

    def video_camera_embedding(self, index):
        return jnp.zeros((1, 4))

    def video_in_proj(self, value):
        return value

    def video_out_proj(self, value):
        return value

    def action_out_proj(self, value):
        return value


def test_video_loss_weights_valid_tokens_and_preserves_masked_action_loss():
    model = TinyVideoPolicy()
    actions = jnp.zeros((1, 50, 4))
    observation = Observation(
        images={}, image_masks={}, state=jnp.zeros((1, 4)),
        action_loss_mask=jnp.zeros((1, 50), bool),
        future_video_latents=jnp.ones((1, 1, 2, 1, 1, 4), jnp.float16),
        future_video_mask=jnp.array([[[True, False]]]),
    )
    rng = jax.random.key(4)
    loss, metrics = model.compute_loss_with_metrics(rng, observation, actions, train=True)
    noise_rng, _ = jax.random.split(jax.random.fold_in(rng, 1))
    expected = jnp.mean((jax.random.normal(noise_rng, observation.future_video_latents.shape)[:, :, :1] - 1) ** 2)
    np.testing.assert_allclose(metrics["video_loss"], expected, rtol=1e-6)
    np.testing.assert_allclose(loss, 0.1 * expected, rtol=1e-6)
    np.testing.assert_array_equal(metrics["action_loss"], 0)


def test_split_video_and_action_each_average_their_valid_tokens():
    import dataclasses
    model = TinyVideoPolicy()
    actions = jnp.ones((1, 50, 4))
    obs = Observation(
        images={}, image_masks={}, state=jnp.zeros((1, 4)),
        action_loss_mask=jnp.ones((1, 50), bool),
        future_video_latents=jnp.ones((1, 1, 2, 1, 1, 4), jnp.float16),
        future_video_mask=jnp.array([[[True, True]]]),
    )
    rng = jax.random.key(23)

    def evaluate(inputs):
        model.first_latent_valid = bool(inputs.future_video_mask[0, 0, 0])
        return model.compute_loss_with_metrics(rng, inputs, actions, train=True)

    reference, metrics = evaluate(obs)
    for n in (1, 20, 49):
        valid = jnp.arange(50)[None, :] < n
        parts = [dataclasses.replace(obs, action_loss_mask=mask, future_video_mask=video_mask,
                                     split_window_scale=jnp.array([2.0]))
                 for mask, video_mask in ((valid, obs.future_video_mask), (~valid, jnp.zeros((1,1,2),bool)))]
        first, second = map(evaluate, parts)
        expected_actions = reference - model.video_flow_weight * metrics["video_loss"]
        for (res, info), selected, expected_video in (
            (first, valid, metrics["video_loss"]),
            (second, ~valid, 0.0),
        ):
            expected = expected_actions[selected].mean()
            np.testing.assert_allclose(info["action_loss"], 2 * expected, rtol=1e-6)
            np.testing.assert_allclose(info["video_loss"], 2 * expected_video, rtol=1e-6)
            np.testing.assert_allclose(res.mean(), 2 * (expected + 0.1 * expected_video), rtol=1e-6)
