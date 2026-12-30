"""Short batches must never discard a token or modify action/video losses."""

import numpy as np
import pytest
import torch
from openpi.data.dataloaders import trim_prompt_padding


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize(
    "last_token,width", [(0, 224), (223, 224), (224, 384), (383, 384)]
)
def test_short_bucket(as_tensor, last_token, width):
    mask = np.zeros((2, 384), dtype=bool)
    mask[0, :170] = True
    mask[1, last_token] = True
    tokens = np.arange(mask.size).reshape(mask.shape)
    batch = {
        "tokenized_prompt": tokens,
        "tokenized_prompt_mask": mask,
        "token_ar_mask": mask,
        "token_loss_mask": mask,
        "action_loss_mask": np.ones((2, 50), dtype=bool),
        "future_video_mask": np.ones((2, 600), dtype=bool),
    }
    if as_tensor:
        batch = {name: torch.from_numpy(value) for name, value in batch.items()}
    out = trim_prompt_padding(batch, 224)
    for key in (
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "token_ar_mask",
        "token_loss_mask",
    ):
        assert batch[key].shape == (2, 384)
        np.testing.assert_array_equal(out[key], batch[key][:, :width])
    for key in ("action_loss_mask", "future_video_mask"):
        assert out[key] is batch[key]
    np.testing.assert_array_equal(
        out["tokenized_prompt"][out["tokenized_prompt_mask"]], tokens[mask]
    )


def test_prompt_shape_mismatch():
    batch = {
        "tokenized_prompt": np.zeros((2, 384)),
        "tokenized_prompt_mask": np.zeros((2, 224)),
    }
    with pytest.raises(ValueError, match="Invalid prompt"):
        trim_prompt_padding(batch, 224)
