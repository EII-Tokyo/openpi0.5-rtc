import json
from types import SimpleNamespace

import numpy as np
import pytest

from openpi.data.future_video import LatentCache
from openpi.data.future_video import target_frames
from openpi.data.future_video import twist_cache_identity


@pytest.mark.parametrize(("anchor", "mask"), [(0, [True, True]), (1, [True, False]),
                                               (40, [True, False]), (41, [False, False])])
def test_future_frames_and_episode_end(anchor, mask):
    target = target_frames(anchor, 0, 51)
    np.testing.assert_array_equal(target.indices, np.minimum(anchor + np.arange(10, 51, 10), 50))
    np.testing.assert_array_equal(target.latent_valid, mask)


def test_twist_cache_checks_revision_and_masks_mistake_transitions(tmp_path):
    revision = "a" * 40
    repo_root = tmp_path / "dataset"
    repo_root.mkdir()
    (repo_root / ".platform-dataset.json").write_text(json.dumps({"repo": "user/twist", "revision": revision}))
    repo = SimpleNamespace(root=repo_root, repo_id="user/twist", fps=50,
                           episodes={4: {"dataset_from_index": 200, "dataset_to_index": 260}})
    with pytest.raises(ValueError, match="revision mismatch"):
        twist_cache_identity(repo, "b" * 40)
    identity = twist_cache_identity(repo, revision)
    dest = tmp_path / "user" / "twist" / revision
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps(identity))
    encoded = np.ones((60, 1, 2, 15, 20, 192), dtype=np.float16)
    np.save(dest / "4.npy", encoded)

    cache = LatentCache(tmp_path, identity)
    latents, mask = cache.sample(4, 200, target_stop=251)
    assert latents.shape == (1, 2, 15, 20, 192)
    np.testing.assert_array_equal(mask, [[True, True]])
    np.testing.assert_array_equal(cache.sample(4, 200, target_stop=250)[1], [[True, False]])
    np.testing.assert_array_equal(cache.sample(4, 200, target_stop=210)[1], [[False, False]])
    np.testing.assert_array_equal(cache.sample(4, 250)[1], [[False, False]])
