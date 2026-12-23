from types import SimpleNamespace

import numpy as np
import pytest

from openpi.data.mistake_windows import MistakeWindows
from openpi.data.parquet_schema import subtask_bounds
from openpi.recording_cuts import recording_cuts
from openpi.training.config import get_config


def test_new_recipe():
    cfg = get_config("eii_twist_cam4_448_pool256_85repo_mrope_split_video_flow_20k_20261223")
    old = get_config("eii_twist_cam4_448_pool256_73repo_mrope_split_video_flow_20k_20261223")
    assert cfg.data.repo_ids[:len(old.data.repo_ids)] == old.data.repo_ids
    assert len(set(cfg.data.repo_ids)) == 85 and len(cfg.data.repo_ids) == len(old.data.repo_ids) + 12
    assert cfg.model.use_mrope and cfg.model.video_flow_weight == 0.1 and not cfg.model.training_time_rtc
    assert cfg.data.split_mistake_windows and cfg.data.use_action_loss_mask and not cfg.resume
    assert not hasattr(cfg.data, 'recording_cuts')


class Repo(SimpleNamespace):
    def __len__(self):
        return len(self.mistakes)


def fixture():
    labels = list("A"*90 + "BA"*10 + "C"*160)
    ids = np.repeat([0, 1], [210, 60])
    episodes = {0: dict(dataset_from_index=0, dataset_to_index=210),
                1: dict(dataset_from_index=210, dataset_to_index=270)}
    return Repo(mistake_only=True, mistakes=labels, episodes=episodes, mask_padding=True,
                hf_dataset={"episode_index": ids}, stage_end=subtask_bounds(ids, labels)[0])


def test_all_windows_around_cuts():
    repo = fixture()
    repo.recording_cuts = recording_cuts({"recording_cuts": [85, 95, 173]}, repo.episodes)
    windows = MistakeWindows(repo, 50)
    i = 0
    for anchor in range(len(repo)):
        stop = next(c for c in [85, 95, 173, 210, 270] if c > anchor)
        seq = ''.join(repo.mistakes[anchor:stop])
        coverage = np.zeros(50, int)
        for prompt in dict.fromkeys(seq[:50]):
            row, label, action, video = windows.masks(i)
            assert (row, label) == (anchor, prompt)
            assert action.tolist() == [s == prompt for s in seq[:50].ljust(50)]
            assert video.tolist() == [seq[10:11] == prompt, seq[10:51] == prompt*41]
            coverage += action
            i += 1
        assert np.array_equal(coverage, np.arange(50) < stop - anchor)
    assert i == len(windows)


@pytest.mark.parametrize("cuts", [[0], [210], [270], [11, 11], [6, 4], [1.2], [True], None, "99"])
def test_invalid_cuts(cuts):
    with pytest.raises(ValueError):
        recording_cuts({"recording_cuts": cuts}, fixture().episodes)


def test_real_episode_padding_policy_is_separate():
    repo = fixture()
    repo.mask_padding = False
    assert recording_cuts({}, repo.episodes) == ()
    repo.recording_cuts = recording_cuts({"recording_cuts": [45]}, repo.episodes)
    w = MistakeWindows(repo, 50)
    assert w.masks(44)[2].sum() == 1
    assert w.stop(45) == 210
    assert w.masks(len(w)-1)[2].all()
