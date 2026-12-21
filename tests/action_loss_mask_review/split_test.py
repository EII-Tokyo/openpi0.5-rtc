from types import SimpleNamespace
import numpy as np
import pytest

from openpi.data.mistake_windows import MistakeWindows
from openpi.data.parquet_schema import subtask_bounds


@pytest.mark.parametrize("padding", [True, False])
def test_every_offset_recurring_labels_and_episode_edges(padding):
    eps = ["A"*k+"B"*(102-k) for k in range(1, 102)] + ["AB"*50, "AAABCA", "A", "A"*19+"B"+"A"*80]
    labels = list("".join(eps))
    ids = np.repeat(np.arange(len(eps)), list(map(len, eps)))
    ends, _ = subtask_bounds(ids, labels)
    episodes = {}
    start = 0
    for i, ep in enumerate(eps):
        episodes[i] = {"dataset_from_index": start, "dataset_to_index": start + len(ep)}
        start += len(ep)
    class Repo(SimpleNamespace):
        def __len__(self):
            return len(labels)
    repo = Repo(mistake_only=True, mistakes=labels, episodes=episodes, mask_padding=padding,
                hf_dataset={"episode_index": ids}, stage_end=ends)
    windows = MistakeWindows(repo, 50)
    idx = start = 0
    for ep in eps:
        for k in range(len(ep)):
            raw = ep[k:k+50]
            expected = raw.ljust(50, " " if padding else raw[-1])
            coverage = np.zeros(50, int)
            for label in dict.fromkeys(raw):
                anchor, text, mask, latent = windows.masks(idx)
                assert (anchor, text) == (start+k, label)
                assert mask.tolist() == [v == text for v in expected]
                coverage += mask
                assert latent.tolist() == [ep[k+10:k+11] == text, ep[k+10:k+51] == text*41]
                idx += 1
            assert coverage.tolist() == [int(v != " ") for v in expected]
        start += len(ep)
    assert idx == len(windows)
