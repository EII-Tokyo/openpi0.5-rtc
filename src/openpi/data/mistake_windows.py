"""Disjoint supervision of the same physical window under distinct Mistake prompts."""

import numpy as np

from openpi.recording_cuts import recording_stop

from openpi.data.future_video import FRAME_OFFSETS


class MistakeWindows:
    def __init__(self, repo, horizon):
        if not repo.mistake_only or horizon != 50:
            raise ValueError("Split supervision requires a Mistake-only 50-action window")
        self.repo = repo
        self.offsets = np.arange(horizon)
        _, self.codes = np.unique(np.asarray(repo.mistakes, dtype=object), return_inverse=True)
        # A row can see another label only within horizon-1 frames before a change.
        # Keep one representative per label, including non-contiguous A/B/A windows.
        extra = {}
        # A cut is the first retained row after an interruption (exclusive stop
        # of the preceding piece). Never create label variants across a cut.
        self.cuts = getattr(repo, "recording_cuts", ())
        spans = []
        used = 0
        for episode in repo.episodes.values():
            lo, hi = episode["dataset_from_index"], episode["dataset_to_index"]
            internal = [c for c in self.cuts if type(c) is int and lo < c < hi]
            used += len(internal)
            spans.extend(zip([lo, *internal], [*internal, hi], strict=True))
        if used != len(self.cuts):
            raise ValueError("Each recording cut must lie strictly inside an episode")
        for first, stop in spans:
            for cut in first + 1 + np.flatnonzero(np.diff(self.codes[first:stop])):
                for anchor in range(max(first, cut - horizon + 1), cut):
                    if self.codes[cut] != self.codes[anchor]:
                        extra.setdefault(anchor, {}).setdefault(self.codes[cut], cut)

        counts = np.ones(len(repo), dtype=np.int32)
        for anchor, labels in extra.items():
            counts[anchor] += len(labels)
        self.anchors = np.repeat(np.arange(len(repo), dtype=np.int32), counts)
        self.representatives = self.anchors.copy()
        ends = counts.cumsum()
        for anchor, labels in extra.items():
            self.representatives[ends[anchor] - len(labels):ends[anchor]] = list(labels.values())

    def __len__(self):
        return len(self.anchors)

    def stop(self, anchor):
        episode = self.repo.episodes[int(self.repo.hf_dataset["episode_index"][anchor])]
        end = episode["dataset_to_index"]
        return recording_stop(self.cuts, anchor, end)

    def masks(self, index):
        anchor = int(self.anchors[index])
        label = int(self.representatives[index])
        stop = self.stop(anchor)
        targets = anchor + self.offsets
        # Padding repeats both the last action and its label, never the next EP.
        action = self.codes[np.minimum(targets, stop - 1)] == self.codes[label]
        episode = self.repo.episodes[int(self.repo.hf_dataset["episode_index"][anchor])]
        if self.repo.mask_padding or stop < episode["dataset_to_index"]:
            action &= targets < stop

        # Wan causal latent 0 sees only +10. Latent 1 also sees +20..+50 and
        # must not bridge even a short A/B/A transition between sampled frames.
        first = anchor + FRAME_OFFSETS[0]
        last = anchor + FRAME_OFFSETS[-1]
        owns_first = first < stop and self.codes[first] == self.codes[label]
        owns_all = owns_first and last < stop and last < self.repo.stage_end[first]
        return anchor, self.repo.mistakes[label], action, np.array([owns_first, owns_all], dtype=bool)
