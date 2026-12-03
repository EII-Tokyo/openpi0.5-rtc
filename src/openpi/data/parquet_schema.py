"""Frame flags shared by the HF export and the native training reader."""

import json

import numpy as np

MASK_PADDED_ACTIONS = "mask_padded_actions"
SUBTASK_LAST_50 = "is_subtask_last_50"


def subtask_name(payload):
    value = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(value, dict):
        raise ValueError("Expected a structured subtask annotation")
    return (value.get("subtask") or "").strip()


def subtask_bounds(episode_ids, labels):
    """Return the exclusive end and last-50 marker for each annotated row."""
    if len(episode_ids) != len(labels):
        raise ValueError("Episode and subtask columns are misaligned")
    label_changes = np.asarray(labels[1:]) != np.asarray(labels[:-1])
    episode_changes = np.asarray(episode_ids[1:]) != np.asarray(episode_ids[:-1])
    cuts = np.r_[0, np.flatnonzero(label_changes | episode_changes) + 1, len(labels)]
    ends = np.repeat(cuts[1:], np.diff(cuts))
    tail = (ends - np.arange(len(labels)) <= 50) & np.asarray(labels, dtype=bool)
    return ends, tail
