"""Map source annotations to the three Current task instructions and their loss boundaries."""

from itertools import groupby
import json

from openpi.data.merge_return_stages import ALL_RETURN_LABELS
from openpi.shared import binary_twist_task

NORMAL = binary_twist_task.NORMAL
DISCARD_AND_RETURN = binary_twist_task.DISCARD + ". Return to initial pose"
RELEASE_INVERTED = "The bottle is held upside down in the left gripper. Open the left gripper to release the bottle"
TASKS = (NORMAL, DISCARD_AND_RETURN, RELEASE_INVERTED)


def _source_stage(raw):
    if raw is None:
        return "", NORMAL
    row = json.loads(raw) if isinstance(raw, str) else raw
    label = (row.get("subtask") or "").strip()
    if binary_twist_task.task_from_annotation(row) == binary_twist_task.DISCARD:
        return label, DISCARD_AND_RETURN
    if label == "Release gripper" and row.get("bottle_state") == "Bottle in left hand and upside down":
        return label, RELEASE_INVERTED
    return label, NORMAL


def three_twist_stages(episodes, annotations):
    """Preserve source stage breaks except for a bottle-only throw followed by an EP-local return."""
    catalog = {raw: _source_stage(raw) for raw in dict.fromkeys(annotations)}
    keys = ((episode, *catalog[raw]) for episode, raw in zip(episodes, annotations, strict=True))
    tasks, stage_ids, merged = [], [], []
    start = 0
    previous = None
    for (episode, label, task), group in groupby(keys):
        length = sum(1 for _ in group)
        end = start + length
        # Use unique stage IDs so distinct stages sharing Continue never acquire the same loss boundary.
        stage_id = start + 1 if label else 0
        if (
            label in ALL_RETURN_LABELS
            and previous is not None
            and previous[0] == episode
            and previous[1] == DISCARD_AND_RETURN
        ):
            stage_id = previous[2]
            task = DISCARD_AND_RETURN
            merged.append((int(episode), stage_id - 1, start, end, task))
        tasks.extend([task] * length)
        stage_ids.extend([stage_id] * length)
        previous = (episode, task, stage_id)
        start = end
    return tasks, stage_ids, merged
