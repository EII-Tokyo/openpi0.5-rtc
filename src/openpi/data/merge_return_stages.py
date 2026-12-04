"""Merge the two explicitly qualified return labels with their EP-local predecessor."""
from itertools import groupby

from openpi.shared.completed_step_memory import normalize_six_task

RETURN_LABELS = frozenset({
    "One bottle has been processed: Return to initial pose",
    "No bottle on table: Return to initial pose",
})
RETURN_SUFFIX = ". Return to initial pose."
PRECEDING_STAGES = frozenset({
    "Bottle to left trash bin",
    "Bottle to left trash bin, cap to right trash bin",
    "Pick up cap and place into right trash bin",
    "Release gripper",
})


def merge_return_stages(episode_ids, labels, *, keep_unpaired_returns=False):
    """Return the new labels and the original boundaries of each merged pair."""
    merged = list(labels)
    boundaries = []
    start = 0
    previous = None
    keys = zip(episode_ids, labels, strict=True)
    for (episode, label), group in groupby(keys):
        end = start + sum(1 for _ in group)
        if label in RETURN_LABELS:
            has_disposal = previous is not None and previous[0] == episode and previous[1] in PRECEDING_STAGES
            if has_disposal:
                first = previous[2]
                combined = previous[1] + RETURN_SUFFIX
                merged[first:end] = [combined] * (end - first)
                boundaries.append((episode, first, start, end, combined))
            elif not keep_unpaired_returns:
                raise ValueError(f"EP {episode}, row {start}: unexpected predecessor {previous!r} for {label}")
            # Reviewed failures can return directly after a failed attempt. Keep that boundary visible.
        previous = (episode, label, start)
        start = end
    return merged, boundaries


ALL_RETURN_LABELS = RETURN_LABELS | {"Return to initial pose", "return to home position"}


def merge_previous_returns(episode_ids, labels):
    """Attach every annotated home interval to the preceding task in that episode."""
    merged = list(labels)
    boundaries = []
    start = 0
    predecessor = None
    for (episode, label), group in groupby(zip(episode_ids, labels, strict=True)):
        end = start + sum(1 for _ in group)
        if label in ALL_RETURN_LABELS:
            if predecessor is None or predecessor[0] != episode or not predecessor[1]:
                raise ValueError(f"EP {episode}, row {start}: return has no preceding task")
            _, previous, first = predecessor
            combined = previous.rstrip(".") + RETURN_SUFFIX
            merged[first:end] = [combined] * (end - first)
            if boundaries and boundaries[-1][:2] == (episode, first):
                start = boundaries.pop()[2]
            boundaries.append((episode, first, start, end, combined))
        else:
            predecessor = (episode, label, start)
        start = end
    return merged, boundaries


def six_task_stage_labels(episode_ids, labels):
    """Collapse source aliases before merging the return or computing loss boundaries."""
    ordinary = dict.fromkeys(labels)
    for label in ordinary:
        ordinary[label] = normalize_six_task(label) if label and label not in ALL_RETURN_LABELS else label
    return merge_previous_returns(episode_ids, [ordinary[label] for label in labels])
