"""Merge the two explicitly qualified return labels with their EP-local predecessor."""
from itertools import groupby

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
