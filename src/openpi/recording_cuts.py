"""Offsets in the exported repo, after trimming. No frame numbers in TrainConfig."""
from bisect import bisect_right


def recording_cuts(info, episodes):
    """First retained row AFTER each interruption, never an episode boundary."""
    cuts = info.get("recording_cuts", [])  # Old, immutable exports may predate this field.
    if not isinstance(cuts, list) or any(type(c) is not int for c in cuts) or cuts != sorted(set(cuts)):
        raise ValueError("meta/info.json recording_cuts must be a strictly increasing list of integers")
    if cuts:
        spans = sorted((ep["dataset_from_index"], ep["dataset_to_index"]) for ep in episodes.values())
        starts = [start for start, _ in spans]
        for cut in cuts:
            i = bisect_right(starts, cut) - 1
            if i < 0 or not starts[i] < cut < spans[i][1]:
                raise ValueError(f"recording_cuts index {cut} must lie strictly inside an episode")
    return tuple(cuts)


def recording_stop(cuts, index, ep_end):
    """End is exclusive. An anchor ON a cut already belongs to the new recording."""
    i = bisect_right(cuts, index)
    return min(ep_end, cuts[i]) if i < len(cuts) else ep_end


def check_legacy_recordings(dataset):
    """LeRobot's fixed deltas do not enforce within-episode discontinuities."""
    for part in getattr(dataset, "_datasets", [dataset]):
        info = getattr(getattr(part, "meta", None), "info", {})
        if info.get("recording_cuts", []) != []:
            raise ValueError(f"{getattr(part, 'repo_id', '')}: recording_cuts require the native Parquet reader")
