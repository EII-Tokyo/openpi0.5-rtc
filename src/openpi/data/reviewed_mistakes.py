"""Apply reviewed error start positions before indexing future action windows."""
import json
from pathlib import Path

import numpy as np

from openpi.data.parquet_schema import subtask_bounds


def apply_review(repos, path):
    review = json.loads(Path(path).read_text())
    if review["schema"] != 1 or not review["repos"] or review["label"] in ("", "false"):
        raise ValueError("Invalid Mistake boundary manifest")
    expected = review["label"]
    for key, item in review["repos"].items():
        repo = repos[key]
        marker = json.loads((repo.root / ".platform-dataset.json").read_text())
        if marker["repo"] != key or marker["revision"] != item["revision"] or not repo.mistake_only:
            raise ValueError(f"Unverified Mistake boundary source: {key}")
        before = repo.mistakes
        labels = before.copy()
        covered = np.zeros(len(before), dtype=bool)
        for eid, ep_id, start, stop, corrected in item["spans"]:
            ep = repo.episodes[ep_id]
            # Episode-local indices in the actual exported rows, stop exclusive.
            if ep["source_episode_id"] != eid or not 0 <= start <= corrected < stop <= ep["length"]:
                raise ValueError(f"Incorrect episode mapping: {key} {ep_id}")
            base = ep["dataset_from_index"]
            span = slice(base + start, base + stop)
            if covered[span].any() or before[span] != [expected] * (stop - start):
                raise ValueError(f"Conflicting Mistake annotation: {key} {ep_id} {start}")
            covered[span] = True
            labels[base + start : base + corrected] = ["false"] * (corrected - start)
        if covered.sum() != before.count(expected) or labels.count(expected) != item["retained"]:
            raise ValueError(f"Incomplete Mistake review: {key}")
        repo.mistakes = labels
        repo.stage_end, _ = subtask_bounds(repo.hf_dataset["episode_index"], labels)
