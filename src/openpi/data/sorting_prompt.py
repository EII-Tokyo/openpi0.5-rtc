"""Optional, task-scoped conditioning for mixed ALOHA training."""
from dataclasses import dataclass
import json
import random

import numpy as np

from openpi.shared.sorting_conditioning import Conditioning, TASK


@dataclass(frozen=True)
class SortingTrainingPrompt:
    settings: Conditioning

    def with_audit(self, data):
        task = data["task"]
        if isinstance(task, np.ndarray) and task.size == 1:
            task = task.item()
        if task != TASK:
            return data, None
        annotation = data.get("subtask")
        if isinstance(annotation, np.ndarray) and annotation.size == 1:
            annotation = annotation.item()
        if not isinstance(annotation, str):
            raise ValueError("Approved sorting task requires the sorting annotation column")
        payload = json.loads(annotation)
        if payload.get("schema") != "sorting_conditioning_v2":
            raise ValueError("Approved sorting task requires a versioned sorting annotation")
        row = {**payload, "task": task}
        prompt, audit = self.settings.render(row, training=True, rng=random)
        return {**data, "task": prompt}, audit

    def __call__(self, data):
        updated, _ = self.with_audit(data)
        return updated
