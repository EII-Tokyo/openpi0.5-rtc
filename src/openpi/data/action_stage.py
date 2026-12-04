"""Condition on a task and its frame-aligned mistake label as one action stage."""

from functools import lru_cache
import json

from openpi.data.parquet_schema import subtask_bounds


@lru_cache(maxsize=128)
def normalize_mistake(value: str | bool | None) -> str:
    """Keep unknown labels distinct from explicitly reviewed no-mistake frames."""
    if value is None or value == "":
        return ""
    if value is False:
        return "false"
    if not isinstance(value, str):
        raise ValueError(f"Invalid mistake annotation: {value!r}")
    parts = {part.strip() for part in value.split(";") if part.strip()}
    if len(parts) > 1 and "false" in parts:
        raise ValueError(f"Conflicting mistake annotation: {value!r}")
    return " + ".join(sorted(parts))


def legacy_mistake(subtask: str | None) -> str:
    """Match the platform exporter for explicit legacy good/bad actions."""
    if not subtask:
        return ""
    action = json.loads(subtask).get("good_bad_action")
    return {
        "good action": "false",
        "bad action": "Mistake recorded without a description",
    }.get(action, "")


@lru_cache(maxsize=2048)
def action_stage_text(task: str, mistake: str) -> str:
    """Render the entire pair in one current-task line."""
    if not task or not mistake:
        return task
    return f"{task.rstrip().removesuffix('.')} [Mistake: {mistake}]"


@lru_cache(maxsize=2048)
def _stage_key(task: str, mistake: str) -> str:
    return json.dumps((task, mistake), ensure_ascii=False, separators=(",", ":")) if task else ""


def action_stage_bounds(episodes, labels, mistakes):
    """Use an exclusive boundary when the subtask or the mistake label changes."""
    # An empty subtask remains unlabeled regardless of the mistake annotation.
    stages = [action_stage_text(task, mistake) for task, mistake in zip(labels, mistakes, strict=True)]
    keys = [_stage_key(task, mistake) for task, mistake in zip(labels, mistakes, strict=True)]
    ends, tail = subtask_bounds(episodes, keys)
    return stages, ends, tail
