"""Two-state language conditioning shared by the training reader and policy."""
import json

NORMAL = "Continue normal operation"
DISCARD = "The left gripper holds an uncapped bottle and the right gripper holds no cap. Throw the bottle into the left trash bin"
TASKS = (NORMAL, DISCARD)

_BOTTLE = "Bottle in left hand, cap removed, and cap not in right hand"
_ACTION = "Bottle to left trash bin"


def task_from_annotation(raw):
    """Require evidence of both gripper states and bottle-only disposal."""
    if hasattr(raw, "item") and not isinstance(raw, str):
        raw = raw.item()
    if raw is None:
        return NORMAL
    annotation = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(annotation, dict):
        raise ValueError("Expected a structured subtask annotation")
    if annotation.get("bottle_state") == _BOTTLE and annotation.get("subtask") == _ACTION:
        return DISCARD
    return NORMAL
