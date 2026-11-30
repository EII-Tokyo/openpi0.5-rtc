"""Sorting annotation contract and train-time conditioning for LeRobot frames."""

from dataclasses import dataclass
from random import Random
from typing import Any, Mapping

TASK = (
    "Sort the target container on the tabletop. Place a plastic bottle with a cap "
    "or a label in the leftmost bin. Place a plastic bottle with neither a cap nor "
    "a label in the middle bin. Place a drink can in the rightmost bin. "
    "Use both arms to relay the container when it is too far from its destination "
    "for one arm to complete the placement."
)

CONDITIONING_FIELDS = ("bottle_description", "process")


@dataclass(frozen=True)
class Conditioning:
    description_probability: float = 0.2
    process_probability: float = 0.2

    def render(
        self, row: Mapping[str, Any], *, training: bool, rng: Random
    ) -> tuple[str, dict[str, dict[str, bool]]]:
        """Return the prompt and auditable independent draws; never mutate the row."""
        task = row.get("task")
        if task != TASK:
            raise ValueError("Unexpected sorting task")
        fields = (
            ("bottle_description", "Target container", row.get("bottle_description"), self.description_probability),
            ("process", "Process", row.get("process"), self.process_probability),
        )
        lines = [task.rstrip(".;") + ";"]
        audit = {}
        for key, label, value, probability in fields:
            if not 0 <= probability <= 1:
                raise ValueError(f"Invalid dropout probability for {key}")
            draw = training and rng.random() < probability
            audit[key] = {"draw": draw, "removed": bool(value) and draw}
            if value and not draw:
                text = " ".join(value.splitlines()).strip().rstrip(".;")
                lines.append(f"{label}: {text};")
        return "\n".join(lines), audit
