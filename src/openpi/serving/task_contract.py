"""Bind prompt, schema and decoding to the checkpoint's immutable task vocabulary."""
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class TaskContract:
    """A single catalog used by dispatch, state application and the web display."""
    tasks: tuple
    schema: dict
    decode: object
    prompt: str
    prompt_zh: str
    version: str


def task_contract(version):
    """Reject unknown conditioning rather than silently shifting task indices."""
    root = Path(__file__).resolve().parents[3]
    if version.startswith('eight_tasks_merged_adjust_pickup'):
        from openpi.shared.completed_step_memory import CURRENT_TASKS
        from openpi.shared.high_level_index_protocol import INDEX_MEMORY_SCHEMA, decode_index_prediction
        from openpi.shared.sol_eight_task_prompt import SYSTEM_PROMPT, PROMPT_VERSION
        return TaskContract(CURRENT_TASKS, INDEX_MEMORY_SCHEMA, decode_index_prediction,
                            SYSTEM_PROMPT, (root/'docs/sol-eight-task-prompt-zh.txt').read_text().strip(), PROMPT_VERSION)
    if version.startswith('nine_tasks_left_opening_cap_cleanup_v4'):
        from openpi.shared.nine_task_memory import CURRENT_TASKS
        from openpi.shared.nine_task_index_protocol import INDEX_MEMORY_SCHEMA, decode_index_prediction
        return TaskContract(CURRENT_TASKS, INDEX_MEMORY_SCHEMA, decode_index_prediction,
                            (root/'docs/sol-nine-task-prompt-en.txt').read_text().strip(),
                            (root/'docs/sol-nine-task-prompt-zh.txt').read_text().strip(),
                            'nine-tasks-box-release-boundary-index-v3')
    raise ValueError('Unsupported high-level task catalog: '+str(version))
