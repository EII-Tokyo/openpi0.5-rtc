"""Repository metadata and frame flags from ALOHA Parquet exports."""

import json

import numpy as np

MASK_PADDED_ACTIONS = "mask_padded_actions"
SUBTASK_LAST_50 = "is_subtask_last_50"


def uses_legacy_padding_column(info):
    """Only published schema-v1 exports may recover the policy from frame rows."""
    return MASK_PADDED_ACTIONS not in info and (info.get("action_mask_schema") or {}).get("version") == 1


def repo_padding_policy(info, table, repo_id):
    """Read one explicit boolean policy for the whole repository."""
    if MASK_PADDED_ACTIONS in info:
        policy = info[MASK_PADDED_ACTIONS]
        if type(policy) is bool:
            return policy
        raise ValueError(f"{repo_id}: meta/info.json {MASK_PADDED_ACTIONS} must be a boolean")
    if uses_legacy_padding_column(info) and MASK_PADDED_ACTIONS in getattr(table, "column_names", table):
        values = np.asarray(table[MASK_PADDED_ACTIONS])
        if values.ndim == 1 and values.size and values.dtype == np.bool_ and np.all(values == values[0]):
            return bool(values[0])
        raise ValueError(f"{repo_id}: schema v1 requires a single non-null {MASK_PADDED_ACTIONS} value across all rows")
    raise ValueError(f"{repo_id}: missing {MASK_PADDED_ACTIONS} in meta/info.json")


def padding_policy_from_receipt(root, info, table, repo_id):
    """Read a source-project policy attached to an older alias at its verified revision."""
    if MASK_PADDED_ACTIONS in info or uses_legacy_padding_column(info):
        return repo_padding_policy(info, table, repo_id)
    receipt_path = root / "meta/padding-policy-receipt.json"
    manifest_path = root / ".verified-revision.json"
    if not receipt_path.is_file():
        # Host 200 keeps source-project metadata outside the byte-verified HF payload.
        receipt_path = root / ".cache/openpi/padding-policy-receipt.json"
        manifest_path = root / ".platform-dataset.json"
    if not receipt_path.is_file():
        return repo_padding_policy(info, table, repo_id)
    receipt = json.loads(receipt_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if manifest_path.name == ".verified-revision.json":
        manifest = manifest["manifest"]
    if (receipt["repo_id"] != repo_id or manifest["repo"] != repo_id
            or receipt["dataset_revision"] != manifest["revision"]):
        raise ValueError(f"{repo_id}: padding policy receipt belongs to a different dataset revision")
    return repo_padding_policy({MASK_PADDED_ACTIONS: receipt[MASK_PADDED_ACTIONS]}, table, repo_id)


def subtask_name(payload):
    value = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(value, dict):
        raise ValueError("Expected a structured subtask annotation")
    return (value.get("subtask") or "").strip()


def subtask_bounds(episode_ids, labels):
    """Return the exclusive end and last-50 marker for each annotated row."""
    if len(episode_ids) != len(labels):
        raise ValueError("Episode and subtask columns are misaligned")
    label_changes = np.asarray(labels[1:]) != np.asarray(labels[:-1])
    episode_changes = np.asarray(episode_ids[1:]) != np.asarray(episode_ids[:-1])
    cuts = np.r_[0, np.flatnonzero(label_changes | episode_changes) + 1, len(labels)]
    ends = np.repeat(cuts[1:], np.diff(cuts))
    tail = (ends - np.arange(len(labels)) <= 50) & np.asarray(labels, dtype=bool)
    return ends, tail
