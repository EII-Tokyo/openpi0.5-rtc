"""Shared, commit-isolated Hugging Face dataset downloads."""

from functools import cache
import json
import logging
import os
from pathlib import Path
import re

from huggingface_hub import HfApi
from huggingface_hub import snapshot_download


def manifest_revisions(path: str, revision: str, repo_ids=None) -> dict[str, str]:
    """Reject stale plans and require one immutable commit per configured repo."""
    plan = json.loads(Path(path).read_text())
    if plan.get("dataset_revision") != revision:
        raise ValueError("Dataset manifest revision does not match config")
    rows = plan["repos"]
    commits = {row["repo"]: row["revision"] for row in rows}
    if len(commits) != len(rows) or not commits:
        raise ValueError("Dataset manifest has duplicate or missing repositories")
    if any(not re.fullmatch(r"[0-9a-f]{40}", sha) for sha in commits.values()):
        raise ValueError("Dataset manifest must contain full commit hashes")
    if repo_ids is not None and set(commits) != set(repo_ids):
        raise ValueError("Dataset manifest repositories do not match config")
    return commits


def resolve_revision(repo_id: str, revision: str) -> str:
    """Use the shared deployment plan when present; never re-resolve its refs."""
    manifest = os.environ.get("OPENPI_DATASET_MANIFEST")
    if manifest:
        return manifest_revisions(manifest, revision)[repo_id]
    return _resolve_hub_revision(repo_id, revision)


@cache
def _resolve_hub_revision(repo_id: str, revision: str) -> str:
    """Resolve once per process so repeated reads use the same commit."""
    if not revision.strip():
        raise ValueError("Dataset revision must not be empty")
    commit = HfApi().dataset_info(repo_id, revision=revision).sha
    if not commit:
        raise ValueError(f"No commit found for {repo_id}@{revision}")
    logging.info("Dataset %s: revision=%s commit=%s", repo_id, revision, commit)
    return commit


def download_dataset(
    repo_id: str, revision: str, *, metadata_only: bool = False, parquet_only: bool = False, max_workers: int = 8
) -> tuple[Path, str]:
    """Use Hub snapshots, never the legacy shared LeRobot cache directory."""
    commit = resolve_revision(repo_id, revision)
    patterns = ["meta/**"] if metadata_only else (["meta/**", "data/**"] if parquet_only else None)
    root = snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=commit, allow_patterns=patterns, max_workers=max_workers
    )
    return Path(root), commit
