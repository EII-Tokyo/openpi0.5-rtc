"""Bind OpenPI reads to the HF commit sealed for this attempt, including CPU audits."""
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import re


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("Dataset revision must be a full HF commit SHA")
    return value


@functools.lru_cache(maxsize=4)
def _decode(raw):
    rows = json.loads(raw)
    if isinstance(rows, dict):
        rows = [{"id": key, "revision": sha} for key, sha in rows.items()]
    result = {}
    for row in rows:
        repo = row["id"]
        if not repo or repo in result:
            raise ValueError("Invalid or duplicate dataset lock entry")
        result[repo] = (_sha(row["revision"]), row.get("manifest_sha256"))
    return result


def _lock():
    raw = os.environ.get("OPENPI_DATASET_LOCK")
    if raw:
        return _decode(raw)
    if os.environ.get("OPENPI_NATIVE") == "1":
        # Older platform agents already supply this same provenance to both processes.
        status = os.environ.get("OPENPI_STATUS_FILE")
        if status:
            path = Path(status).with_name("provenance.json")
            return _decode(json.dumps(json.loads(path.read_text())["dataset_revisions"]))
        raise ValueError("Native training needs an HF dataset lock")
    return None


def local_revision(repo, root):
    """The host hashes the entire payload before launch. Check its receipt again at open."""
    root = Path(root)
    lock = _lock()
    if lock is not None and repo not in lock:
        raise ValueError(f"Dataset absent from this attempt: {repo}")
    marker = root / ".platform-dataset.json"
    if not marker.exists() and lock is None:
        # Locally created test fixtures and offline, non-Hub derivatives have no Hub identity.
        return None
    if marker.is_symlink() or not marker.is_file() or root.is_symlink():
        raise ValueError(f"Missing verified dataset manifest: {repo}")
    manifest = json.loads(marker.read_bytes())
    sha = _sha(manifest["revision"])
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    if manifest["repo"] != repo or (lock is not None and lock[repo] not in ((sha, digest), (sha, None))):
        raise ValueError(f"HF snapshot mismatch for {repo}")
    if os.environ.get("OPENPI_NATIVE") == "1" and lock[repo][1] != digest:
        raise ValueError(f"Unsealed native dataset: {repo}")
    return sha


@functools.lru_cache(maxsize=None)
def _remote(repo, ref):
    from huggingface_hub import HfApi, snapshot_download

    sha = _sha(HfApi().dataset_info(repo, revision=ref).sha)
    return Path(snapshot_download(repo, repo_type="dataset", revision=sha)), sha


def _home(factory):
    module = importlib.import_module(factory.__module__)
    return Path(os.environ.get("HF_LEROBOT_HOME") or module.HF_LEROBOT_HOME)


def open_dataset(factory, repo_id, **options):
    """LeRobot falls back to the format tag unless each child receives its own commit."""
    root = Path(options.get("root") or _home(factory) / repo_id)
    sha = local_revision(repo_id, root)
    requested = options.get("revision")
    if sha and requested not in (None, "main", "v3.0", sha):
        raise ValueError(f"Conflicting revisions for {repo_id}")
    if sha is None and requested and re.fullmatch("[0-9a-f]{40}", requested):
        sha = requested
    if sha is None:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise ValueError(f"No verified HF snapshot for {repo_id}")
        root, sha = _remote(repo_id, requested or "main")
    options.update(root=root, revision=sha, force_cache_sync=False)
    return factory(repo_id, **options)


def open_multi(factory, repo_ids, *, root=None, episodes=None, tolerances_s=None,
               image_transforms=None, delta_timestamps=None, **options):
    """LeRobot v3 Multi has no per-child revision argument. Retain its indexing and feature policy."""
    module = importlib.import_module(factory.__module__)
    dataset = factory.__new__(factory)
    dataset.root = Path(root or _home(factory))
    dataset.repo_ids = repo_ids
    dataset.tolerances_s = tolerances_s or dict.fromkeys(repo_ids, 0.0001)
    dataset.image_transforms = image_transforms
    dataset.delta_timestamps = delta_timestamps
    dataset._datasets = [
        open_dataset(module.LeRobotDataset, repo, root=dataset.root / repo,
                     episodes=episodes[repo] if episodes else None, image_transforms=image_transforms,
                     delta_timestamps=delta_timestamps, tolerance_s=dataset.tolerances_s[repo], **options)
        for repo in repo_ids
    ]
    features = [set(child.features) for child in dataset._datasets]
    common = set.intersection(*features)
    if not common:
        raise ValueError("No common LeRobot features")
    dataset.disabled_features = set.union(*features) - common
    dataset.stats = module.aggregate_stats([child.meta.stats for child in dataset._datasets])
    return dataset
