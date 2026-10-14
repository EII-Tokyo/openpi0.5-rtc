from unittest.mock import Mock

import pytest

from openpi.data import hub


def test_snapshot_is_pinned_across_metadata_and_data(monkeypatch, tmp_path):
    hub._resolve_hub_revision.cache_clear()
    api = Mock()
    api.dataset_info.return_value.sha = "a" * 40
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(hub, "snapshot_download", download)
    root, commit = hub.download_dataset("owner/repo", "main", metadata_only=True)
    api.dataset_info.return_value.sha = "b" * 40
    assert hub.download_dataset("owner/repo", "main", parquet_only=True) == (root, commit)
    hub.download_dataset("owner/repo", "main")
    assert api.dataset_info.call_count == 1
    for call in download.call_args_list:
        assert call.kwargs["revision"] == "a" * 40
        assert "local_dir" not in call.kwargs
    assert download.call_args_list[0].kwargs["allow_patterns"] == ["meta/**"]
    assert download.call_args_list[1].kwargs["allow_patterns"] == ["meta/**", "data/**"]
    assert download.call_args_list[2].kwargs["allow_patterns"] is None
    hub._resolve_hub_revision.cache_clear()


def test_missing_revision_does_not_fall_back_to_main(monkeypatch):
    hub._resolve_hub_revision.cache_clear()
    api = Mock()
    api.dataset_info.side_effect = RuntimeError("revision missing")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    download = Mock()
    monkeypatch.setattr(hub, "snapshot_download", download)
    with pytest.raises(RuntimeError, match="revision missing"):
        hub.download_dataset("owner/repo", "v3.0")
    download.assert_not_called()
    with pytest.raises(ValueError, match="empty"):
        hub.download_dataset("owner/repo", "")
    hub._resolve_hub_revision.cache_clear()


def test_plan_overrides_network_and_rejects_mismatch(monkeypatch, tmp_path):
    import json
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"dataset_revision": "v3.0", "repos": [{"repo": "owner/repo", "revision": "c" * 40}]}))
    monkeypatch.setenv("OPENPI_DATASET_MANIFEST", str(plan))
    monkeypatch.setattr(hub, "HfApi", lambda: pytest.fail("Frozen plans must not resolve moving refs"))
    assert hub.resolve_revision("owner/repo", "v3.0") == "c" * 40
    with pytest.raises(ValueError, match="revision"):
        hub.resolve_revision("owner/repo", "main")
    with pytest.raises(ValueError, match="repositories"):
        hub.manifest_revisions(str(plan), "v3.0", ["other/repo"])
    with pytest.raises(KeyError):
        hub.resolve_revision("other/repo", "v3.0")
