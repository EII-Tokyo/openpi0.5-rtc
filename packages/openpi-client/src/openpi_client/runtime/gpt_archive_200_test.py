"""Offline storage tests. No API access, credentials or network filesystem needed."""
import io
import json
from pathlib import Path
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest

from openpi_client.runtime import gpt_archive_200 as archive


def test_local_marker_cannot_authorize_a_call(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPI_HIGH_LEVEL_DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("OPENPI_REQUIRE_GPT_200", "1")
    (tmp_path / ".archive-200").write_text(archive.MARKER)
    with patch("urllib.request.urlopen") as send:
        with pytest.raises(OSError):
            archive.verify_deployment(tmp_path)
        with pytest.raises(OSError):
            archive.ArchivedCall(urllib.request.Request("https://example.invalid", data=b"{}"))
        send.assert_not_called()


@pytest.mark.parametrize("failure", ["timeout", "http", None])
def test_wire_record_and_http_errors(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("OPENPI_HIGH_LEVEL_DATASET_DIR", str(tmp_path))
    monkeypatch.setattr(archive, "verify_volume", lambda _: None)
    request = urllib.request.Request("https://example.invalid", data=b'{"input":[]}',
                                     headers={"Authorization": "Bearer fixture-only"})
    raw = b'{"id":"test","usage":{"input_tokens":7}}'

    def send(req, timeout):
        assert (trace.directory / "request.json").read_bytes() == req.data
        assert (trace.directory / "metadata.json").is_file()
        if failure == "timeout":
            raise TimeoutError
        if failure == "http":
            raise urllib.error.HTTPError(req.full_url, 429, "limited", {}, io.BytesIO(raw))
        return io.BytesIO(raw)

    monkeypatch.setattr(urllib.request, "urlopen", send)
    try:
        with archive.ArchivedCall(request, frames=[(1.25, {"cam_high": None})]) as trace:
            assert trace.send(1) == raw
    except (TimeoutError, urllib.error.HTTPError):
        assert failure
    else:
        assert not failure
        archive.decision(trace.directory, True, "accepted")
    folder = trace.directory
    assert json.loads((folder / "application.json").read_bytes())["applied"] is (not failure)
    if failure != "timeout":
        assert (folder / "response.json").read_bytes() == raw
        assert json.loads((folder / "result.json").read_bytes())["usage"]["input_tokens"] == 7
    assert all(b"fixture-only" not in p.read_bytes() for p in folder.iterdir())
