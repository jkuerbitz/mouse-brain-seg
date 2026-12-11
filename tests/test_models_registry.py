"""Tests for the versioned model registry, SHA-256 verification, and redirect auth stripping."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pytest

from mouse_brain_seg.models import (
    DEFAULT_RELEASE,
    RELEASES,
    _StripAuthRedirectHandler,
    ensure_model,
    sha256_file,
)


def test_release_manifest_has_expected_five_checkpoints() -> None:
    specs = RELEASES[DEFAULT_RELEASE]
    expected = {
        "cbm_stage1_layers",
        "cbm_stage2_lobules",
        "cbm_stage2b_axial",
        "wb_stage1_regions",
        "wb_stage2_landmarks",
    }
    assert set(specs) == expected
    for spec in specs.values():
        assert len(spec.sha256) == 64
        assert spec.filename.endswith(".pt")


def test_models_dir_override_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"dummy-checkpoint-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    f = tmp_path / "dummy.pt"
    f.write_bytes(payload)
    assert sha256_file(f) == digest

    spec = RELEASES[DEFAULT_RELEASE]["wb_stage2_landmarks"]
    bad_file = tmp_path / spec.filename
    bad_file.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_model("wb_stage2_landmarks", models_dir=tmp_path, verify=True)

    # verify=False accepts the local file directly
    resolved = ensure_model("wb_stage2_landmarks", models_dir=tmp_path, verify=False)
    assert resolved == bad_file

    # Missing file raises FileNotFoundError
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        ensure_model("wb_stage2_landmarks", models_dir=empty)


def test_redirect_handler_strips_authorization_header() -> None:
    handler = _StripAuthRedirectHandler()
    orig = urllib.request.Request(
        "https://api.github.com/repos/jkuerbitz/mouse-brain-seg/releases/assets/123",
        headers={
            "Authorization": "Bearer secret-token",
            "Accept": "application/octet-stream",
            "User-Agent": "mouse-brain-seg",
        },
    )
    redirected = handler.redirect_request(
        orig, None, 302, "Found", {}, "https://objects.githubusercontent.com/signed-url"
    )
    assert redirected is not None
    assert not redirected.has_header("Authorization")
    assert not redirected.has_header("Accept")
