"""The scene closure check, on a synthetic two-file scene tree and its manifest."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest
from navprobe_harness.scene_closure import (
    verify_scene_closure,
    verify_scene_closure_manifest,
)
from pydantic import ValidationError


def _tree(tmp_path: pathlib.Path, *, file_count: int = 2) -> tuple[pathlib.Path, pathlib.Path, str]:
    """A scenes/ tree, its manifest, and the manifest's SHA-256."""
    root = tmp_path / "scenes_root"
    (root / "scenes" / "hand").mkdir(parents=True)
    (root / "scenes" / "hand" / "hand.xml").write_bytes(b"<mujoco/>")
    (root / "scenes" / "mug.stl").write_bytes(b"solid mug")
    manifest = {
        "schema_version": 1,
        "generated_utc": "2026-12-11",
        "pins": {"hand": {"repo": "https://example.invalid/menagerie", "commit": "0" * 40, "subtree": "hand"}},
        "file_count": file_count,
        "files_sha256": {
            "hand/hand.xml": hashlib.sha256(b"<mujoco/>").hexdigest(),
            "mug.stl": hashlib.sha256(b"solid mug").hexdigest(),
        },
    }
    path = tmp_path / "scene_closure_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return root, path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_pinned_manifest_with_every_file_intact_verifies(tmp_path: pathlib.Path) -> None:
    root, path, sha = _tree(tmp_path)
    assert verify_scene_closure(root, path, expected_sha256=sha, expected_file_count=2) == (sha, 2)
    assert verify_scene_closure_manifest(root, path) == (sha, 2)


def test_a_manifest_other_than_the_pinned_one_is_refused_before_any_file_is_read(tmp_path: pathlib.Path) -> None:
    root, path, sha = _tree(tmp_path)
    (root / "scenes" / "mug.stl").unlink()
    with pytest.raises(ValueError, match=rf"^Scene closure mismatch: got \({sha}, 2\), expected \({'0' * 64}, 2\)$"):
        verify_scene_closure(root, path, expected_sha256="0" * 64, expected_file_count=2)


def test_a_missing_or_changed_scene_file_is_refused(tmp_path: pathlib.Path) -> None:
    root, path, sha = _tree(tmp_path)
    (root / "scenes" / "mug.stl").write_bytes(b"solid cup")
    with pytest.raises(ValueError, match="^Scene closure SHA-256 mismatch on mug.stl: "):
        verify_scene_closure(root, path, expected_sha256=sha, expected_file_count=2)
    (root / "scenes" / "hand" / "hand.xml").unlink()
    with pytest.raises(FileNotFoundError, match="^Scene closure file missing: .*hand/hand.xml$"):
        verify_scene_closure(root, path, expected_sha256=sha, expected_file_count=2)


def test_a_manifest_whose_count_disagrees_with_its_files_is_malformed(tmp_path: pathlib.Path) -> None:
    root, path, sha = _tree(tmp_path, file_count=3)
    with pytest.raises(ValidationError, match="scene closure declares file_count=3 but lists 2 files"):
        verify_scene_closure(root, path, expected_sha256=sha, expected_file_count=3)
