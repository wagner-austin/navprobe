"""The Stage 3A scene closure manifest: strict parsing, and verification of every listed scene file."""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Callable

import pytest
from navprobe_harness.scene_closure import (
    SceneClosureManifest,
    verify_scene_closure_manifest,
)
from pydantic import ValidationError

from navprobe_stage3b.phase0_constants import (
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
)

REPO_MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "contracts" / "scene_closure_manifest.json"
PINS = {
    "menagerie_370c4396": {"repo": "https://example.invalid/menagerie", "commit": "a" * 40, "subtree": "sharpa_wave"},
    "mjw_v4_1_0": {"repo": "https://example.invalid/mjw", "commit": "b" * 40, "tag": "v4.1.0", "subtree": "benchmarks"},
}


def _write_scenes(root: pathlib.Path, files: dict[str, bytes]) -> dict[str, str]:
    shas: dict[str, str] = {}
    for rel, payload in files.items():
        p = root / "scenes" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)
        shas[rel] = hashlib.sha256(payload).hexdigest()
    return shas


def _write_manifest(path: pathlib.Path, body: dict[str, object]) -> pathlib.Path:
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path


def _manifest_body(shas: dict[str, str], file_count: int) -> dict[str, object]:
    return {"schema_version": 1, "generated_utc": "2026-12-11", "pins": PINS, "file_count": file_count, "files_sha256": shas}


def test_verifies_every_listed_file_and_returns_the_manifest_digest(tmp_path: pathlib.Path) -> None:
    shas = _write_scenes(tmp_path, {"menagerie_370c4396/sharpa_wave/scene.xml": b"<mujoco/>", "mjw_v4_1_0/a.xml": b"<a/>"})
    manifest = _write_manifest(tmp_path / "scene_closure_manifest.json", _manifest_body(shas, 2))

    digest, count = verify_scene_closure_manifest(tmp_path, manifest)

    assert digest == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert count == 2


def test_a_changed_scene_file_is_refused(tmp_path: pathlib.Path) -> None:
    shas = _write_scenes(tmp_path, {"a.xml": b"<a/>"})
    manifest = _write_manifest(tmp_path / "m.json", _manifest_body(shas, 1))
    (tmp_path / "scenes" / "a.xml").write_bytes(b"<a model='tampered'/>")

    with pytest.raises(ValueError, match="Scene closure SHA-256 mismatch on a.xml"):
        verify_scene_closure_manifest(tmp_path, manifest)


def test_a_missing_scene_file_is_refused(tmp_path: pathlib.Path) -> None:
    shas = _write_scenes(tmp_path, {"a.xml": b"<a/>"})
    manifest = _write_manifest(tmp_path / "m.json", _manifest_body(shas, 1))
    (tmp_path / "scenes" / "a.xml").unlink()

    with pytest.raises(FileNotFoundError, match="a.xml"):
        verify_scene_closure_manifest(tmp_path, manifest)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.update(file_count=2), "file_count=2 but lists 1"),
        (lambda b: b.update(files_sha256={}), "files_sha256"),
        (lambda b: b.update(files=b.pop("files_sha256")), "files_sha256"),
        (lambda b: b.update(schema_version=2), "schema_version"),
        (lambda b: b.update(note="unexpected"), "note"),
    ],
    ids=["count-disagrees", "no-files", "wrong-key", "unknown-version", "unknown-key"],
)
def test_a_malformed_manifest_is_refused_before_any_file_is_read(
    tmp_path: pathlib.Path, change: Callable[[dict[str, object]], None], message: str
) -> None:
    body = _manifest_body({"a.xml": "0" * 64}, 1)
    change(body)
    manifest = _write_manifest(tmp_path / "m.json", body)

    with pytest.raises(ValidationError, match=message):
        verify_scene_closure_manifest(tmp_path, manifest)


def test_the_sealed_repository_manifest_parses_and_matches_its_frozen_pins() -> None:
    raw = REPO_MANIFEST.read_bytes()
    manifest = SceneClosureManifest.model_validate_json(raw)

    assert hashlib.sha256(raw).hexdigest() == PINNED_STAGE3A_SCENE_CLOSURE_SHA256
    assert manifest.file_count == PINNED_STAGE3A_SCENE_CLOSURE_FILES
