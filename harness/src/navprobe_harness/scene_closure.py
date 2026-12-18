"""The Stage 3A scene closure manifest every stage's scenes are verified against.

scene_closure_manifest.json lists the SHA-256 of every file under scenes/ that a scene XML
can reach, with the upstream commit each group came from. A worker verifies every listed file
before it loads a scene, and the manifest's own hash and file count are pinned by each stage.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SceneSourcePin(BaseModel):
    """The upstream repository, commit and subtree one group of scene files was taken from."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    repo: str
    commit: str
    subtree: str
    tag: str | None = None  # present only where upstream tagged the commit


class SceneClosureManifest(BaseModel):
    """scene_closure_manifest.json: every scene file's SHA-256, keyed by its path under scenes/."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal[1]
    generated_utc: str
    pins: dict[str, SceneSourcePin]
    file_count: int
    files_sha256: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def _count_matches_files(self) -> SceneClosureManifest:
        if self.file_count != len(self.files_sha256):
            raise ValueError(f"scene closure declares file_count={self.file_count} but lists {len(self.files_sha256)} files")
        return self


def _verify_listed_files(scene_root_dir: pathlib.Path, manifest: SceneClosureManifest) -> None:
    for rel in sorted(manifest.files_sha256):
        target = scene_root_dir / "scenes" / rel
        if not target.is_file():
            raise FileNotFoundError(f"Scene closure file missing: {target}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != manifest.files_sha256[rel]:
            raise ValueError(
                f"Scene closure SHA-256 mismatch on {rel}: {actual} != {manifest.files_sha256[rel]}"
            )


def verify_scene_closure_manifest(
    scene_root_dir: pathlib.Path, manifest_path: pathlib.Path
) -> tuple[str, int]:
    """Verify every file the manifest lists under scene_root_dir/scenes; return its SHA-256 and file count."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Scene closure manifest missing: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = SceneClosureManifest.model_validate_json(manifest_bytes)
    _verify_listed_files(scene_root_dir, manifest)
    return manifest_sha, manifest.file_count


def verify_scene_closure(
    scene_root_dir: pathlib.Path, manifest_path: pathlib.Path, *, expected_sha256: str, expected_file_count: int
) -> tuple[str, int]:
    """Verify the manifest is the pinned one and every file it lists under scene_root_dir/scenes; return its SHA-256 and file count."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Scene closure manifest missing: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = SceneClosureManifest.model_validate_json(manifest_bytes)
    if manifest_sha != expected_sha256 or manifest.file_count != expected_file_count:
        raise ValueError(
            f"Scene closure mismatch: got ({manifest_sha}, {manifest.file_count}), "
            f"expected ({expected_sha256}, {expected_file_count})"
        )
    _verify_listed_files(scene_root_dir, manifest)
    return manifest_sha, manifest.file_count
