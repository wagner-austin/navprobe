"""Staging writes a complete, hashed harness copy, and verification refuses any copy that differs from it.

The stage package here is a synthetic one in a temporary src/ layout; navprobe_harness is the
real package, staged beside it the way a run stages it.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import sys

import pytest
from navprobe_harness.staging import (
    MANIFEST_NAME,
    StagedHarnessError,
    parse_manifest,
    stage_harness,
    staged_packages,
    verify_staged_harness,
    verify_staged_packages_loaded,
)

PACKAGES = staged_packages("fake_stage")


@pytest.fixture
def staged(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pathlib.Path, str]:
    """A synthetic stage project staged with navprobe_harness; returns the root and its manifest SHA-256."""
    project = tmp_path / "project"
    pkg = project / "src" / "fake_stage"
    (pkg / "sub").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "fake-stage"\n', encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "runner.py").write_text("STEPS = 3\n", encoding="utf-8")
    (pkg / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "notes.txt").write_text("not source\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(project / "src"))
    root = tmp_path / "staged"
    return root, stage_harness(stage_package="fake_stage", out_root=root)


def _verify(root: pathlib.Path, manifest_sha: str) -> str:
    return verify_staged_harness(
        harness_root=root, manifest_path=root / MANIFEST_NAME, expected_manifest_sha256=manifest_sha, packages=PACKAGES
    )


def test_staging_copies_every_source_file_of_both_packages_and_hashes_each(staged: tuple[pathlib.Path, str]) -> None:
    root, manifest_sha = staged
    manifest = root / MANIFEST_NAME
    assert manifest_sha == hashlib.sha256(manifest.read_bytes()).hexdigest()
    rels = [e.rel for e in parse_manifest(manifest)]
    harness_dir = pathlib.Path(__file__).resolve().parents[1] / "src" / "navprobe_harness"
    expected_harness = sorted(f"src/navprobe_harness/{p.name}" for p in harness_dir.glob("*.py"))
    assert rels == sorted(
        ["pyproject.toml", "src/fake_stage/__init__.py", "src/fake_stage/runner.py", "src/fake_stage/sub/__init__.py"]
        + expected_harness
    )
    for entry in parse_manifest(manifest):
        assert entry.sha256 == hashlib.sha256((root / entry.rel).read_bytes()).hexdigest()
    assert _verify(root, manifest_sha) == manifest_sha


def test_a_manifest_other_than_the_one_named_is_refused(staged: tuple[pathlib.Path, str]) -> None:
    root, _ = staged
    with pytest.raises(StagedHarnessError, match="^Harness manifest SHA-256 mismatch: "):
        _verify(root, "0" * 64)


def test_a_changed_staged_file_is_refused(staged: tuple[pathlib.Path, str]) -> None:
    root, manifest_sha = staged
    (root / "src" / "navprobe_harness" / "overlay_abi.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(StagedHarnessError, match="^Staged harness file hash mismatch on src/navprobe_harness/overlay_abi.py: "):
        _verify(root, manifest_sha)


def test_a_lost_staged_file_is_refused(staged: tuple[pathlib.Path, str]) -> None:
    root, manifest_sha = staged
    (root / "src" / "fake_stage" / "runner.py").unlink()
    with pytest.raises(StagedHarnessError, match="^Missing staged harness file src/fake_stage/runner.py under "):
        _verify(root, manifest_sha)


def test_a_source_file_added_after_staging_is_refused(staged: tuple[pathlib.Path, str]) -> None:
    root, manifest_sha = staged
    (root / "src" / "fake_stage" / "sub" / "late.py").write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(StagedHarnessError) as caught:
        _verify(root, manifest_sha)
    assert str(caught.value) == "Staged source files missing from the harness manifest: ['src/fake_stage/sub/late.py']"


def test_a_package_the_manifest_does_not_stage_is_refused(staged: tuple[pathlib.Path, str]) -> None:
    root, manifest_sha = staged
    with pytest.raises(StagedHarnessError, match=r"lists no package other_stage \(src/other_stage/__init__.py\)$"):
        verify_staged_harness(
            harness_root=root, manifest_path=root / MANIFEST_NAME, expected_manifest_sha256=manifest_sha,
            packages=("other_stage", "navprobe_harness"),
        )


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("abc  src/a.py", "Malformed sha256sum line"),
        (f"{'A' * 64}  src/a.py", "Malformed sha256sum line"),
        (f"{'a' * 64}", "Malformed sha256sum line"),
        (f"{'a' * 64}  /etc/passwd", "absolute, escapes the root or repeats"),
        (f"{'a' * 64}  src/../../x.py", "absolute, escapes the root or repeats"),
        (f"{'a' * 64}  src/a.py\n{'b' * 64}  src/a.py", "absolute, escapes the root or repeats"),
        ("\n\n", "Empty harness source manifest"),
    ],
)
def test_a_malformed_manifest_is_refused(tmp_path: pathlib.Path, line: str, reason: str) -> None:
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(StagedHarnessError, match=reason):
        parse_manifest(manifest)


def test_staging_refuses_a_directory_that_already_holds_files(staged: tuple[pathlib.Path, str]) -> None:
    root, _ = staged
    with pytest.raises(StagedHarnessError, match="^Refusing to stage into a non-empty directory: "):
        stage_harness(stage_package="fake_stage", out_root=root)


def test_staging_refuses_a_package_outside_a_src_layout(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "flat_stage").mkdir()
    (tmp_path / "flat_stage" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(StagedHarnessError, match="is not in a src/ layout beside a pyproject.toml"):
        stage_harness(stage_package="flat_stage", out_root=tmp_path / "out")


def test_packages_are_accepted_only_when_imported_from_the_staged_root(staged: tuple[pathlib.Path, str]) -> None:
    root, _ = staged
    probe = (
        "import pathlib, sys; from navprobe_harness.staging import verify_staged_packages_loaded; "
        "found = verify_staged_packages_loaded(pathlib.Path(sys.argv[1]), ('fake_stage', 'navprobe_harness')); "
        "print(sorted(str(p) for p in found.values()))"
    )
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(root / "src"), "PYTHONNOUSERSITE": "1"}
    out = subprocess.run([sys.executable, "-c", probe, str(root)], env=env, capture_output=True, text=True, check=True).stdout
    src = (root / "src").resolve()
    assert out.strip() == str(sorted([str(src / "fake_stage" / "__init__.py"), str(src / "navprobe_harness" / "__init__.py")]))

    # This interpreter imported navprobe_harness from the repository, not from the staged root.
    with pytest.raises(StagedHarnessError, match=f"^Module navprobe_harness loaded from .*, outside expected root {src}$"):
        verify_staged_packages_loaded(root, ("navprobe_harness",))
