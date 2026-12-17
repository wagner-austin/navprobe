"""The staged harness a measurement run executes: how it is written, and how a launch checks it.

A run executes a frozen copy of the harness source, never the working tree. Staging copies a
stage package and navprobe_harness into ``<root>/src/`` with the stage project's
pyproject.toml, and writes ``<root>/harness_source_SHA256SUMS.txt``: one
``<sha256>  <path relative to root>`` line per file, sorted by path. Workers then run with
``PYTHONPATH=<root>/src`` and nothing else on it.

Before anything runs, a launch checks three things: the manifest's own hash is the one the
contract names, every listed file still has its hash, and the manifest lists every source
file of each staged package, so code added after staging cannot run unhashed. Inside the
worker it also checks that each staged package was imported from ``<root>/src``.

Stage it with:

    python -m navprobe_harness.staging --stage-package navprobe_stage4 --out <root>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import pathlib
import sys
from collections.abc import Sequence

from navprobe_harness.sha256sums import (
    Sha256SumsEntry,
    parse_sha256sums,
    render_sha256sums,
)

MANIFEST_NAME = "harness_source_SHA256SUMS.txt"
HARNESS_PACKAGE = "navprobe_harness"


class StagedHarnessError(RuntimeError):
    """The staged harness is not the one the contract names, or a staged file was changed, added or lost."""


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_dir(package: str) -> pathlib.Path:
    """A top-level package's source directory, found from its import spec without importing it."""
    spec = importlib.util.find_spec(package)
    if spec is None or spec.submodule_search_locations is None:
        raise StagedHarnessError(f"{package!r} is not an importable package in this environment")
    return pathlib.Path(next(iter(spec.submodule_search_locations))).resolve()


def _package_sources(package_dir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in package_dir.rglob("*.py") if "__pycache__" not in p.parts)


def staged_packages(stage_package: str) -> tuple[str, str]:
    """The packages a stage's run stages: the stage package and the shared harness."""
    return (stage_package, HARNESS_PACKAGE)


def stage_harness(*, stage_package: str, out_root: pathlib.Path) -> str:
    """Copy the stage package, navprobe_harness and the stage's pyproject.toml into out_root; return the manifest SHA-256."""
    if out_root.exists() and any(out_root.iterdir()):
        raise StagedHarnessError(f"Refusing to stage into a non-empty directory: {out_root}")
    stage_dir = _package_dir(stage_package)
    pyproject = stage_dir.parent.parent / "pyproject.toml"
    if stage_dir.parent.name != "src" or not pyproject.is_file():
        raise StagedHarnessError(f"{stage_package} is not in a src/ layout beside a pyproject.toml: {stage_dir}")
    copies: list[tuple[pathlib.Path, str]] = [(pyproject, "pyproject.toml")]
    for package in staged_packages(stage_package):
        package_dir = _package_dir(package)
        copies.extend((src, f"src/{package}/{src.relative_to(package_dir).as_posix()}") for src in _package_sources(package_dir))
    entries: list[Sha256SumsEntry] = []
    for src, rel in copies:
        payload = src.read_bytes()
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)
        entries.append(Sha256SumsEntry(sha256=hashlib.sha256(payload).hexdigest(), rel=rel))
    manifest = render_sha256sums(entries)
    (out_root / MANIFEST_NAME).write_bytes(manifest)
    return hashlib.sha256(manifest).hexdigest()


def verify_staged_harness(
    *,
    harness_root: pathlib.Path,
    manifest_path: pathlib.Path,
    expected_manifest_sha256: str,
    packages: Sequence[str],
) -> str:
    """Check the manifest's hash, every listed file's hash, and that it lists every staged source file of packages."""
    manifest_sha = _sha256_file(manifest_path)
    if manifest_sha != expected_manifest_sha256:
        raise StagedHarnessError(f"Harness manifest SHA-256 mismatch: {manifest_sha} != {expected_manifest_sha256}")
    root = harness_root.resolve()
    entries = parse_sha256sums(manifest_path)
    for entry in entries:
        target = root / entry.rel
        if not target.is_file():
            raise StagedHarnessError(f"Missing staged harness file {entry.rel} under {root}")
        actual = _sha256_file(target)
        if actual != entry.sha256:
            raise StagedHarnessError(f"Staged harness file hash mismatch on {entry.rel}: {actual} != {entry.sha256}")
    listed = {entry.rel for entry in entries}
    for package in packages:
        package_dir = root / "src" / package
        if f"src/{package}/__init__.py" not in listed:
            raise StagedHarnessError(f"Staged harness manifest lists no package {package} (src/{package}/__init__.py)")
        on_disk = [p.relative_to(root).as_posix() for p in _package_sources(package_dir)]
        unlisted = [rel for rel in on_disk if rel not in listed]
        if unlisted:
            raise StagedHarnessError(f"Staged source files missing from the harness manifest: {unlisted}")
    return manifest_sha


def verify_module_under_root(mod_file: str | None, expected_root: pathlib.Path, label: str) -> pathlib.Path:
    """Reject module-origin hijacking via inherited PYTHONPATH by verifying __file__ sits under expected_root."""
    if not mod_file:
        raise StagedHarnessError(f"Module {label} has no __file__ attribute")
    resolved = pathlib.Path(mod_file).resolve()
    root_res = expected_root.resolve()
    if not resolved.is_relative_to(root_res):
        raise StagedHarnessError(f"Module {label} loaded from {resolved}, outside expected root {root_res}")
    return resolved


def verify_staged_packages_loaded(harness_root: pathlib.Path, packages: Sequence[str]) -> dict[str, pathlib.Path]:
    """Each staged package as this interpreter imported it, refused unless it came from <harness_root>/src."""
    return {
        package: verify_module_under_root(
            getattr(importlib.import_module(package), "__file__", None), harness_root / "src", package
        )
        for package in packages
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage a frozen harness copy for one Stage 4 or Stage 5 run")
    ap.add_argument("--stage-package", required=True, choices=("navprobe_stage4", "navprobe_stage5"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    manifest_sha = stage_harness(stage_package=args.stage_package, out_root=args.out)
    print(f"{manifest_sha}  {args.out / MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
