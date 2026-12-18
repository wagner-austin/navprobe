"""Isolated XDG/CUDA cache directories: their canonical leaf manifests and content-addressed blob store.

A cache tree is summarized as a TSV of ``relpath<TAB>sha256`` lines sorted by POSIX relpath,
and its tree hash is the SHA-256 of those bytes, so an empty tree hashes to the SHA-256 of
nothing. The per-stage cache-chain verifiers read the manifests and blobs written here.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

CacheRoleId = Literal["cohort_first_empty", "cohort_reuse"]
EMPTY_CACHE_TREE_SHA256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FORBIDDEN_CUDA_JIT_ENV_VARS: tuple[str, ...] = (
    "CUDA_FORCE_PTX_JIT",
    "CUDA_DISABLE_PTX_JIT",
    "CUDA_CACHE_DISABLE",
    "WARP_CACHE_PATH",
)


def refuse_forbidden_cuda_jit_env(env: Mapping[str, str]) -> tuple[str, ...]:
    """Fail closed if any inherited CUDA JIT override or conflicting Warp cache env var is present."""
    present = [name for name in FORBIDDEN_CUDA_JIT_ENV_VARS if name in env]
    if present:
        raise ValueError(f"Forbidden inherited CUDA/Warp cache or JIT override env vars present: {present}")
    return FORBIDDEN_CUDA_JIT_ENV_VARS

_HEX_CHARS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class CacheSnapshotReceipt:
    """Persisted canonical cache-leaf snapshot bound to a manifest TSV and content-addressed blob store."""

    entries: int
    tree_sha256: str
    manifest_rel: str


def _cache_leaves(cache_dir: pathlib.Path) -> list[tuple[pathlib.Path, str]]:
    """Every regular file under cache_dir with its POSIX relpath, sorted by relpath; a symlink is refused."""
    root = cache_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Cache directory does not exist: {root}")
    leaves: list[tuple[pathlib.Path, str]] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink inside isolated cache dir: {p}")
        if p.is_file():
            leaves.append((p, p.relative_to(root).as_posix()))
    leaves.sort(key=lambda pair: pair[1])
    return leaves


def _manifest_bytes(rows: list[tuple[str, str]]) -> bytes:
    return "".join(f"{rel}\t{digest}\n" for rel, digest in rows).encode("utf-8")


def snapshot_cache_dir_leaves(cache_dir: pathlib.Path) -> tuple[int, str]:
    """Return (leaf_file_count, canonical_sha256) over all regular files under cache_dir sorted by POSIX relpath."""
    rows = [(rel, hashlib.sha256(p.read_bytes()).hexdigest()) for p, rel in _cache_leaves(cache_dir)]
    return len(rows), hashlib.sha256(_manifest_bytes(rows)).hexdigest()


def _store_blob_dedup(blobs_dir: pathlib.Path, digest: str, payload: bytes) -> None:
    sub = blobs_dir / digest[:2]
    dst = sub / digest
    if dst.is_file():
        return
    sub.mkdir(parents=True, exist_ok=True)
    tmp = sub / f".{digest}.{os.getpid()}.tmp"
    tmp.write_bytes(payload)
    os.replace(tmp, dst)


def persist_cache_snapshot(
    *,
    cache_dir: pathlib.Path,
    out_dir: pathlib.Path,
    manifest_rel: str,
) -> CacheSnapshotReceipt:
    """Snapshot cache_dir into a canonical sorted relpath->SHA256 TSV and deduplicated content-addressed cache_blobs/."""
    if not cache_dir.resolve().is_dir():
        raise ValueError(f"Cache directory does not exist: {cache_dir.resolve()}")
    out_res = out_dir.resolve()
    manifest_path = (out_res / manifest_rel).resolve()
    manifests_root = (out_res / "cache_manifests").resolve()
    if not manifest_path.is_relative_to(manifests_root):
        raise ValueError(f"Cache manifest path must reside under {manifests_root}: {manifest_path}")
    blobs_dir = out_res / "cache_blobs"

    rows: list[tuple[str, str]] = []
    for p, rel in _cache_leaves(cache_dir):
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        _store_blob_dedup(blobs_dir, digest, raw)
        rows.append((rel, digest))

    tsv_bytes = _manifest_bytes(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(tsv_bytes)
    return CacheSnapshotReceipt(
        entries=len(rows), tree_sha256=hashlib.sha256(tsv_bytes).hexdigest(), manifest_rel=manifest_rel
    )


def verify_persisted_cache_manifest(
    *,
    out_dir: pathlib.Path,
    manifest_rel: str,
    expected_entries: int,
    expected_sha256: str,
) -> list[tuple[str, str]]:
    """Verify persisted canonical cache-leaf TSV digest, sorted unique entries, and every referenced blob in cache_blobs/."""
    out_res = out_dir.resolve()
    manifests_root = (out_res / "cache_manifests").resolve()
    manifest_path = (out_res / manifest_rel).resolve()
    if not manifest_path.is_relative_to(manifests_root):
        raise ValueError(f"Cache manifest path escapes cache_manifests/: {manifest_rel!r}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing persisted cache manifest: {manifest_path}")

    raw_bytes = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"Cache manifest SHA-256 mismatch for {manifest_rel}: {actual_sha} != {expected_sha256}")

    lines = raw_bytes.decode("utf-8").splitlines()
    if len(lines) != expected_entries:
        raise ValueError(f"Cache manifest leaf count mismatch for {manifest_rel}: {len(lines)} != {expected_entries}")

    parsed: list[tuple[str, str]] = []
    seen_rels: set[str] = set()
    blobs_dir = out_res / "cache_blobs"
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) != 2:
            raise ValueError(f"Malformed cache manifest line in {manifest_rel}: {ln!r}")
        rel, digest = parts[0], parts[1]
        if not rel or rel in seen_rels or len(digest) != 64 or any(ch not in _HEX_CHARS for ch in digest):
            raise ValueError(f"Invalid cache manifest entry in {manifest_rel}: {ln!r}")
        seen_rels.add(rel)
        blob_p = blobs_dir / digest[:2] / digest
        if not blob_p.is_file():
            raise FileNotFoundError(f"Missing content-addressed cache leaf blob {digest} for {rel} in {manifest_rel}")
        blob_sha = hashlib.sha256(blob_p.read_bytes()).hexdigest()
        if blob_sha != digest:
            raise ValueError(f"Corrupted cache leaf blob {digest} for {rel}: actual {blob_sha}")
        parsed.append((rel, digest))

    if [r for r, _ in parsed] != sorted(r for r, _ in parsed):
        raise ValueError(f"Cache manifest {manifest_rel} is not canonically sorted by relpath")
    if _manifest_bytes(parsed) != raw_bytes:
        raise ValueError(f"Cache manifest {manifest_rel} bytes are not canonical TSV")
    return parsed


def verify_isolated_caches(
    env: Mapping[str, str],
    *,
    scratch_root: pathlib.Path,
    expected_host: str,
    expected_cohort_id: str,
    cache_role: CacheRoleId,
) -> tuple[pathlib.Path, pathlib.Path, int, int, str, str, str]:
    """Verify run+host+cohort isolated XDG/CUDA caches under scratch_root/caches and return leaf counts, hashes, and run_id."""
    raw_xdg = env.get("XDG_CACHE_HOME", "").strip()
    raw_cuda = env.get("CUDA_CACHE_PATH", "").strip()
    if not raw_xdg or not raw_cuda:
        raise ValueError(f"Missing XDG_CACHE_HOME={raw_xdg!r} or CUDA_CACHE_PATH={raw_cuda!r}")
    caches_root = (scratch_root / "caches").resolve()
    xdg_p = pathlib.Path(raw_xdg).resolve()
    cuda_p = pathlib.Path(raw_cuda).resolve()
    if not xdg_p.is_relative_to(caches_root) or not cuda_p.is_relative_to(caches_root):
        raise ValueError(f"Cache dirs must reside under {caches_root}: xdg={xdg_p}, cuda={cuda_p}")
    xdg_rel = xdg_p.relative_to(caches_root).parts
    cuda_rel = cuda_p.relative_to(caches_root).parts
    if len(xdg_rel) != 4 or len(cuda_rel) != 4:
        raise ValueError(f"Cache paths must match caches/<run_id>/<host>/<cohort>/(xdg|cuda): {xdg_rel}, {cuda_rel}")
    if xdg_rel[:3] != cuda_rel[:3] or xdg_rel[3] != "xdg" or cuda_rel[3] != "cuda":
        raise ValueError(f"Mismatched XDG/CUDA cache cohort paths: {xdg_rel} vs {cuda_rel}")
    run_id, path_host, path_cohort = xdg_rel[0], xdg_rel[1], xdg_rel[2]
    if not run_id or path_host != expected_host or path_cohort != expected_cohort_id:
        raise ValueError(
            f"Cache cohort mismatch: got ({run_id}, {path_host}, {path_cohort}) "
            f"!= expected (*, {expected_host}, {expected_cohort_id})"
        )
    if not xdg_p.is_dir() or not cuda_p.is_dir():
        raise ValueError(f"Cache dirs must exist: xdg={xdg_p}, cuda={cuda_p}")
    xdg_n, xdg_sha = snapshot_cache_dir_leaves(xdg_p)
    cuda_n, cuda_sha = snapshot_cache_dir_leaves(cuda_p)
    if cache_role == "cohort_first_empty" and (
        xdg_n != 0 or cuda_n != 0 or xdg_sha != EMPTY_CACHE_TREE_SHA256 or cuda_sha != EMPTY_CACHE_TREE_SHA256
    ):
        raise ValueError(
            f"cohort_first_empty caches must start empty: xdg=({xdg_n},{xdg_sha[:12]}), cuda=({cuda_n},{cuda_sha[:12]})"
        )
    return xdg_p, cuda_p, xdg_n, cuda_n, xdg_sha, cuda_sha, run_id
