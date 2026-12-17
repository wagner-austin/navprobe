"""The cache store's tree hash, persisted manifests, blob store and cache isolation checks, on real directories."""

from __future__ import annotations

import hashlib
import pathlib

import pytest
from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    persist_cache_snapshot,
    snapshot_cache_dir_leaves,
    verify_isolated_caches,
    verify_persisted_cache_manifest,
)


def _cache(root: pathlib.Path) -> pathlib.Path:
    (root / "kernels" / "b").mkdir(parents=True)
    (root / "kernels" / "b" / "k.cubin").write_bytes(b"\x00cubin")
    (root / "kernels" / "a.meta").write_bytes(b"meta")
    (root / "top.bin").write_bytes(b"top")
    return root


def test_the_tree_hash_is_the_hash_of_the_sorted_relpath_tsv(tmp_path: pathlib.Path) -> None:
    cache = _cache(tmp_path / "xdg")
    tsv = "".join(
        f"{rel}\t{hashlib.sha256(data).hexdigest()}\n"
        for rel, data in sorted([("kernels/a.meta", b"meta"), ("kernels/b/k.cubin", b"\x00cubin"), ("top.bin", b"top")])
    ).encode("utf-8")
    assert snapshot_cache_dir_leaves(cache) == (3, hashlib.sha256(tsv).hexdigest())
    (tmp_path / "empty").mkdir()
    assert snapshot_cache_dir_leaves(tmp_path / "empty") == (0, EMPTY_CACHE_TREE_SHA256)
    assert hashlib.sha256(b"").hexdigest() == EMPTY_CACHE_TREE_SHA256


def test_a_persisted_snapshot_verifies_and_matches_the_live_tree_hash(tmp_path: pathlib.Path) -> None:
    cache = _cache(tmp_path / "xdg")
    out = tmp_path / "out"
    rec = persist_cache_snapshot(cache_dir=cache, out_dir=out, manifest_rel="cache_manifests/c_pre.tsv")
    assert (rec.entries, rec.tree_sha256) == snapshot_cache_dir_leaves(cache)
    rows = verify_persisted_cache_manifest(
        out_dir=out, manifest_rel=rec.manifest_rel, expected_entries=3, expected_sha256=rec.tree_sha256
    )
    assert [r for r, _ in rows] == ["kernels/a.meta", "kernels/b/k.cubin", "top.bin"]
    for _, digest in rows:
        assert hashlib.sha256((out / "cache_blobs" / digest[:2] / digest).read_bytes()).hexdigest() == digest


def test_a_corrupted_blob_or_a_manifest_outside_cache_manifests_is_refused(tmp_path: pathlib.Path) -> None:
    cache = _cache(tmp_path / "xdg")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="must reside under"):
        persist_cache_snapshot(cache_dir=cache, out_dir=out, manifest_rel="elsewhere/c.tsv")
    rec = persist_cache_snapshot(cache_dir=cache, out_dir=out, manifest_rel="cache_manifests/c.tsv")
    digest = hashlib.sha256(b"top").hexdigest()
    (out / "cache_blobs" / digest[:2] / digest).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=f"^Corrupted cache leaf blob {digest} for top.bin"):
        verify_persisted_cache_manifest(out_dir=out, manifest_rel=rec.manifest_rel, expected_entries=3, expected_sha256=rec.tree_sha256)


def test_a_symlink_inside_a_cache_is_refused(tmp_path: pathlib.Path) -> None:
    cache = _cache(tmp_path / "xdg")
    (cache / "link").symlink_to(cache / "top.bin")
    with pytest.raises(ValueError, match="^Unexpected symlink inside isolated cache dir: "):
        snapshot_cache_dir_leaves(cache)


def _env(scratch: pathlib.Path, run_id: str, host: str, cohort: str) -> dict[str, str]:
    base = scratch / "caches" / run_id / host / cohort
    (base / "xdg").mkdir(parents=True)
    (base / "cuda").mkdir(parents=True)
    return {"XDG_CACHE_HOME": str(base / "xdg"), "CUDA_CACHE_PATH": str(base / "cuda")}


def test_isolated_caches_must_sit_at_their_run_host_and_cohort_and_start_empty_when_first(tmp_path: pathlib.Path) -> None:
    env = _env(tmp_path, "run7", "demure", "ALL_PR")
    xdg, cuda, xdg_n, cuda_n, xdg_sha, cuda_sha, run_id = verify_isolated_caches(
        env, scratch_root=tmp_path, expected_host="demure", expected_cohort_id="ALL_PR", cache_role="cohort_first_empty"
    )
    assert (xdg.name, cuda.name, xdg_n, cuda_n, run_id) == ("xdg", "cuda", 0, 0, "run7")
    assert xdg_sha == cuda_sha == EMPTY_CACHE_TREE_SHA256

    with pytest.raises(ValueError, match=r"^Cache cohort mismatch: got \(run7, demure, ALL_PR\) != expected \(\*, lavender, ALL_PR\)$"):
        verify_isolated_caches(env, scratch_root=tmp_path, expected_host="lavender", expected_cohort_id="ALL_PR", cache_role="cohort_reuse")

    (pathlib.Path(env["XDG_CACHE_HOME"]) / "k.bin").write_bytes(b"k")
    with pytest.raises(ValueError, match="^cohort_first_empty caches must start empty: "):
        verify_isolated_caches(env, scratch_root=tmp_path, expected_host="demure", expected_cohort_id="ALL_PR", cache_role="cohort_first_empty")
    assert verify_isolated_caches(
        env, scratch_root=tmp_path, expected_host="demure", expected_cohort_id="ALL_PR", cache_role="cohort_reuse"
    )[2] == 1
