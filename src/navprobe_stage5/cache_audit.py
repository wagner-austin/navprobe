"""Persisted canonical cache-leaf manifests, deduplicated content-addressed blob store, and cache-chain verifier."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

from navprobe_stage5.schema import EMPTY_CACHE_TREE_SHA256, CacheRoleId

_HEX_CHARS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class CacheSnapshotReceipt:
    """Persisted canonical cache-leaf snapshot bound to a manifest TSV and blob store."""

    entries: int
    tree_sha256: str
    manifest_rel: str


@dataclass(frozen=True)
class CacheChainItem:
    """Minimal uniform view over a train or eval record for Option A cache-chain audit."""

    order: int
    item_id: str
    cache_run_id: str
    cache_cohort_id: str
    cache_role: CacheRoleId
    xdg_init_entries: int
    cuda_init_entries: int
    xdg_pre_sha256: str
    cuda_pre_sha256: str
    xdg_pre_manifest_rel: str
    cuda_pre_manifest_rel: str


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
    """Snapshot cache_dir into a canonical sorted relpath->SHA256 TSV and deduplicated cache_blobs/."""
    root = cache_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Cache directory does not exist: {root}")
    out_res = out_dir.resolve()
    manifest_path = (out_res / manifest_rel).resolve()
    manifests_root = (out_res / "cache_manifests").resolve()
    if not manifest_path.is_relative_to(manifests_root):
        raise ValueError(
            f"Cache manifest path must reside under {manifests_root}: {manifest_path}"
        )
    blobs_dir = out_res / "cache_blobs"

    leaves: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink inside isolated cache dir: {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            raw = p.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            _store_blob_dedup(blobs_dir, digest, raw)
            leaves.append((rel, digest))
    leaves.sort(key=lambda pair: pair[0])

    tsv_bytes = "".join(f"{rel}\t{digest}\n" for rel, digest in leaves).encode("utf-8")
    tree_sha = hashlib.sha256(tsv_bytes).hexdigest()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(tsv_bytes)
    return CacheSnapshotReceipt(
        entries=len(leaves), tree_sha256=tree_sha, manifest_rel=manifest_rel
    )


def verify_persisted_cache_manifest(
    *,
    out_dir: pathlib.Path,
    manifest_rel: str,
    expected_entries: int,
    expected_sha256: str,
) -> list[tuple[str, str]]:
    """Verify persisted canonical cache-leaf TSV digest, sorted entries, and every referenced blob."""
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
        raise ValueError(
            f"Cache manifest SHA-256 mismatch for {manifest_rel}: {actual_sha} != {expected_sha256}"
        )

    lines = raw_bytes.decode("utf-8").splitlines()
    if len(lines) != expected_entries:
        raise ValueError(
            f"Cache manifest leaf count mismatch for {manifest_rel}: {len(lines)} != {expected_entries}"
        )

    parsed: list[tuple[str, str]] = []
    seen_rels: set[str] = set()
    blobs_dir = out_res / "cache_blobs"
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) != 2:
            raise ValueError(f"Malformed cache manifest line in {manifest_rel}: {ln!r}")
        rel, digest = parts[0], parts[1]
        if (
            not rel
            or rel in seen_rels
            or len(digest) != 64
            or any(ch not in _HEX_CHARS for ch in digest)
        ):
            raise ValueError(f"Invalid cache manifest entry in {manifest_rel}: {ln!r}")
        seen_rels.add(rel)
        blob_p = blobs_dir / digest[:2] / digest
        if not blob_p.is_file():
            raise FileNotFoundError(
                f"Missing content-addressed cache leaf blob {digest} for {rel} in {manifest_rel}"
            )
        blob_sha = hashlib.sha256(blob_p.read_bytes()).hexdigest()
        if blob_sha != digest:
            raise ValueError(f"Corrupted cache leaf blob {digest} for {rel}: actual {blob_sha}")
        parsed.append((rel, digest))

    if [r for r, _ in parsed] != sorted(r for r, _ in parsed):
        raise ValueError(f"Cache manifest {manifest_rel} is not canonically sorted by relpath")
    canonical_check = "".join(f"{r}\t{d}\n" for r, d in parsed).encode("utf-8")
    if canonical_check != raw_bytes:
        raise ValueError(f"Cache manifest {manifest_rel} bytes are not canonical TSV")
    return parsed


def verify_segment_cache_chain(
    *,
    segment_name: str,
    host_name: str,
    items: Sequence[CacheChainItem],
    out_dir: pathlib.Path,
    expected_contract_sha256: str,
) -> str:
    """Verify segment preflight receipt, cache chain continuity, persisted manifests, and blobs."""
    preflight_p = out_dir / f"host_preflight_{host_name}_{segment_name}.json"
    if not preflight_p.is_file():
        raise FileNotFoundError(f"Missing mandatory segment preflight receipt: {preflight_p}")
    pre_obj = json.loads(preflight_p.read_text(encoding="utf-8"))
    if not isinstance(pre_obj, dict):
        raise ValueError(f"Malformed segment preflight receipt: {preflight_p}")
    if pre_obj.get("host") != host_name or pre_obj.get("segment") != segment_name:
        raise ValueError(f"Preflight host/segment mismatch in {preflight_p}")
    if pre_obj.get("contract_sha256") != expected_contract_sha256:
        raise ValueError(f"Preflight contract_sha256 mismatch in {preflight_p}")
    if pre_obj.get("planned_item_count") != len(items):
        raise ValueError(
            f"Preflight planned_item_count mismatch in {preflight_p}: "
            f"{pre_obj.get('planned_item_count')!r} != {len(items)}"
        )
    cache_run_id = pre_obj.get("cache_run_id")
    if not isinstance(cache_run_id, str) or not cache_run_id.strip():
        raise ValueError(f"Preflight missing cache_run_id in {preflight_p}")

    chain_p = out_dir / f"host_cache_chain_{host_name}_{segment_name}.json"
    if not chain_p.is_file():
        raise FileNotFoundError(f"Missing mandatory cache chain file: {chain_p}")
    rows = json.loads(chain_p.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != len(items):
        raise ValueError(
            f"Cache chain length mismatch in {chain_p}: expected {len(items)}"
        )

    prev_post_exit: dict[str, tuple[int, str, int, str]] = {}
    for item, row in zip(items, rows, strict=True):
        if not isinstance(row, dict):
            raise ValueError(f"Malformed cache chain row for {item.item_id}")
        if item.cache_run_id != cache_run_id:
            raise ValueError(
                f"Record cache_run_id {item.cache_run_id!r} != preflight {cache_run_id!r} on {item.item_id}"
            )
        if (
            row.get("order") != item.order
            or row.get("item_id") != item.item_id
            or row.get("cache_run_id") != cache_run_id
            or row.get("cache_cohort_id") != item.cache_cohort_id
            or row.get("cache_role") != item.cache_role
        ):
            raise ValueError(f"Cache chain row identity/order/role mismatch on {item.item_id}")

        pre_tuple = (
            row.get("pre_xdg_entries"),
            row.get("pre_xdg_sha256"),
            row.get("pre_xdg_manifest_rel"),
            row.get("pre_cuda_entries"),
            row.get("pre_cuda_sha256"),
            row.get("pre_cuda_manifest_rel"),
        )
        expected_pre = (
            item.xdg_init_entries,
            item.xdg_pre_sha256,
            item.xdg_pre_manifest_rel,
            item.cuda_init_entries,
            item.cuda_pre_sha256,
            item.cuda_pre_manifest_rel,
        )
        if pre_tuple != expected_pre:
            raise ValueError(f"Cache chain pre-snapshot disagrees with record on {item.item_id}")

        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=item.xdg_pre_manifest_rel,
            expected_entries=item.xdg_init_entries,
            expected_sha256=item.xdg_pre_sha256,
        )
        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=item.cuda_pre_manifest_rel,
            expected_entries=item.cuda_init_entries,
            expected_sha256=item.cuda_pre_sha256,
        )

        post_x_n = row.get("post_exit_xdg_entries")
        post_x_sha = row.get("post_exit_xdg_sha256")
        post_x_rel = row.get("post_exit_xdg_manifest_rel")
        post_c_n = row.get("post_exit_cuda_entries")
        post_c_sha = row.get("post_exit_cuda_sha256")
        post_c_rel = row.get("post_exit_cuda_manifest_rel")
        if (
            not isinstance(post_x_n, int)
            or not isinstance(post_x_sha, str)
            or not isinstance(post_x_rel, str)
            or not isinstance(post_c_n, int)
            or not isinstance(post_c_sha, str)
            or not isinstance(post_c_rel, str)
        ):
            raise ValueError(f"Malformed post_exit cache chain fields on {item.item_id}")

        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=post_x_rel,
            expected_entries=post_x_n,
            expected_sha256=post_x_sha,
        )
        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=post_c_rel,
            expected_entries=post_c_n,
            expected_sha256=post_c_sha,
        )

        if item.cache_role == "cohort_first_empty":
            if (
                item.xdg_init_entries,
                item.xdg_pre_sha256,
                item.cuda_init_entries,
                item.cuda_pre_sha256,
            ) != (0, EMPTY_CACHE_TREE_SHA256, 0, EMPTY_CACHE_TREE_SHA256):
                raise ValueError(
                    f"cohort_first_empty item {item.item_id} did not start empty in cache chain"
                )
        else:
            expected_prev = prev_post_exit.get(item.cache_cohort_id)
            actual_pre = (
                item.xdg_init_entries,
                item.xdg_pre_sha256,
                item.cuda_init_entries,
                item.cuda_pre_sha256,
            )
            if expected_prev != actual_pre:
                raise ValueError(
                    f"Broken cohort cache chain before {item.item_id}: "
                    f"expected {expected_prev}, got {actual_pre}"
                )
        prev_post_exit[item.cache_cohort_id] = (post_x_n, post_x_sha, post_c_n, post_c_sha)
    return cache_run_id
