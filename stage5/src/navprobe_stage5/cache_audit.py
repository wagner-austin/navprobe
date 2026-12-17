"""Persisted canonical cache-leaf manifests, deduplicated content-addressed blob store, and cache-chain verifier."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    CacheRoleId,
    verify_persisted_cache_manifest,
)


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
