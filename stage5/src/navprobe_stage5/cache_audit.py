"""Stage 5 segment cache-chain verifier: the preflight, the chain rows and every persisted manifest they name."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    CacheRoleId,
    verify_persisted_cache_manifest,
)

from navprobe_stage5.receipts import CACHE_CHAIN, Stage5SegmentPreflight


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
    preflight = Stage5SegmentPreflight.model_validate_json(preflight_p.read_text(encoding="utf-8"))
    if preflight.host != host_name or preflight.segment != segment_name:
        raise ValueError(f"Preflight host/segment mismatch in {preflight_p}")
    if preflight.contract_sha256 != expected_contract_sha256:
        raise ValueError(f"Preflight contract_sha256 mismatch in {preflight_p}")
    if preflight.planned_item_count != len(items):
        raise ValueError(
            f"Preflight planned_item_count mismatch in {preflight_p}: "
            f"{preflight.planned_item_count} != {len(items)}"
        )
    cache_run_id = preflight.cache_run_id

    chain_p = out_dir / f"host_cache_chain_{host_name}_{segment_name}.json"
    if not chain_p.is_file():
        raise FileNotFoundError(f"Missing mandatory cache chain file: {chain_p}")
    rows = CACHE_CHAIN.validate_json(chain_p.read_text(encoding="utf-8"))
    if len(rows) != len(items):
        raise ValueError(
            f"Cache chain length mismatch in {chain_p}: expected {len(items)}"
        )

    prev_post_exit: dict[str, tuple[int, str, int, str]] = {}
    for item, row in zip(items, rows, strict=True):
        if item.cache_run_id != cache_run_id:
            raise ValueError(
                f"Record cache_run_id {item.cache_run_id!r} != preflight {cache_run_id!r} on {item.item_id}"
            )
        if (
            row.order != item.order
            or row.item_id != item.item_id
            or row.cache_run_id != cache_run_id
            or row.cache_cohort_id != item.cache_cohort_id
            or row.cache_role != item.cache_role
        ):
            raise ValueError(f"Cache chain row identity/order/role mismatch on {item.item_id}")

        pre_tuple = (
            row.pre_xdg_entries,
            row.pre_xdg_sha256,
            row.pre_xdg_manifest_rel,
            row.pre_cuda_entries,
            row.pre_cuda_sha256,
            row.pre_cuda_manifest_rel,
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

        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=row.post_exit_xdg_manifest_rel,
            expected_entries=row.post_exit_xdg_entries,
            expected_sha256=row.post_exit_xdg_sha256,
        )
        verify_persisted_cache_manifest(
            out_dir=out_dir,
            manifest_rel=row.post_exit_cuda_manifest_rel,
            expected_entries=row.post_exit_cuda_entries,
            expected_sha256=row.post_exit_cuda_sha256,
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
        prev_post_exit[item.cache_cohort_id] = (
            row.post_exit_xdg_entries,
            row.post_exit_xdg_sha256,
            row.post_exit_cuda_entries,
            row.post_exit_cuda_sha256,
        )
    return cache_run_id
