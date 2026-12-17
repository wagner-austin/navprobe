"""Verify a host's cache chain: each cell's caches started where its cohort's previous cell left them.

A host's preflight names its cache run, and its cache chain holds one row per cell with the
leaves of its caches before it ran and after it exited. The first cell of a cohort must start
empty; every later cell must start from the previous cell's post-exit leaves, and every post-exit
manifest the chain names must still match its persisted blobs.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    verify_persisted_cache_manifest,
)

from navprobe_stage4.receipts import CACHE_CHAIN, HOST_PREFLIGHT
from navprobe_stage4.schema import Stage4CellRecord, Stage4CellSpec


def verify_cache_chain_rows(
    *,
    host_name: str,
    host_cells: Sequence[Stage4CellSpec],
    records: Mapping[str, Stage4CellRecord],
    host_dir: pathlib.Path,
    host_run_id: str,
) -> None:
    """Verify host_cache_chain_<host>.json continuity, persisted manifests, and blob integrity for host_cells."""
    chain_p = host_dir / f"host_cache_chain_{host_name}.json"
    if not chain_p.is_file():
        raise FileNotFoundError(f"Missing mandatory host cache chain file: {chain_p}")
    rows = CACHE_CHAIN.validate_json(chain_p.read_bytes())
    if len(rows) != len(host_cells):
        raise ValueError(f"host_cache_chain_{host_name}.json length mismatch: expected {len(host_cells)}")

    prev_post_exit: dict[str, tuple[int, str, int, str]] = {}
    for c, row in zip(host_cells, rows, strict=True):
        rec = records[c.cell_id]
        if rec.cache_run_id != host_run_id:
            raise ValueError(f"Record cache_run_id {rec.cache_run_id!r} != host preflight {host_run_id!r} on {c.cell_id}")
        if (row.execution_order, row.cell_id, row.cache_run_id, row.cache_cohort_id, row.cache_role) != (
            c.execution_order, c.cell_id, host_run_id, c.cache_cohort_id, c.cache_role,
        ):
            raise ValueError(f"Cache chain row identity/order/role mismatch on {c.cell_id}: {row}")

        pre = (row.pre_xdg_entries, row.pre_xdg_sha256, row.pre_cuda_entries, row.pre_cuda_sha256)
        if (*pre, row.pre_xdg_manifest_rel, row.pre_cuda_manifest_rel) != (
            rec.xdg_cache_init_entries,
            rec.xdg_cache_pre_sha256,
            rec.cuda_cache_init_entries,
            rec.cuda_cache_pre_sha256,
            rec.xdg_cache_pre_manifest_rel,
            rec.cuda_cache_pre_manifest_rel,
        ):
            raise ValueError(f"Cache chain pre-snapshot disagrees with worker record on {c.cell_id}")

        verify_persisted_cache_manifest(
            out_dir=host_dir, manifest_rel=row.post_exit_xdg_manifest_rel,
            expected_entries=row.post_exit_xdg_entries, expected_sha256=row.post_exit_xdg_sha256,
        )
        verify_persisted_cache_manifest(
            out_dir=host_dir, manifest_rel=row.post_exit_cuda_manifest_rel,
            expected_entries=row.post_exit_cuda_entries, expected_sha256=row.post_exit_cuda_sha256,
        )

        if c.cache_role == "cohort_first_empty":
            if pre != (0, EMPTY_CACHE_TREE_SHA256, 0, EMPTY_CACHE_TREE_SHA256):
                raise ValueError(f"cohort_first_empty cell {c.cell_id} did not start empty in cache chain")
        else:
            expected_prev = prev_post_exit.get(c.cache_cohort_id)
            if expected_prev != pre:
                raise ValueError(f"Broken cohort cache chain before {c.cell_id}: expected {expected_prev}, got {pre}")
        prev_post_exit[c.cache_cohort_id] = (
            row.post_exit_xdg_entries, row.post_exit_xdg_sha256, row.post_exit_cuda_entries, row.post_exit_cuda_sha256,
        )


def verify_host_cache_chain(
    *,
    host_name: str,
    host_cells: Sequence[Stage4CellSpec],
    records: Mapping[str, Stage4CellRecord],
    host_dir: pathlib.Path,
    expected_contract_sha256: str,
) -> str:
    """Enforce mandatory complete-run host_preflight_<host>.json and host_cache_chain_<host>.json continuity + blob integrity."""
    preflight_p = host_dir / f"host_preflight_{host_name}.json"
    if not preflight_p.is_file():
        raise FileNotFoundError(f"Missing mandatory host preflight receipt: {preflight_p}")
    preflight = HOST_PREFLIGHT.validate_json(preflight_p.read_bytes())
    if preflight.host != host_name:
        raise ValueError(f"Host preflight host mismatch: {preflight.host!r} != {host_name!r}")
    if preflight.contract_sha256 != expected_contract_sha256:
        raise ValueError(
            f"Host preflight contract_sha256 mismatch on {host_name}: "
            f"{preflight.contract_sha256!r} != {expected_contract_sha256!r}"
        )
    if preflight.planned_cell_count != len(host_cells):
        raise ValueError(
            f"Host preflight planned_cell_count mismatch on {host_name}: "
            f"{preflight.planned_cell_count!r} != {len(host_cells)}"
        )

    verify_cache_chain_rows(
        host_name=host_name,
        host_cells=host_cells,
        records=records,
        host_dir=host_dir,
        host_run_id=preflight.cache_run_id,
    )
    return preflight.cache_run_id
