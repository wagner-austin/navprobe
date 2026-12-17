"""Persisted canonical cache-leaf manifests, deduplicated content-addressed blob store, and mandatory host cache-chain verifier."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence

from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    CacheSnapshotReceipt,
    persist_cache_snapshot,
    verify_persisted_cache_manifest,
)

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
    rows = json.loads(chain_p.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != len(host_cells):
        raise ValueError(f"host_cache_chain_{host_name}.json length mismatch: expected {len(host_cells)}")

    prev_post_exit: dict[str, tuple[int, str, int, str]] = {}
    for c, row in zip(host_cells, rows, strict=True):
        if not isinstance(row, dict):
            raise ValueError(f"Malformed cache chain row on {host_name} for {c.cell_id}")
        rec = records[c.cell_id]
        if rec.cache_run_id != host_run_id:
            raise ValueError(f"Record cache_run_id {rec.cache_run_id!r} != host preflight {host_run_id!r} on {c.cell_id}")
        if (
            row.get("execution_order") != c.execution_order
            or row.get("cell_id") != c.cell_id
            or row.get("cache_run_id") != host_run_id
            or row.get("cache_cohort_id") != c.cache_cohort_id
            or row.get("cache_role") != c.cache_role
        ):
            raise ValueError(f"Cache chain row identity/order/role mismatch on {c.cell_id}: {row}")

        pre_x_n, pre_x_sha, pre_x_rel = row.get("pre_xdg_entries"), row.get("pre_xdg_sha256"), row.get("pre_xdg_manifest_rel")
        pre_c_n, pre_c_sha, pre_c_rel = row.get("pre_cuda_entries"), row.get("pre_cuda_sha256"), row.get("pre_cuda_manifest_rel")
        if (pre_x_n, pre_x_sha, pre_x_rel, pre_c_n, pre_c_sha, pre_c_rel) != (
            rec.xdg_cache_init_entries,
            rec.xdg_cache_pre_sha256,
            rec.xdg_cache_pre_manifest_rel,
            rec.cuda_cache_init_entries,
            rec.cuda_cache_pre_sha256,
            rec.cuda_cache_pre_manifest_rel,
        ):
            raise ValueError(f"Cache chain pre-snapshot disagrees with worker record on {c.cell_id}")

        post_x_n = row.get("post_exit_xdg_entries")
        post_x_sha = row.get("post_exit_xdg_sha256")
        post_x_rel = row.get("post_exit_xdg_manifest_rel")
        post_c_n = row.get("post_exit_cuda_entries")
        post_c_sha = row.get("post_exit_cuda_sha256")
        post_c_rel = row.get("post_exit_cuda_manifest_rel")
        if (
            not isinstance(post_x_n, int) or not isinstance(post_x_sha, str) or not isinstance(post_x_rel, str)
            or not isinstance(post_c_n, int) or not isinstance(post_c_sha, str) or not isinstance(post_c_rel, str)
        ):
            raise ValueError(f"Malformed post_exit cache chain fields on {c.cell_id}")

        verify_persisted_cache_manifest(
            out_dir=host_dir, manifest_rel=post_x_rel, expected_entries=post_x_n, expected_sha256=post_x_sha
        )
        verify_persisted_cache_manifest(
            out_dir=host_dir, manifest_rel=post_c_rel, expected_entries=post_c_n, expected_sha256=post_c_sha
        )

        if c.cache_role == "cohort_first_empty":
            if (pre_x_n, pre_x_sha, pre_c_n, pre_c_sha) != (0, EMPTY_CACHE_TREE_SHA256, 0, EMPTY_CACHE_TREE_SHA256):
                raise ValueError(f"cohort_first_empty cell {c.cell_id} did not start empty in cache chain")
        else:
            expected_prev = prev_post_exit.get(c.cache_cohort_id)
            if expected_prev != (pre_x_n, pre_x_sha, pre_c_n, pre_c_sha):
                raise ValueError(
                    f"Broken cohort cache chain before {c.cell_id}: expected {expected_prev}, got {(pre_x_n, pre_x_sha, pre_c_n, pre_c_sha)}"
                )
        prev_post_exit[c.cache_cohort_id] = (post_x_n, post_x_sha, post_c_n, post_c_sha)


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
    pre_obj = json.loads(preflight_p.read_text(encoding="utf-8"))
    if not isinstance(pre_obj, dict):
        raise ValueError(f"Malformed host preflight receipt: {preflight_p}")
    if pre_obj.get("host") != host_name:
        raise ValueError(f"Host preflight host mismatch: {pre_obj.get('host')!r} != {host_name!r}")
    if pre_obj.get("contract_sha256") != expected_contract_sha256:
        raise ValueError(
            f"Host preflight contract_sha256 mismatch on {host_name}: "
            f"{pre_obj.get('contract_sha256')!r} != {expected_contract_sha256!r}"
        )
    if pre_obj.get("planned_cell_count") != len(host_cells):
        raise ValueError(
            f"Host preflight planned_cell_count mismatch on {host_name}: "
            f"{pre_obj.get('planned_cell_count')!r} != {len(host_cells)}"
        )
    host_run_id = pre_obj.get("cache_run_id")
    if not isinstance(host_run_id, str) or not host_run_id.strip():
        raise ValueError(f"Host preflight receipt missing cache_run_id on {host_name}")

    verify_cache_chain_rows(
        host_name=host_name,
        host_cells=host_cells,
        records=records,
        host_dir=host_dir,
        host_run_id=host_run_id,
    )
    return host_run_id


__all__ = [
    "CacheSnapshotReceipt",
    "persist_cache_snapshot",
    "verify_cache_chain_rows",
    "verify_host_cache_chain",
    "verify_persisted_cache_manifest",
]
