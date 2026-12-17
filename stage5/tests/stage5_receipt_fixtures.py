"""Stage 5 receipts for tests, built through the same models the orchestrator writes them with."""

from __future__ import annotations

import pathlib

from navprobe_harness.cache_store import CacheRoleId, CacheSnapshotReceipt
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.receipts import (
    Stage5CacheChainRow,
    Stage5SegmentPreflight,
    render_segment_preflight,
)
from navprobe_stage5.schema import (
    GpuTelemetrySnapshot,
    HostLimits,
    SegmentId,
    VramGuardVerdict,
)

DIPHTHERIA_GPU_UUID = HostLimits(segment_wall_caps_minutes={}).gpu_uuid


def clean_telemetry() -> GpuTelemetrySnapshot:
    """An idle 12 GiB GPU whose used, free and reserved memory add up to its total."""
    return GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00+00:00",
        gpu_uuid=DIPHTHERIA_GPU_UUID, sm_clock_mhz=1200, mem_clock_mhz=6000, temp_c=42, power_w=25.0, gpu_util_pct=0,
        mem_used_mib=100.0, mem_free_mib=11000.0, mem_reserved_mib=900.0, mem_total_mib=12000.0,
        accounting_residual_mib=0.0, telemetry_ok=True, unavailable_fields=(), error="",
    )


def write_segment_preflight(
    out_dir: pathlib.Path,
    *,
    segment: SegmentId,
    contract_sha256: str,
    cache_run_id: str,
    planned_item_count: int,
    harness_source_manifest_sha256: str = "c" * 64,
    venv_installed_tree_sha256: str = "1" * 64,
) -> tuple[str, str]:
    """Write host_preflight_diphtheria_<segment>.json and return its archive-relative path and SHA-256."""
    rel = f"host_preflight_diphtheria_{segment}.json"
    preflight = Stage5SegmentPreflight(
        schema_version="stage5_segment_preflight_v2",
        captured_utc_iso="2026-12-13T00:00:00+00:00",
        host="diphtheria",
        gpu_uuid=DIPHTHERIA_GPU_UUID,
        segment=segment,
        cache_run_id=cache_run_id,
        contract_sha256=contract_sha256,
        harness_source_manifest_sha256=harness_source_manifest_sha256,
        venv_root="/venv",
        venv_leaf_count=0,
        venv_installed_tree_sha256=venv_installed_tree_sha256,
        planned_item_count=planned_item_count,
        resident_compute_apps=(),
        telemetry_pre=clean_telemetry(),
        vram_pre=VramGuardVerdict(
            passed=True, host="diphtheria", phase="prelaunch", total_device_used_mib=100.0,
            total_device_free_mib=11000.0, wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="segment_preflight", reasons=(),
        ),
    )
    (out_dir / rel).write_bytes(render_segment_preflight(preflight))
    return rel, sha256_file(out_dir / rel)


def cache_chain_row(
    *,
    order: int,
    item_id: str,
    cache_run_id: str,
    cache_cohort_id: str,
    cache_role: CacheRoleId,
    pre: tuple[CacheSnapshotReceipt, CacheSnapshotReceipt],
    post_exit: tuple[CacheSnapshotReceipt, CacheSnapshotReceipt],
) -> Stage5CacheChainRow:
    """One chain row from an item's (XDG, CUDA) cache snapshots before launch and after exit."""
    (pre_x, pre_c), (post_x, post_c) = pre, post_exit
    return Stage5CacheChainRow(
        order=order, item_id=item_id, cache_run_id=cache_run_id,
        cache_cohort_id=cache_cohort_id, cache_role=cache_role,
        pre_xdg_entries=pre_x.entries, pre_xdg_sha256=pre_x.tree_sha256, pre_xdg_manifest_rel=pre_x.manifest_rel,
        pre_cuda_entries=pre_c.entries, pre_cuda_sha256=pre_c.tree_sha256, pre_cuda_manifest_rel=pre_c.manifest_rel,
        post_exit_xdg_entries=post_x.entries, post_exit_xdg_sha256=post_x.tree_sha256,
        post_exit_xdg_manifest_rel=post_x.manifest_rel,
        post_exit_cuda_entries=post_c.entries, post_exit_cuda_sha256=post_c.tree_sha256,
        post_exit_cuda_manifest_rel=post_c.manifest_rel,
        elapsed_s=1.0, peak_device_used_mib=100.0,
    )
