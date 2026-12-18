"""Shared Stage 5 live worker lifecycle helpers: preflight/cache/telemetry guards and failure receipts."""

from __future__ import annotations

import datetime
import os
import pathlib
from collections.abc import Callable
from dataclasses import dataclass

from navprobe_harness.cache_store import (
    CacheRoleId,
    CacheSnapshotReceipt,
    persist_cache_snapshot,
    verify_isolated_caches,
)

from navprobe_stage5.cuda_extension_schema import ExtensionSegmentId
from navprobe_stage5.guards import capture_gpu_telemetry, evaluate_dual_vram_guard
from navprobe_stage5.io_utils import HealthAbortError
from navprobe_stage5.provenance_audit import verify_preflight_receipt_on_disk
from navprobe_stage5.schema import (
    FailureReceipt,
    GpuTelemetrySnapshot,
    HostLimits,
    PhysicalWitnessVerdict,
    Stage5Contract,
    VramGuardVerdict,
)

TelemetryProvider = Callable[[str, float], GpuTelemetrySnapshot]


def default_telemetry_provider(gpu_uuid: str, tolerance_mib: float) -> GpuTelemetrySnapshot:
    return capture_gpu_telemetry(gpu_uuid, tolerance_mib=tolerance_mib)


@dataclass(frozen=True)
class WorkerPreRunContext:
    xdg_dir: pathlib.Path
    cuda_dir: pathlib.Path
    xdg_init_entries: int
    cuda_init_entries: int
    xdg_pre_sha256: str
    cuda_pre_sha256: str
    cache_run_id: str
    xdg_pre_rec: CacheSnapshotReceipt
    cuda_pre_rec: CacheSnapshotReceipt
    telemetry_pre: GpuTelemetrySnapshot


@dataclass(frozen=True)
class WorkerPostRunContext:
    telemetry_post: GpuTelemetrySnapshot
    vram_guard_post: VramGuardVerdict
    xdg_post_rec: CacheSnapshotReceipt
    cuda_post_rec: CacheSnapshotReceipt
    mj_fatal_or_unknown_union: int
    failure_reasons: tuple[str, ...]


def write_worker_failure_receipt(
    *,
    out_dir: pathlib.Path,
    segment: str,
    item_id: str,
    failed_phase: str,
    exc: Exception,
) -> None:
    fail_dir = out_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    partial_rel = exc.partial_prefix_rel if isinstance(exc, HealthAbortError) else None
    partial_upds = exc.updates_completed if isinstance(exc, HealthAbortError) else 0
    partial_steps = exc.steps_completed if isinstance(exc, HealthAbortError) else 0
    rec = FailureReceipt(
        utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        segment=segment,
        item_id=item_id,
        failed_phase=failed_phase,
        reason=f"{type(exc).__name__}:{exc}",
        partial_prefix_rel=partial_rel,
        partial_updates_completed=partial_upds,
        partial_steps_completed=partial_steps,
    )
    (fail_dir / f"{item_id}_worker_failure_receipt.json").write_text(
        rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def prepare_worker_run(
    *,
    contract: Stage5Contract,
    contract_sha: str,
    preflight_rel: str,
    preflight_sha: str,
    segment: ExtensionSegmentId,
    item_id: str,
    cache_cohort_id: str,
    cache_role: CacheRoleId,
    scratch_root: pathlib.Path,
    out_dir: pathlib.Path,
    expected_harness_manifest_sha256: str | None = None,
    expected_venv_installed_tree_sha256: str | None = None,
    telemetry_fn: TelemetryProvider = default_telemetry_provider,
) -> WorkerPreRunContext:
    """Verify preflight receipt, isolated caches, and prelaunch VRAM guard before GPU init."""
    limits = contract.host_limits
    verify_preflight_receipt_on_disk(
        out_dir=out_dir,
        preflight_rel=preflight_rel,
        expected_preflight_sha256=preflight_sha,
        contract=contract,
        contract_sha256=contract_sha,
        expected_segment=segment,
        expected_harness_manifest_sha256=expected_harness_manifest_sha256,
        expected_venv_installed_tree_sha256=expected_venv_installed_tree_sha256,
    )
    xdg_p, cuda_p, xdg_init, cuda_init, xdg_pre_sha, cuda_pre_sha, cache_run_id = (
        verify_isolated_caches(
            os.environ,
            scratch_root=scratch_root,
            expected_host=limits.host,
            expected_cohort_id=cache_cohort_id,
            cache_role=cache_role,
        )
    )
    xdg_pre_rec = persist_cache_snapshot(
        cache_dir=xdg_p,
        out_dir=out_dir,
        manifest_rel=f"cache_manifests/{item_id}_worker_pre_xdg_leaves.tsv",
    )
    cuda_pre_rec = persist_cache_snapshot(
        cache_dir=cuda_p,
        out_dir=out_dir,
        manifest_rel=f"cache_manifests/{item_id}_worker_pre_cuda_leaves.tsv",
    )
    tel_pre = telemetry_fn(limits.gpu_uuid, limits.mem_accounting_tolerance_mib)
    vram_pre = evaluate_dual_vram_guard(
        limits=limits,
        phase="prelaunch",
        telemetry=tel_pre,
        wp_pool_highwater_mib=0.0,
        wp_pool_highwater_source="prelaunch_zero",
    )
    if not vram_pre.passed:
        raise RuntimeError(f"Prelaunch VRAM guard failed: {vram_pre.reasons}")
    return WorkerPreRunContext(
        xdg_dir=xdg_p,
        cuda_dir=cuda_p,
        xdg_init_entries=xdg_init,
        cuda_init_entries=cuda_init,
        xdg_pre_sha256=xdg_pre_sha,
        cuda_pre_sha256=cuda_pre_sha,
        cache_run_id=cache_run_id,
        xdg_pre_rec=xdg_pre_rec,
        cuda_pre_rec=cuda_pre_rec,
        telemetry_pre=tel_pre,
    )


def finalize_worker_run(
    *,
    limits: HostLimits,
    pre_ctx: WorkerPreRunContext,
    item_id: str,
    out_dir: pathlib.Path,
    pool_mib: float,
    pool_src: str,
    physical_witness: PhysicalWitnessVerdict,
    warp_error_union: int,
    all_finite: bool,
    nonfinite_label: str,
    telemetry_fn: TelemetryProvider = default_telemetry_provider,
) -> WorkerPostRunContext:
    """Capture post-run telemetry, VRAM verdict, cache snapshots, and aggregate fail-closed reasons."""
    tel_post = telemetry_fn(limits.gpu_uuid, limits.mem_accounting_tolerance_mib)
    vram_post = evaluate_dual_vram_guard(
        limits=limits,
        phase="post_run",
        telemetry=tel_post,
        wp_pool_highwater_mib=pool_mib,
        wp_pool_highwater_source=pool_src,
    )
    xdg_post_rec = persist_cache_snapshot(
        cache_dir=pre_ctx.xdg_dir,
        out_dir=out_dir,
        manifest_rel=f"cache_manifests/{item_id}_worker_post_xdg_leaves.tsv",
    )
    cuda_post_rec = persist_cache_snapshot(
        cache_dir=pre_ctx.cuda_dir,
        out_dir=out_dir,
        manifest_rel=f"cache_manifests/{item_id}_worker_post_cuda_leaves.tsv",
    )
    ov_sum = physical_witness.mj_overflow_summary
    mj_bad_u = ov_sum.fatal_known_union | ov_sum.unknown_bits_union
    fails: list[str] = []
    if ov_sum.has_fatal_or_unknown_or_negative:
        fails.append(
            f"mj_fatal_or_unknown_overflow:fatal=0x{ov_sum.fatal_known_union:x},"
            f"unknown=0x{ov_sum.unknown_bits_union:x},neg={ov_sum.negative_entry_count}"
        )
    if warp_error_union != 0:
        fails.append(f"warp_error_union={warp_error_union}")
    if not all_finite:
        fails.append(nonfinite_label)
    if not physical_witness.passed:
        fails.append(f"physical_witness_failed:{physical_witness.errors}")
    if not vram_post.passed:
        fails.append(f"vram_post_failed:{vram_post.reasons}")
    return WorkerPostRunContext(
        telemetry_post=tel_post,
        vram_guard_post=vram_post,
        xdg_post_rec=xdg_post_rec,
        cuda_post_rec=cuda_post_rec,
        mj_fatal_or_unknown_union=mj_bad_u,
        failure_reasons=tuple(fails),
    )
