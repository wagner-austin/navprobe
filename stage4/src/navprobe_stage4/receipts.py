"""The receipt files a Stage 4 run writes beside its cell records.

Per cell: preflight provenance, failure, VRAM stop and timeout. Per host: the preflight taken
before the first cell, the cache chain row appended after each cell, and a continuation
segment's run summary. Each file is written from its model and read back through it.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from typing import Annotated, Literal

from navprobe_harness.cache_store import CacheRoleId
from navprobe_harness.gpu_host import ResidentComputeProcess
from pydantic import Field, TypeAdapter

from navprobe_stage4.schema import (
    ExecutionPhaseId,
    GpuTelemetrySnapshot,
    HostId,
    SceneId,
    Sha256Hex,
    StackId,
    Stage4EdgeVerdict,
    StrictStage4Model,
)

CacheRunId = Annotated[str, Field(pattern=r"\S")]


class HostPreflight(StrictStage4Model):
    """What a host recorded before its first cell: its GPU's resident processes and telemetry, the run's cache id and caps."""

    host: HostId
    gpu_uuid: str
    cache_run_id: CacheRunId
    contract_sha256: Sha256Hex
    captured_utc_iso: str
    resident_compute_apps: tuple[ResidentComputeProcess, ...]
    telemetry: GpuTelemetrySnapshot
    planned_cell_count: int = Field(gt=0)
    host_wall_cap_minutes: int = Field(gt=0)
    max_total_device_used_mib: float = Field(gt=0.0)
    vram_poll_interval_s: float = Field(gt=0.0)
    max_retries: int = Field(ge=0)


class Stage4HostPreflight(HostPreflight):
    """host_preflight_<host>.json of a full host run, which also states its VRAM monitor's limits and its cache policy."""

    vram_monitor_scope_note: str
    cache_policy: str


class Stage4SegmentPreflight(HostPreflight):
    """host_preflight_<host>.json of a continuation segment, which names its segment and execution phase."""

    segment_id: str
    execution_phase: ExecutionPhaseId


# Either preflight, told apart by its fields.
HOST_PREFLIGHT: TypeAdapter[Stage4HostPreflight | Stage4SegmentPreflight] = TypeAdapter(
    Stage4HostPreflight | Stage4SegmentPreflight
)


class Stage4CacheChainRow(StrictStage4Model):
    """One row of host_cache_chain_<host>.json: a cell's cache cohort, and its caches' leaves before it ran and after it exited."""

    execution_order: int = Field(ge=0)
    cell_id: str
    cache_run_id: CacheRunId
    cache_cohort_id: str
    cache_role: CacheRoleId
    pre_xdg_entries: int = Field(ge=0)
    pre_xdg_sha256: Sha256Hex
    pre_xdg_manifest_rel: str
    pre_cuda_entries: int = Field(ge=0)
    pre_cuda_sha256: Sha256Hex
    pre_cuda_manifest_rel: str
    post_exit_xdg_entries: int = Field(ge=0)
    post_exit_xdg_sha256: Sha256Hex
    post_exit_xdg_manifest_rel: str
    post_exit_cuda_entries: int = Field(ge=0)
    post_exit_cuda_sha256: Sha256Hex
    post_exit_cuda_manifest_rel: str


CACHE_CHAIN: TypeAdapter[tuple[Stage4CacheChainRow, ...]] = TypeAdapter(tuple[Stage4CacheChainRow, ...])


def write_receipt(path: pathlib.Path, receipt: StrictStage4Model) -> None:
    """Write a host receipt as indented JSON, its fields in the model's order."""
    path.write_text(json.dumps(receipt.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def write_cache_chain(path: pathlib.Path, rows: Sequence[Stage4CacheChainRow]) -> None:
    """Rewrite the host's cache chain with every row so far, so it is whole after each cell."""
    path.write_text(json.dumps([r.model_dump(mode="json") for r in rows], indent=2) + "\n", encoding="utf-8")

# host_within_edges_<host>.json: the verdict of every stop edge the host evaluated, in order.
HOST_WITHIN_EDGES: TypeAdapter[tuple[Stage4EdgeVerdict, ...]] = TypeAdapter(tuple[Stage4EdgeVerdict, ...])


class Stage4HostRunSummary(StrictStage4Model):
    """host_run_summary_<host>.json of a full host matrix run that ran to its end."""

    host: HostId
    completed_cells: int = Field(ge=0)
    planned_cells: int = Field(gt=0)
    elapsed_wall_s: float = Field(ge=0.0)
    host_wall_cap_s: float = Field(gt=0.0)
    within_stop_edges_evaluated: int = Field(ge=0)
    within_stop_edges_passed: int = Field(ge=0)
    all_completed: bool


class Stage4SegmentRunSummary(StrictStage4Model):
    """host_run_summary_<host>.json of a continuation segment that ran to its end."""

    segment_id: str
    host: HostId
    execution_phase: ExecutionPhaseId
    cache_run_id: CacheRunId
    completed_cells: int = Field(ge=0)
    planned_cells: int = Field(gt=0)
    elapsed_wall_s: float = Field(ge=0.0)
    host_wall_cap_s: float = Field(gt=0.0)
    online_stop_edges_evaluated: int = Field(ge=0)
    online_stop_edges_passed: int = Field(ge=0)
    expected_online_stop_edge_ids: tuple[str, ...]
    evaluated_online_stop_edge_ids: tuple[str, ...]
    all_completed: bool


class ArchivedCellTelemetry(StrictStage4Model):
    """Point-in-time GPU telemetry recorded inside an archived Stage 3B A30 cell record."""

    captured_utc_iso: str
    gpu_uuid: str
    sm_clock_mhz: int | None
    mem_clock_mhz: int | None
    temp_c: int | None
    power_w: float | None
    gpu_util_pct: int | None
    mem_used_mib: float | None
    mem_free_mib: float | None
    mem_total_mib: float | None
    telemetry_ok: bool
    unavailable_fields: tuple[str, ...] = ()
    missing_optional_policy: str
    error: str = ""


class ArchivedA30CellRecord(StrictStage4Model):
    """Strict schema for the archived Stage 3B HPC3 A30 cell record compared in Stage 4 observational edges."""

    cell_id: str
    process_uuid: str
    pid: int = Field(gt=0)
    start_utc_iso: str
    slurm_job_id: str
    hostname: str
    gpu_model: str
    expected_arch: str
    detected_arch: str
    gpu_uuid: str
    driver_version: str
    image_sha256: Sha256Hex
    overlay_so_sha256: Sha256Hex
    input_bundle_rel: str
    input_bundle_sha256: Sha256Hex
    checkpoint_source: str
    checkpoint_npz_rel: str
    checkpoint_sha256: str
    ladder_stage: str
    scene: SceneId
    window: Literal["s0_600", "s0_100"]
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    variant: str
    trace_npz_rel: str
    trace_npz_sha256: Sha256Hex
    t0_state_npz_rel: str
    t0_state_npz_sha256: Sha256Hex
    final_seven_field_sha256: Sha256Hex
    t0_pre_capture_sha256: Sha256Hex
    t0_post_restore_sha256: Sha256Hex
    t0_restore_matched: bool
    step_cursor: int = Field(ge=0)
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    physical_witness_passed: bool
    wp_pool_highwater_mib: float = Field(ge=0.0)
    wp_pool_highwater_source: str
    telemetry_pre: ArchivedCellTelemetry
    telemetry_post: ArchivedCellTelemetry
    vram_guard_passed: bool
    passed: bool
    failure_reason: str = ""


class Stage4PreflightReceipt(StrictStage4Model):
    """Sealed pre-init provenance receipt bound to every Stage 4 cell record."""

    schema_version: Literal["stage4_preflight_receipt_v1"] = "stage4_preflight_receipt_v1"
    cell_id: str
    stack_id: StackId
    host: HostId
    contract_sha256: str = Field(min_length=64, max_length=64)
    harness_source_manifest_sha256: str = Field(min_length=64, max_length=64)
    navprobe_stage4_module_file: str
    python_version: str
    python_executable: str
    installed_tree_sha256: str = Field(min_length=64, max_length=64)
    installed_distribution_count: int = Field(gt=0)
    warp_so_sha256: str = Field(min_length=64, max_length=64)
    warp_clang_so_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str | None
    verified_utc_iso: str


class Stage4FailureReceipt(StrictStage4Model):
    """Typed failure receipt emitted if any worker phase raises, preserving raw rollout evidence."""

    schema_version: Literal["stage4_failure_receipt_v1"] = "stage4_failure_receipt_v1"
    cell_id: str
    execution_order: int = Field(ge=0)
    host: HostId
    stack_id: StackId
    failed_phase: Literal["preflight", "gpu_init", "capture_restore", "rollout", "post_telemetry", "cpu_witness", "save_record"]
    completed_steps: int = Field(ge=0)
    raw_rollout_npz_rel: str | None
    t0_state_npz_rel: str | None
    error_type: str
    error_message: str
    failed_utc_iso: str


class Stage4VramStopReceipt(StrictStage4Model):
    """Explicit receipt written when the in-flight VRAM monitor stops a worker on cap breach or unhealthy telemetry."""

    schema_version: Literal["stage4_vram_stop_receipt_v1"] = "stage4_vram_stop_receipt_v1"
    cell_id: str
    execution_order: int = Field(ge=0)
    host: HostId
    stack_id: StackId
    stop_reason: Literal["vram_cap_exceeded", "telemetry_unhealthy", "telemetry_exception"]
    max_total_device_used_mib: float = Field(gt=0.0)
    observed_mem_used_mib: float | None
    observed_mem_free_mib: float | None
    telemetry_error: str = ""
    elapsed_wall_s: float = Field(ge=0.0)
    terminated_utc_iso: str
    exit_code: int | None
    stdout_log_rel: str
    stderr_log_rel: str


class Stage4TimeoutReceipt(StrictStage4Model):
    """Explicit receipt written when a per-cell watchdog or shared host wall-clock cap terminates a worker."""

    schema_version: Literal["stage4_timeout_receipt_v1"] = "stage4_timeout_receipt_v1"
    cell_id: str
    execution_order: int = Field(ge=0)
    host: HostId
    stack_id: StackId
    watchdog_timeout_s: int = Field(gt=0)
    effective_timeout_s: float = Field(gt=0.0)
    timeout_reason: Literal["cell_watchdog", "host_wall_cap"]
    elapsed_wall_s: float = Field(ge=0.0)
    terminated_utc_iso: str
    exit_code: int | None
    stdout_log_rel: str
    stderr_log_rel: str
