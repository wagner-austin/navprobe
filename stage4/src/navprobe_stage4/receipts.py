"""The receipt files a Stage 4 run writes beside its cell records: preflight provenance, failure, VRAM stop and timeout."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from navprobe_stage4.schema import HostId, StackId, StrictStage4Model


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
