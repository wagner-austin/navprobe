"""Strictly validated Pydantic v2 schemas for sequential fresh-subprocess Track 3B-2 cache prewarm (v3-a5)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from navprobe_stage3b.phase0_schema import Hpc3GpuModel
from navprobe_stage3b.phase1_schema import (
    Phase1GpuTelemetrySnapshot,
    SceneId,
    StrictPhase1Model,
    TimingVariantId,
)

PROCESS_LIFETIME_NOTE = (
    "v3-a5 isolated prewarm: each frozen (nworld, timing_variant) warmup unit runs sequentially "
    "in its own fresh executable Python child process (no CUDA-initialized fork, no concurrency, "
    "no automatic retry); each child exits and is reaped before the next begins, while the parent "
    "never initializes CUDA and job-local XDG/CUDA disk caches remain shared across children."
)


class Phase1CacheWarmupUnitReceipt(StrictPhase1Model):
    """Strictly validated per-unit child prewarm receipt bound to job provenance and VRAM guards."""

    schema_version: Literal[1] = 1
    unit_index: int = Field(ge=0)
    unit_spec_id: str = Field(min_length=1)
    job_id_logical: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    gpu_uuid: str = Field(min_length=1)
    scene: SceneId
    nworld: int = Field(gt=0)
    timing_variant: TimingVariantId
    child_pid: int = Field(gt=0)
    child_process_uuid: str = Field(min_length=1)
    contract_sha256: str = Field(min_length=64, max_length=64)
    job_provenance_sha256: str = Field(min_length=64, max_length=64)
    input_manifest_sha256: str = Field(min_length=64, max_length=64)
    input_bundle_rel: str = Field(min_length=1)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    xdg_cache_home: str = Field(min_length=1)
    cuda_cache_path: str = Field(min_length=1)
    started_utc: str = Field(min_length=1)
    finished_utc: str = Field(min_length=1)
    elapsed_s: float = Field(ge=0.0)
    pre_telemetry: Phase1GpuTelemetrySnapshot
    pre_pool_highwater_mib: float = Field(ge=0.0)
    pre_pool_highwater_source: str = Field(min_length=1)
    pre_guard_passed: bool
    pre_guard_reasons: tuple[str, ...]
    unit_executed: bool
    post_telemetry: Phase1GpuTelemetrySnapshot | None
    post_pool_highwater_mib: float | None
    post_pool_highwater_source: str = Field(min_length=1)
    post_guard_passed: bool
    post_guard_reasons: tuple[str, ...]
    post_unit_xdg_files: int = Field(ge=0)
    post_unit_cuda_cache_files: int = Field(ge=0)
    post_unit_cuda_cache_bytes: int = Field(ge=0)
    passed: bool
    failure_reason: str


class Phase1CacheWarmupManifestEntry(StrictPhase1Model):
    """Per-unit execution & receipt hash binding inside the sibling isolation manifest."""

    unit_index: int = Field(ge=0)
    unit_spec_id: str = Field(min_length=1)
    receipt_rel_path: str = Field(min_length=1)
    receipt_sha256: str | None
    subprocess_returncode: int
    child_pid: int | None
    child_process_uuid: str | None
    unit_executed: bool
    passed: bool
    failure_reason: str


class Phase1CacheWarmupIsolationManifest(StrictPhase1Model):
    """Sibling manifest binding Phase1CacheWarmupRecord to every isolated child prewarm receipt."""

    schema_version: Literal[1] = 1
    process_isolation_mode: Literal["sequential_fresh_subprocess_per_unit"] = "sequential_fresh_subprocess_per_unit"
    process_lifetime_note: str = Field(min_length=1)
    parent_pid: int = Field(gt=0)
    parent_cuda_initialized: Literal[False] = False
    job_id_logical: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    gpu_uuid: str = Field(min_length=1)
    contract_sha256: str = Field(min_length=64, max_length=64)
    job_provenance_sha256: str = Field(min_length=64, max_length=64)
    warmup_record_rel_path: str = Field(min_length=1)
    warmup_record_sha256: str = Field(min_length=64, max_length=64)
    intended_unit_count: int = Field(gt=0)
    completed_unit_count: int = Field(ge=0)
    distinct_child_pids: tuple[int, ...]
    distinct_child_process_uuids: tuple[str, ...]
    max_wp_pool_highwater_mib: float = Field(ge=0.0)
    max_wp_pool_highwater_source: str = Field(min_length=1)
    passed: bool
    failure_reason: str
    units: tuple[Phase1CacheWarmupManifestEntry, ...]
