"""Strictly validated Pydantic v2 schemas for sequential fresh-subprocess Track 3B-2 cache prewarm (v3-a5)."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import Field

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_schema import Phase1NodeRunProvenance
from navprobe_stage3b.phase1_types import (
    Phase1GpuTelemetrySnapshot,
    SceneId,
    StrictPhase1Model,
    TimingVariantId,
)

_VARIANTS_ORDER: tuple[TimingVariantId, ...] = ("NONE_W", "ALL_W", "ALL_U", "ALL_PR")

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


def build_frozen_prewarm_unit_sequence(
    scene: SceneId,
    nworlds: tuple[int, ...],
    expected_prewarm_specs: tuple[str, ...],
) -> tuple[tuple[int, int, TimingVariantId, str], ...]:
    """Return exact frozen (unit_index, nworld, variant, unit_spec_id) order matching job.prewarm_specs."""
    seq: list[tuple[int, int, TimingVariantId, str]] = []
    idx = 0
    for nw in nworlds:
        for tv in _VARIANTS_ORDER:
            seq.append((idx, nw, tv, f"{scene}__n{nw}__{tv}"))
            idx += 1
    got_specs = tuple(item[3] for item in seq)
    if got_specs != expected_prewarm_specs:
        raise RuntimeError(f"Frozen prewarm unit order mismatch: {got_specs} != {expected_prewarm_specs}")
    return tuple(seq)


def validate_child_unit_provenance(
    *,
    receipt: Phase1CacheWarmupUnitReceipt,
    unit_index: int,
    unit_spec_id: str,
    job_id_logical: str,
    scene: SceneId,
    nworld: int,
    timing_variant: TimingVariantId,
    job_prov: Phase1NodeRunProvenance,
    contract_sha: str,
    expected_job_provenance_sha256: str,
    expected_input_manifest_sha256: str,
    expected_input_bundle_sha256: str,
    parent_pid: int,
    seen_process_uuids: set[str],
) -> str | None:
    """Strictly verify identity, provenance, cache, and distinct-child invariants on one child receipt."""
    if receipt.unit_index != unit_index or receipt.unit_spec_id != unit_spec_id:
        return f"child_unit_identity_mismatch:{unit_spec_id}"
    if receipt.job_id_logical != job_id_logical or receipt.scene != scene or receipt.nworld != nworld:
        return f"child_job_scene_nworld_mismatch:{unit_spec_id}"
    if receipt.timing_variant != timing_variant:
        return f"child_variant_mismatch:{unit_spec_id}"
    if receipt.slurm_job_id != job_prov.slurm.slurm_job_id or receipt.gpu_model != job_prov.gpu_model:
        return f"child_slurm_or_model_mismatch:{unit_spec_id}"
    if receipt.gpu_uuid != job_prov.detected_gpu_uuid:
        return f"child_gpu_uuid_mismatch:{unit_spec_id}"
    if (
        receipt.contract_sha256 != contract_sha
        or receipt.job_provenance_sha256 != expected_job_provenance_sha256
        or receipt.input_manifest_sha256 != expected_input_manifest_sha256
        or receipt.input_bundle_sha256 != expected_input_bundle_sha256
        or receipt.image_sha256 != job_prov.slurm.container_image_sha256
        or receipt.overlay_so_sha256 != job_prov.overlay_so_sha256
    ):
        return f"child_provenance_hash_mismatch:{unit_spec_id}"
    if (
        os.path.realpath(receipt.xdg_cache_home) != os.path.realpath(job_prov.xdg_cache_home)
        or os.path.realpath(receipt.cuda_cache_path) != os.path.realpath(job_prov.cuda_cache_path)
    ):
        return f"child_cache_dir_mismatch:{unit_spec_id}"
    if receipt.child_pid == parent_pid:
        return f"child_pid_equals_parent_pid:{unit_spec_id}"
    if receipt.child_process_uuid in seen_process_uuids:
        return f"child_process_uuid_reused:{unit_spec_id}"
    return None


def validate_child_unit_outcome(receipt: Phase1CacheWarmupUnitReceipt, unit_spec_id: str) -> str | None:
    """Strictly verify guard, execution, and post-unit telemetry completeness on a provenance-verified receipt."""
    if not receipt.passed:
        return receipt.failure_reason or f"child_unit_failed:{unit_spec_id}"
    if not (receipt.pre_guard_passed and receipt.unit_executed and receipt.post_guard_passed):
        return f"child_incomplete_guards_or_exec:{unit_spec_id}"
    if receipt.post_pool_highwater_mib is None or receipt.post_telemetry is None or not receipt.post_telemetry.telemetry_ok:
        return f"child_missing_post_telemetry_or_pool:{unit_spec_id}"
    return None
