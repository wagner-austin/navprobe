"""Strict records of the GPU node a Phase 0 probe ran on: VRAM, resource guards, image, Slurm and Warp runtime."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import Field, model_validator

from navprobe_stage3b.phase0_constants import (
    ProbeStageId,
    is_hex64,
)
from stage3_pkg.schema import StrictModel


class VramReading(StrictModel):
    telemetry_ok: bool
    source: str
    expected_gpu_uuid: str
    gpu_uuid: str
    gpu_name: str
    driver_version: str
    total_mib: float
    used_mib: float
    free_mib: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> VramReading:
        if not self.telemetry_ok:
            return self
        if not (
            self.gpu_uuid.startswith("GPU-")
            and self.gpu_uuid == self.expected_gpu_uuid
            and bool(self.gpu_name.strip())
            and bool(self.driver_version.strip())
        ):
            raise ValueError("telemetry_ok=True requires matching GPU UUID, gpu_name, and driver_version")
        if not (
            math.isfinite(self.total_mib)
            and math.isfinite(self.used_mib)
            and math.isfinite(self.free_mib)
            and self.total_mib > 0.0
            and 0.0 <= self.used_mib <= self.total_mib
            and 0.0 <= self.free_mib <= self.total_mib
        ):
            raise ValueError("telemetry_ok=True requires finite, bounded VRAM readings")
        return self


class StageResourceCheck(StrictModel):
    stage: ProbeStageId
    vram: VramReading
    wp_pool_highwater_mib: float
    wp_pool_metric_source: Literal["wp.get_mempool_used_mem_high", "unavailable"] = "wp.get_mempool_used_mem_high"
    min_free_guard_mib: float = Field(gt=0.0)
    max_pool_guard_mib: float = Field(gt=0.0)
    guard_passed: bool
    guard_reason: str
    guard_nature: str = "sampled_measured_guard_not_allocator_cap"

    @model_validator(mode="after")
    def _validate_guard(self) -> StageResourceCheck:
        if not math.isfinite(self.wp_pool_highwater_mib) or self.wp_pool_highwater_mib < 0.0:
            raise ValueError("wp_pool_highwater_mib must be finite and non-negative")
        expected_ok = (
            self.vram.telemetry_ok
            and self.wp_pool_metric_source == "wp.get_mempool_used_mem_high"
            and self.vram.free_mib >= self.min_free_guard_mib
            and self.wp_pool_highwater_mib <= self.max_pool_guard_mib
        )
        if self.guard_passed != expected_ok:
            raise ValueError(
                f"StageResourceCheck guard_passed={self.guard_passed} disagrees with measured values "
                f"(telemetry_ok={self.vram.telemetry_ok}, pool_src={self.wp_pool_metric_source}, "
                f"free={self.vram.free_mib}, min_free={self.min_free_guard_mib}, "
                f"pool={self.wp_pool_highwater_mib}, max_pool={self.max_pool_guard_mib})"
            )
        return self


class ImageRecord(StrictModel):
    """Strict schema for the immutable verified HPC3 container image receipt (pinned_refs/image_record.json)."""

    project: Literal["navprobe-stage3b"]
    image_name: str
    image_path: str
    image_sha256: str
    git_commit: str
    build_job_id: str
    build_partition: str
    build_qos: str

    @model_validator(mode="after")
    def _validate_image_record(self) -> ImageRecord:
        if not self.image_name.strip():
            raise ValueError("ImageRecord.image_name must be non-empty")
        if not (self.image_path.startswith("/") and self.image_path.endswith(".sif")):
            raise ValueError(f"ImageRecord.image_path must be an absolute .sif path: {self.image_path!r}")
        if not is_hex64(self.image_sha256):
            raise ValueError(f"ImageRecord.image_sha256 must be 64 lowercase hex: {self.image_sha256!r}")
        if not re.match(r"^[0-9a-f]{40}$", self.git_commit):
            raise ValueError(f"ImageRecord.git_commit must be 40 lowercase hex: {self.git_commit!r}")
        if not self.build_job_id.strip().isdigit():
            raise ValueError(f"ImageRecord.build_job_id must be numeric Slurm job id: {self.build_job_id!r}")
        if not self.build_partition.strip() or not self.build_qos.strip():
            raise ValueError("ImageRecord requires non-empty build_partition and build_qos")
        return self


class SlurmNodeContext(StrictModel):
    hostname: str
    slurm_job_id: str
    slurm_restart_count: int = Field(ge=0)
    slurm_partition: str
    slurm_nodelist: str
    slurm_job_qos: str
    slurm_job_qos_source: Literal["env", "scontrol", "unavailable_verify_via_sacct"]
    cuda_visible_devices: str
    tmpdir: str
    warp_cache_dir: str
    image_record_path: str
    image_record_sha256: str
    image_record_image_path: str
    image_record_image_sha256: str
    image_record_git_commit: str
    image_record_build_job_id: str
    container_env_git_commit: str
    apptainer_container_env: str
    apptainer_container_source: Literal["APPTAINER_CONTAINER", "SINGULARITY_CONTAINER", "unavailable"]
    container_image_path: str
    container_image_sha256: str
    container_image_sha256_verified: bool


class WarpRuntimeProvenance(StrictModel):
    warp_package_version: str
    warp_toolkit_version: str
    warp_driver_version: str
    cuda_driver_api_version: int
    nvrtc_version: str
    nvrtc_source: Literal["warp_runtime_wp_nvrtc_version", "unavailable"]
    nvrtc_supported_archs: list[int]
    overlay_cudart_version: int
