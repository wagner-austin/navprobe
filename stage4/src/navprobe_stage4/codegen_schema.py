"""Strict Pydantic v2 schemas for Stage 4 CUDA PTX-vs-CUBIN output-path comparison experiments."""

from __future__ import annotations

from typing import Literal

from navprobe_harness.cuda_artifact import (
    ConditionalHelperReport,
    CudaOutputFormat,
    LoadedModuleArtifact,
)
from navprobe_harness.runtime_probe import LoadedLibraryHash
from pydantic import Field, model_validator

from navprobe_stage4.schema import Sha256Hex, StrictStage4Model

CodegenArmId = Literal["arm_a_ptx", "arm_b_cubin"]


class CudaOutputPathArm(StrictStage4Model):
    """One arm of the CUDA output-path comparison (explicit output format and target arch)."""

    arm_id: CodegenArmId
    cuda_output: CudaOutputFormat
    ptx_target_arch: int = Field(gt=0)
    warp_debug: bool = True

    @model_validator(mode="after")
    def _check_arm_format(self) -> CudaOutputPathArm:
        if self.arm_id == "arm_a_ptx" and self.cuda_output != "ptx":
            raise ValueError(f"arm_a_ptx requires cuda_output='ptx', got {self.cuda_output!r}")
        if self.arm_id == "arm_b_cubin" and self.cuda_output != "cubin":
            raise ValueError(f"arm_b_cubin requires cuda_output='cubin', got {self.cuda_output!r}")
        return self


class CudaOutputPathSpec(StrictStage4Model):
    """Strict CUDA output-path experiment descriptor embedded in Stage4Contract."""

    experiment_kind: Literal["cuda_output_path_comparison_v1"] = "cuda_output_path_comparison_v1"
    arms: dict[CodegenArmId, CudaOutputPathArm]
    cell_arms: dict[str, CodegenArmId] = Field(min_length=1)
    per_cell_empty_cache_required: Literal[True] = True
    forbid_inherited_jit_env: Literal[True] = True
    max_aggregate_wall_s: int = Field(gt=0)
    expected_loaded_library_sha256: dict[str, Sha256Hex] = Field(min_length=1)
    allow_overlay: Literal[False] = False

    @model_validator(mode="after")
    def _check_arms(self) -> CudaOutputPathSpec:
        required_arms: set[CodegenArmId] = {"arm_a_ptx", "arm_b_cubin"}
        if set(self.arms.keys()) != required_arms:
            raise ValueError(
                f"cuda_output_path_experiment.arms must declare exactly {sorted(required_arms)}, "
                f"got {sorted(self.arms.keys())}"
            )
        for key, arm in self.arms.items():
            if arm.arm_id != key:
                raise ValueError(f"Arm key {key!r} != arm.arm_id {arm.arm_id!r}")
        arches = {arm.ptx_target_arch for arm in self.arms.values()}
        if len(arches) != 1:
            raise ValueError(f"Both output-path arms must pin the same ptx_target_arch, got {sorted(arches)}")
        return self


class Stage4CodegenEvidence(StrictStage4Model):
    """Per-cell typed observation of Warp CUDA output selection, loaded binaries, and runtime library hashes."""

    schema_version: Literal["stage4_codegen_evidence_v1"] = "stage4_codegen_evidence_v1"
    cell_id: str = Field(min_length=1)
    arm_id: CodegenArmId
    requested_cuda_output: CudaOutputFormat
    requested_ptx_target_arch: int = Field(gt=0)
    warp_config_cuda_output_before_init: CudaOutputFormat
    warp_config_ptx_target_arch_before_init: int = Field(gt=0)
    effective_cuda_output: CudaOutputFormat
    effective_compile_arch: int = Field(gt=0)
    warp_debug_enabled: bool
    forbidden_env_absent: tuple[str, ...]
    loaded_libraries_pre: tuple[LoadedLibraryHash, ...]
    loaded_libraries_post: tuple[LoadedLibraryHash, ...]
    loaded_modules: tuple[LoadedModuleArtifact, ...] = Field(min_length=1)
    conditional_helpers: ConditionalHelperReport
    stdout_log_rel: str | None = None
    stderr_log_rel: str | None = None


class CodegenArtifactComparison(StrictStage4Model):
    """Generated-binary hash comparison reported separately from physics edge pass/fail verdicts."""

    edge_id: str
    cell_a: str
    cell_b: str
    shared_module_count: int = Field(ge=0)
    matching_binary_sha256_count: int = Field(ge=0)
    differing_binary_sha256_count: int = Field(ge=0)
    differing_modules: tuple[str, ...] = ()


class CodegenAuxiliaryArrayDiff(StrictStage4Model):
    """Concrete first raw-byte/dtype/shape difference among auxiliary scientific arrays (counts, CSR, geometry)."""

    edge_id: str
    cell_a: str
    cell_b: str
    array_name: str = Field(min_length=1)
    dtype_a: str = Field(min_length=1)
    dtype_b: str = Field(min_length=1)
    shape_a: tuple[int, ...]
    shape_b: tuple[int, ...]
    first_index: tuple[int, ...] = ()
    raw_hex_a: str = ""
    raw_hex_b: str = ""
    value_a: float | int | None = None
    value_b: float | int | None = None
