"""Strict Pydantic v2 schemas for the Stage 5 explicit CUDA learner extension and receipts."""

from __future__ import annotations

from typing import Annotated, Literal

from navprobe_harness.cache_store import CacheRoleId
from pydantic import Field, model_validator

from navprobe_stage5.schema import (
    GpuTelemetrySnapshot,
    MjOverflowSummary,
    PhysicalWitnessVerdict,
    RepeatId,
    RuntimeProvenanceRecord,
    StrictModel,
    TimingDecomposition,
    UpdateMetricSummary,
    VariantId,
    VramGuardVerdict,
)

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
LearnerDeviceMode = Literal["cpu", "cuda"]
ExtensionSegmentId = Literal[
    "seg1_none_and_pr", "seg2_all_w", "seg3_heldout_eval", "cuda_closed_loop"
]


class OptimizerFlagsRecord(StrictModel):
    """Explicit Adam and gradient-clipping configuration recorded on every extension receipt."""

    lr: float = Field(gt=0.0)
    eps: float = Field(gt=0.0)
    betas: tuple[float, float]
    weight_decay: float = Field(ge=0.0)
    amsgrad: bool
    foreach: bool
    fused: bool
    capturable: bool
    grad_clip_foreach: bool
    max_grad_norm: float = Field(gt=0.0)


class Stage5CudaLearnerExtension(StrictModel):
    """Separate strict extension descriptor binding a bounded CUDA learner run to frozen Stage 5 v6."""

    schema_version: Literal["stage5_cuda_learner_extension_v1"] = "stage5_cuda_learner_extension_v1"
    base_contract_sha256: Sha256Hex
    harness_source_manifest_sha256: Sha256Hex
    venv_installed_tree_sha256: Sha256Hex
    segment: ExtensionSegmentId = "cuda_closed_loop"
    run_id: str = Field(min_length=1)
    variant: VariantId = "ALL_PR"
    seed: int = 1001
    repeat: RepeatId
    cache_cohort_id: str = Field(min_length=1)
    cache_role: CacheRoleId
    learner_device: LearnerDeviceMode
    torch_version: str = Field(min_length=1)
    torch_cuda_version: str | None = None
    cublas_workspace_config: str | None = None
    cuda_memory_fraction: float | None = None
    num_updates: int = Field(ge=1)
    checkpoint_updates: tuple[int, ...] = (0, 1, 2)
    initial_checkpoint_rel: str = Field(min_length=1)
    initial_checkpoint_sha256: Sha256Hex
    expected_scene_xml_sha256: Sha256Hex
    expected_overlay_so_sha256: Sha256Hex | None = None
    per_run_watchdog_s: int = Field(default=600, ge=1)
    aggregate_wall_cap_s: int = Field(default=1200, ge=1)
    preflight_max_used_mib: float = Field(default=512.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_mode_invariants(self) -> Stage5CudaLearnerExtension:
        if self.learner_device == "cuda":
            if not self.torch_cuda_version:
                raise ValueError("learner_device='cuda' requires non-empty torch_cuda_version")
            if not self.cublas_workspace_config:
                raise ValueError("learner_device='cuda' requires non-empty cublas_workspace_config")
            if self.cuda_memory_fraction is None or not (0.0 < self.cuda_memory_fraction <= 1.0):
                raise ValueError("learner_device='cuda' requires cuda_memory_fraction in (0, 1]")
        else:
            if self.torch_cuda_version is not None:
                raise ValueError("learner_device='cpu' must set torch_cuda_version=None")
            if self.cuda_memory_fraction is not None:
                raise ValueError("learner_device='cpu' must set cuda_memory_fraction=None")

        if not self.checkpoint_updates:
            raise ValueError("checkpoint_updates must be non-empty")
        if tuple(sorted(set(self.checkpoint_updates))) != self.checkpoint_updates:
            raise ValueError("checkpoint_updates must be strictly ascending without duplicates")
        if any(u < 0 or u > self.num_updates for u in self.checkpoint_updates):
            raise ValueError(f"checkpoint_updates entries must lie in [0, {self.num_updates}]")

        if self.variant == "ALL_PR" and self.expected_overlay_so_sha256 is None:
            raise ValueError("variant='ALL_PR' requires expected_overlay_so_sha256")
        if self.variant != "ALL_PR" and self.expected_overlay_so_sha256 is not None:
            raise ValueError(f"variant={self.variant!r} must set expected_overlay_so_sha256=None")
        if self.aggregate_wall_cap_s < self.per_run_watchdog_s:
            raise ValueError(
                f"aggregate_wall_cap_s ({self.aggregate_wall_cap_s}) "
                f"must be >= per_run_watchdog_s ({self.per_run_watchdog_s})"
            )
        return self


class CudaExtensionTrainRunRecord(StrictModel):
    """Fresh-process receipt for an explicit-mode Stage 5 closed-loop learner execution."""

    schema_version: Literal["stage5_cuda_extension_train_run_record_v1"] = (
        "stage5_cuda_extension_train_run_record_v1"
    )
    run_id: str
    segment: ExtensionSegmentId
    variant: VariantId
    seed: int
    repeat: RepeatId
    process_uuid: str
    pid: int
    start_utc_iso: str
    end_utc_iso: str
    base_contract_sha256: Sha256Hex
    extension_sha256: Sha256Hex
    harness_source_manifest_sha256: Sha256Hex
    initial_checkpoint_rel: str
    initial_checkpoint_sha256: Sha256Hex
    preflight_receipt_rel: str
    preflight_receipt_sha256: Sha256Hex
    cache_run_id: str
    cache_cohort_id: str
    cache_role: CacheRoleId
    xdg_cache_init_entries: int
    cuda_cache_init_entries: int
    xdg_cache_pre_sha256: Sha256Hex
    cuda_cache_pre_sha256: Sha256Hex
    xdg_cache_pre_manifest_rel: str
    cuda_cache_pre_manifest_rel: str
    xdg_cache_post_entries: int
    cuda_cache_post_entries: int
    xdg_cache_post_sha256: Sha256Hex
    cuda_cache_post_sha256: Sha256Hex
    xdg_cache_post_manifest_rel: str
    cuda_cache_post_manifest_rel: str
    requested_learner_device: LearnerDeviceMode
    actual_learner_device: str
    parameter_devices: tuple[str, ...]
    optimizer_step_devices: tuple[str, ...]
    optimizer_flags: OptimizerFlagsRecord
    cublas_workspace_config: str | None
    torch_cuda_version: str | None
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    cuda_matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    cuda_memory_fraction: float | None
    peak_cuda_allocated_bytes: int | None
    loaded_library_sha256_pre: dict[str, str]
    loaded_library_sha256_post: dict[str, str]
    learner_initial_npz_rel: str
    learner_initial_npz_sha256: Sha256Hex
    learner_update_rels: dict[str, str]
    learner_update_sha256s: dict[str, Sha256Hex]
    learner_optimizer_step_count: int
    learner_optimizer_step_rels: tuple[str, ...]
    learner_optimizer_step_sha256s: dict[str, Sha256Hex]
    rollouts_npz_rel: str
    rollouts_npz_sha256: Sha256Hex
    metrics_npz_rel: str
    metrics_npz_sha256: Sha256Hex
    checkpoint_rels: dict[str, str]
    checkpoint_sha256s: dict[str, Sha256Hex]
    mj_overflow_union: int
    mj_fatal_or_unknown_overflow_union: int
    mj_overflow_summary: MjOverflowSummary
    warp_error_union: int
    all_finite: bool
    physical_witness: PhysicalWitnessVerdict
    total_resets: int
    final_episode_indices: tuple[int, ...]
    timing: TimingDecomposition
    update_summaries: tuple[UpdateMetricSummary, ...]
    runtime_provenance: RuntimeProvenanceRecord
    telemetry_pre: GpuTelemetrySnapshot
    telemetry_post: GpuTelemetrySnapshot
    vram_guard_post: VramGuardVerdict
    wp_pool_highwater_mib: float
    passed: bool
    failure_reason: str | None = None
