"""Strict Pydantic v2 schemas for Stage 3B Phase 1 v6 (closing V5-1..V5-6 + full raw evidence & provenance)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from navprobe_stage3b.phase0_schema import (
    ArchSm,
    Hpc3GpuModel,
    SlurmNodeContext,
    WarpRuntimeProvenance,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CertifiedAnchorEntry as Phase1CertifiedAnchorEntry,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CertifiedJobAnchorsReceipt as Phase1CertifiedJobAnchorsReceipt,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CuptiTrialAuditReceipt as Phase1CuptiTrialAuditReceipt,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CuptiTrialRecord as Phase1CuptiTrialRecord,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1ObserveTrialAuditReceipt as Phase1ObserveTrialAuditReceipt,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1ObserveTrialRecord as Phase1ObserveTrialRecord,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1TimingTrialAuditReceipt as Phase1TimingTrialAuditReceipt,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1TimingTrialRecord as Phase1TimingTrialRecord,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1Track3b2JobAuditReceipt as Phase1Track3b2JobAuditReceipt,
)
from navprobe_stage3b.phase1_types import (
    CONTINUATION_ELEVEN_FIELDS as CONTINUATION_ELEVEN_FIELDS,
)
from navprobe_stage3b.phase1_types import (
    CUDA128_CUPTI_DROP_SEMANTICS_NOTE as CUDA128_CUPTI_DROP_SEMANTICS_NOTE,
)
from navprobe_stage3b.phase1_types import (
    PERM_N9_ORDER as PERM_N9_ORDER,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_BOOTSTRAP_RESAMPLES as PHASE1_BOOTSTRAP_RESAMPLES,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_BOOTSTRAP_SEED as PHASE1_BOOTSTRAP_SEED,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_CONTROLLED_DRIVER_VERSION as PHASE1_CONTROLLED_DRIVER_VERSION,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_SCHEDULE_SEED as PHASE1_SCHEDULE_SEED,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_TIMING_BLOCKS as PHASE1_TIMING_BLOCKS,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_TIMING_STEPS as PHASE1_TIMING_STEPS,
)
from navprobe_stage3b.phase1_types import (
    SCENE_FIELD_DIMS as SCENE_FIELD_DIMS,
)
from navprobe_stage3b.phase1_types import (
    SCENE_MANIFEST_SHA256 as SCENE_MANIFEST_SHA256,
)
from navprobe_stage3b.phase1_types import (
    SCENE_TAR_SHA256 as SCENE_TAR_SHA256,
)
from navprobe_stage3b.phase1_types import (
    STAGE3A_T350_CKPT_SHA256 as STAGE3A_T350_CKPT_SHA256,
)
from navprobe_stage3b.phase1_types import (
    TRACKED_SEVEN_FIELDS as TRACKED_SEVEN_FIELDS,
)
from navprobe_stage3b.phase1_types import (
    CheckpointSourceId as CheckpointSourceId,
)
from navprobe_stage3b.phase1_types import (
    DetModeId as DetModeId,
)
from navprobe_stage3b.phase1_types import (
    ExecutionLadderStage as ExecutionLadderStage,
)
from navprobe_stage3b.phase1_types import (
    InitialConditionFamilyId as InitialConditionFamilyId,
)
from navprobe_stage3b.phase1_types import (
    InterventionId as InterventionId,
)
from navprobe_stage3b.phase1_types import (
    Phase1GpuTelemetrySnapshot as Phase1GpuTelemetrySnapshot,
)
from navprobe_stage3b.phase1_types import (
    Phase1VariantId as Phase1VariantId,
)
from navprobe_stage3b.phase1_types import (
    SceneId as SceneId,
)
from navprobe_stage3b.phase1_types import (
    SlurmPartitionId as SlurmPartitionId,
)
from navprobe_stage3b.phase1_types import (
    SlurmRestartCountSource as SlurmRestartCountSource,
)
from navprobe_stage3b.phase1_types import (
    SmCountSourceId as SmCountSourceId,
)
from navprobe_stage3b.phase1_types import (
    StratumId as StratumId,
)
from navprobe_stage3b.phase1_types import (
    StrictPhase1Model as StrictPhase1Model,
)
from navprobe_stage3b.phase1_types import (
    TimingVariantId as TimingVariantId,
)
from navprobe_stage3b.phase1_types import (
    VramClearanceStatus as VramClearanceStatus,
)
from navprobe_stage3b.phase1_types import (
    VramGuardPhase as VramGuardPhase,
)
from navprobe_stage3b.phase1_types import (
    WindowId as WindowId,
)
from navprobe_stage3b.phase1_types import (
    WitnessScopeId as WitnessScopeId,
)


class Phase1VramGuardProfile(StrictPhase1Model):
    """Discrete pre/post sampled VRAM stop-guards (NOT an allocator cap)."""

    profile_id: str
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    vram_class_gib: int = Field(gt=0)
    clearance_status: VramClearanceStatus
    preflight_min_free_mib: float = Field(gt=0.0)
    post_cell_min_free_mib: float = Field(gt=0.0)
    pool_stop_limit_mib: float = Field(gt=0.0)
    guard_semantics_note: str = (
        "Discrete pre/post sampled VRAM and Warp pool stop-guards only; NOT a hard allocator cap or "
        "continuous peak bound between samples."
    )


class Phase1RetainedInvocationMemorySpec(StrictPhase1Model):
    """Exact source-derived byte layout for one retained captured scatter invocation instance (V3-1)."""

    site_index: int = Field(ge=0)
    target_label: str
    kernel_key: str
    value_dtype: Literal["float32", "spatial_vector_6xf32"]
    components: Literal[1, 6]
    workspace_path: Literal["binned_float_scalar", "binned_float_component"]
    capacity_formula_source: str
    stage3a_diphtheria_26sm_observed_c: int = Field(ge=1024)
    stage3a_demure_84sm_observed_c: int = Field(ge=1024)
    # Exact deterministic.py:2105-2110 & ordered deterministic.cu:78-90,653-737 zero-scratch diagnostic at ref C
    scatter_input_bytes_at_ref_c: int = Field(gt=0)
    zero_scratch_fixed_workspace_bytes_at_ref_c: int = Field(gt=0)
    cub_sort_reduce_scratch_bytes: None = None
    cub_scratch_status: Literal["unresolved_requires_bounded_device_query"] = (
        "unresolved_requires_bounded_device_query"
    )


class Phase1DeviceBufferPredictionRow(StrictPhase1Model):
    """Valid fixed-C lower bound separated from non-monotonic PR zero-scratch pool scenario (V4-1)."""

    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    sm_count: int = Field(gt=0)
    sm_count_source: SmCountSourceId
    scene: SceneId
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    variant: Literal["W_graph", "U_graph", "PR_graph"]
    retained_invocation_count: int = Field(gt=0)
    host_retained_trace_bytes: int = Field(gt=0)
    # Exact deterministic.py:2105-2110 scatter input bytes summed over all retained invocations at ref C
    scatter_input_fixed_bytes_at_ref_c: int = Field(gt=0)
    # Valid lower-bound fixed workspace term at ref C: sum(ws) for W/U, max(ws) for PR
    workspace_lower_bound_bytes_at_ref_c: int = Field(gt=0)
    guaranteed_fixed_lower_bound_bytes_at_ref_c: int = Field(gt=0)
    guaranteed_fixed_lower_bound_mib_at_ref_c: float = Field(gt=0.0)
    # Empirical zero-scratch PR best-fit pool diagnostic (NON-MONOTONIC in request sizes; NOT a guaranteed bound!)
    pr_zero_scratch_pool_scenario_bytes_at_ref_c: int | None
    workspace_lifetime_rule: Literal["per_invocation_retained_sum", "per_stream_pool_lower_bound_max_plus_scenario"]
    cub_scratch_bytes_status: Literal["unresolved_requires_bounded_device_query"] = (
        "unresolved_requires_bounded_device_query"
    )
    target_arch_c_status: str
    invocations: tuple[Phase1RetainedInvocationMemorySpec, ...] = Field(min_length=1)
    stage3a_measured_pool_mib_ref: str
    unresolved_overhead_note: str
    vram_profile_id: str


class Phase1RolloutCellSpec(StrictPhase1Model):
    """Frozen machine-readable specification for one Track 3B-1 full-trajectory rollout cell."""

    cell_id: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    ladder_stage: ExecutionLadderStage
    scene: SceneId
    window: WindowId
    start_step: int = Field(ge=0)
    steps: int = Field(gt=0)
    nworld: int = Field(gt=0)
    logical_env_ids: tuple[int, ...]
    det_mode: DetModeId
    variant: Phase1VariantId
    repeat_idx: int = Field(ge=0)
    amp: float | None
    checkpoint_source: CheckpointSourceId
    initial_condition_family: InitialConditionFamilyId
    world_construction_note: str
    witness_scope: WitnessScopeId
    expected_arrays: tuple[str, ...] = TRACKED_SEVEN_FIELDS
    saves_self_t350_ckpt: bool = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> Phase1RolloutCellSpec:
        if self.expected_arrays != TRACKED_SEVEN_FIELDS:
            raise ValueError(f"{self.cell_id}: expected_arrays must equal canonical TRACKED_SEVEN_FIELDS")
        if len(self.logical_env_ids) != self.nworld or len(set(self.logical_env_ids)) != self.nworld:
            raise ValueError(f"{self.cell_id}: logical_env_ids must have {self.nworld} unique IDs")
        if any(i < 0 for i in self.logical_env_ids):
            raise ValueError(f"{self.cell_id}: negative logical_env_id")
        if (self.det_mode == "NONE") != (self.variant == "NONE_W"):
            raise ValueError(f"{self.cell_id}: NONE mode must pair exclusively with NONE_W variant")
        if self.scene == "sharpa_wave" and self.amp is not None:
            raise ValueError(f"{self.cell_id}: sharpa_wave requires amp=None")
        if self.scene == "unitree_g1_with_hands" and self.amp != 0.3:
            raise ValueError(f"{self.cell_id}: Phase 1 unitree_g1_with_hands requires amp=0.3")

        if self.window == "s0_600":
            if (
                self.scene != "sharpa_wave"
                or self.start_step != 0
                or self.steps != 600
                or self.checkpoint_source != "none"
                or self.initial_condition_family != "frozen_t0_unperturbed_plus_id"
            ):
                raise ValueError(f"{self.cell_id}: invalid s0_600 cell definition")
        elif self.window == "s0_100":
            if (
                self.start_step != 0
                or self.steps != 100
                or self.checkpoint_source != "none"
                or self.initial_condition_family != "frozen_t0_unperturbed_plus_id"
            ):
                raise ValueError(f"{self.cell_id}: invalid s0_100 cell definition")
        elif self.window == "s0_50":
            if (
                self.scene != "unitree_g1_with_hands"
                or self.start_step != 0
                or self.steps != 50
                or self.checkpoint_source != "none"
                or self.initial_condition_family != "frozen_t0_unperturbed_plus_id"
            ):
                raise ValueError(f"{self.cell_id}: invalid s0_50 cell definition")
        elif self.window == "t350_400_shared":
            if (
                self.scene != "sharpa_wave"
                or self.start_step != 350
                or self.steps != 50
                or self.checkpoint_source != "stage3a_ac59348e"
                or self.initial_condition_family != "stage3a_t350_env0_broadcast"
            ):
                raise ValueError(f"{self.cell_id}: invalid t350_400_shared cell definition")
        elif self.window == "t350_400_self":
            if (
                self.scene != "sharpa_wave"
                or self.start_step != 350
                or self.steps != 50
                or self.checkpoint_source != "self_n1_t350"
                or self.initial_condition_family != "self_n1_t350_exact"
                or self.nworld != 1
            ):
                raise ValueError(f"{self.cell_id}: invalid t350_400_self cell definition")

        if self.witness_scope == "full_grasp_lift_and_taxels":
            if self.scene != "sharpa_wave" or self.window != "s0_600":
                raise ValueError(f"{self.cell_id}: full_grasp_lift_and_taxels restricted to sharpa_wave s0_600")
        return self


class Phase1ComparisonEdge(StrictPhase1Model):
    """Frozen machine-readable comparison edge separating stratum from intervention."""

    edge_id: str = Field(min_length=1)
    cell_a_id: str = Field(min_length=1)
    cell_b_id: str = Field(min_length=1)
    stratum: StratumId
    intervention: InterventionId
    shared_logical_env_ids: tuple[int, ...] = Field(min_length=1)
    step_start_a: int = Field(ge=0)
    step_start_b: int = Field(ge=0)
    compared_step_count: int = Field(gt=0)
    expect_exact_match: bool
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def _no_duplicate_shared_ids(self) -> Phase1ComparisonEdge:
        if len(set(self.shared_logical_env_ids)) != len(self.shared_logical_env_ids):
            raise ValueError(f"{self.edge_id}: duplicate entries in shared_logical_env_ids")
        if any(i < 0 for i in self.shared_logical_env_ids):
            raise ValueError(f"{self.edge_id}: negative logical_env_id in shared_logical_env_ids")
        return self


class Phase1ArchiveReferenceEdge(StrictPhase1Model):
    """Explicit cross-stack/cross-driver reference edge to a frozen archived Stage 3A local trace."""

    ref_edge_id: str = Field(min_length=1)
    hpc3_cell_id: str = Field(min_length=1)
    stage3a_host: Literal["diphtheria", "demure", "lavender"]
    stage3a_arch: ArchSm
    stage3a_driver: str
    stage3a_cuda_toolkit: str
    stage3a_archive_rel_path: str
    stage3a_trace_sha256: str = Field(min_length=64, max_length=64)
    stratum: Literal["cross_stack_cross_driver_reference"] = "cross_stack_cross_driver_reference"
    shared_logical_env_ids: tuple[int, ...] = Field(min_length=1)
    compared_step_count: int = Field(gt=0)
    expect_exact_match: Literal[False] = False
    disclosure_note: str


class Phase1Track3b2TrialSpec(StrictPhase1Model):
    """Frozen specification for one Track 3B-2 timing, CUPTI, or observe trial."""

    trial_spec_id: str = Field(min_length=1)
    job_id_logical: str = Field(min_length=1)
    track: Literal["timing", "cupti", "observe"]
    gpu_model: Hpc3GpuModel
    partition: SlurmPartitionId
    scene: SceneId
    window: Literal["t350_400_shared", "s0_50"]
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    timing_variant: TimingVariantId
    block_id: int = Field(ge=0)
    order_in_block: int = Field(ge=0)
    schedule_seed: int
    preflight_cell_id: str | None


class Phase1Track3b2JobSpec(StrictPhase1Model):
    """Frozen specification for one Track 3B-2 single-GPU job covering 2 batch sizes for 1 scene."""

    job_id_logical: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    partition: Literal["free-gpu", "free-gpu32"]
    scene: SceneId
    nworlds: tuple[int, ...] = Field(min_length=1)
    wall_minutes: int = Field(gt=0)
    teardown_reserve_minutes: int = Field(gt=0)
    prewarm_specs: tuple[str, ...] = Field(min_length=1)
    timing_trial_count: int = Field(gt=0)
    cupti_trial_count: int = Field(gt=0)
    observe_trial_count: int = Field(gt=0)


class Phase1CacheWarmupRecord(StrictPhase1Model):
    """Explicit job-local cache prewarm record excluded from Track 3B-2 timing statistics."""

    slurm_job_id: str
    hostname: str
    gpu_model: Hpc3GpuModel
    gpu_uuid: str
    xdg_cache_home: str
    cuda_cache_path: str
    xdg_cache_init_entries: int = Field(ge=0)
    cuda_cache_init_entries: int = Field(ge=0)
    warmup_elapsed_s: float = Field(ge=0.0)
    covered_specs: tuple[str, ...] = Field(min_length=1)
    completed_unit_count: int = Field(ge=0)
    post_warmup_xdg_files: int = Field(ge=0)
    post_warmup_cuda_cache_files: int = Field(ge=0)
    post_warmup_cuda_cache_bytes: int = Field(ge=0)
    max_wp_pool_highwater_mib: float = Field(default=0.0, ge=0.0)
    wp_pool_highwater_source: str = "wp.get_mempool_used_mem_high"
    passed: bool = True
    failure_reason: str = ""
    excluded_from_timing_stats: Literal[True] = True


class Phase1RolloutRecord(StrictPhase1Model):
    """Serializable Track 3B-1 rollout receipt with process identity, input/t0/checkpoint & telemetry pins (v7)."""

    cell_id: str = Field(min_length=1)
    process_uuid: str = Field(min_length=1)
    pid: int = Field(gt=0)
    start_utc_iso: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm
    gpu_uuid: str = Field(min_length=1)
    driver_version: str = Field(min_length=1)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    input_bundle_rel: str
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    checkpoint_source: CheckpointSourceId
    checkpoint_npz_rel: str = ""
    checkpoint_sha256: str = ""
    ladder_stage: ExecutionLadderStage
    scene: SceneId
    window: WindowId
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    variant: Phase1VariantId
    trace_npz_rel: str
    trace_npz_sha256: str
    t0_state_npz_rel: str
    t0_state_npz_sha256: str
    final_seven_field_sha256: str
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    t0_restore_matched: bool
    step_cursor: int = Field(ge=0)
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)
    all_finite: bool
    physical_witness_passed: bool
    wp_pool_highwater_mib: float
    wp_pool_highwater_source: str = Field(min_length=1)
    telemetry_pre: Phase1GpuTelemetrySnapshot
    telemetry_post: Phase1GpuTelemetrySnapshot
    vram_guard_passed: bool
    passed: bool
    failure_reason: str = ""


class Phase1RatioSummary(StrictPhase1Model):
    """Paired-block timing ratio summary (primary Student-t log-ratio CI + secondary bootstrap median CI)."""

    numerator_variant: TimingVariantId
    denominator_variant: TimingVariantId
    block_count: int = Field(ge=2)
    paired_ratios: tuple[float, ...]
    geom_mean: float = Field(gt=0.0)
    geom_ci95_low: float = Field(gt=0.0)
    geom_ci95_high: float = Field(gt=0.0)
    median_ratio: float = Field(gt=0.0)
    median_boot_ci95_low: float = Field(gt=0.0)
    median_boot_ci95_high: float = Field(gt=0.0)
    bootstrap_resamples: int = Field(gt=0)
    bootstrap_seed: int
    ci_scope_note: str = (
        "Primary: exp(mean(log r) +/- t[0.975, df=B-1] * sample_sd(log r)/sqrt(B)). "
        "Secondary: median of paired block ratios with paired-block percentile bootstrap. "
        "Both are pointwise exploratory 95% CIs, not simultaneous across cells."
    )


class Phase1BudgetRow(StrictPhase1Model):
    """Single-partition budget row (never mixes free-gpu and free-gpu32)."""

    component_id: str
    gpu_models: tuple[Hpc3GpuModel, ...]
    partition: SlurmPartitionId
    job_count: int = Field(ge=0)
    wall_minutes_per_job: int = Field(ge=0)
    teardown_minutes_per_job: int = Field(ge=0)
    conservative_gpu_hours: float = Field(ge=0.0)
    max_service_units: float = Field(default=0.0, ge=0.0, le=0.0)
    notes: str


class Phase1BudgetAmendment(StrictPhase1Model):
    old_config_path: str
    old_config_sha256: str = Field(min_length=64, max_length=64)
    old_cap_gpu_hours: float = Field(gt=0.0)
    proposed_cap_gpu_hours: float = Field(gt=0.0)
    derived_conservative_total_gpu_hours: float = Field(gt=0.0)
    headroom_gpu_hours: float = Field(ge=0.0)
    max_service_units: float = Field(default=0.0, ge=0.0, le=0.0)
    target_image_build_name: str
    sif_pin_resolution_policy: str
    rows: tuple[Phase1BudgetRow, ...]


class Phase1FrozenContract(StrictPhase1Model):
    """Top-level frozen machine-readable Stage 3B Phase 1 v9 contract."""

    schema_version: Literal[9] = 9
    stage: str
    executor_task_id: str
    gate_task_id: str
    planned_baseline_models: tuple[Hpc3GpuModel, ...]
    controlled_driver_version: str = PHASE1_CONTROLLED_DRIVER_VERSION
    scene_tar_sha256: str = SCENE_TAR_SHA256
    scene_manifest_sha256: str = SCENE_MANIFEST_SHA256
    stage3a_t350_ckpt_sha256: str = STAGE3A_T350_CKPT_SHA256
    overlay_build_job_id: str = "60488518"
    overlay_audit_sha256: str = "6933160b6abf14c3653c4d851b054a61f71833cbd8c022675713bdc77c526fa7"
    target_image_build_name: str = "navprobe-cu128-v3-a1"
    vram_guard_profiles: tuple[Phase1VramGuardProfile, ...]
    device_buffer_predictions: tuple[Phase1DeviceBufferPredictionRow, ...]
    track3b1_cells: tuple[Phase1RolloutCellSpec, ...]
    track3b1_edges: tuple[Phase1ComparisonEdge, ...]
    stage3a_archive_reference_edges: tuple[Phase1ArchiveReferenceEdge, ...]
    track3b2_jobs: tuple[Phase1Track3b2JobSpec, ...]
    track3b2_trials: tuple[Phase1Track3b2TrialSpec, ...]
    budget_amendment: Phase1BudgetAmendment
    runtime_provenance_notes: tuple[str, ...]
    cleanup_policy_notes: tuple[str, ...]


class Phase1NodeRunProvenance(StrictPhase1Model):
    """Immutable job-start provenance, staged paths & cache receipt saved once per job before child workers (V6-4)."""

    slurm: SlurmNodeContext
    slurm_restart_count_raw: str | None
    slurm_restart_count_source: SlurmRestartCountSource
    warp_runtime: WarpRuntimeProvenance
    installed_packages: dict[str, str]
    installed_package_record_sha256: dict[str, str]
    contract_path: str
    contract_sha256: str = Field(min_length=64, max_length=64)
    input_manifest_path: str
    input_manifest_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_path: str
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    overlay_receipt_path: str
    overlay_receipt_sha256: str = Field(min_length=64, max_length=64)
    gpu_model: Hpc3GpuModel
    detected_gpu_name: str
    detected_arch: ArchSm
    detected_sm_count: int = Field(gt=0)
    detected_gpu_uuid: str
    detected_driver_version: str
    same_driver_stratum_eligible: bool
    vram_profile_id: str
    xdg_cache_home: str
    cuda_cache_path: str
    xdg_cache_init_entries: int = Field(ge=0)
    cuda_cache_init_entries: int = Field(ge=0)
    local_scenes_dir: str
    scene_closure_sha256: str
    scene_closure_file_count: int = Field(gt=0)
    local_scenes_tar_path: str | None = None
    local_scenes_tar_sha256: str | None = None
    local_scenes_tar_sha256_verified: bool

    @model_validator(mode="after")
    def _validate_restart_count_provenance(self) -> Phase1NodeRunProvenance:
        if self.slurm_restart_count_source == "env_explicit":
            if self.slurm_restart_count_raw is None or not self.slurm_restart_count_raw.strip():
                raise ValueError("env_explicit slurm_restart_count_source requires non-empty slurm_restart_count_raw")
            if self.slurm_restart_count_raw.strip() != str(self.slurm.slurm_restart_count):
                raise ValueError("slurm_restart_count_raw contradicts slurm.slurm_restart_count")
        else:
            if self.slurm_restart_count_raw is not None:
                raise ValueError(f"{self.slurm_restart_count_source} requires slurm_restart_count_raw=None")
            if self.slurm.slurm_restart_count != 0:
                raise ValueError(f"{self.slurm_restart_count_source} requires slurm_restart_count==0")
        return self
