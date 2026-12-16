"""Strict Pydantic v2 schemas and canonical constants for Stage 4 single-factor version sensitivity."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SceneId = Literal["sharpa_wave", "unitree_g1_with_hands"]
SceneKeyId = Literal["sharpa_n1_s0_600", "sharpa_n9_s0_100", "g1_n9_s0_100"]
HostId = Literal["diphtheria", "demure", "lavender"]
StackId = Literal[
    "S0_BASE",
    "S1_CU13",
    "S2_WARP119",
    "S3_WARP1201",
    "S4_MJW401",
    "OBS_DEMURE_S0",
    "OBS_LAVENDER_S0",
]
VariantId = Literal["ALL_W", "ALL_PR", "NONE_W"]
RepeatId = Literal["r0", "r1", "r2_drift"]
CacheRoleId = Literal["cohort_first_empty", "cohort_reuse"]
EMPTY_CACHE_TREE_SHA256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
WitnessScopeId = Literal["full_grasp_lift_and_taxels", "floor_com_and_contact"]
ExecutionPhaseId = Literal[
    "phase1a_diphtheria_baseline",
    "phase1b_diphtheria_interventions",
    "phase1c_diphtheria_post_intervention_drift_screen",
    "phase2_demure_observational",
    "phase3_lavender_observational",
]
EdgeStratumId = Literal[
    "within_stack_repeatability",
    "within_stack_baseline_drift_screen",
    "within_stack_w_vs_pr",
    "combined_stack_cross_version",
    "single_factor_cross_version",
    "none_nondeterministic_control",
    "observational_cross_driver_sku",
    "observational_same_driver_cross_arch_cu12",
    "observational_cross_driver_sku_vs_archived_hpc3",
]

TRACKED_SEVEN_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
    "sensordata",
)

CONTINUATION_ELEVEN_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
    "ctrl",
    "time",
    "qfrc_applied",
    "xfrc_applied",
    "sensordata",
)

PINNED_SCENE_CLOSURE_SHA256: str = "b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4"
PINNED_SCENE_CLOSURE_FILES: int = 194
SIGNED_FLOOR_THRESHOLD_M: float = -0.025
SHARPA_MUG_FLOOR_THRESHOLD_M: float = -0.005
SHARPA_MUG_DELTA_LIFT_MIN_M: float = 0.040
SHARPA_DISTINCT_ACTIVE_TAXELS_MIN: int = 200
SHARPA_EXPECTED_TACTILE_SENSOR_COUNT: int = 5
SHARPA_EXPECTED_TACTILE_TAXEL_COUNT: int = 3562
SHARPA_EXPECTED_TACTILE_SENSOR_DIMS: tuple[int, ...] = (2130, 2139, 2139, 2139, 2139)

SCENE_DIMS: dict[SceneId, dict[str, int]] = {
    "sharpa_wave": {
        "nq": 35,
        "nv": 34,
        "nu": 28,
        "nbody": 27,
        "ngeom": 117,
        "nsensordata": 10686,
        "nconmax": 64,
        "njmax": 256,
    },
    "unitree_g1_with_hands": {
        "nq": 50,
        "nv": 49,
        "nu": 43,
        "nbody": 45,
        "ngeom": 101,
        "nsensordata": 12,
        "nconmax": 128,
        "njmax": 512,
    },
}

SCENE_FIELD_DIMS: dict[SceneId, dict[str, int]] = {
    "sharpa_wave": {
        "qpos": 35,
        "qvel": 34,
        "qacc": 34,
        "qfrc_smooth": 34,
        "qfrc_constraint": 34,
        "qacc_warmstart": 34,
        "sensordata": 10686,
    },
    "unitree_g1_with_hands": {
        "qpos": 50,
        "qvel": 49,
        "qacc": 49,
        "qfrc_smooth": 49,
        "qfrc_constraint": 49,
        "qacc_warmstart": 49,
        "sensordata": 12,
    },
}


class StrictStage4Model(BaseModel):
    """Canonical strict immutable Pydantic v2 base model."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class HostVramLimits(StrictStage4Model):
    """Dual discrete sampled VRAM limits covering BOTH total device memory and Warp mempool highwater."""

    host: HostId
    gpu_uuid: str = Field(min_length=1)
    max_total_device_used_mib: float = Field(gt=0.0)
    preflight_min_free_mib: float = Field(gt=0.0)
    post_cell_min_free_mib: float = Field(gt=0.0)
    post_cell_max_pool_mib: float = Field(gt=0.0)
    host_wall_cap_minutes: int = Field(gt=0)


HOST_VRAM_LIMITS: dict[HostId, HostVramLimits] = {
    "diphtheria": HostVramLimits(
        host="diphtheria",
        gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
        max_total_device_used_mib=10240.0,
        preflight_min_free_mib=9500.0,
        post_cell_min_free_mib=1800.0,
        post_cell_max_pool_mib=7500.0,
        host_wall_cap_minutes=90,
    ),
    "demure": HostVramLimits(
        host="demure",
        gpu_uuid="GPU-faebf8b5-ce63-6e5b-9188-ef23c0412abc",
        max_total_device_used_mib=14336.0,
        preflight_min_free_mib=15500.0,
        post_cell_min_free_mib=10000.0,
        post_cell_max_pool_mib=10000.0,
        host_wall_cap_minutes=25,
    ),
    "lavender": HostVramLimits(
        host="lavender",
        gpu_uuid="GPU-0cf6a044-af9a-84f2-95a8-a84e49e77ede",
        max_total_device_used_mib=3584.0,
        preflight_min_free_mib=3200.0,
        post_cell_min_free_mib=400.0,
        post_cell_max_pool_mib=2500.0,
        host_wall_cap_minutes=20,
    ),
}


class GpuTelemetrySnapshot(StrictStage4Model):
    """Point-in-time nvidia-smi telemetry snapshot."""

    captured_utc_iso: str
    gpu_uuid: str
    sm_clock_mhz: int | None
    mem_clock_mhz: int | None
    temp_c: int | None
    power_w: float | None
    gpu_util_pct: int | None
    mem_used_mib: float | None
    mem_free_mib: float | None
    mem_reserved_mib: float | None = None
    mem_total_mib: float | None
    telemetry_ok: bool
    unavailable_fields: tuple[str, ...] = ()
    error: str = ""


class ResidentComputeProcess(StrictStage4Model):
    """One live GPU compute process reported by nvidia-smi --query-compute-apps."""

    pid: int = Field(ge=0)
    process_name: str
    used_memory_mib: float | None


class VramGuardVerdict(StrictStage4Model):
    """Pass/fail verdict over both total-device nvidia-smi memory and Warp mempool highwater."""

    passed: bool
    host: HostId
    phase: Literal["prelaunch", "post_cell"]
    total_device_used_mib: float
    total_device_free_mib: float
    wp_pool_highwater_mib: float
    wp_pool_highwater_source: str
    reasons: tuple[str, ...]


class RuntimeProvenanceRecord(StrictStage4Model):
    """Live runtime provenance captured inside the worker process (distinct from static ELF strings)."""

    python_executable: str
    python_version: str
    hostname: str
    gpu_uuid: str
    gpu_name: str
    gpu_arch: str
    driver_version: str
    warp_version: str
    warp_cuda_toolkit_version: int
    warp_nvrtc_version: str
    warp_config_mode: str
    warp_config_enable_backward: bool
    warp_config_verify_cuda: bool
    mujoco_version: str
    mujoco_warp_version: str
    numpy_version: str
    loaded_cuda_nvrtc_maps: tuple[str, ...]
    overlay_so_sha256: str | None
    overlay_abi_version: int | None
    effective_model_options_sha256: str
    effective_model_options: dict[str, str | int | float | bool]


class Stage4CellSpec(StrictStage4Model):
    """One executable Stage 4 cell with explicit execution order and phase."""

    execution_order: int = Field(ge=0)
    execution_phase: ExecutionPhaseId
    cell_id: str = Field(min_length=1)
    stack_id: StackId
    host: HostId
    scene_key: SceneKeyId
    scene: SceneId
    window: Literal["s0_600", "s0_100"]
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    nconmax: int = Field(gt=0)
    njmax: int = Field(gt=0)
    variant: VariantId
    repeat: RepeatId
    exec_mode: Literal["graph"] = "graph"
    witness_scope: WitnessScopeId
    input_bundle_rel: str = Field(min_length=1)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    watchdog_timeout_s: int = Field(gt=0)
    cache_cohort_id: str = Field(min_length=1)
    cache_role: CacheRoleId

    @model_validator(mode="after")
    def _check_cell_invariants(self) -> Stage4CellSpec:
        if self.scene_key == "sharpa_n1_s0_600":
            if self.scene != "sharpa_wave" or self.nworld != 1 or self.steps != 600:
                raise ValueError(f"{self.cell_id}: sharpa_n1_s0_600 mismatch")
            if self.witness_scope != "full_grasp_lift_and_taxels":
                raise ValueError(f"{self.cell_id}: sharpa_n1_s0_600 requires full_grasp_lift_and_taxels")
        elif self.scene_key == "sharpa_n9_s0_100":
            if self.scene != "sharpa_wave" or self.nworld != 9 or self.steps != 100:
                raise ValueError(f"{self.cell_id}: sharpa_n9_s0_100 mismatch")
        elif self.scene_key == "g1_n9_s0_100":
            if self.scene != "unitree_g1_with_hands" or self.nworld != 9 or self.steps != 100:
                raise ValueError(f"{self.cell_id}: g1_n9_s0_100 mismatch")
        if self.repeat == "r2_drift":
            if self.stack_id != "S0_BASE" or self.execution_phase != "phase1c_diphtheria_post_intervention_drift_screen":
                raise ValueError(f"{self.cell_id}: r2_drift allowed only in phase1c on S0_BASE")
        return self


class Stage4EdgeSpec(StrictStage4Model):
    """One machine-readable Stage 4 comparison edge with strict stratum separation."""

    edge_id: str = Field(min_length=1)
    stratum: EdgeStratumId
    factor: str | None = None
    cell_a: str = Field(min_length=1)
    cell_b: str | None = None
    cell_b_archived_producer: str | None = None
    cell_b_archived_trace_rel_from_archives: str | None = None
    cell_b_archived_trace_sha256: str | None = None
    cell_b_archived_record_rel_from_archives: str | None = None
    cell_b_archived_record_sha256: str | None = None
    cell_b_transitive_stage3b_audited_matches: tuple[str, ...] = ()
    expect_exact_match: bool | None
    triggers_stop_on_diff: bool

    @model_validator(mode="after")
    def _check_stratum_contract(self) -> Stage4EdgeSpec:
        is_archived = self.stratum == "observational_cross_driver_sku_vs_archived_hpc3"
        if is_archived:
            if self.cell_b is not None or not self.cell_b_archived_trace_sha256 or not self.cell_b_archived_record_sha256:
                raise ValueError(f"{self.edge_id}: archived edge must bind trace_sha256 & record_sha256 with cell_b=None")
        else:
            if not self.cell_b:
                raise ValueError(f"{self.edge_id}: live edge must specify cell_b")
        if self.stratum == "single_factor_cross_version" and self.cell_b and self.cell_b.startswith("S1_CU13__"):
            raise ValueError(f"{self.edge_id}: S1_CU13 is combined_stack_cross_version, NEVER single_factor_cross_version")
        if self.stratum == "combined_stack_cross_version":
            if not self.cell_b or not self.cell_b.startswith("S1_CU13__"):
                raise ValueError(f"{self.edge_id}: combined_stack_cross_version must target S1_CU13")
        return self


class FirstDivergenceRecord(StrictStage4Model):
    """Exact first differing float32 element across all 7 tracked fields."""

    frame: int = Field(ge=0)
    field: str
    logical_world_id: int = Field(ge=0)
    component_index: int = Field(ge=0)
    u32_hex_a: str
    u32_hex_b: str
    f32_a: float
    f32_b: float


class TraceBitwiseVerdict(StrictStage4Model):
    """Primary uint32 raw-word verdict + supplementary float64/signed-zero/NaN/ULP diagnostics."""

    exact_match: bool
    compared_float32_words: int = Field(ge=0)
    unequal_float32_words: int = Field(ge=0)
    signed_zero_diff_count: int = Field(ge=0)
    nonfinite_count_a: int = Field(ge=0)
    nonfinite_count_b: int = Field(ge=0)
    max_abs_diff_f64: float | None
    max_ulp_distance: int | None
    first_divergence: FirstDivergenceRecord | None


class ContactCsrVerdict(StrictStage4Model):
    """Unordered per-(step, logical_world_id) contact-pair multiset comparison verdict."""

    matched: bool
    scene: SceneId
    ngeom_bound: int = Field(gt=0)
    compared_world_steps: int = Field(ge=0)
    differing_world_steps: int = Field(ge=0)
    total_contacts_a: int = Field(ge=0)
    total_contacts_b: int = Field(ge=0)
    min_world_cum_contacts_a: int = Field(ge=0)
    min_world_cum_contacts_b: int = Field(ge=0)
    first_diff_step: int | None
    first_diff_world: int | None


class PhysicalWitnessVerdict(StrictStage4Model):
    """CPU MuJoCo 4.1.0 kinematic + tactile physical consistency verdict (NOT a bitwise dynamics oracle)."""

    passed: bool
    scene: SceneId
    witness_scope: WitnessScopeId
    all_finite: bool
    min_body_com_z_m: float
    min_moving_coll_geom_z_m: float
    min_world_cum_contacts: int = Field(ge=0)
    env0_mug_min_z_m: float | None = None
    env0_mug_lift_delta_m: float | None = None
    env0_max_distinct_active_taxels: int | None = None
    errors: tuple[str, ...] = ()


class Stage4CellRecord(StrictStage4Model):
    """Serializable per-cell execution receipt emitted by each fresh worker process."""

    schema_version: Literal["stage4_cell_record_v1"] = "stage4_cell_record_v1"
    cell_id: str
    execution_order: int = Field(ge=0)
    execution_phase: ExecutionPhaseId
    stack_id: StackId
    host: HostId
    scene_key: SceneKeyId
    scene: SceneId
    window: Literal["s0_600", "s0_100"]
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    variant: VariantId
    repeat: RepeatId
    process_uuid: str
    pid: int = Field(gt=0)
    start_utc_iso: str
    end_utc_iso: str
    elapsed_wall_s: float = Field(ge=0.0)
    compile_and_capture_wall_s: float = Field(ge=0.0)
    rollout_wall_s: float = Field(ge=0.0)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    scene_closure_sha256: str = Field(min_length=64, max_length=64)
    contract_sha256: str = Field(min_length=64, max_length=64)
    harness_source_manifest_sha256: str = Field(min_length=64, max_length=64)
    preflight_receipt_rel: str
    preflight_receipt_sha256: str = Field(min_length=64, max_length=64)
    cache_run_id: str = Field(min_length=1)
    cache_cohort_id: str = Field(min_length=1)
    cache_role: CacheRoleId
    xdg_cache_home: str
    cuda_cache_path: str
    xdg_cache_init_entries: int = Field(ge=0)
    cuda_cache_init_entries: int = Field(ge=0)
    xdg_cache_pre_sha256: str = Field(min_length=64, max_length=64)
    cuda_cache_pre_sha256: str = Field(min_length=64, max_length=64)
    xdg_cache_pre_manifest_rel: str = Field(min_length=1)
    cuda_cache_pre_manifest_rel: str = Field(min_length=1)
    xdg_cache_post_entries: int = Field(ge=0)
    cuda_cache_post_entries: int = Field(ge=0)
    xdg_cache_post_sha256: str = Field(min_length=64, max_length=64)
    cuda_cache_post_sha256: str = Field(min_length=64, max_length=64)
    xdg_cache_post_manifest_rel: str = Field(min_length=1)
    cuda_cache_post_manifest_rel: str = Field(min_length=1)
    trace_npz_rel: str
    trace_npz_sha256: str
    t0_state_npz_rel: str
    t0_state_npz_sha256: str
    t0_pre_capture_eleven_field_sha256: str
    t0_post_restore_eleven_field_sha256: str
    t0_restore_matched: bool
    final_seven_field_sha256: str
    step_cursor: int = Field(ge=0)
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    runtime_provenance: RuntimeProvenanceRecord
    physical_witness: PhysicalWitnessVerdict
    telemetry_pre: GpuTelemetrySnapshot
    telemetry_post: GpuTelemetrySnapshot
    vram_pre: VramGuardVerdict
    vram_post: VramGuardVerdict
    passed: bool
    failure_reason: str = ""


class ExpectedStackPins(StrictStage4Model):
    """Typed expected stack provenance verified strictly BEFORE wp.init() and asserted at runtime."""

    stack_id: StackId
    host: HostId
    gpu_uuid: str = Field(min_length=1)
    gpu_arch: str = Field(min_length=1)
    driver_version: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    warp_version: str = Field(min_length=1)
    warp_so_sha256: str = Field(min_length=64, max_length=64)
    warp_clang_so_sha256: str = Field(min_length=64, max_length=64)
    static_wp_cuda_toolkit_version: int = Field(gt=0)
    mujoco_warp_version: str = Field(min_length=1)
    mujoco_version: str = Field(min_length=1)
    numpy_version: str = Field(min_length=1)
    overlay_so_staged_rel: str | None
    overlay_so_sha256: str | None
    expected_installed_tree_sha256: str = Field(min_length=64, max_length=64)
    expected_distributions: dict[str, str]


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


class Stage4EdgeVerdict(StrictStage4Model):
    """Evaluated comparison edge verdict binding raw trace & contact CSR checks."""

    edge_id: str
    stratum: EdgeStratumId
    factor: str | None
    cell_a: str
    cell_b_label: str
    expect_exact_match: bool | None
    triggers_stop_on_diff: bool
    trace_verdict: TraceBitwiseVerdict
    contact_verdict: ContactCsrVerdict
    t0_eleven_field_matched: bool | None
    edge_passed: bool
    stop_triggered: bool
    note: str = ""
