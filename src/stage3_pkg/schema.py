"""Strict Pydantic v2 schemas (strict=True, v6) for Stage 3A rollouts, witnesses, gates, and comparators."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SceneId = Literal["sharpa_wave", "unitree_g1_with_hands"]
DetModeId = Literal["ALL", "NONE"]
Variant3Id = Literal["W", "U", "E", "P", "R", "PR"]
DispatchPathKind = Literal[
    "wheel_upstream_sort_reduce",
    "overlay_direct_upstream_sort_reduce",
    "overlay_captured_cond_upstream_sort_reduce",
    "skipped_inactive_target",
]

SCHEMA_VERSION: int = 6
SIGNED_FLOOR_THRESHOLD_M: float = -0.025
SHARPA_MUG_FLOOR_THRESHOLD_M: float = -0.005
SHARPA_MUG_DELTA_LIFT_MIN_M: float = 0.040
SHARPA_DISTINCT_ACTIVE_TAXELS_MIN: int = 200
WORLD_PERM_N9: tuple[int, ...] = (5, 2, 8, 0, 7, 1, 4, 6, 3)

EXPECTED_SCENE_CLOSURE_FILE_COUNT: int = 194
REQUIRED_PACKAGES: tuple[str, ...] = ("mujoco", "mujoco-warp", "warp-lang", "numpy", "pydantic")
PINNED_SOFTWARE_STACK: dict[str, str] = {
    "mujoco": "4.1.0",
    "mujoco-warp": "4.1.0",
    "warp-lang": "1.20.0",
    "numpy": "2.5.5",
    "pydantic": "2.14.4",
}
PINNED_CUDA_TOOLKIT_VERSION: str = "13.4"
EXPECTED_SMALL_COMPARISON_COUNT: int = 60
EXPECTED_FULL_PREFLIGHT_COMPARISON_COUNT: int = 74

COMPOSITE_CAPACITY: int = 1024
COMPOSITE_EMITTED: int = 96
COMPOSITE_N_DEST: int = 16
COMPOSITE_COMPONENTS: int = 6

PINNED_MODEL_OPTIONS_SHA256: dict[SceneId, str] = {
    "sharpa_wave": "6ccd3b4e0f3beb569a4d217aa3742248082d5d299dc9bbc99b744781f0b7a311",
    "unitree_g1_with_hands": "53573f4d06919b5c2b27c0f19e9a9be5cea49da9bd6d54c7e1653acfa6797d92",
}

PINNED_HOST_SO_SHA256: dict[str, str] = {
    "demure": "5ce1095bbfcceb3e5fe0baa52e5571a5ee2c4f0b1b82f18642ae68a37136ddaa",
    "diphtheria": "70b90b45159d610306832557240962547d2a48456cf6c16d5c0209f4477c60dc",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class SceneExpectedSchema(StrictModel):
    scene_id: SceneId
    nq: int
    nv: int
    nu: int
    nbody: int
    ngeom: int
    nsensordata: int
    nconmax: int
    njmax: int
    xml_sha256: str


SCENE_EXPECTED_SCHEMAS: dict[SceneId, SceneExpectedSchema] = {
    "sharpa_wave": SceneExpectedSchema(
        scene_id="sharpa_wave",
        nq=35,
        nv=34,
        nu=28,
        nbody=27,
        ngeom=117,
        nsensordata=10686,
        nconmax=64,
        njmax=256,
        xml_sha256="0767c2185def4fb2f8e9c721de71a269f61f21bddcbe98d5c01ff5c9d8bdfeaa",
    ),
    "unitree_g1_with_hands": SceneExpectedSchema(
        scene_id="unitree_g1_with_hands",
        nq=50,
        nv=49,
        nu=43,
        nbody=45,
        ngeom=101,
        nsensordata=12,
        nconmax=128,
        njmax=512,
        xml_sha256="8c42984b0c53a71792758be8f4623c14283bb01473b48f2f5176b990617eee4c",
    ),
}


class HostVramGuardConfig(StrictModel):
    preflight_min_free_mib: int
    post_max_pool_mib: float
    post_min_free_mib: int


HOST_VRAM_GUARDS: dict[str, HostVramGuardConfig] = {
    "demure": HostVramGuardConfig(preflight_min_free_mib=15500, post_max_pool_mib=10000.0, post_min_free_mib=10000),
    "diphtheria": HostVramGuardConfig(preflight_min_free_mib=9500, post_max_pool_mib=7500.0, post_min_free_mib=3000),
    "lavender": HostVramGuardConfig(preflight_min_free_mib=3200, post_max_pool_mib=2500.0, post_min_free_mib=500),
}


class ApprovedPackagePins(StrictModel):
    schema_version: int
    harness_source_sha256: str
    contract_sha256: str
    scene_closure_sha256: str
    scene_closure_file_count: int
    package_manifest_sha256: str


class VramTelemetrySample(StrictModel):
    telemetry_ok: bool
    source: str
    expected_gpu_uuid: str
    gpu_uuid: str
    gpu_name: str
    driver_version: str
    total_mib: float
    used_mib: float
    free_mib: float


class VramGuardResult(StrictModel):
    telemetry_ok: bool
    host_guard_key: str
    pre: VramTelemetrySample
    post: VramTelemetrySample
    wp_pool_highwater_mib: float
    guard_passed: bool
    guard_reason: str


class DispatchTargetAudit(StrictModel):
    site_id: int
    stream_is_capturing: bool
    kernel_key: str
    target_label: str
    components: int
    scalar_dtype: str
    reduce_op: int
    capacity: int
    dest_span: int
    buckets: tuple[int, ...]
    dispatch_path: DispatchPathKind
    actual_native_symbol: str
    keys_ptr: int
    values_ptr: int
    dest_ptr: int


class EnvFloorWitness(StrictModel):
    env_id: int
    min_moving_coll_geom_z_m: float
    worst_geom_id: int
    worst_geom_name: str
    worst_geom_type: str
    worst_step: int
    min_body_com_z_m: float
    all_geom_finite: bool
    passed_floor_threshold: bool
    passed_com_nonnegative: bool


class FloorWitnessBundle(StrictModel):
    floor_plane_geom_id: int
    floor_plane_z_m: float
    threshold_m: float
    evaluated_moving_coll_geom_ids: tuple[int, ...]
    exempt_static_or_visual_geom_ids: tuple[int, ...]
    unsupported_geom_ids: tuple[int, ...]
    per_env: tuple[EnvFloorWitness, ...]
    all_envs_passed: bool


class TactileWitness(StrictModel):
    all_finite: bool
    all_nonnegative: bool
    within_cutoff: bool
    min_val: float
    max_val: float
    max_distinct_active_taxels_by_env: tuple[int, ...]
    max_active_taxels_ch0_by_env: tuple[int, ...]
    max_nonzero_entries_by_env: tuple[int, ...]
    passed: bool


class SharpaSceneWitness(StrictModel):
    window_kind: Literal["canonical_s600", "timing_t350_400"]
    env0_max_total_contacts: int
    env0_max_hand_mug_contacts: int
    env0_cum_hand_mug_contacts: int
    env0_min_step_hand_mug_contacts: int
    env0_max_distinct_active_taxels: int
    env0_max_active_taxels_ch0: int
    env0_max_nonzero_tactile: int
    env0_init_mug_bottom_z_m: float
    env0_min_mug_bottom_z_m: float
    env0_max_mug_bottom_delta_z_m: float
    env0_init_mug_xpos_z_m: float
    env0_max_mug_xpos_delta_z_m: float
    per_env_cum_total_contacts: tuple[int, ...]
    per_env_cum_hand_mug_contacts: tuple[int, ...]
    per_env_min_step_hand_mug_contacts: tuple[int, ...]
    per_env_max_mug_bottom_delta_z_m: tuple[float, ...]
    passed_canonical_env0: bool
    passed_perturbed_envs: bool
    passed: bool


class G1SceneWitness(StrictModel):
    per_env_cum_total_contacts: tuple[int, ...]
    per_env_cum_foot_floor_contacts: tuple[int, ...]
    passed_zero_overflow: bool
    passed: bool


class Track31SlotSpec(StrictModel):
    host: str
    scene: SceneId
    amp: float | None
    nworld: int
    steps: int


TRACK31_SUMMARY_SPECS: dict[str, Track31SlotSpec] = {
    "track31_sharpa_wave_replay_n1_s600_summary.json": Track31SlotSpec(
        host="diphtheria", scene="sharpa_wave", amp=None, nworld=1, steps=600
    ),
    "track31_sharpa_wave_replay_n9_s600_summary.json": Track31SlotSpec(
        host="diphtheria", scene="sharpa_wave", amp=None, nworld=9, steps=600
    ),
    "track31_unitree_g1_with_hands_amp0.3_n1_s100_summary.json": Track31SlotSpec(
        host="diphtheria", scene="unitree_g1_with_hands", amp=0.3, nworld=1, steps=100
    ),
    "track31_unitree_g1_with_hands_amp0.3_n9_s100_summary.json": Track31SlotSpec(
        host="diphtheria", scene="unitree_g1_with_hands", amp=0.3, nworld=9, steps=100
    ),
}

TRACK31_PHASE_B_SUMMARY_SPECS: dict[str, Track31SlotSpec] = {
    "track31_unitree_g1_with_hands_amp0.0_n1_s100_summary.json": Track31SlotSpec(
        host="diphtheria", scene="unitree_g1_with_hands", amp=0.0, nworld=1, steps=100
    ),
    "track31_unitree_g1_with_hands_amp0.0_n9_s100_summary.json": Track31SlotSpec(
        host="diphtheria", scene="unitree_g1_with_hands", amp=0.0, nworld=9, steps=100
    ),
}

APPROVED_V6_2_PREFLIGHT_PINS: ApprovedPackagePins = ApprovedPackagePins(
    schema_version=6,
    harness_source_sha256="262f6807b47e1a34ceba9cee8dd91ad15c16abd2dd424f0bd274fa704b5c226f",
    contract_sha256="7d03cc93243018ede77ee70a54428b038b67714f8b2d8442051aad465daf2dcf",
    scene_closure_sha256="b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4",
    scene_closure_file_count=194,
    package_manifest_sha256="f6cfd77aae8ef97a6fd6a2348b1550e464438d65f9818b4eb29f8b1eaa77e111",
)
APPROVED_V6_2_T350_AUDIT_SHA256: str = "62e0f30c2beda90ac986b29bb44e6ac328b5a5b2f035508c01149941ce26e3e3"
APPROVED_V6_2_T350_CKPT_SHA256: str = "ac59348e4e7d7441f95a4eb9ee76798529780d550892472842f61e32e131c6b6"
APPROVED_V6_2_FULL_PREFLIGHT_GATE_SHA256: str = "e32b5811d8a938ff658f23680a9ff6e40092d4f9f6bd31c68a275397fff8b69c"

APPROVED_V7_1_PREFLIGHT_LARGE_PINS: ApprovedPackagePins = ApprovedPackagePins(
    schema_version=6,
    harness_source_sha256="5cc3e6b4ed3d8f2dd72dc51de1f3600574a06fd2e2bb7298a574a9db148e61cd",
    contract_sha256="0e4389508d49b791bda1cf5d58c401f37094ace38530ee68eb2b6d99dc231ff2",
    scene_closure_sha256="b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4",
    scene_closure_file_count=194,
    package_manifest_sha256="2a95f803348ea6eed562747f5379ab32ffecd0d8593c7e03f2704ab7ed4cc01a",
)
APPROVED_V7_1_LARGE_GATE_SHA256: str = "daa41ca45896962aa5caae005cca709ea7c867880eb53bc5d886789b5c7ce92c"


class RolloutRecord(StrictModel):
    schema_version: int = 6
    host: str
    pid: int
    arch_sm: str
    gpu_name: str
    active_gpu_uuid: str
    driver_version: str
    cuda_toolkit_version: str
    python_version: str
    installed_packages: dict[str, str]
    harness_source_sha256: str
    contract_sha256: str
    package_manifest_sha256: str
    model_options_sha256: str
    scene: SceneId
    nconmax: int
    njmax: int
    det_mode: DetModeId
    variant: Variant3Id
    exec_mode: Literal["graph", "eager"]
    nworld: int
    steps: int
    window_label: str
    canonical_input_origin: str
    amp: float | None
    perm: tuple[int, ...] | None
    logical_env_ids: tuple[int, ...]
    rep: int
    xml_rel: str
    xml_sha256: str
    scene_closure_sha256: str
    scene_closure_verified_file_count: int
    inputs_npz_rel: str
    inputs_npz_sha256: str
    ctrl_npy_rel: str
    ctrl_npy_sha256: str
    t350_ckpt_sha256: str | None
    t350_audit_sha256: str | None
    t350_pre_capture_sha256: str | None
    t350_post_restore_sha256: str | None
    so_path_used: str | None
    so_sha256: str | None
    trace_npz_rel: str
    trace_npz_sha256: str
    kinematics_alignment_note: str
    pure_wheel_overflow_buf_count: int | None
    pure_wheel_excluded_counter_buf_count: int | None
    dispatch_targets: tuple[DispatchTargetAudit, ...]
    all_fields_finite: bool
    mj_overflow_union: int
    mj_overflow_nonzero_steps: int
    warp_error_union: int
    warp_error_nonzero_steps: int
    step_witness_cursor: int
    floor_witness: FloorWitnessBundle
    tactile_witness: TactileWitness | None
    sharpa_witness: SharpaSceneWitness | None
    g1_witness: G1SceneWitness | None
    vram_guard: VramGuardResult
    harness_health_ok: bool
    physical_witness_passed: bool
    compile_capture_s: float
    replay_s: float
    total_elapsed_s: float


class FirstMismatch(StrictModel):
    step: int
    env_id: int
    field: str
    flat_idx: int
    a_hex: str
    b_hex: str
    a_val: float
    b_val: float


class BitwiseComparisonRecord(StrictModel):
    label: str
    comparison_kind: Literal["determinism_check", "control_mode_diff_diagnostic"]
    trace_a_rel: str
    trace_b_rel: str
    trace_a_sha256: str
    trace_b_sha256: str
    compared_env_ids: tuple[int, ...]
    compared_steps: int
    schema_and_inputs_valid: bool
    raw_traces_finite_and_error_free: bool
    input_initial_state_bytes_equal: bool
    input_ctrl_bytes_equal: bool
    field_bit_diffs: dict[str, int]
    total_scalar_comparisons: int
    total_bit_diffs: int
    byte_match: bool
    first_mismatch: FirstMismatch | None
    per_env_contact_count_diffs: int
    per_env_contact_pair_multiset_diffs: int
    contacts_match: bool
    rejection_reasons: tuple[str, ...]
    valid_match: bool


class CompositeSyntheticTestRecord(StrictModel):
    schema_version: int = 6
    host: str
    gpu_name: str
    active_gpu_uuid: str
    driver_version: str
    cuda_toolkit_version: str
    harness_source_sha256: str
    contract_sha256: str
    package_manifest_sha256: str
    scene_closure_sha256: str
    so_sha256: str
    artifact_npz_rel: str
    artifact_npz_sha256: str
    components: int
    capacity: int
    emitted_count: int
    variants_tested: tuple[Variant3Id, ...]
    bit_diffs_vs_W_eager: dict[str, int]
    bit_diffs_vs_W_graph: dict[str, int]
    bit_diffs_eager_vs_graph_by_variant: dict[str, int]
    all_six_components_nonzero: bool
    cancellation_checked: bool
    signed_zero_checked: bool
    vram_guard: VramGuardResult
    passed: bool


class WheelObserverFaultRecord(StrictModel):
    schema_version: int = 6
    host: str
    gpu_name: str
    active_gpu_uuid: str
    driver_version: str
    cuda_toolkit_version: str
    harness_source_sha256: str
    contract_sha256: str
    package_manifest_sha256: str
    scene_closure_sha256: str
    clean_emitted_sum: float
    clean_identified_overflow_bufs: int
    clean_excluded_counter_bufs: int
    clean_graph_warp_error: int
    fault_while_graph_warp_error: int
    vram_guard: VramGuardResult
    passed: bool


class T350ContinuationAuditRecord(StrictModel):
    schema_version: int = 6
    host: str
    gpu_name: str
    active_gpu_uuid: str
    driver_version: str
    cuda_toolkit_version: str
    harness_source_sha256: str
    contract_sha256: str
    package_manifest_sha256: str
    scene_closure_sha256: str
    xml_sha256: str
    model_options_sha256: str
    ckpt_path_rel: str
    ckpt_sha256: str
    continuous_trace_sha256: str
    restored_graph_trace_sha256: str
    pre_capture_sha256: str
    post_restore_sha256: str
    producer_all_finite: bool
    restored_all_finite: bool
    producer_mj_overflow_union: int
    producer_warp_error_union: int
    restored_mj_overflow_union: int
    restored_warp_error_union: int
    first_step_t351_bit_diffs: dict[str, int]
    full_t350_400_bit_diffs: dict[str, int]
    total_bit_diffs: int
    vram_guard: VramGuardResult
    passed: bool


class SmallPreflightGateManifest(StrictModel):
    schema_version: int = 6
    expect_phase: Literal["small", "full-preflight"]
    harness_source_sha256: str
    contract_sha256: str
    package_manifest_sha256: str
    scene_closure_sha256: str
    expected_cell_count: int
    unique_rollout_count: int
    duplicate_key_count: int
    missing_expected_cell_count: int
    record_integrity_error_count: int
    provenance_error_count: int
    prerequisite_error_count: int
    missing_comparison_count: int
    comparison_count: int
    wheel_observer_fault_shas: dict[str, str]
    composite_6comp_shas: dict[str, str]
    track31_summary_shas: dict[str, str]
    t350_audit_sha256: str
    t350_ckpt_sha256: str
    rollout_record_shas: dict[str, str]
    all_determinism_comparisons_valid_match: bool
    overall_passed: bool
