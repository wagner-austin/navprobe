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

SIGNED_FLOOR_THRESHOLD_M: float = -0.025
SHARPA_MUG_FLOOR_THRESHOLD_M: float = -0.005
SHARPA_MUG_DELTA_LIFT_MIN_M: float = 0.040
SHARPA_DISTINCT_ACTIVE_TAXELS_MIN: int = 200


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
