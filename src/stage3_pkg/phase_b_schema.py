"""Strict Pydantic v2 schemas, pinned scene constants, and deterministic schedule helpers for Stage 3A Phase B (v7_1)."""

from __future__ import annotations

import pathlib
import random
from typing import Literal

import numpy as np

from stage2_pkg.schema import CuptiProfileReport, ObserveReport
from stage3_pkg.scenes import TRACKED_SEVEN_FIELDS, sha256_state_dict
from stage3_pkg.schema import (
    SCENE_EXPECTED_SCHEMAS,
    SCHEMA_VERSION,
    ApprovedPackagePins,
    DetModeId,
    SceneId,
    StrictModel,
    Variant3Id,
    VramGuardResult,
)

TimingVariantId = Literal["NONE_W", "ALL_W", "ALL_U", "ALL_PR"]
PhaseBTrackId = Literal["timing", "cupti", "observe"]

PHASE_B_TIMING_BLOCKS: int = 10
PHASE_B_TIMING_SEED: int = 20261211
PHASE_B_TIMING_STEPS: int = 50
PHASE_B_TIMING_VARIANTS: tuple[TimingVariantId, ...] = ("NONE_W", "ALL_W", "ALL_U", "ALL_PR")
PHASE_B_TIMING_SIZES: dict[SceneId, tuple[int, int]] = {
    "sharpa_wave": (64, 256),
    "unitree_g1_with_hands": (64, 128),
}
PHASE_B_CUPTI_COUNTS: dict[TimingVariantId, int] = {"ALL_PR": 3, "ALL_U": 1}
PHASE_B_OBSERVE_VARIANTS: tuple[TimingVariantId, ...] = ("ALL_PR", "ALL_U")

PINNED_SCENE_XML_SHA256: dict[SceneId, str] = {
    "sharpa_wave": "0767c2185def4fb2f8e9c721de71a269f61f21bddcbe98d5c01ff5c9d8bdfeaa",
    "unitree_g1_with_hands": "8c42984b0c53a71792758be8f4623c14283bb01473b48f2f5176b990617eee4c",
}
EXPECTED_TIMING_WINDOW: dict[SceneId, str] = {
    "sharpa_wave": "t350_400",
    "unitree_g1_with_hands": "amp0.3_s0_50",
}
EXPECTED_TIMING_AMP: dict[SceneId, float | None] = {
    "sharpa_wave": None,
    "unitree_g1_with_hands": 0.3,
}
EXPECTED_WARP_ERROR_STATUS: dict[TimingVariantId, str] = {
    "NONE_W": "not_applicable_det_mode_NONE",
    "ALL_W": "observed_pure_wheel_per_step_50step",
    "ALL_U": "observed_device_step_witness_50step",
    "ALL_PR": "observed_device_step_witness_50step",
}


def parse_timing_variant(tv: TimingVariantId) -> tuple[DetModeId, Variant3Id]:
    if tv == "NONE_W":
        return "NONE", "W"
    if tv == "ALL_W":
        return "ALL", "W"
    if tv == "ALL_U":
        return "ALL", "U"
    return "ALL", "PR"


def expected_tracked_field_dim(scene: SceneId, field_name: str) -> int:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    if field_name == "qpos":
        return sc.nq
    if field_name == "sensordata":
        return sc.nsensordata
    if field_name in ("qvel", "qacc", "qfrc_smooth", "qfrc_constraint", "qacc_warmstart"):
        return sc.nv
    raise ValueError(f"Unknown tracked field: {field_name!r}")


def build_randomized_block_schedule(
    host: str,
    scene: SceneId,
    nworld: int,
    blocks: int = PHASE_B_TIMING_BLOCKS,
    seed: int = PHASE_B_TIMING_SEED,
) -> list[tuple[int, int, TimingVariantId]]:
    """Deterministic per-(host, scene, nworld) randomized-block schedule of (block_id, order_in_block, variant)."""
    salt = sum((idx + 1) * ord(ch) for idx, ch in enumerate(f"{host}:{scene}:{nworld}"))
    rng = random.Random(seed + salt)
    sched: list[tuple[int, int, TimingVariantId]] = []
    for b in range(blocks):
        order = list(PHASE_B_TIMING_VARIANTS)
        rng.shuffle(order)
        for pos, tv in enumerate(order):
            sched.append((b, pos, tv))
    return sched


def final_seven_field_sha256_from_trace_npz(
    trace_npz_path: pathlib.Path,
    expected_step_idx: int = PHASE_B_TIMING_STEPS,
    expected_scene: SceneId | None = None,
    expected_nworld: int | None = None,
) -> str:
    """Compute exact sha256_state_dict of tracked 7 finite native float32 fields at step `expected_step_idx`."""
    with np.load(str(trace_npz_path)) as z:
        state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
        for f in TRACKED_SEVEN_FIELDS:
            if f not in z:
                raise ValueError(f"Missing tracked field {f} in {trace_npz_path.name}")
            arr = z[f]
            if arr.dtype != np.float32 or arr.ndim != 3 or arr.shape[0] != expected_step_idx + 1:
                raise ValueError(
                    f"Invalid trace {trace_npz_path.name} field {f}: dtype={arr.dtype} shape={arr.shape} exp_t={expected_step_idx + 1}"
                )
            if expected_nworld is not None and arr.shape[1] != expected_nworld:
                raise ValueError(f"Invalid trace {trace_npz_path.name} field {f} nworld={arr.shape[1]} != {expected_nworld}")
            if expected_scene is not None:
                exp_dim = expected_tracked_field_dim(expected_scene, f)
                if arr.shape[2] != exp_dim:
                    raise ValueError(f"Invalid trace {trace_npz_path.name} field {f} dim={arr.shape[2]} != {exp_dim}")
            step_arr = np.ascontiguousarray(arr[expected_step_idx])
            if not bool(np.all(np.isfinite(step_arr))):
                raise ValueError(f"Non-finite values in trace {trace_npz_path.name} field {f} at step {expected_step_idx}")
            state[f] = step_arr
    return sha256_state_dict(state)


class PhaseBLargePreflightGateManifest(StrictModel):
    schema_version: int = SCHEMA_VERSION
    expect_phase: Literal["preflight_large"] = "preflight_large"
    approved_pins: ApprovedPackagePins
    expected_cell_count: int
    unique_rollout_count: int
    comparison_count: int
    comparisons_passed: int
    rollout_record_shas: dict[str, str]
    trace_npz_shas: dict[str, str]
    final_seven_field_shas: dict[str, str]
    overall_passed: bool


class PhaseBTrialRecord(StrictModel):
    schema_version: int = SCHEMA_VERSION
    track: PhaseBTrackId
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
    scene_closure_sha256: str
    scene_closure_verified_file_count: int
    xml_sha256: str
    model_options_sha256: str
    scene: SceneId
    window_label: str
    nconmax: int
    njmax: int
    nworld: int
    steps: int
    amp: float | None
    timing_variant: TimingVariantId
    det_mode: DetModeId
    variant: Variant3Id
    block_id: int
    order_in_block: int
    schedule_seed: int
    rep: int
    so_path_used: str | None
    so_sha256: str | None
    t350_ckpt_sha256: str | None
    t350_audit_sha256: str | None
    gate_manifest_sha256: str
    preflight_record_sha256: str | None
    expected_final_seven_field_sha256: str | None
    final_seven_field_sha256: str
    matches_preflight_final_sha256: bool | None
    witness_npz_rel: str
    witness_npz_sha256: str
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    capture_ms: float
    first_launch_ms: float
    wall_ms: float
    ms_per_step: float
    retained_graph_buf_count: int
    retained_graph_bytes: int
    all_fields_finite: bool
    mj_overflow_union: int
    mj_overflow_nonzero_steps: int
    warp_error_union: int
    warp_error_nonzero_steps: int
    warp_error_status: str
    step_witness_cursor: int
    vram_guard: VramGuardResult
    loadavg_before: tuple[float, float, float]
    loadavg_after: tuple[float, float, float]
    cupti_report: CuptiProfileReport | None = None
    observe_report: ObserveReport | None = None
    health_ok: bool
    health_errors: tuple[str, ...]
