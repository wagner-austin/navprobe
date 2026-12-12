"""Canonical Stage 3B Phase 1 v7 Literal types, frozen constants, telemetry, and strict base model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SceneId = Literal["sharpa_wave", "unitree_g1_with_hands"]
DetModeId = Literal["ALL", "NONE"]
Phase1VariantId = Literal["W_eager", "W_graph", "U_graph", "PR_graph", "NONE_W"]
TimingVariantId = Literal["NONE_W", "ALL_W", "ALL_U", "ALL_PR"]
VramGuardPhase = Literal["prelaunch", "post_cell"]

WindowId = Literal[
    "s0_600",
    "s0_100",
    "s0_50",
    "t350_400_shared",
    "t350_400_self",
]

CheckpointSourceId = Literal["none", "stage3a_ac59348e", "self_n1_t350"]

InitialConditionFamilyId = Literal[
    "frozen_t0_unperturbed_plus_id",
    "stage3a_t350_env0_broadcast",
    "self_n1_t350_exact",
]

WitnessScopeId = Literal[
    "full_grasp_lift_and_taxels",
    "floor_com_and_contact",
    "timing_final_state_only",
]

StratumId = Literal[
    "within_arch",
    "same_arch_cross_model",
    "controlled_same_driver_cross_arch",
    "cross_stack_cross_driver_reference",
]

InterventionId = Literal[
    "repeat",
    "eager_vs_graph",
    "variant_w_u_pr",
    "cross_hardware_fixed_variant",
    "batch_size",
    "world_permutation",
    "shared_t350_continuation",
    "self_t350_continuation",
    "none_repeat_diagnostic",
    "observe_vs_unobserved",
]

ExecutionLadderStage = Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large", "ladder_timing"]
VramClearanceStatus = Literal["phase0_cleared", "proposed_unprobed_profile"]
SlurmPartitionId = Literal["free", "free-gpu", "free-gpu32"]
SlurmRestartCountSource = Literal["env_explicit", "absent_in_slurm_env_verify_via_sacct", "non_slurm_local_default"]
SmCountSourceId = Literal["verified_phase0b_receipt", "nominal_unprobed_spec"]

CUDA128_CUPTI_DROP_SEMANTICS_NOTE: str = (
    "Global (context_handle=0x0, stream_id=0) is the authoritative CUDA 12.8 CUPTI zero-drop witness; "
    "per-context queries pass the CUcontext handle mapped via cupti.get_context_id and fail closed on "
    "unmapped activity context IDs."
)

STAGE3A_T350_CKPT_SHA256: str = "ac59348e4e7d7441f95a4eb9ee76798529780d550892472842f61e32e131c6b6"
SCENE_TAR_SHA256: str = "b17716860f7be342019264daa4bc7a16f559b2fd44c4a68ff4e435ba7999edc2"
SCENE_MANIFEST_SHA256: str = "b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4"
PERM_N9_ORDER: tuple[int, ...] = (5, 2, 8, 0, 7, 1, 4, 6, 3)

PHASE1_CONTROLLED_DRIVER_VERSION: str = "580.82.07"
PHASE1_TIMING_BLOCKS: int = 10
PHASE1_TIMING_STEPS: int = 50
PHASE1_BOOTSTRAP_RESAMPLES: int = 10000
PHASE1_BOOTSTRAP_SEED: int = 20261211
PHASE1_SCHEDULE_SEED: int = 20261211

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

TRACKED_SEVEN_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
    "sensordata",
)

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


class StrictPhase1Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Phase1GpuTelemetrySnapshot(StrictPhase1Model):
    """Point-in-time GPU telemetry; unavailable optional fields are explicit rather than zero-filled."""

    captured_utc_iso: str
    gpu_uuid: str
    sm_clock_mhz: int | None
    mem_clock_mhz: int | None
    temp_c: int | None
    power_w: float | None
    gpu_util_pct: int | None
    mem_used_mib: float | None
    mem_free_mib: float | None
    mem_total_mib: float | None
    telemetry_ok: bool
    unavailable_fields: tuple[str, ...] = ()
    missing_optional_policy: str = (
        "Missing optional clocks/temp/power/util fields are recorded as None in unavailable_fields and "
        "reported transparently; required UUID and finite consistent VRAM fields must pass."
    )
    error: str = ""
