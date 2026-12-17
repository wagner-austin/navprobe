"""Deterministic generator for the Stage 3B Phase 1 v6 cell manifest, resource profiles, and per-partition budget."""

from __future__ import annotations

from typing import Literal

from navprobe_stage3b.phase0_schema import GPU_MODEL_EXPECTED_ARCH, ArchSm, Hpc3GpuModel
from navprobe_stage3b.phase1_capacity import (
    build_device_buffer_prediction_table,
    build_track3b2_schedule_manifest,
)
from navprobe_stage3b.phase1_edges import (
    build_stage3a_archive_reference_edges,
    build_track3b1_comparison_edges,
    make_cell_id,
    validate_comparison_edge,
    validate_comparison_edge_graph,
)
from navprobe_stage3b.phase1_schema import (
    Phase1BudgetAmendment,
    Phase1BudgetRow,
    Phase1FrozenContract,
    Phase1RolloutCellSpec,
    Phase1VramGuardProfile,
)
from navprobe_stage3b.phase1_types import (
    PERM_N9_ORDER,
    PHASE1_TIMING_BLOCKS,
    PHASE1_TIMING_STEPS,
    SCENE_FIELD_DIMS,
    ExecutionLadderStage,
    Phase1VariantId,
    SceneId,
)

__all__ = [
    "BASELINE_PHASE1_MODELS",
    "SCENE_SEVEN_FIELD_DIM",
    "build_device_buffer_prediction_table",
    "build_phase1_budget_amendment",
    "build_phase1_frozen_contract",
    "build_phase1_vram_profiles",
    "build_stage3a_archive_reference_edges",
    "build_track3b1_cells",
    "build_track3b1_comparison_edges",
    "build_track3b2_schedule_manifest",
    "validate_comparison_edge",
    "validate_comparison_edge_graph",
]

BASELINE_PHASE1_MODELS: tuple[Hpc3GpuModel, ...] = ("V100", "A30", "A100", "L40S")

SCENE_SEVEN_FIELD_DIM: dict[SceneId, int] = {
    scene: sum(dims.values()) for scene, dims in SCENE_FIELD_DIMS.items()
}

LIVE_CONFIG_PATH: str = "/home/corvis/PROJECTS/API/tools/hpc3/runs/hpc3-navprobe-stage3b.json"
LIVE_CONFIG_OLD_SHA256: str = "c3a27a28c9f64d3e6bbc8cc351c8a2d52867607dbcb42ffdfefdd910ccbf2e27"
# Split actual Phase 0B consumed max(parent,batch) seconds strictly by partition:
# free-gpu: 60488592 (402s) + 60488868 (920s) + 60489011 (1072s) + 60489273 (72s) = 2466s
# free-gpu32: 60489701 (922s)
PHASE0_CONSUMED_FREE_GPU_SECONDS: int = 2466
PHASE0_CONSUMED_FREE_GPU32_SECONDS: int = 922


def build_phase1_vram_profiles() -> tuple[Phase1VramGuardProfile, ...]:
    """Build discrete pre/post sampled Phase 1 VRAM guard profiles (Phase 0 guards remain untouched)."""
    return (
        Phase1VramGuardProfile(
            profile_id="v100_16gb_phase1",
            gpu_model="V100",
            expected_arch="sm_70",
            vram_class_gib=16,
            clearance_status="phase0_cleared",
            preflight_min_free_mib=12288.0,
            post_cell_min_free_mib=8192.0,
            pool_stop_limit_mib=6144.0,
        ),
        Phase1VramGuardProfile(
            profile_id="a30_24gb_phase1",
            gpu_model="A30",
            expected_arch="sm_80",
            vram_class_gib=24,
            clearance_status="phase0_cleared",
            preflight_min_free_mib=12288.0,
            post_cell_min_free_mib=8192.0,
            pool_stop_limit_mib=6144.0,
        ),
        Phase1VramGuardProfile(
            profile_id="a100_40gb_phase1",
            gpu_model="A100",
            expected_arch="sm_80",
            vram_class_gib=40,
            clearance_status="proposed_unprobed_profile",
            preflight_min_free_mib=24576.0,
            post_cell_min_free_mib=16384.0,
            pool_stop_limit_mib=6144.0,
        ),
        Phase1VramGuardProfile(
            profile_id="a100_80gb_phase1",
            gpu_model="A100",
            expected_arch="sm_80",
            vram_class_gib=80,
            clearance_status="proposed_unprobed_profile",
            preflight_min_free_mib=60000.0,
            post_cell_min_free_mib=48000.0,
            pool_stop_limit_mib=6144.0,
        ),
        Phase1VramGuardProfile(
            profile_id="l40s_48gb_phase1",
            gpu_model="L40S",
            expected_arch="sm_89",
            vram_class_gib=48,
            clearance_status="proposed_unprobed_profile",
            preflight_min_free_mib=32768.0,
            post_cell_min_free_mib=24576.0,
            pool_stop_limit_mib=6144.0,
        ),
    )


def _append_n9_s0_100_family(
    cells: list[Phase1RolloutCellSpec],
    model: Hpc3GpuModel,
    arch: ArchSm,
    scene: SceneId,
    amp: float | None,
) -> None:
    """Append the canonical 11-cell n=9 s0..100 family (W_graph r0/1/2, W_eager, U, PR, perm W/U/PR, NONE r0/1)."""
    all_graph_vars: tuple[Phase1VariantId, ...] = ("W_graph", "U_graph", "PR_graph")
    n9_other_vars: tuple[Phase1VariantId, ...] = ("W_eager", "U_graph", "PR_graph")
    id_n9 = tuple(range(9))
    specs: list[tuple[str, tuple[int, ...], Literal["ALL", "NONE"], Phase1VariantId, int, str]] = [
        ("id", id_n9, "ALL", "W_graph", rep, "Frozen raw float32 inputs: env0 unperturbed, env1..8 distinct perturbations")
        for rep in (0, 1, 2)
    ]
    specs.extend(
        ("id", id_n9, "ALL", var, 0, "Frozen raw float32 inputs: env0 unperturbed, env1..8 distinct perturbations")
        for var in n9_other_vars
    )
    specs.extend(
        ("perm", PERM_N9_ORDER, "ALL", var, 0, "Permuted slots [5,2,8,0,7,1,4,6,3] sharing identical per-logical-ID inputs")
        for var in all_graph_vars
    )
    specs.extend(
        ("id", id_n9, "NONE", "NONE_W", rep, "Unmodified NONE baseline repeat control (sensitivity diagnostic only)")
        for rep in (0, 1)
    )
    for layout, env_ids, det_mode, var, rep, note in specs:
        cells.append(
            Phase1RolloutCellSpec(
                cell_id=make_cell_id(model, scene, "s0_100", 9, layout, det_mode, var, rep),
                gpu_model=model,
                expected_arch=arch,
                ladder_stage="ladder_n9",
                scene=scene,
                window="s0_100",
                start_step=0,
                steps=100,
                nworld=9,
                logical_env_ids=env_ids,
                det_mode=det_mode,
                variant=var,
                repeat_idx=rep,
                amp=amp,
                checkpoint_source="none",
                initial_condition_family="frozen_t0_unperturbed_plus_id",
                world_construction_note=note,
                witness_scope="floor_com_and_contact",
            )
        )


def _append_sharpa_cells(cells: list[Phase1RolloutCellSpec], model: Hpc3GpuModel, arch: ArchSm) -> None:
    all_graph_vars: tuple[Phase1VariantId, ...] = ("W_graph", "U_graph", "PR_graph")
    id_n1 = (0,)
    for var in all_graph_vars:
        cells.append(
            Phase1RolloutCellSpec(
                cell_id=make_cell_id(model, "sharpa_wave", "s0_600", 1, "id", "ALL", var, 0),
                gpu_model=model,
                expected_arch=arch,
                ladder_stage="ladder_n1",
                scene="sharpa_wave",
                window="s0_600",
                start_step=0,
                steps=600,
                nworld=1,
                logical_env_ids=id_n1,
                det_mode="ALL",
                variant=var,
                repeat_idx=0,
                amp=None,
                checkpoint_source="none",
                initial_condition_family="frozen_t0_unperturbed_plus_id",
                world_construction_note="Frozen raw float32 env0 grasp_mug.npz trajectory from t=0",
                witness_scope="full_grasp_lift_and_taxels",
                saves_self_t350_ckpt=(var == "W_graph"),
            )
        )
    cells.append(
        Phase1RolloutCellSpec(
            cell_id=make_cell_id(model, "sharpa_wave", "t350_400_self", 1, "id", "ALL", "W_graph", 0),
            gpu_model=model,
            expected_arch=arch,
            ladder_stage="ladder_n1",
            scene="sharpa_wave",
            window="t350_400_self",
            start_step=350,
            steps=50,
            nworld=1,
            logical_env_ids=id_n1,
            det_mode="ALL",
            variant="W_graph",
            repeat_idx=0,
            amp=None,
            checkpoint_source="self_n1_t350",
            initial_condition_family="self_n1_t350_exact",
            world_construction_note="Restored from this architecture's own 11-array t=350 checkpoint",
            witness_scope="floor_com_and_contact",
        )
    )
    _append_n9_s0_100_family(cells, model, arch, "sharpa_wave", None)
    large_specs: tuple[tuple[int, ExecutionLadderStage], ...] = ((64, "ladder_n64"), (256, "ladder_large"))
    for nworld, ladder in large_specs:
        env_ids = tuple(range(nworld))
        for var in all_graph_vars:
            cells.append(
                Phase1RolloutCellSpec(
                    cell_id=make_cell_id(model, "sharpa_wave", "t350_400_shared", nworld, "id", "ALL", var, 0),
                    gpu_model=model,
                    expected_arch=arch,
                    ladder_stage=ladder,
                    scene="sharpa_wave",
                    window="t350_400_shared",
                    start_step=350,
                    steps=50,
                    nworld=nworld,
                    logical_env_ids=env_ids,
                    det_mode="ALL",
                    variant=var,
                    repeat_idx=0,
                    amp=None,
                    checkpoint_source="stage3a_ac59348e",
                    initial_condition_family="stage3a_t350_env0_broadcast",
                    world_construction_note=(
                        "Shared-checkpoint broadcast of pinned Stage 3A env0 11-array t=350 checkpoint "
                        "(ac59348e...) with frozen per-logical-ID controls at offset 350..400"
                    ),
                    witness_scope="floor_com_and_contact",
                )
            )


def _append_g1_cells(cells: list[Phase1RolloutCellSpec], model: Hpc3GpuModel, arch: ArchSm) -> None:
    all_graph_vars: tuple[Phase1VariantId, ...] = ("W_graph", "U_graph", "PR_graph")
    id_n1 = (0,)
    for var in all_graph_vars:
        cells.append(
            Phase1RolloutCellSpec(
                cell_id=make_cell_id(model, "unitree_g1_with_hands", "s0_100", 1, "id", "ALL", var, 0),
                gpu_model=model,
                expected_arch=arch,
                ladder_stage="ladder_n1",
                scene="unitree_g1_with_hands",
                window="s0_100",
                start_step=0,
                steps=100,
                nworld=1,
                logical_env_ids=id_n1,
                det_mode="ALL",
                variant=var,
                repeat_idx=0,
                amp=0.3,
                checkpoint_source="none",
                initial_condition_family="frozen_t0_unperturbed_plus_id",
                world_construction_note="Frozen raw float32 env0 G1 amp=0.3 trajectory from t=0",
                witness_scope="floor_com_and_contact",
            )
        )
    _append_n9_s0_100_family(cells, model, arch, "unitree_g1_with_hands", 0.3)
    large_specs: tuple[tuple[int, ExecutionLadderStage], ...] = ((64, "ladder_n64"), (128, "ladder_large"))
    for nworld, ladder in large_specs:
        env_ids = tuple(range(nworld))
        for var in all_graph_vars:
            cells.append(
                Phase1RolloutCellSpec(
                    cell_id=make_cell_id(model, "unitree_g1_with_hands", "s0_50", nworld, "id", "ALL", var, 0),
                    gpu_model=model,
                    expected_arch=arch,
                    ladder_stage=ladder,
                    scene="unitree_g1_with_hands",
                    window="s0_50",
                    start_step=0,
                    steps=50,
                    nworld=nworld,
                    logical_env_ids=env_ids,
                    det_mode="ALL",
                    variant=var,
                    repeat_idx=0,
                    amp=0.3,
                    checkpoint_source="none",
                    initial_condition_family="frozen_t0_unperturbed_plus_id",
                    world_construction_note=(
                        "Frozen raw float32 G1 amp=0.3 s0..50 prefix (preserves known Stage 3A n33 s0..100 "
                        "floor-witness crossing at steps 96..98 without erasing it)"
                    ),
                    witness_scope="floor_com_and_contact",
                )
            )


def build_track3b1_cells(
    models: tuple[Hpc3GpuModel, ...] = BASELINE_PHASE1_MODELS,
) -> tuple[Phase1RolloutCellSpec, ...]:
    """Build the exact 41-rollout/model (164 total) Track 3B-1 cell manifest."""
    cells: list[Phase1RolloutCellSpec] = []
    for model in models:
        arch: ArchSm = GPU_MODEL_EXPECTED_ARCH[model]
        _append_sharpa_cells(cells, model, arch)
        _append_g1_cells(cells, model, arch)
    return tuple(cells)


def build_phase1_budget_amendment(
    l40s_phase0_hours: float = round(699.0 / 3600.0, 6),
    a100_phase0_hours: float = 0.300000,
) -> Phase1BudgetAmendment:
    """Derive exact per-partition GPU-hour budget amendment (zero mixed-partition rows)."""
    rows: tuple[Phase1BudgetRow, ...] = (
        Phase1BudgetRow(
            component_id="phase0b_consumed_free_gpu",
            gpu_models=("V100", "A30"),
            partition="free-gpu",
            job_count=4,
            wall_minutes_per_job=0,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=round(PHASE0_CONSUMED_FREE_GPU_SECONDS / 3600.0, 6),
            notes="Actual max(parent,batch) on free-gpu: 60488592(402s)+60488868(920s)+60489011(1072s)+60489273(72s)=2466s; 60489483=0s",
        ),
        Phase1BudgetRow(
            component_id="phase0b_consumed_free_gpu32",
            gpu_models=("RTX6000",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=0,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=round(PHASE0_CONSUMED_FREE_GPU32_SECONDS / 3600.0, 6),
            notes="Actual max(parent,batch) on free-gpu32: 60489701(922s)",
        ),
        Phase1BudgetRow(
            component_id="phase0b_remaining_l40s",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=15,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(l40s_phase0_hours, 6),
            notes="Completed job 60489947 on free-gpu32: native sacct max(parent,batch)=699s (0.194167 GPU-h, extern=700s, audited PASS 0d81a1c9)",
        ),
        Phase1BudgetRow(
            component_id="phase0b_remaining_a100",
            gpu_models=("A100",),
            partition="free-gpu",
            job_count=1,
            wall_minutes_per_job=15,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(a100_phase0_hours, 6),
            notes="Job 60496211 queued on free-gpu (15m + 3m reserve); replace with native sacct actual before cap mutation",
        ),
        Phase1BudgetRow(
            component_id="phase1_cpu_image_build_v3_a1",
            gpu_models=(),
            partition="free",
            job_count=1,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=0.0,
            notes="CPU-only build navprobe-cu128-v3-a1 on free partition; reuses audited 60488518 overlays",
        ),
        Phase1BudgetRow(
            component_id="track3b3_deferred_rtx6000_phase0b",
            gpu_models=("RTX6000",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=75,
            teardown_minutes_per_job=5,
            conservative_gpu_hours=round(80.0 / 60.0, 6),
            notes="Bounded 75m proposal on free-gpu32 (not proven completion bound); resolved to audited v3-a1 SIF SHA",
        ),
        Phase1BudgetRow(
            component_id="track3b1_portability_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 48.0 / 60.0, 6),
            notes="3 free-gpu models x 41 rollouts/model (123 rollouts) + compile + witnesses",
        ),
        Phase1BudgetRow(
            component_id="track3b1_portability_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(48.0 / 60.0, 6),
            notes="L40S on free-gpu32 x 41 rollouts + compile + witnesses",
        ),
        Phase1BudgetRow(
            component_id="track3b2_sharpa_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 33.0 / 60.0, 6),
            notes="3 free-gpu models x sharpa n={64,256} (80 timing + 8 CUPTI + 4 observe/model)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_sharpa_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(33.0 / 60.0, 6),
            notes="L40S on free-gpu32 x sharpa n={64,256} (80 timing + 8 CUPTI + 4 observe)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_g1_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 48.0 / 60.0, 6),
            notes="3 free-gpu models x G1 n={64,128} (80 timing + 8 CUPTI + 4 observe/model)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_g1_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(48.0 / 60.0, 6),
            notes="L40S on free-gpu32 x G1 n={64,128} (80 timing + 8 CUPTI + 4 observe)",
        ),
    )
    total = round(sum(r.conservative_gpu_hours for r in rows), 6)
    proposed_cap = 12.0
    headroom = round(proposed_cap - total, 6)
    if headroom < 0.0:
        raise ValueError(f"Derived conservative total {total} exceeds proposed cap {proposed_cap}")
    return Phase1BudgetAmendment(
        old_config_path=LIVE_CONFIG_PATH,
        old_config_sha256=LIVE_CONFIG_OLD_SHA256,
        old_cap_gpu_hours=1.5,
        proposed_cap_gpu_hours=proposed_cap,
        derived_conservative_total_gpu_hours=total,
        headroom_gpu_hours=headroom,
        target_image_build_name="navprobe-cu128-v3-a1",
        sif_pin_resolution_policy=(
            "navprobe-cu128-v3-a1 is a target build name only; immutable image_record.json, git commit, "
            "and 64-hex SIF SHA-256 must be audited and pinned before any Phase 1 or Blackwell GPU job."
        ),
        rows=rows,
    )


def build_phase1_frozen_contract() -> Phase1FrozenContract:
    """Assemble the complete frozen machine-readable Stage 3B Phase 1 v9 contract."""
    cells = build_track3b1_cells(BASELINE_PHASE1_MODELS)
    edges = build_track3b1_comparison_edges(cells, BASELINE_PHASE1_MODELS)
    ref_edges = build_stage3a_archive_reference_edges(BASELINE_PHASE1_MODELS)
    t3b2_jobs, t3b2_trials = build_track3b2_schedule_manifest(BASELINE_PHASE1_MODELS)
    return Phase1FrozenContract(
        stage="Stage 3B Phase 1 v9 — Frozen Cross-Architecture Portability, Capacity, Timing, CUPTI & Observe Contract",
        executor_task_id="e339171c-45e0-4c6d-ae09-329e1533b8fb",
        gate_task_id="0d46e5b0-5585-4f7e-bf32-038de18747db",
        planned_baseline_models=BASELINE_PHASE1_MODELS,
        vram_guard_profiles=build_phase1_vram_profiles(),
        device_buffer_predictions=build_device_buffer_prediction_table(BASELINE_PHASE1_MODELS),
        track3b1_cells=cells,
        track3b1_edges=edges,
        stage3a_archive_reference_edges=ref_edges,
        track3b2_jobs=t3b2_jobs,
        track3b2_trials=t3b2_trials,
        budget_amendment=build_phase1_budget_amendment(),
        runtime_provenance_notes=(
            "Base overlay compiler CUDA 12.8.1, observed Warp toolkit 12.9, and CUDA driver API 13.0 are "
            "recorded as distinct provenance facts.",
            "Track 3B-2 timing trials are keyed by trial_spec_id + trial_uuid + slurm_job_id + pid + start_utc_iso + gpu_uuid.",
            "Every job isolates XDG_CACHE_HOME and CUDA_CACHE_PATH under $TMPDIR (verified empty at start), "
            "stages contract/manifest/image-record/overlay/checkpoint/scenes-tar locally under $TMPDIR/pinned_stage, "
            "and extracts SHA-256-verified stage3a_scenes_194.tar.gz to $TMPDIR/stage3a_scenes; frozen input NPZs "
            "and prior Track 3B-1 reference traces resolve under durable shared artifacts_root (SHA-256 verified before read).",
            f"Track 3B-2 uses B={PHASE1_TIMING_BLOCKS} randomized complete blocks x {PHASE1_TIMING_STEPS} steps.",
        ),
        cleanup_policy_notes=(
            "Archive and SHA-256-verify all task-owned outputs, frozen inputs, checkpoints, build receipts, "
            "failed attempts, native sacct records, scripts, and cache inventories on ziggurat before cleanup.",
            "Delete only dedicated /pub/wagnera3/navprobe-stage3b/ task subtree after verification.",
            "Do NOT blanket-delete shared ~/.cache/warp/1.20.0 or ~/.nv/ComputeCache; leave shared caches "
            "intact and record that explicit exception unless demonstrably task-owned.",
        ),
    )
