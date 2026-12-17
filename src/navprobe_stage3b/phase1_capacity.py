"""Source-faithful Warp deterministic buffer accounting (V4-1) and Track 3B-2 schedule manifest."""

from __future__ import annotations

import random
from typing import Literal

from navprobe_stage3b.phase0_constants import (
    GPU_MODEL_EXPECTED_ARCH,
    ArchSm,
    Hpc3GpuModel,
)
from navprobe_stage3b.phase1_edge_rules import make_cell_id
from navprobe_stage3b.phase1_schema import (
    Phase1DeviceBufferPredictionRow,
    Phase1RetainedInvocationMemorySpec,
    Phase1Track3b2JobSpec,
    Phase1Track3b2TrialSpec,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_SCHEDULE_SEED,
    PHASE1_TIMING_BLOCKS,
    PHASE1_TIMING_STEPS,
    SCENE_FIELD_DIMS,
    Phase1VariantId,
    SceneId,
    SmCountSourceId,
    TimingVariantId,
)

# Verified Phase 0B receipt SM counts vs nominal unprobed device specs (never conflated!)
MODEL_SM_COUNT_INFO: dict[Hpc3GpuModel, tuple[int, SmCountSourceId]] = {
    "V100": (80, "verified_phase0b_receipt"),
    "A30": (56, "verified_phase0b_receipt"),
    "A100": (108, "nominal_unprobed_spec"),
    "L40S": (142, "verified_phase0b_receipt"),
    "RTX6000": (188, "nominal_unprobed_spec"),
}

MODEL_SLURM_PARTITION: dict[Hpc3GpuModel, Literal["free-gpu", "free-gpu32"]] = {
    "V100": "free-gpu",
    "A30": "free-gpu",
    "A100": "free-gpu",
    "L40S": "free-gpu32",
    "RTX6000": "free-gpu32",
}

# Exact source constants from pinned wheel:
# /home/corvis/archives/navprobe-wheel-sources-v4-1-0-20261211/deterministic.py:2096-2110
# /home/corvis/archives/navprobe-wheel-sources-v4-1-0-20261211/deterministic.cu:258-271, 653-737
# /home/corvis/archives/navprobe-stage3a-20261211/sources/frozen_v7_2_package/stage2_pkg/overlay_loader.py:248-270
BINNED_FLOAT_ACCUMULATOR_BYTES: int = 24  # 3x float primary + 3x float carry (deterministic.cu:269-270)
SCATTER_KEY_BYTES: int = 8  # warp.int64 keys (deterministic.py:2105,2108)
SCATTER_COUNTER_BYTES: int = 4  # warp.int32[1] counter (deterministic.py:2110)
LAYOUT_BYTES_ALIGNMENT: int = 256
WORKSPACE_SLOT_PAGE_BYTES: int = 4096


def align_offset(offset: int, alignment: int) -> int:
    """Exact align_offset(offset, alignment) from deterministic.cu:76."""
    return (offset + alignment - 1) & ~(alignment - 1)


def round_workspace_slot_bytes(byte_count: int) -> int:
    """4 KiB slot rounding used by PR workspace pool in overlay_abi.py:42-46."""
    if byte_count <= 0:
        return 0
    return ((byte_count + WORKSPACE_SLOT_PAGE_BYTES - 1) // WORKSPACE_SLOT_PAGE_BYTES) * WORKSPACE_SLOT_PAGE_BYTES


def compute_exact_scatter_input_bytes(capacity_c: int, components: Literal[1, 6]) -> int:
    """Exact scatter input allocation from deterministic.py:2105-2110: int64 keys + float32[components] values + int32 counter."""
    if capacity_c < 1024:
        raise ValueError(f"capacity_c must be >= 1024 (deterministic.py:2096), got {capacity_c}")
    return capacity_c * (SCATTER_KEY_BYTES + 4 * components) + SCATTER_COUNTER_BYTES


def compute_zero_scratch_fixed_workspace_bytes(capacity_c: int, components: Literal[1, 6]) -> int:
    """Source-faithful ordered workspace layout (deterministic.cu:78-90,653-737) with CUB scratch set to 0.

    Uses real element alignment alignof(T) for layout_array<T> and 256-byte alignment only for layout_bytes.
    Diagnostic zero-scratch lower-bound term for a single site at fixed C, NOT an actual queried workspace size.
    """
    if capacity_c < 1024:
        raise ValueError(f"capacity_c must be >= 1024 (deterministic.py:2096), got {capacity_c}")
    # Ordered (alignment, byte_count) matching deterministic.cu:662-670 (scalar) and 728-737 (component)
    if components == 1:
        steps: tuple[tuple[int, int], ...] = (
            (8, 8 * capacity_c),  # layout_array<int64_t>(C)
            (4, 4 * capacity_c),  # layout_array<float>(C)
            (LAYOUT_BYTES_ALIGNMENT, 0),  # layout_bytes(sort_temp_size=0)
            (4, 4 * capacity_c),  # layout_array<int>(C)
            (4, BINNED_FLOAT_ACCUMULATOR_BYTES * capacity_c),  # layout_array<BinnedFloatAccumulator>(C)
            (4, 4),  # layout_array<int>(1)
            (LAYOUT_BYTES_ALIGNMENT, 0),  # layout_bytes(reduce_temp_size=0)
        )
    else:
        steps = (
            (8, 8 * capacity_c),  # layout_array<int64_t>(C)
            (4, 4 * capacity_c),  # layout_array<int>(C)
            (4, 4 * capacity_c),  # layout_array<int>(C)
            (LAYOUT_BYTES_ALIGNMENT, 0),  # layout_bytes(sort_temp_size=0)
            (4, 4 * capacity_c),  # layout_array<int>(C)
            (4, BINNED_FLOAT_ACCUMULATOR_BYTES * capacity_c),  # layout_array<BinnedFloatAccumulator>(C)
            (4, 4),  # layout_array<int>(1)
            (LAYOUT_BYTES_ALIGNMENT, 0),  # layout_bytes(reduce_temp_size=0)
        )
    off = 0
    for align_b, nbytes in steps:
        off = align_offset(off, align_b) + nbytes
    return off


def simulate_pr_zero_scratch_pool_scenario_bytes(workspace_sizes_in_capture_order: tuple[int, ...]) -> int:
    """Empirical zero-scratch PR best-fit pool scenario (overlay_loader.py:248-270).

    IMPORTANT (V4-1): Best-fit reuse is NON-MONOTONIC in request sizes (e.g. (4096, 8192) -> 12288 bytes
    while pointwise larger (8192, 8192) -> 8192 bytes due to slot reuse). This helper is a diagnostic
    zero-scratch scenario only and MUST NOT be treated as a guaranteed mathematical lower bound.
    """
    pool_slot_capacities: list[int] = []
    for req in workspace_sizes_in_capture_order:
        best_idx = -1
        best_cap = -1
        for idx, cap in enumerate(pool_slot_capacities):
            if cap >= req and (best_idx < 0 or cap < best_cap):
                best_idx = idx
                best_cap = cap
        if best_idx < 0:
            pool_slot_capacities.append(round_workspace_slot_bytes(req))
    return sum(pool_slot_capacities)


def _profile_id_for_model(gpu_model: Hpc3GpuModel) -> str:
    if gpu_model == "V100":
        return "v100_16gb_phase1"
    if gpu_model == "A30":
        return "a30_24gb_phase1"
    if gpu_model == "A100":
        return "a100_80gb_phase1"
    if gpu_model == "L40S":
        return "l40s_48gb_phase1"
    return "rtx6000_96gb_phase0_deferred"


_RawSiteTuple = tuple[int, str, str, Literal["float32", "spatial_vector_6xf32"], Literal[1, 6], int, int]

# Verbatim archived Stage 3A per-site capacities from:
# /home/corvis/archives/navprobe-stage3a-20261211/raw_artifacts/phase_b_v7_2_track33/{diphtheria,demure}/observe/
# ZERO linear scaling: every (scene, nworld) cell uses its exact archived observed capacities on 26 SMs and 84 SMs!
_ARCHIVED_OBSERVED_SITES: dict[tuple[SceneId, int], tuple[_RawSiteTuple, ...]] = {
    ("sharpa_wave", 64): (
        (0, "efc_Jqvel_out", "_efc_contact_jac_sparse__locals__kernel", "float32", 1, 98304, 98304),
        (1, "qfrc_actuator_out", "_qfrc_actuator__locals__kernel", "float32", 1, 60928, 60928),
        (2, "qfrc_out", "_apply_ft_scatter__locals__kernel", "float32", 1, 58752, 58752),
        (3, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 278528, 278528),
        (4, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 2176, 2176),
        (5, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 2785280, 4505600),
        (6, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 278528, 278528),
        (7, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 2176, 2176),
        (8, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 2785280, 4505600),
        (9, "qDeriv_out", "_qderiv_actuator_passive_actuation_sparse__locals__kernel", "float32", 1, 419328, 419328),
    ),
    ("sharpa_wave", 256): (
        (0, "efc_Jqvel_out", "_efc_contact_jac_sparse__locals__kernel", "float32", 1, 393216, 393216),
        (1, "qfrc_actuator_out", "_qfrc_actuator__locals__kernel", "float32", 1, 243712, 243712),
        (2, "qfrc_out", "_apply_ft_scatter__locals__kernel", "float32", 1, 235008, 235008),
        (3, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1114112, 1949696),
        (4, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 8704, 8704),
        (5, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 11141120, 11264000),
        (6, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1114112, 1949696),
        (7, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 8704, 8704),
        (8, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 11141120, 11264000),
        (9, "qDeriv_out", "_qderiv_actuator_passive_actuation_sparse__locals__kernel", "float32", 1, 1677312, 1677312),
    ),
    ("unitree_g1_with_hands", 64): (
        (0, "efc_Jqvel_out", "_efc_contact_jac_sparse__locals__kernel", "float32", 1, 262144, 262144),
        (1, "qfrc_actuator_out", "_qfrc_actuator__locals__kernel", "float32", 1, 134848, 134848),
        (2, "qfrc_out", "_apply_ft_scatter__locals__kernel", "float32", 1, 141120, 141120),
        (3, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1069056, 950272),
        (4, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 3136, 3136),
        (5, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 14966784, 16228352),
        (6, "ctx_h_out", "_update_gradient_h_incremental_sparse__locals__kernel", "float32", 1, 16773120, 21676032),
        (7, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1069056, 950272),
        (8, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 3136, 3136),
        (9, "cfrc_ext_out", "_cfrc_ext_contact__locals__kernel", "spatial_vector_6xf32", 6, 16384, 16384),
        (10, "qDeriv_out", "_qderiv_actuator_passive_actuation_sparse__locals__kernel", "float32", 1, 1620928, 1620928),
    ),
    ("unitree_g1_with_hands", 128): (
        (0, "efc_Jqvel_out", "_efc_contact_jac_sparse__locals__kernel", "float32", 1, 524288, 524288),
        (1, "qfrc_actuator_out", "_qfrc_actuator__locals__kernel", "float32", 1, 269696, 269696),
        (2, "qfrc_out", "_apply_ft_scatter__locals__kernel", "float32", 1, 282240, 282240),
        (3, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1900544, 3563520),
        (4, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 6272, 6272),
        (5, "h_out", "_JTDACJ_sparse__locals__kernel", "float32", 1, 29589504, 32342016),
        (6, "ctx_h_out", "_update_gradient_h_incremental_sparse__locals__kernel", "float32", 1, 29933568, 32514048),
        (7, "qfrc_constraint_out", "_update_constraint_init_qfrc_constraint_blocks__locals__kernel", "float32", 1, 1900544, 3563520),
        (8, "ctx_grad_dot_out", "_update_gradient_grad__locals__kernel", "float32", 1, 6272, 6272),
        (9, "cfrc_ext_out", "_cfrc_ext_contact__locals__kernel", "spatial_vector_6xf32", 6, 32768, 32768),
        (10, "qDeriv_out", "_qderiv_actuator_passive_actuation_sparse__locals__kernel", "float32", 1, 3241856, 3241856),
    ),
}


def _archived_scene_invocations(
    scene: SceneId,
    nworld: int,
) -> tuple[Phase1RetainedInvocationMemorySpec, ...]:
    """Enumerate ALL verbatim archived retained captured invocation instances per (scene, nworld)."""
    raw = _ARCHIVED_OBSERVED_SITES[(scene, nworld)]
    out: list[Phase1RetainedInvocationMemorySpec] = []
    for idx, label, kkey, vdtype, comps, c_diph, c_dem in raw:
        out.append(
            Phase1RetainedInvocationMemorySpec(
                site_index=idx,
                target_label=label,
                kernel_key=kkey,
                value_dtype=vdtype,
                components=comps,
                workspace_path="binned_float_scalar" if comps == 1 else "binned_float_component",
                capacity_formula_source="deterministic.py:2096 C=max(dim_size*records_per_thread, 1024)",
                stage3a_diphtheria_26sm_observed_c=c_diph,
                stage3a_demure_84sm_observed_c=c_dem,
                scatter_input_bytes_at_ref_c=compute_exact_scatter_input_bytes(c_dem, comps),
                zero_scratch_fixed_workspace_bytes_at_ref_c=compute_zero_scratch_fixed_workspace_bytes(c_dem, comps),
            )
        )
    return tuple(out)


def build_device_buffer_prediction_table(
    models: tuple[Hpc3GpuModel, ...],
) -> tuple[Phase1DeviceBufferPredictionRow, ...]:
    """Build exact source-formula fixed lower-bound buffer table (before unresolved CUB scratch)."""
    rows: list[Phase1DeviceBufferPredictionRow] = []
    cell_specs: tuple[tuple[SceneId, int, int, str], ...] = (
        ("sharpa_wave", 64, 50, "Stage 3A demure 84-SM retained_graph_bytes: U 536.6 MB, PR 320.8 MB"),
        ("sharpa_wave", 256, 50, "Stage 3A demure 84-SM retained_graph_bytes: U 1524.2 MB, PR 900.9 MB"),
        ("unitree_g1_with_hands", 64, 50, "Stage 3A demure 84-SM retained_graph_bytes: U 2207.7 MB, PR 2091.3 MB"),
        ("unitree_g1_with_hands", 128, 50, "Stage 3A demure 84-SM retained_graph_bytes: U 4014.9 MB, PR 3714.8 MB"),
    )
    variants: tuple[Literal["W_graph", "U_graph", "PR_graph"], ...] = ("W_graph", "U_graph", "PR_graph")

    for model in models:
        arch: ArchSm = GPU_MODEL_EXPECTED_ARCH[model]
        sm_count, sm_src = MODEL_SM_COUNT_INFO[model]
        prof = _profile_id_for_model(model)
        for scene, nworld, steps, ref_note in cell_specs:
            seven_dim = sum(SCENE_FIELD_DIMS[scene].values())
            host_trace_bytes = (steps + 1) * nworld * seven_dim * 4
            invocations = _archived_scene_invocations(scene, nworld)
            scatter_input_sum = sum(inv.scatter_input_bytes_at_ref_c for inv in invocations)
            ws_seq = tuple(inv.zero_scratch_fixed_workspace_bytes_at_ref_c for inv in invocations)
            for var in variants:
                if var == "PR_graph":
                    # Guaranteed weaker fixed-C lower bound: scatter inputs + at least 1 slot >= max(fixed ws)
                    ws_lb = round_workspace_slot_bytes(max(ws_seq))
                    pr_scenario: int | None = scatter_input_sum + simulate_pr_zero_scratch_pool_scenario_bytes(ws_seq)
                    lifetime: Literal[
                        "per_invocation_retained_sum", "per_stream_pool_lower_bound_max_plus_scenario"
                    ] = "per_stream_pool_lower_bound_max_plus_scenario"
                else:
                    ws_lb = sum(ws_seq)
                    pr_scenario = None
                    lifetime = "per_invocation_retained_sum"
                guaranteed_lb = scatter_input_sum + ws_lb
                rows.append(
                    Phase1DeviceBufferPredictionRow(
                        gpu_model=model,
                        expected_arch=arch,
                        sm_count=sm_count,
                        sm_count_source=sm_src,
                        scene=scene,
                        nworld=nworld,
                        steps=steps,
                        variant=var,
                        retained_invocation_count=len(invocations),
                        host_retained_trace_bytes=host_trace_bytes,
                        scatter_input_fixed_bytes_at_ref_c=scatter_input_sum,
                        workspace_lower_bound_bytes_at_ref_c=ws_lb,
                        guaranteed_fixed_lower_bound_bytes_at_ref_c=guaranteed_lb,
                        guaranteed_fixed_lower_bound_mib_at_ref_c=round(float(guaranteed_lb) / (1024.0 * 1024.0), 2),
                        pr_zero_scratch_pool_scenario_bytes_at_ref_c=pr_scenario,
                        workspace_lifetime_rule=lifetime,
                        target_arch_c_status=(
                            f"Evaluated at verbatim archived demure 84-SM C; exact target {model} "
                            f"({arch}, {sm_count} SMs, {sm_src}) launch dim_size/C (non-monotonic in SMs, e.g. "
                            "G1 n=64 qfrc_constraint_out) and CUB scratch require live bounded query during the "
                            "n1->n64->large execution ladder (not certified fit)."
                        ),
                        invocations=invocations,
                        stage3a_measured_pool_mib_ref=ref_note,
                        unresolved_overhead_note=(
                            "Guaranteed lower bound uses ordered alignof(T) + layout_bytes(256) with CUB scratch=0 "
                            "(sum for W/U; scatter_sum + rounded max(ws) for PR). For PR, "
                            "pr_zero_scratch_pool_scenario_bytes_at_ref_c is an empirical zero-scratch scenario only "
                            "(NOT a lower bound because best-fit pool reuse is non-monotonic in request sizes). "
                            "Excludes unresolved CUB sort/reduce scratch, CUDA context/graph overhead, and MjData arrays."
                        ),
                        vram_profile_id=prof,
                    )
                )
    return tuple(rows)


def build_track3b2_schedule_manifest(
    models: tuple[Hpc3GpuModel, ...],
) -> tuple[tuple[Phase1Track3b2JobSpec, ...], tuple[Phase1Track3b2TrialSpec, ...]]:
    """Generate exact machine-readable Track 3B-2 jobs and all 640 timing + 64 CUPTI + 32 observe trials."""
    jobs: list[Phase1Track3b2JobSpec] = []
    trials: list[Phase1Track3b2TrialSpec] = []
    timing_vars: list[TimingVariantId] = ["NONE_W", "ALL_W", "ALL_U", "ALL_PR"]

    job_templates: tuple[tuple[SceneId, Literal["t350_400_shared", "s0_50"], tuple[int, int], int], ...] = (
        ("sharpa_wave", "t350_400_shared", (64, 256), 30),
        ("unitree_g1_with_hands", "s0_50", (64, 128), 45),
    )

    for model in models:
        arch: ArchSm = GPU_MODEL_EXPECTED_ARCH[model]
        partition = MODEL_SLURM_PARTITION[model]
        for scene, window, nworlds, wall_min in job_templates:
            job_id = f"t3b2__{model}__{scene}__n{'_'.join(str(n) for n in nworlds)}"
            prewarm = tuple(f"{scene}__n{n}__{tv}" for n in nworlds for tv in timing_vars)
            job_timing_cnt = 0
            job_cupti_cnt = 0
            job_observe_cnt = 0

            for nw in nworlds:
                rng = random.Random(f"{PHASE1_SCHEDULE_SEED}:{model}:{scene}:{nw}")
                for b in range(PHASE1_TIMING_BLOCKS):
                    order = list(timing_vars)
                    rng.shuffle(order)
                    for pos, tv in enumerate(order):
                        preflight_cid: str | None = None
                        if tv != "NONE_W":
                            v_map: dict[str, Phase1VariantId] = {
                                "ALL_W": "W_graph",
                                "ALL_U": "U_graph",
                                "ALL_PR": "PR_graph",
                            }
                            preflight_cid = make_cell_id(model, scene, window, nw, "id", "ALL", v_map[tv], 0)
                        trials.append(
                            Phase1Track3b2TrialSpec(
                                trial_spec_id=f"timing__{model}__{scene}__n{nw}__b{b:02d}_o{pos}__{tv}",
                                job_id_logical=job_id,
                                track="timing",
                                gpu_model=model,
                                partition=partition,
                                scene=scene,
                                window=window,
                                nworld=nw,
                                steps=PHASE1_TIMING_STEPS,
                                timing_variant=tv,
                                block_id=b,
                                order_in_block=pos,
                                schedule_seed=PHASE1_SCHEDULE_SEED,
                                preflight_cell_id=preflight_cid,
                            )
                        )
                        job_timing_cnt += 1

                for tv_c in ("ALL_U", "ALL_PR"):
                    v_c: Phase1VariantId = "U_graph" if tv_c == "ALL_U" else "PR_graph"
                    pf_c = make_cell_id(model, scene, window, nw, "id", "ALL", v_c, 0)
                    for rep in range(2):
                        trials.append(
                            Phase1Track3b2TrialSpec(
                                trial_spec_id=f"cupti__{model}__{scene}__n{nw}__{tv_c}__r{rep}",
                                job_id_logical=job_id,
                                track="cupti",
                                gpu_model=model,
                                partition=partition,
                                scene=scene,
                                window=window,
                                nworld=nw,
                                steps=PHASE1_TIMING_STEPS,
                                timing_variant=tv_c,
                                block_id=rep,
                                order_in_block=0 if tv_c == "ALL_U" else 1,
                                schedule_seed=PHASE1_SCHEDULE_SEED,
                                preflight_cell_id=pf_c,
                            )
                        )
                        job_cupti_cnt += 1

                    trials.append(
                        Phase1Track3b2TrialSpec(
                            trial_spec_id=f"observe__{model}__{scene}__n{nw}__{tv_c}__r0",
                            job_id_logical=job_id,
                            track="observe",
                            gpu_model=model,
                            partition=partition,
                            scene=scene,
                            window=window,
                            nworld=nw,
                            steps=PHASE1_TIMING_STEPS,
                            timing_variant=tv_c,
                            block_id=0,
                            order_in_block=0 if tv_c == "ALL_U" else 1,
                            schedule_seed=PHASE1_SCHEDULE_SEED,
                            preflight_cell_id=pf_c,
                        )
                    )
                    job_observe_cnt += 1

            jobs.append(
                Phase1Track3b2JobSpec(
                    job_id_logical=job_id,
                    gpu_model=model,
                    expected_arch=arch,
                    partition=partition,
                    scene=scene,
                    nworlds=nworlds,
                    wall_minutes=wall_min,
                    teardown_reserve_minutes=3,
                    prewarm_specs=prewarm,
                    timing_trial_count=job_timing_cnt,
                    cupti_trial_count=job_cupti_cnt,
                    observe_trial_count=job_observe_cnt,
                )
            )

    return tuple(jobs), tuple(trials)
