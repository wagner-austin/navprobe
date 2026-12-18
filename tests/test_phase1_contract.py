"""Strict CPU unit and counterexample tests for Stage 3B Phase 1 v6 contract, capacity (V4-1), and edges."""

from __future__ import annotations

import hashlib
import math
from typing import Literal

import numpy as np
import pytest
from navprobe_harness.overlay_abi import (
    OverlayCDLL as HarnessOverlayCDLL,
)
from navprobe_harness.overlay_abi import (
    compute_pr_bucket_ladder,
    round_workspace_slot_bytes,
)

from navprobe_stage3b.phase1_budget import build_phase1_budget_amendment
from navprobe_stage3b.phase1_capacity import (
    MODEL_SLURM_PARTITION,
    compute_exact_scatter_input_bytes,
    compute_zero_scratch_fixed_workspace_bytes,
    simulate_pr_zero_scratch_pool_scenario_bytes,
)
from navprobe_stage3b.phase1_edge_rules import validate_comparison_edge
from navprobe_stage3b.phase1_plan import (
    BASELINE_PHASE1_MODELS,
    SCENE_SEVEN_FIELD_DIM,
    build_phase1_frozen_contract,
)
from navprobe_stage3b.phase1_schema import (
    Phase1ComparisonEdge,
    Phase1FrozenContract,
    Phase1RolloutCellSpec,
)
from navprobe_stage3b.phase1_schema_trials import Phase1CuptiTrialRecord
from navprobe_stage3b.phase1_stats import (
    Float32Array,
    Int32Array,
    compare_raw_float32_arrays_strict,
    verify_cell_manifest_completeness,
    verify_scientific_full_trace_parity,
)
from navprobe_stage3b.phase1_timing_stats import (
    compute_paired_ratio_summary,
    reconcile_driver_strata,
)
from navprobe_stage3b.phase1_types import (
    CUDA128_CUPTI_DROP_SEMANTICS_NOTE,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    Phase1GpuTelemetrySnapshot,
    SceneId,
)


def _make_full_seven_field_trace(scene: SceneId, nworld: int, steps: int, fill: float = 1.25) -> dict[str, Float32Array]:
    dims = SCENE_FIELD_DIMS[scene]
    return {
        f: np.full((steps + 1, nworld, dims[f]), np.float32(fill), dtype=np.dtype("<f4"))
        for f in TRACKED_SEVEN_FIELDS
    }


def _zero_masks(steps: int) -> tuple[Int32Array, Int32Array]:
    return np.zeros((steps,), dtype=np.dtype("<i4")), np.zeros((steps,), dtype=np.dtype("<i4"))


def test_frozen_phase1_v9_contract_roundtrip_and_manifests() -> None:
    contract = build_phase1_frozen_contract()
    assert contract.schema_version == 9
    contract_json = contract.model_dump_json(indent=2) + "\n"
    assert (
        hashlib.sha256(contract_json.encode("utf-8")).hexdigest()
        == "4314f3ba7db689f0d7f68a2e1900bfafeaf8b21b023877d5a356bfc57c5f70ee"
    )
    parsed = Phase1FrozenContract.model_validate_json(contract_json)
    assert parsed == contract

    from stage2_pkg.overlay_abi import OverlayCDLL as Stage2OverlayCDLL
    from stage2_pkg.overlay_abi import compute_bucket_ladder

    assert issubclass(Stage2OverlayCDLL, HarnessOverlayCDLL)
    assert compute_bucket_ladder(8192, "E") == [8192]
    assert compute_bucket_ladder(8192, "PR") == compute_pr_bucket_ladder(8192)

    assert len(contract.track3b1_cells) == 41 * len(BASELINE_PHASE1_MODELS)
    assert len(contract.track3b1_edges) == 174
    assert len(contract.stage3a_archive_reference_edges) == 5 * len(BASELINE_PHASE1_MODELS)
    assert all(
        e.stratum == "cross_stack_cross_driver_reference" and e.expect_exact_match is False
        for e in contract.stage3a_archive_reference_edges
    )

    cross_edges = [e for e in contract.track3b1_edges if e.stratum != "within_arch"]
    assert len(cross_edges) == 30
    assert all(e.intervention == "cross_hardware_fixed_variant" for e in cross_edges)

    assert len(contract.track3b2_jobs) == 8
    assert len([t for t in contract.track3b2_trials if t.track == "timing"]) == 640
    assert len([t for t in contract.track3b2_trials if t.track == "cupti"]) == 64
    assert len([t for t in contract.track3b2_trials if t.track == "observe"]) == 32
    assert len({t.trial_spec_id for t in contract.track3b2_trials}) == 736


def test_v4_1_ordered_element_alignment_and_pr_bound_vs_scenario_separation() -> None:
    # Codex V4-1 exact alignment verification: deterministic.cu:78-90,662-670 at C=1025 with zero scratch == 41,472 B!
    assert compute_zero_scratch_fixed_workspace_bytes(1025, 1) == 41472
    assert compute_exact_scatter_input_bytes(1024, 1) == 12 * 1024 + 4
    assert compute_exact_scatter_input_bytes(1024, 6) == 32 * 1024 + 4
    assert compute_zero_scratch_fixed_workspace_bytes(1024, 1) == 40 * 1024 + 256
    assert compute_zero_scratch_fixed_workspace_bytes(1024, 6) == 44 * 1024 + 256
    with pytest.raises(ValueError, match=">= 1024"):
        compute_exact_scatter_input_bytes(512, 1)

    # Codex V4-1 non-monotonicity proof: best-fit pool is NOT a lower bound!
    assert simulate_pr_zero_scratch_pool_scenario_bytes((4096, 8192)) == 12288
    assert simulate_pr_zero_scratch_pool_scenario_bytes((8192, 8192)) == 8192

    contract = build_phase1_frozen_contract()
    assert len(contract.device_buffer_predictions) == 4 * 4 * 3
    by_key = {(r.gpu_model, r.scene, r.nworld, r.variant): r for r in contract.device_buffer_predictions}

    assert by_key[("V100", "sharpa_wave", 256, "PR_graph")].sm_count_source == "verified_phase0b_receipt"
    assert by_key[("A30", "sharpa_wave", 256, "PR_graph")].sm_count_source == "verified_phase0b_receipt"
    assert by_key[("A100", "sharpa_wave", 256, "PR_graph")].sm_count_source == "nominal_unprobed_spec"
    assert by_key[("L40S", "sharpa_wave", 256, "PR_graph")].sm_count_source == "verified_phase0b_receipt"

    observed_demure_bytes: dict[tuple[SceneId, int, Literal["W_graph", "U_graph", "PR_graph"]], int] = {
        ("sharpa_wave", 64, "U_graph"): 536_608_585,
        ("sharpa_wave", 64, "PR_graph"): 320_780_155,
        ("sharpa_wave", 256, "U_graph"): 1_524_203_849,
        ("sharpa_wave", 256, "PR_graph"): 900_929_147,
        ("unitree_g1_with_hands", 64, "U_graph"): 2_207_718_483,
        ("unitree_g1_with_hands", 64, "PR_graph"): 2_091_348_618,
        ("unitree_g1_with_hands", 128, "U_graph"): 4_014_867_283,
        ("unitree_g1_with_hands", 128, "PR_graph"): 3_714_847_882,
    }
    for (scene, nw, var), obs_b in observed_demure_bytes.items():
        row = by_key[("A30", scene, nw, var)]
        assert row.cub_scratch_bytes_status == "unresolved_requires_bounded_device_query"
        assert row.guaranteed_fixed_lower_bound_bytes_at_ref_c < obs_b
        if var == "PR_graph":
            # Guaranteed weaker bound uses scatter_sum + rounded max(ws), SEPARATE from empirical scenario!
            max_ws = round_workspace_slot_bytes(max(inv.zero_scratch_fixed_workspace_bytes_at_ref_c for inv in row.invocations))
            assert row.workspace_lower_bound_bytes_at_ref_c == max_ws
            assert row.guaranteed_fixed_lower_bound_bytes_at_ref_c == row.scatter_input_fixed_bytes_at_ref_c + max_ws
            assert row.pr_zero_scratch_pool_scenario_bytes_at_ref_c is not None
            assert row.pr_zero_scratch_pool_scenario_bytes_at_ref_c >= row.guaranteed_fixed_lower_bound_bytes_at_ref_c
            assert row.workspace_lifetime_rule == "per_stream_pool_lower_bound_max_plus_scenario"
        else:
            assert row.pr_zero_scratch_pool_scenario_bytes_at_ref_c is None
            assert row.workspace_lifetime_rule == "per_invocation_retained_sum"

    g1_row = by_key[("A30", "unitree_g1_with_hands", 128, "PR_graph")]
    assert g1_row.retained_invocation_count == 11
    assert any(inv.target_label == "cfrc_ext_out" and inv.components == 6 for inv in g1_row.invocations)
    assert any(inv.target_label == "qDeriv_out" and inv.site_index == 10 for inv in g1_row.invocations)


def test_r1_scientific_full_trace_positive_contacts_required_and_counterexamples() -> None:
    tr_a = _make_full_seven_field_trace("sharpa_wave", nworld=1, steps=50)
    tr_b = _make_full_seven_field_trace("sharpa_wave", nworld=1, steps=50)
    mj, wp = _zero_masks(50)
    ok = verify_scientific_full_trace_parity(
        tr_a, tr_b, scene="sharpa_wave", expected_nworld=1, expected_steps=50,
        mj_overflow_per_step_a=mj, warp_error_per_step_a=wp, witness_recomputed_a=True,
        mj_overflow_per_step_b=mj, warp_error_per_step_b=wp, witness_recomputed_b=True,
        contacts_matched=True,
    )
    assert ok.valid_match is True
    assert ok.compared_float32_words == 51 * 1 * SCENE_SEVEN_FIELD_DIM["sharpa_wave"]

    bad_contacts = verify_scientific_full_trace_parity(
        tr_a, tr_b, scene="sharpa_wave", expected_nworld=1, expected_steps=50,
        mj_overflow_per_step_a=mj, warp_error_per_step_a=wp, witness_recomputed_a=True,
        mj_overflow_per_step_b=mj, warp_error_per_step_b=wp, witness_recomputed_b=True,
        contacts_matched=False,
    )
    assert bad_contacts.raw_bit_equal is True and bad_contacts.valid_match is False

    qpos_only = {"qpos": np.ones((51, 1, 35), dtype=np.dtype("<f4"))}
    with pytest.raises(ValueError, match="trace fields mismatch"):
        verify_scientific_full_trace_parity(
            qpos_only, qpos_only, scene="sharpa_wave", expected_nworld=1, expected_steps=50,
            mj_overflow_per_step_a=mj, warp_error_per_step_a=wp, witness_recomputed_a=True,
            mj_overflow_per_step_b=mj, warp_error_per_step_b=wp, witness_recomputed_b=True,
            contacts_matched=True,
        )

    zero_dim = dict(tr_a)
    zero_dim["qvel"] = np.empty((51, 1, 0), dtype=np.dtype("<f4"))
    with pytest.raises(ValueError, match="expected shape"):
        verify_scientific_full_trace_parity(
            zero_dim, zero_dim, scene="sharpa_wave", expected_nworld=1, expected_steps=50,
            mj_overflow_per_step_a=mj, warp_error_per_step_a=wp, witness_recomputed_a=True,
            mj_overflow_per_step_b=mj, warp_error_per_step_b=wp, witness_recomputed_b=True,
            contacts_matched=True,
        )

    v_sz = compare_raw_float32_arrays_strict(
        {"x": np.array([0.0], dtype=np.dtype("<f4"))},
        {"x": np.array([-0.0], dtype=np.dtype("<f4"))},
        mj_overflow_a=0, warp_error_a=0, witness_passed_a=True,
        mj_overflow_b=0, warp_error_b=0, witness_passed_b=True,
        contacts_matched=True,
    )
    assert v_sz.raw_bit_equal is False and v_sz.unequal_float32_words == 1


def test_r2_cell_and_edge_boundary_counterexamples() -> None:
    contract = build_phase1_frozen_contract()
    cell_map = {c.cell_id: c for c in contract.track3b1_cells}

    with pytest.raises(ValueError, match="invalid s0_600"):
        Phase1RolloutCellSpec(
            cell_id="bad_s0_600_start5", gpu_model="V100", expected_arch="sm_70", ladder_stage="ladder_n1",
            scene="sharpa_wave", window="s0_600", start_step=5, steps=600, nworld=1, logical_env_ids=(0,),
            det_mode="ALL", variant="W_graph", repeat_idx=0, amp=None, checkpoint_source="none",
            initial_condition_family="frozen_t0_unperturbed_plus_id", world_construction_note="bad",
            witness_scope="full_grasp_lift_and_taxels",
        )

    bad_ckpt_mix = Phase1ComparisonEdge(
        edge_id="bad_self_vs_shared_t350",
        cell_a_id="V100__sharpa_wave__t350_400_self__n1_id__ALL_W_graph__r0",
        cell_b_id="V100__sharpa_wave__t350_400_shared__n64_id__ALL_W_graph__r0",
        stratum="within_arch", intervention="batch_size", shared_logical_env_ids=(0,),
        step_start_a=0, step_start_b=0, compared_step_count=51, expect_exact_match=True,
        rationale="invalid: mixes self_n1_t350 and stage3a_ac59348e",
    )
    with pytest.raises(ValueError, match="incompatible initial_condition_family"):
        validate_comparison_edge(bad_ckpt_mix, cell_map)

    bad_mislabeled = Phase1ComparisonEdge(
        edge_id="bad_cross_mislabeled",
        cell_a_id="A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0",
        cell_b_id="A100__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0",
        stratum="same_arch_cross_model", intervention="variant_w_u_pr", shared_logical_env_ids=(0,),
        step_start_a=0, step_start_b=0, compared_step_count=601, expect_exact_match=True, rationale="bad",
    )
    with pytest.raises(ValueError, match="variant_w_u_pr"):
        validate_comparison_edge(bad_mislabeled, cell_map)


def test_budget_completeness_strata_ratios_and_cupti_wording() -> None:
    budget = build_phase1_budget_amendment()
    row_sum = round(sum(r.conservative_gpu_hours for r in budget.rows), 6)
    assert math.isclose(row_sum, budget.derived_conservative_total_gpu_hours, abs_tol=1e-6)
    assert budget.max_service_units == 0.0
    for r in budget.rows:
        for gm in r.gpu_models:
            assert r.partition == MODEL_SLURM_PARTITION[gm]

    contract = build_phase1_frozen_contract()
    all_ids = tuple(c.cell_id for c in contract.track3b1_cells)
    assert verify_cell_manifest_completeness(contract.track3b1_cells, all_ids).complete is True
    assert verify_cell_manifest_completeness(contract.track3b1_cells, all_ids[1:]).complete is False

    rec = reconcile_driver_strata(("V100", "L40S"), {"V100": "580.82.07", "L40S": "570.00"})
    assert rec.same_driver_unfilled_models == ("L40S",)
    ratio = compute_paired_ratio_summary(
        numerator_variant="ALL_U", denominator_variant="ALL_PR",
        numerator_by_block=(20.0,) * 10, denominator_by_block=(4.0,) * 10,
    )
    assert math.isclose(ratio.geom_mean, 5.0, rel_tol=1e-12)
    assert "CUDA 12.8 CUPTI" in CUDA128_CUPTI_DROP_SEMANTICS_NOTE and "13.5" not in CUDA128_CUPTI_DROP_SEMANTICS_NOTE
    tel = Phase1GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-11T00:00:00Z", gpu_uuid="GPU-1", sm_clock_mhz=1380, mem_clock_mhz=877,
        temp_c=40, power_w=100.0, gpu_util_pct=99, mem_used_mib=1024.0, mem_free_mib=15000.0,
        mem_total_mib=16384.0, telemetry_ok=True,
    )
    cupti_rec = Phase1CuptiTrialRecord(
        trial_spec_id="c1", trial_uuid="u1", slurm_job_id="1", pid=1, start_utc_iso="2026-12-11T00:00:00Z",
        gpu_model="V100", expected_arch="sm_70", detected_arch="sm_70", gpu_uuid="GPU-1", driver_version="580.82.07",
        input_bundle_sha256="b" * 64, image_sha256="c" * 64, overlay_so_sha256="d" * 64,
        scene="sharpa_wave", window="t350_400_shared", nworld=64, steps=50, timing_variant="ALL_PR",
        rep_idx=0, record_count=100, kernel_record_count=80, memset_record_count=10, memcpy_record_count=10,
        invalid_timestamp_count=0, context_count_mapped=1, drop_query_count=4, all_drop_queries_ok_zero=True,
        gpu_interval_union_ms_per_step=1.0, gpu_kernel_sum_ms_per_step=1.1, raw_events_sha256="a" * 64,
        telemetry_pre=tel, telemetry_post=tel, wp_pool_highwater_mib=128.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        preflight_final_unequal_words=0, mj_overflow_union=0, warp_error_union=0, trial_passed=True,
    )
    assert "13.5" not in cupti_rec.drop_query_semantics_note
