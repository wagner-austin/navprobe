"""Strict whole-file Stage4Contract, Stage4HostRunSummary, and ArchivedA30CellRecord validation tests."""

from __future__ import annotations

import hashlib
import json
import pathlib

import pytest
from navprobe_stage4.contract import Stage4Contract, load_stage4_contract
from navprobe_stage4.guards import validate_schedule_and_edges
from navprobe_stage4.preflight import extract_expected_stack_pins
from navprobe_stage4.receipts import ArchivedA30CellRecord, Stage4HostRunSummary
from navprobe_stage4.schema import Stage4CellSpec, Stage4EdgeSpec
from pydantic import ValidationError
from stage4_contract_fixtures import (
    DEMURE_SEGMENT,
    LAVENDER_SEGMENT,
    P1C_SEGMENT,
    archived_a30_record,
    common_wheels_19,
    continuation_segment,
    stack_def,
)


def test_14_stage4_contract_model_validates_full_matrix_and_rejects_extras(tmp_path: pathlib.Path) -> None:
    """Validate Stage4Contract, Stage4HostRunSummary, and ArchivedA30CellRecord strictly across all stacks, cohorts, and strata."""
    sha = "a" * 64
    cells = [
        Stage4CellSpec(
            execution_order=0, execution_phase="phase1a_diphtheria_baseline",
            cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r0", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=1, execution_phase="phase1a_diphtheria_baseline",
            cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r1", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r1",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE", cache_role="cohort_reuse",
        ),
        Stage4CellSpec(
            execution_order=2, execution_phase="phase1a_diphtheria_baseline",
            cell_id="S0_BASE__g1_n9_s0_100__ALL_PR__r0", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_PR", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE", cache_role="cohort_reuse",
        ),
        Stage4CellSpec(
            execution_order=3, execution_phase="phase1a_diphtheria_baseline",
            cell_id="S0_BASE__g1_n9_s0_100__NONE_W__r0", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="NONE_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE", cache_role="cohort_reuse",
        ),
        Stage4CellSpec(
            execution_order=4, execution_phase="phase1a_diphtheria_baseline",
            cell_id="S0_BASE__g1_n9_s0_100__NONE_W__r1", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="NONE_W", repeat="r1",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE", cache_role="cohort_reuse",
        ),
        Stage4CellSpec(
            execution_order=5, execution_phase="phase1b_diphtheria_interventions",
            cell_id="S1_CU13__g1_n9_s0_100__ALL_W__r0", stack_id="S1_CU13", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S1_CU13", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=6, execution_phase="phase1b_diphtheria_interventions",
            cell_id="S2_WARP119__g1_n9_s0_100__ALL_W__r0", stack_id="S2_WARP119", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S2_WARP119", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=7, execution_phase="phase1b_diphtheria_interventions",
            cell_id="S3_WARP1201__g1_n9_s0_100__ALL_W__r0", stack_id="S3_WARP1201", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S3_WARP1201", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=8, execution_phase="phase1b_diphtheria_interventions",
            cell_id="S4_MJW401__g1_n9_s0_100__ALL_W__r0", stack_id="S4_MJW401", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S4_MJW401", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=9, execution_phase="phase1c_diphtheria_post_intervention_drift_screen",
            cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", stack_id="S0_BASE", host="diphtheria",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r2_drift",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="S0_BASE_r2_drift", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=10, execution_phase="phase2_demure_observational",
            cell_id="OBS_DEMURE_S0__g1_n9_s0_100__ALL_W__r0", stack_id="OBS_DEMURE_S0", host="demure",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
        ),
        Stage4CellSpec(
            execution_order=11, execution_phase="phase3_lavender_observational",
            cell_id="OBS_LAVENDER_S0__g1_n9_s0_100__ALL_W__r0", stack_id="OBS_LAVENDER_S0", host="lavender",
            scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=sha, watchdog_timeout_s=600, cache_cohort_id="OBS_LAVENDER_S0", cache_role="cohort_first_empty",
        ),
    ]
    edges = [
        Stage4EdgeSpec(edge_id="e_rep", stratum="within_stack_repeatability", cell_a=cells[0].cell_id, cell_b=cells[1].cell_id, expect_exact_match=True, triggers_stop_on_diff=True),
        Stage4EdgeSpec(edge_id="e_drift", stratum="within_stack_baseline_drift_screen", cell_a=cells[0].cell_id, cell_b=cells[9].cell_id, expect_exact_match=True, triggers_stop_on_diff=True),
        Stage4EdgeSpec(edge_id="e_wpr", stratum="within_stack_w_vs_pr", cell_a=cells[0].cell_id, cell_b=cells[2].cell_id, expect_exact_match=True, triggers_stop_on_diff=True),
        Stage4EdgeSpec(edge_id="e_comb", stratum="combined_stack_cross_version", cell_a=cells[0].cell_id, cell_b=cells[5].cell_id, expect_exact_match=None, triggers_stop_on_diff=False),
        Stage4EdgeSpec(edge_id="e_sf", stratum="single_factor_cross_version", cell_a=cells[0].cell_id, cell_b=cells[6].cell_id, expect_exact_match=None, triggers_stop_on_diff=False),
        Stage4EdgeSpec(edge_id="e_none", stratum="none_nondeterministic_control", cell_a=cells[3].cell_id, cell_b=cells[4].cell_id, expect_exact_match=False, triggers_stop_on_diff=False),
        Stage4EdgeSpec(edge_id="e_obs_drv", stratum="observational_cross_driver_sku", cell_a=cells[0].cell_id, cell_b=cells[10].cell_id, expect_exact_match=None, triggers_stop_on_diff=False),
        Stage4EdgeSpec(edge_id="e_obs_arch", stratum="observational_same_driver_cross_arch_cu12", cell_a=cells[10].cell_id, cell_b=cells[11].cell_id, expect_exact_match=None, triggers_stop_on_diff=False),
        Stage4EdgeSpec(
            edge_id="e_obs_a30", stratum="observational_cross_driver_sku_vs_archived_hpc3",
            cell_a=cells[0].cell_id, cell_b=None, cell_b_archived_producer="archived_a30_60524975",
            cell_b_archived_trace_rel_from_archives="a30_trace.npz", cell_b_archived_trace_sha256="b" * 64,
            cell_b_archived_record_rel_from_archives="a30_record.json", cell_b_archived_record_sha256="c" * 64,
            expect_exact_match=None, triggers_stop_on_diff=False,
        ),
    ]
    contract_dict: dict[str, object] = {
        "schema_version": "stage4_contract_v5_2_3",
        "common_transitive_wheels_19": common_wheels_19(),
        "stacks": [
            stack_def("S0_BASE"),
            stack_def("S1_CU13", warp_version="1.20.0+cu13"),
            stack_def("S2_WARP119", warp_version="1.19.0+cu12"),
            stack_def("S3_WARP1201", warp_version="1.20.1+cu12"),
            stack_def("S4_MJW401", mujoco_warp_version="4.0.1"),
            stack_def("OBS_DEMURE_S0", host="demure", python_version="3.12.12"),
            stack_def("OBS_LAVENDER_S0", host="lavender", driver_version="580.95.05", gpu_arch="sm_75", python_version="3.12.12"),
        ],
        "planned_cells": [c.model_dump() for c in cells],
        "planned_edges": [e.model_dump() for e in edges],
        "v5_2_continuation_segments": {
            "diphtheria_phase1c": continuation_segment("diphtheria", P1C_SEGMENT[1], 20, [9]),
            "demure": continuation_segment("demure", DEMURE_SEGMENT[1], 25, [10]),
            "lavender": continuation_segment("lavender", LAVENDER_SEGMENT[1], 20, [11]),
        },
    }
    cpath = tmp_path / "stage4_contract_v5_2_3.json"
    cpath.write_text(json.dumps(contract_dict, indent=2) + "\n", encoding="utf-8")
    c_sha = hashlib.sha256(cpath.read_bytes()).hexdigest()
    contract = load_stage4_contract(cpath, expected_sha256=c_sha)
    validate_schedule_and_edges(list(contract.planned_cells), list(contract.planned_edges))
    assert {c.cache_cohort_id for c in contract.planned_cells} == {
        "S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201", "S4_MJW401",
        "S0_BASE_r2_drift", "OBS_DEMURE_S0", "OBS_LAVENDER_S0",
    }
    assert sum(1 for c in contract.planned_cells if c.cache_role == "cohort_first_empty") == 8
    for sid in ("S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201", "S4_MJW401", "OBS_DEMURE_S0", "OBS_LAVENDER_S0"):
        pins = extract_expected_stack_pins(contract, sid)
        assert pins.stack_id == sid and len(pins.expected_distributions) == 21
    assert len({e.stratum for e in contract.planned_edges}) == 9

    with pytest.raises(ValueError, match="Authoritative contract SHA-256 mismatch"):
        load_stage4_contract(cpath, expected_sha256="0" * 64)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Stage4Contract.model_validate_json(json.dumps({**contract_dict, "unexpected_key": 1}))
    missing_edges = {k: v for k, v in contract_dict.items() if k != "planned_edges"}
    with pytest.raises(ValidationError, match="planned_edges"):
        Stage4Contract.model_validate_json(json.dumps(missing_edges))
    empty_edges = Stage4Contract.model_validate_json(json.dumps({**contract_dict, "planned_edges": []}))
    assert empty_edges.planned_edges == ()

    summary = Stage4HostRunSummary(
        host="diphtheria", completed_cells=10, planned_cells=10, elapsed_wall_s=12.5,
        host_wall_cap_s=5400.0, within_stop_edges_evaluated=3, within_stop_edges_passed=3, all_completed=True,
    )
    assert Stage4HostRunSummary.model_validate_json(summary.model_dump_json()) == summary
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Stage4HostRunSummary.model_validate_json(json.dumps({**summary.model_dump(), "extra": 1}))

    a30 = archived_a30_record(
        cell_id="A30__unitree_g1_with_hands__s0_100__n9_id__ALL_W_graph__r0",
        scene="unitree_g1_with_hands", nworld=9, steps=100,
        trace_npz_rel="a30_trace.npz", trace_npz_sha256="b" * 64, t0_post_restore_sha256="c" * 64,
    )
    assert ArchivedA30CellRecord.model_validate_json(a30.model_dump_json()) == a30
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ArchivedA30CellRecord.model_validate_json(json.dumps({**a30.model_dump(), "extra": 1}))
