"""eval_matrix run as its command line over real on-disk run packets, including its nonzero exit."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from navprobe_stage4.compare import (
    Float32Array,
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
    compute_float32_ulp_distance,
)
from navprobe_stage4.guards import (
    evaluate_dual_vram_guard,
    exclusive_gpu_lock,
    limits_for_host,
    parse_nvidia_smi_csv,
    validate_schedule_and_edges,
    verify_isolated_cell_caches,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    TRACKED_SEVEN_FIELDS,
    Stage4CellSpec,
    Stage4EdgeSpec,
)
from navprobe_stage4.witness import (
    KinematicWitnessArrays,
    compute_eleven_field_state_sha256,
    evaluate_physical_witness,
    expected_eleven_field_shapes,
    verify_eleven_field_restore_exact,
)
from pydantic import ValidationError
from stage4_trace_fixtures import zero_eleven_state, zero_trace


def test_19_eval_matrix_real_disk_packets_and_nonzero_exit(tmp_path: pathlib.Path) -> None:
    """Real disk packets: valid packet exits 0; corrupted trace hash, failed witness, or stop-edge diff exits nonzero."""
    import hashlib
    import json

    from navprobe_stage4.eval_matrix import main as eval_main
    from navprobe_stage4.preflight import (
        extract_expected_stack_pins,
        verify_live_cell_record_and_artifacts,
    )
    from navprobe_stage4.schema import (
        EMPTY_CACHE_TREE_SHA256,
        PINNED_SCENE_CLOSURE_SHA256,
        CacheRoleId,
        ExecutionPhaseId,
        GpuTelemetrySnapshot,
        PhysicalWitnessVerdict,
        RepeatId,
        RuntimeProvenanceRecord,
        StackId,
        Stage4CellRecord,
        Stage4PreflightReceipt,
        VramGuardVerdict,
    )
    from navprobe_stage4.witness import (
        LoadedFrozenInputs,
        compute_final_seven_field_sha256,
    )

    dims = SCENE_DIMS["unitree_g1_with_hands"]
    steps, nworld = 100, 9
    assets = tmp_path / "assets"
    (assets / "frozen_inputs").mkdir(parents=True)
    bundle_p = assets / "frozen_inputs/g1.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bundle_p), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bundle_sha = hashlib.sha256(bundle_p.read_bytes()).hexdigest()
    expected_inputs = LoadedFrozenInputs(
        qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq,
        logical_env_ids=tuple(range(nworld)), bundle_sha256=bundle_sha,
    )

    def _make_cell(
        order: int, phase: ExecutionPhaseId, cid: str, sid: StackId, rep: RepeatId, cohort: str, role: CacheRoleId
    ) -> Stage4CellSpec:
        return Stage4CellSpec(
            execution_order=order, execution_phase=phase,
            cell_id=cid, stack_id=sid,
            host="diphtheria", scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=nworld, steps=steps, nconmax=128, njmax=512, variant="ALL_W", repeat=rep,
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id=cohort, cache_role=role,
        )

    c0 = _make_cell(0, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r0", "S0_BASE", "r0", "S0_BASE", "cohort_first_empty")
    c1 = _make_cell(1, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r1", "S0_BASE", "r1", "S0_BASE", "cohort_reuse")
    c2 = _make_cell(2, "phase1b_diphtheria_interventions", "S2_WARP119__g1_n9_s0_100__ALL_W__r0", "S2_WARP119", "r0", "S2_WARP119", "cohort_first_empty")
    c3 = _make_cell(3, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", "S0_BASE", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")
    edge_rep = Stage4EdgeSpec(
        edge_id="within_rep__S0_BASE__g1_n9_s0_100__ALL_W__r0_vs_r1",
        stratum="within_stack_repeatability", cell_a=c0.cell_id, cell_b=c1.cell_id,
        expect_exact_match=True, triggers_stop_on_diff=True,
    )

    def _stack_def(sid: str, wver: str) -> dict[str, object]:
        return {
            "stack_id": sid, "host": "diphtheria", "gpu_uuid": "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            "gpu_arch": "sm_86", "driver_version": "615.78.08", "python_version": "3.12.15",
            "warp_version": wver, "mujoco_warp_version": "4.1.0",
            "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
            "warp_pins": {
                "warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090,
            },
        }

    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]
    contract_raw: dict[str, object] = {
        "common_transitive_wheels_19": common_19,
        "stacks": [_stack_def("S0_BASE", "1.20.0+cu12"), _stack_def("S2_WARP119", "1.19.0+cu12")],
        "planned_cells": [c.model_dump() for c in (c0, c1, c2, c3)],
        "planned_edges": [edge_rep.model_dump()],
    }
    contract_p = tmp_path / "contract.json"
    contract_p.write_text(json.dumps(contract_raw), encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()
    m_sha = "d" * 64

    run_dir = tmp_path / "runs" / "diphtheria"
    run_dir.mkdir(parents=True)
    st_11 = zero_eleven_state(nworld=nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="unitree_g1_with_hands", nworld=nworld)

    def _write_cell_artifacts(cell: Stage4CellSpec, qpos_bump: float = 0.0, phys_passed: bool = True) -> Stage4CellRecord:
        tr_fields = zero_trace(n_frames=steps + 1, nworld=nworld)
        if qpos_bump != 0.0:
            tr_fields["qpos"][1, 0, 0] = np.float32(qpos_bump)
        tr_p = run_dir / f"{cell.cell_id}_trace.npz"
        np.savez(
            str(tr_p),
            qpos=tr_fields["qpos"], qvel=tr_fields["qvel"], qacc=tr_fields["qacc"],
            qfrc_smooth=tr_fields["qfrc_smooth"], qfrc_constraint=tr_fields["qfrc_constraint"],
            qacc_warmstart=tr_fields["qacc_warmstart"], sensordata=tr_fields["sensordata"],
            logical_env_ids=lids, applied_ctrl_seq=ctrl_seq,
            mj_overflow_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            warp_error_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            nefc_per_step=np.zeros((steps, nworld), dtype=np.dtype("<i4")),
            nacon_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            contact_offsets=np.zeros((steps + 1,), dtype=np.dtype("<i4")),
            contact_worldid_flat=np.zeros((0,), dtype=np.dtype("<i4")),
            contact_geom_flat=np.zeros((0, 2), dtype=np.dtype("<i4")),
            body_com_z_kin=np.ones((steps + 1, nworld, dims["nbody"] - 1), dtype=np.dtype("<f8")),
            min_moving_coll_geom_z_tw=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
        )
        t0_p = run_dir / f"{cell.cell_id}_t0_state.npz"
        np.savez(
            str(t0_p),
            pre_qpos=st_11["qpos"], pre_qvel=st_11["qvel"], pre_qacc=st_11["qacc"],
            pre_qfrc_smooth=st_11["qfrc_smooth"], pre_qfrc_constraint=st_11["qfrc_constraint"],
            pre_qacc_warmstart=st_11["qacc_warmstart"], pre_ctrl=st_11["ctrl"],
            pre_time=st_11["time"], pre_qfrc_applied=st_11["qfrc_applied"],
            pre_xfrc_applied=st_11["xfrc_applied"], pre_sensordata=st_11["sensordata"],
            post_qpos=st_11["qpos"], post_qvel=st_11["qvel"], post_qacc=st_11["qacc"],
            post_qfrc_smooth=st_11["qfrc_smooth"], post_qfrc_constraint=st_11["qfrc_constraint"],
            post_qacc_warmstart=st_11["qacc_warmstart"], post_ctrl=st_11["ctrl"],
            post_time=st_11["time"], post_qfrc_applied=st_11["qfrc_applied"],
            post_xfrc_applied=st_11["xfrc_applied"], post_sensordata=st_11["sensordata"],
        )
        wver = "1.20.0+cu12" if cell.stack_id == "S0_BASE" else "1.19.0+cu12"
        pre_rec = Stage4PreflightReceipt(
            cell_id=cell.cell_id, stack_id=cell.stack_id, host=cell.host, contract_sha256=c_sha,
            harness_source_manifest_sha256=m_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
            python_version="3.12.15", python_executable="/venv/bin/python", installed_tree_sha256="e" * 64,
            installed_distribution_count=21, warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
            overlay_so_sha256=None, verified_utc_iso="2026-12-13T00:00:00Z",
        )
        pre_p = run_dir / f"{cell.cell_id}_preflight_receipt.json"
        pre_p.write_text(pre_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tel = GpuTelemetrySnapshot(
            captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
            mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
        )
        vg = VramGuardVerdict(
            passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
            total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
            wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
        )
        from navprobe_stage4.cache_audit import persist_cache_snapshot

        empty_dir = tmp_path / "empty_cache_dir"
        empty_dir.mkdir(exist_ok=True)
        pre_x = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_xdg_leaves.tsv")
        pre_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_cuda_leaves.tsv")
        post_x = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_xdg_leaves.tsv")
        post_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_cuda_leaves.tsv")
        persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_xdg_leaves.tsv")
        persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_cuda_leaves.tsv")
        rec = Stage4CellRecord(
            cell_id=cell.cell_id, execution_order=cell.execution_order, execution_phase=cell.execution_phase,
            stack_id=cell.stack_id, host=cell.host, scene_key=cell.scene_key, scene=cell.scene,
            window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant, repeat=cell.repeat,
            process_uuid="u", pid=123, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            elapsed_wall_s=1.0, compile_and_capture_wall_s=0.5, rollout_wall_s=0.5,
            input_bundle_sha256=bundle_sha, scene_closure_sha256=PINNED_SCENE_CLOSURE_SHA256,
            contract_sha256=c_sha, harness_source_manifest_sha256=m_sha,
            preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=hashlib.sha256(pre_p.read_bytes()).hexdigest(),
            cache_run_id="run_diphtheria_test19", cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
            xdg_cache_home=f"/scratch/caches/run_diphtheria_test19/{cell.host}/{cell.cache_cohort_id}/xdg",
            cuda_cache_path=f"/scratch/caches/run_diphtheria_test19/{cell.host}/{cell.cache_cohort_id}/cuda",
            xdg_cache_init_entries=pre_x.entries, cuda_cache_init_entries=pre_c.entries,
            xdg_cache_pre_sha256=pre_x.tree_sha256, cuda_cache_pre_sha256=pre_c.tree_sha256,
            xdg_cache_pre_manifest_rel=pre_x.manifest_rel, cuda_cache_pre_manifest_rel=pre_c.manifest_rel,
            xdg_cache_post_entries=post_x.entries, cuda_cache_post_entries=post_c.entries,
            xdg_cache_post_sha256=post_x.tree_sha256, cuda_cache_post_sha256=post_c.tree_sha256,
            xdg_cache_post_manifest_rel=post_x.manifest_rel, cuda_cache_post_manifest_rel=post_c.manifest_rel,
            trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
            t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
            t0_restore_matched=True, final_seven_field_sha256=compute_final_seven_field_sha256(tr_fields),
            step_cursor=steps, mj_overflow_union=0, warp_error_union=0, all_finite=True,
            runtime_provenance=RuntimeProvenanceRecord(
                python_executable="/venv/bin/python", python_version="3.12.15", hostname="diphtheria",
                gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4", gpu_name="RTX A2000", gpu_arch="sm_86",
                driver_version="615.78.08", warp_version=wver, warp_cuda_toolkit_version=12090,
                warp_nvrtc_version="12.9", warp_config_mode="release", warp_config_enable_backward=False,
                warp_config_verify_cuda=False, mujoco_version="4.1.0", mujoco_warp_version="4.1.0",
                numpy_version="2.5.5", loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
                overlay_so_sha256=None, overlay_abi_version=None, effective_model_options_sha256="2" * 64,
                effective_model_options={"timestep": 0.002},
            ),
            physical_witness=PhysicalWitnessVerdict(
                passed=phys_passed, scene="unitree_g1_with_hands", witness_scope="floor_com_and_contact",
                all_finite=True, min_body_com_z_m=0.5, min_moving_coll_geom_z_m=0.01, min_world_cum_contacts=10,
                errors=() if phys_passed else ("floor_breach",),
            ),
            telemetry_pre=tel, telemetry_post=tel, vram_pre=vg, vram_post=vg,
            passed=phys_passed, failure_reason="" if phys_passed else "physical_witness_failed",
        )
        (run_dir / f"{cell.cell_id}_record.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return rec

    chain_rows = []
    for c in (c0, c1, c2, c3):
        _write_cell_artifacts(c)
        chain_rows.append({
            "execution_order": c.execution_order, "cell_id": c.cell_id, "cache_run_id": "run_diphtheria_test19",
            "cache_cohort_id": c.cache_cohort_id, "cache_role": c.cache_role,
            "pre_xdg_entries": 0, "pre_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "pre_xdg_manifest_rel": f"cache_manifests/{c.cell_id}_worker_pre_xdg_leaves.tsv",
            "pre_cuda_entries": 0, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "pre_cuda_manifest_rel": f"cache_manifests/{c.cell_id}_worker_pre_cuda_leaves.tsv",
            "post_exit_xdg_entries": 0, "post_exit_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_manifest_rel": f"cache_manifests/{c.cell_id}_orch_post_exit_xdg_leaves.tsv",
            "post_exit_cuda_entries": 0, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_cuda_manifest_rel": f"cache_manifests/{c.cell_id}_orch_post_exit_cuda_leaves.tsv",
        })
    (run_dir / "host_preflight_diphtheria.json").write_text(json.dumps({
        "host": "diphtheria", "contract_sha256": c_sha, "cache_run_id": "run_diphtheria_test19", "planned_cell_count": 4,
    }), encoding="utf-8")
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain_rows), encoding="utf-8")
    out_verdicts = tmp_path / "verdicts.json"
    eval_argv = [
        "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
        "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--out", str(out_verdicts),
    ]
    assert eval_main(eval_argv) == 0

    # 1) Required within-stack repeatability diff -> CLI MUST return nonzero (2)!
    _write_cell_artifacts(c1, qpos_bump=1.0)
    assert eval_main(eval_argv) == 2

    pins_s0 = extract_expected_stack_pins(contract_raw, "S0_BASE")
    # 2) Failed physical witness on cell -> verify_live_cell_record_and_artifacts rejects!
    bad_rec = _write_cell_artifacts(c1, qpos_bump=0.0, phys_passed=False)
    with pytest.raises(ValueError, match="failed execution health gate"):
        verify_live_cell_record_and_artifacts(
            cell=c1, pins=pins_s0, expected_contract_sha256=c_sha, expected_harness_manifest_sha256=m_sha,
            record=bad_rec, cell_dir=run_dir, expected_inputs=expected_inputs,
        )

    # 3) Corrupted live trace digest on disk -> verify_live_cell_record_and_artifacts rejects!
    good_rec = _write_cell_artifacts(c1, qpos_bump=0.0, phys_passed=True)
    (run_dir / good_rec.trace_npz_rel).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Trace NPZ SHA-256 mismatch"):
        verify_live_cell_record_and_artifacts(
            cell=c1, pins=pins_s0, expected_contract_sha256=c_sha, expected_harness_manifest_sha256=m_sha,
            record=good_rec, cell_dir=run_dir, expected_inputs=expected_inputs,
        )
