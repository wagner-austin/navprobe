"""CPU-only tests for Stage 4 v5.2 bounded continuation runner & evaluator (immutable Run 3 + 32-cell 4.1.0 continuation)."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest

from navprobe_stage4.cache_audit import persist_cache_snapshot
from navprobe_stage4.compare import Float32Array
from navprobe_stage4.continuation import (
    KNOWN_S4_FAILED_STOP_EDGE_ID,
    evaluate_v5_2_continuation_matrix,
    run_host_continuation_segment,
)
from navprobe_stage4.guards import limits_for_host
from navprobe_stage4.rollout_io import save_t0_state_npz
from navprobe_stage4.schema import (
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    CacheRoleId,
    GpuTelemetrySnapshot,
    HostId,
    PhysicalWitnessVerdict,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4PreflightReceipt,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)


def _zero_fields(n_frames: int, nworld: int) -> dict[str, Float32Array]:
    fdims = SCENE_FIELD_DIMS["sharpa_wave"]
    return {f: np.zeros((n_frames, nworld, fdims[f]), dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}


def _zero_eleven(nworld: int) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("sharpa_wave", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}


def test_26_v5_2_continuation_evaluator_separates_s4_failure_and_rejects_all_counterexamples(tmp_path: pathlib.Path) -> None:
    """Delivered v5.2 evaluator binds immutable Run 3 under old v5.1 pins, separates S4 scientific failure, and fails closed on every tamper."""
    dims = SCENE_DIMS["sharpa_wave"]
    steps, nworld = 600, 1
    assets = tmp_path / "assets"
    (assets / "frozen_inputs").mkdir(parents=True)
    bp = assets / "frozen_inputs/sharpa_n1.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bp), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bsha = hashlib.sha256(bp.read_bytes()).hexdigest()

    def _mk(order: int, phase: str, cid: str, sid: str, host: HostId, rep: str, cohort: str, role: CacheRoleId) -> Stage4CellSpec:
        return Stage4CellSpec.model_validate_json(json.dumps({
            "execution_order": order, "execution_phase": phase, "cell_id": cid, "stack_id": sid, "host": host,
            "scene_key": "sharpa_n1_s0_600", "scene": "sharpa_wave", "window": "s0_600",
            "nworld": nworld, "steps": steps, "nconmax": 64, "njmax": 256, "variant": "ALL_W", "repeat": rep,
            "witness_scope": "full_grasp_lift_and_taxels", "input_bundle_rel": "frozen_inputs/sharpa_n1.npz",
            "input_bundle_sha256": bsha, "watchdog_timeout_s": 480, "cache_cohort_id": cohort, "cache_role": role,
        }))

    # Compact 7-cell partition mirroring full 112-cell v5.2 structure:
    # Run 3 (0..2): S0 r0, S4 r0, S4 r1 (known failed stop edge); Halted (3): S4 ALL_PR r0;
    # Continuation (4..6): diphtheria phase1c r2_drift, demure r0, lavender r0.
    c0 = _mk(0, "phase1a_diphtheria_baseline", "S0_BASE__sharpa_n1_s0_600__ALL_W__r0", "S0_BASE", "diphtheria", "r0", "S0_BASE", "cohort_first_empty")
    c1 = _mk(1, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_W__r0", "S4_MJW401", "diphtheria", "r0", "S4_MJW401", "cohort_first_empty")
    c2 = _mk(2, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_W__r1", "S4_MJW401", "diphtheria", "r1", "S4_MJW401", "cohort_reuse")
    c3 = _mk(3, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_PR__r0", "S4_MJW401", "diphtheria", "r0", "S4_MJW401", "cohort_reuse").model_copy(update={"variant": "ALL_PR"})
    c4 = _mk(4, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__sharpa_n1_s0_600__ALL_W__r2_drift", "S0_BASE", "diphtheria", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")
    c5 = _mk(5, "phase2_demure_observational", "OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r0", "OBS_DEMURE_S0", "demure", "r0", "OBS_DEMURE_S0", "cohort_first_empty")
    c6 = _mk(6, "phase3_lavender_observational", "OBS_LAVENDER_S0__sharpa_n1_s0_600__ALL_W__r0", "OBS_LAVENDER_S0", "lavender", "r0", "OBS_LAVENDER_S0", "cohort_first_empty")
    all_cells = [c0, c1, c2, c3, c4, c5, c6]

    e_s4_fail = Stage4EdgeSpec(edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID, stratum="within_stack_repeatability", cell_a=c1.cell_id, cell_b=c2.cell_id, expect_exact_match=True, triggers_stop_on_diff=True)
    e_s4_halted = Stage4EdgeSpec(edge_id="within_w_vs_pr__S4_MJW401__sharpa_n1_s0_600__r0", stratum="within_stack_w_vs_pr", cell_a=c1.cell_id, cell_b=c3.cell_id, expect_exact_match=True, triggers_stop_on_diff=True)
    e_drift = Stage4EdgeSpec(edge_id="baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2", stratum="within_stack_baseline_drift_screen", cell_a=c0.cell_id, cell_b=c4.cell_id, expect_exact_match=True, triggers_stop_on_diff=True)
    e_obs = Stage4EdgeSpec(edge_id="obs_demure__sharpa_n1_s0_600__ALL_W__r0", stratum="observational_cross_driver_sku", cell_a=c0.cell_id, cell_b=c5.cell_id, expect_exact_match=None, triggers_stop_on_diff=False)
    all_edges = [e_s4_fail, e_s4_halted, e_drift, e_obs]

    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]

    def _sdef(sid: str, host: HostId, mjw_ver: str, drv: str, arch: str, py_ver: str) -> dict[str, object]:
        return {
            "stack_id": sid, "host": host, "gpu_uuid": limits_for_host(host).gpu_uuid,
            "gpu_arch": arch, "driver_version": drv, "python_version": py_ver,
            "warp_version": "1.20.0+cu12", "mujoco_warp_version": mjw_ver,
            "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
            "warp_pins": {"warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090},
        }

    old_csha, old_msha, new_msha = "a" * 64, "b" * 64, "c" * 64
    run3_rid = "v5_diphtheria_run3_id"
    p1c_rid, dem_rid, lav_rid = "v5_2_diphtheria_p1c_id", "v5_2_demure_id", "v5_2_lavender_id"

    run3_dir = tmp_path / "run3"
    cont_dir = tmp_path / "cont"
    for d in (run3_dir, cont_dir / "diphtheria_phase1c", cont_dir / "demure", cont_dir / "lavender"):
        d.mkdir(parents=True)
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    st_11 = _zero_eleven(nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="sharpa_wave", nworld=nworld)

    def _emit_cell(
        c: Stage4CellSpec, target_dir: pathlib.Path, c_sha: str, m_sha: str, rid: str,
        drv: str, arch: str, py_ver: str, mjw_ver: str, qpos_bump: float = 0.0,
    ) -> dict[str, object]:
        tr_fields = _zero_fields(steps + 1, nworld)
        if qpos_bump != 0.0:
            tr_fields["qpos"][296, 0, 28] = np.float32(qpos_bump)
        tr_p = target_dir / f"{c.cell_id}_trace.npz"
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
            mug_bottom_z_kin=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
        )
        t0_p = target_dir / f"{c.cell_id}_t0_state.npz"
        save_t0_state_npz(t0_p, st_11, st_11)
        pre_p = target_dir / f"{c.cell_id}_preflight_receipt.json"
        pre_p.write_text(Stage4PreflightReceipt(
            cell_id=c.cell_id, stack_id=c.stack_id, host=c.host, contract_sha256=c_sha,
            harness_source_manifest_sha256=m_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
            python_version=py_ver, python_executable="/venv/bin/python", installed_tree_sha256="e" * 64,
            installed_distribution_count=21, warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
            overlay_so_sha256=None, verified_utc_iso="2026-12-13T00:00:00Z",
        ).model_dump_json(indent=2) + "\n", encoding="utf-8")
        px = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_worker_pre_xdg_leaves.tsv")
        pc = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_worker_pre_cuda_leaves.tsv")
        qx = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_worker_post_xdg_leaves.tsv")
        qc = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_worker_post_cuda_leaves.tsv")
        ex = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_orch_post_exit_xdg_leaves.tsv")
        ec = persist_cache_snapshot(cache_dir=empty_cache, out_dir=target_dir, manifest_rel=f"cache_manifests/{c.cell_id}_orch_post_exit_cuda_leaves.tsv")
        tel = GpuTelemetrySnapshot(
            captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits_for_host(c.host).gpu_uuid,
            sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
            mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
        )
        vg = VramGuardVerdict(
            passed=True, host=c.host, phase="post_cell", total_device_used_mib=500.0,
            total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
            wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
        )
        rec = Stage4CellRecord(
            cell_id=c.cell_id, execution_order=c.execution_order, execution_phase=c.execution_phase,
            stack_id=c.stack_id, host=c.host, scene_key=c.scene_key, scene=c.scene,
            window=c.window, nworld=nworld, steps=steps, variant=c.variant, repeat=c.repeat,
            process_uuid="u", pid=123, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            elapsed_wall_s=1.0, compile_and_capture_wall_s=0.5, rollout_wall_s=0.5,
            input_bundle_sha256=bsha, scene_closure_sha256=PINNED_SCENE_CLOSURE_SHA256,
            contract_sha256=c_sha, harness_source_manifest_sha256=m_sha,
            preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=hashlib.sha256(pre_p.read_bytes()).hexdigest(),
            cache_run_id=rid, cache_cohort_id=c.cache_cohort_id, cache_role=c.cache_role,
            xdg_cache_home=f"/sc/caches/{rid}/{c.host}/{c.cache_cohort_id}/xdg",
            cuda_cache_path=f"/sc/caches/{rid}/{c.host}/{c.cache_cohort_id}/cuda",
            xdg_cache_init_entries=px.entries, cuda_cache_init_entries=pc.entries,
            xdg_cache_pre_sha256=px.tree_sha256, cuda_cache_pre_sha256=pc.tree_sha256,
            xdg_cache_pre_manifest_rel=px.manifest_rel, cuda_cache_pre_manifest_rel=pc.manifest_rel,
            xdg_cache_post_entries=qx.entries, cuda_cache_post_entries=qc.entries,
            xdg_cache_post_sha256=qx.tree_sha256, cuda_cache_post_sha256=qc.tree_sha256,
            xdg_cache_post_manifest_rel=qx.manifest_rel, cuda_cache_post_manifest_rel=qc.manifest_rel,
            trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
            t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
            t0_restore_matched=True, final_seven_field_sha256=compute_final_seven_field_sha256(tr_fields),
            step_cursor=steps, mj_overflow_union=0, warp_error_union=0, all_finite=True,
            runtime_provenance=RuntimeProvenanceRecord(
                python_executable="/venv/bin/python", python_version=py_ver, hostname=c.host,
                gpu_uuid=limits_for_host(c.host).gpu_uuid, gpu_name="GPU", gpu_arch=arch, driver_version=drv,
                warp_version="1.20.0+cu12", warp_cuda_toolkit_version=12090, warp_nvrtc_version="12.9",
                warp_config_mode="release", warp_config_enable_backward=False, warp_config_verify_cuda=False,
                mujoco_version="4.1.0", mujoco_warp_version=mjw_ver, numpy_version="2.5.5",
                loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
                overlay_so_sha256=None, overlay_abi_version=None, effective_model_options_sha256="2" * 64,
                effective_model_options={"timestep": 0.002},
            ),
            physical_witness=PhysicalWitnessVerdict(
                passed=True, scene="sharpa_wave", witness_scope="full_grasp_lift_and_taxels",
                all_finite=True, min_body_com_z_m=0.5,
                min_moving_coll_geom_z_m=0.01, min_world_cum_contacts=10,
                env0_mug_min_z_m=0.01, env0_mug_lift_delta_m=0.05, env0_max_distinct_active_taxels=400,
            ),
            telemetry_pre=tel, telemetry_post=tel, vram_pre=vg, vram_post=vg, passed=True,
        )
        (target_dir / f"{c.cell_id}_record.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return {
            "execution_order": c.execution_order, "cell_id": c.cell_id, "cache_run_id": rid,
            "cache_cohort_id": c.cache_cohort_id, "cache_role": c.cache_role,
            "pre_xdg_entries": px.entries, "pre_xdg_sha256": px.tree_sha256, "pre_xdg_manifest_rel": px.manifest_rel,
            "pre_cuda_entries": pc.entries, "pre_cuda_sha256": pc.tree_sha256, "pre_cuda_manifest_rel": pc.manifest_rel,
            "post_exit_xdg_entries": ex.entries, "post_exit_xdg_sha256": ex.tree_sha256, "post_exit_xdg_manifest_rel": ex.manifest_rel,
            "post_exit_cuda_entries": ec.entries, "post_exit_cuda_sha256": ec.tree_sha256, "post_exit_cuda_manifest_rel": ec.manifest_rel,
        }

    # Emit Run 3 (cells 0..2) with S4 r1 differing from S4 r0 (simulating the real S4_MJW401 failure!)
    r3_rows = [
        _emit_cell(c0, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0),
        _emit_cell(c1, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.0.1", 0.0),
        _emit_cell(c2, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.0.1", 1.0e-4),
    ]
    (run3_dir / "host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": old_csha, "cache_run_id": run3_rid, "planned_cell_count": 3}), encoding="utf-8")
    (run3_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(r3_rows), encoding="utf-8")
    # Seal Run 3 SHA256SUMS.txt
    sums_lines = []
    for p in sorted(run3_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(run3_dir).as_posix()
            sums_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}\n")
    (run3_dir / "SHA256SUMS.txt").write_text("".join(sums_lines), encoding="utf-8")
    r3_seal_sha = hashlib.sha256((run3_dir / "SHA256SUMS.txt").read_bytes()).hexdigest()

    cell_bindings: dict[str, dict[str, str]] = {}
    for c in (c0, c1, c2):
        cell_bindings[c.cell_id] = {
            "record_sha256": hashlib.sha256((run3_dir / f"{c.cell_id}_record.json").read_bytes()).hexdigest(),
            "trace_npz_sha256": hashlib.sha256((run3_dir / f"{c.cell_id}_trace.npz").read_bytes()).hexdigest(),
            "t0_state_npz_sha256": hashlib.sha256((run3_dir / f"{c.cell_id}_t0_state.npz").read_bytes()).hexdigest(),
            "preflight_receipt_sha256": hashlib.sha256((run3_dir / f"{c.cell_id}_preflight_receipt.json").read_bytes()).hexdigest(),
        }

    contract_raw: dict[str, object] = {
        "common_transitive_wheels_19": common_19,
        "stacks": [
            _sdef("S0_BASE", "diphtheria", "4.1.0", "615.78.08", "sm_86", "3.12.15"),
            _sdef("S4_MJW401", "diphtheria", "4.0.1", "615.78.08", "sm_86", "3.12.15"),
            _sdef("OBS_DEMURE_S0", "demure", "4.1.0", "595.71.05", "sm_86", "3.12.13"),
            _sdef("OBS_LAVENDER_S0", "lavender", "4.1.0", "615.78.08", "sm_75", "3.12.15"),
        ],
        "planned_cells": [c.model_dump() for c in all_cells],
        "planned_edges": [e.model_dump() for e in all_edges],
        "immutable_run3_bindings": {
            "sha256sums_sha256": r3_seal_sha, "old_contract_sha256": old_csha,
            "old_harness_manifest_sha256": old_msha, "expected_cache_run_id": run3_rid,
            "execution_orders": [0, 1, 2], "cell_bindings": cell_bindings,
        },
        "halted_s4_execution_orders": [3],
        "v5_2_continuation_segments": {
            "diphtheria_phase1c": {"host": "diphtheria", "execution_phase": "phase1c_diphtheria_post_intervention_drift_screen", "host_wall_cap_minutes": 20, "execution_orders": [4]},
            "demure": {"host": "demure", "execution_phase": "phase2_demure_observational", "host_wall_cap_minutes": 25, "execution_orders": [5]},
            "lavender": {"host": "lavender", "execution_phase": "phase3_lavender_observational", "host_wall_cap_minutes": 20, "execution_orders": [6]},
        },
    }
    cp = tmp_path / "contract_v5_2.json"
    cp.write_text(json.dumps(contract_raw), encoding="utf-8")
    new_csha = hashlib.sha256(cp.read_bytes()).hexdigest()

    # Emit valid continuation segments (4, 5, 6) under NEW v5.2 pins!
    r_p1c = [_emit_cell(c4, cont_dir / "diphtheria_phase1c", new_csha, new_msha, p1c_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)]
    r_dem = [_emit_cell(c5, cont_dir / "demure", new_csha, new_msha, dem_rid, "595.71.05", "sm_86", "3.12.13", "4.1.0", 0.0)]
    r_lav = [_emit_cell(c6, cont_dir / "lavender", new_csha, new_msha, lav_rid, "615.78.08", "sm_75", "3.12.15", "4.1.0", 0.0)]
    (cont_dir / "diphtheria_phase1c/host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": new_csha, "cache_run_id": p1c_rid, "planned_cell_count": 1}), encoding="utf-8")
    (cont_dir / "diphtheria_phase1c/host_cache_chain_diphtheria.json").write_text(json.dumps(r_p1c), encoding="utf-8")
    (cont_dir / "demure/host_preflight_demure.json").write_text(json.dumps({"host": "demure", "contract_sha256": new_csha, "cache_run_id": dem_rid, "planned_cell_count": 1}), encoding="utf-8")
    (cont_dir / "demure/host_cache_chain_demure.json").write_text(json.dumps(r_dem), encoding="utf-8")
    (cont_dir / "lavender/host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": new_csha, "cache_run_id": lav_rid, "planned_cell_count": 1}), encoding="utf-8")
    (cont_dir / "lavender/host_cache_chain_lavender.json").write_text(json.dumps(r_lav), encoding="utf-8")

    # 1) Valid continuation: exit 0 operationally, YET global_all_119_edges_passed MUST be False (never swallows S4 failure!)
    out_v = tmp_path / "verdicts.json"
    payload, rc = evaluate_v5_2_continuation_matrix(
        contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
        run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
    )
    assert rc == 0
    assert payload["global_all_119_edges_passed"] is False
    assert payload["continuation_32cells_and_37edges_valid"] is True
    assert payload["known_prior_scientific_failure_edges"] == [KNOWN_S4_FAILED_STOP_EDGE_ID]
    assert payload["unexpected_required_failures"] == []
    assert payload["unexecuted_halted_cells_count"] == 1
    assert payload["unexecuted_halted_edges_count"] == 1

    # 2) New required drift failure on phase1c -> exit 2, continuation_32cells_and_37edges_valid=False!
    _emit_cell(c4, cont_dir / "diphtheria_phase1c", new_csha, new_msha, p1c_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.5)
    payload_bad, rc_bad = evaluate_v5_2_continuation_matrix(
        contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
        run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
    )
    assert rc_bad == 2
    assert payload_bad["continuation_32cells_and_37edges_valid"] is False
    assert payload_bad["unexpected_required_failures"] == [e_drift.edge_id]
    _emit_cell(c4, cont_dir / "diphtheria_phase1c", new_csha, new_msha, p1c_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)

    # 3) Rogue cell record for halted S4 cell 3 -> MUST fail closed!
    rogue = cont_dir / "diphtheria_phase1c" / f"{c3.cell_id}_record.json"
    rogue.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Rogue record found for halted S4 cell"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
        )
    rogue.unlink()

    # 4) Reusing Run 3 cache_run_id in diphtheria_phase1c -> MUST fail closed!
    r_dup = [_emit_cell(c4, cont_dir / "diphtheria_phase1c", new_csha, new_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)]
    (cont_dir / "diphtheria_phase1c/host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": new_csha, "cache_run_id": run3_rid, "planned_cell_count": 1}), encoding="utf-8")
    (cont_dir / "diphtheria_phase1c/host_cache_chain_diphtheria.json").write_text(json.dumps(r_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="mutually distinct"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
        )
    # Restore valid phase1c
    _emit_cell(c4, cont_dir / "diphtheria_phase1c", new_csha, new_msha, p1c_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)
    (cont_dir / "diphtheria_phase1c/host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": new_csha, "cache_run_id": p1c_rid, "planned_cell_count": 1}), encoding="utf-8")
    (cont_dir / "diphtheria_phase1c/host_cache_chain_diphtheria.json").write_text(json.dumps(r_p1c), encoding="utf-8")

    # 5) Missing mandatory host_cache_chain_demure.json -> MUST fail closed!
    dem_chain = cont_dir / "demure/host_cache_chain_demure.json"
    dem_chain.unlink()
    with pytest.raises(FileNotFoundError, match="Missing mandatory host cache chain"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
        )
    dem_chain.write_text(json.dumps(r_dem), encoding="utf-8")

    # 6) Tampered immutable Run 3 seal -> MUST fail closed (both evaluator AND runner before launch)!
    orig_sums = (run3_dir / "SHA256SUMS.txt").read_bytes()
    (run3_dir / "SHA256SUMS.txt").write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="Immutable Run 3 SHA256SUMS.txt mismatch"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cp, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=out_v,
        )

    # Runner pre-launch gate tests (ZERO GPU): unauthorized segment, missing prior_run3_dir, and tampered Run 3 seal!
    h_root = tmp_path / "hroot"
    (h_root / "src").mkdir(parents=True)
    (h_root / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    m_path = tmp_path / "m.txt"
    m_path.write_text(f"{hashlib.sha256((h_root / 'src/a.py').read_bytes()).hexdigest()}  src/a.py\n", encoding="utf-8")
    m_sha_run = hashlib.sha256(m_path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="Unauthorized continuation segment"):
        run_host_continuation_segment(
            contract_path=cp, expected_contract_sha256=new_csha, harness_root=h_root,
            harness_manifest_path=m_path, expected_harness_manifest_sha256=m_sha_run,
            segment_id="S4_MJW401_unauthorized", scratch_root=tmp_path, assets_root=assets, out_dir=tmp_path / "o1",
        )
    with pytest.raises(ValueError, match="requires --prior-run3-dir"):
        run_host_continuation_segment(
            contract_path=cp, expected_contract_sha256=new_csha, harness_root=h_root,
            harness_manifest_path=m_path, expected_harness_manifest_sha256=m_sha_run,
            segment_id="diphtheria_phase1c", scratch_root=tmp_path, assets_root=assets, out_dir=tmp_path / "o2",
        )
    with pytest.raises(ValueError, match="Immutable Run 3 SHA256SUMS.txt mismatch"):
        run_host_continuation_segment(
            contract_path=cp, expected_contract_sha256=new_csha, harness_root=h_root,
            harness_manifest_path=m_path, expected_harness_manifest_sha256=m_sha_run,
            segment_id="diphtheria_phase1c", scratch_root=tmp_path, assets_root=assets, out_dir=tmp_path / "o3",
            prior_run3_dir=run3_dir,
        )
    (run3_dir / "SHA256SUMS.txt").write_bytes(orig_sums)
