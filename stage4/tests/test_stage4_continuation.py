"""CPU-only tests for Stage 4 Contract v5.2.1 stopped-prefix Run 3 validation, online drift gate, and real-archive import."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np
import pytest
from navprobe_harness.cache_store import CacheRoleId, persist_cache_snapshot
from navprobe_harness.staging import MANIFEST_NAME, stage_harness
from navprobe_stage4 import continuation as cont_mod
from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.compare import Float32Array
from navprobe_stage4.continuation import run_host_continuation_segment
from navprobe_stage4.continuation_eval import evaluate_v5_2_continuation_matrix
from navprobe_stage4.continuation_run3 import (
    KNOWN_S4_FAILED_STOP_EDGE_ID,
    verify_immutable_run3_archive,
    verify_stopped_prefix_host_cache_chain,
)
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import verify_and_load_frozen_input_bundle
from navprobe_stage4.guards import limits_for_host
from navprobe_stage4.receipts import (
    Stage4PreflightReceipt,
    Stage4TimeoutReceipt,
    Stage4VramStopReceipt,
)
from navprobe_stage4.rollout_io import load_trace_npz_strict, save_t0_state_npz
from navprobe_stage4.schema import (
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    GpuTelemetrySnapshot,
    HostId,
    PhysicalWitnessVerdict,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_sha256sums(root: pathlib.Path) -> str:
    lines: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(root).as_posix()
            lines.append(f"{_sha256_file(p)}  {rel}")
    sums_p = root / "SHA256SUMS.txt"
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _sha256_file(sums_p)


def _zero_fields(n_frames: int, nworld: int) -> dict[str, Float32Array]:
    fdims = SCENE_FIELD_DIMS["sharpa_wave"]
    return {f: np.zeros((n_frames, nworld, fdims[f]), dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}


def _zero_eleven(nworld: int) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("sharpa_wave", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}


def _build_fixture(tmp_path: pathlib.Path, *, drift_cell_count: int = 1) -> dict[str, object]:
    """Build a stopped-prefix (planned > completed) Run 3 + v5.2.1 continuation fixture with configurable drift_cell_count."""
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
    bsha = _sha256_file(bp)

    def _mk(order: int, phase: str, cid: str, sid: str, host: HostId, rep: str, cohort: str, role: CacheRoleId) -> Stage4CellSpec:
        return Stage4CellSpec.model_validate_json(json.dumps({
            "execution_order": order, "execution_phase": phase, "cell_id": cid, "stack_id": sid, "host": host,
            "scene_key": "sharpa_n1_s0_600", "scene": "sharpa_wave", "window": "s0_600",
            "nworld": nworld, "steps": steps, "nconmax": 64, "njmax": 256, "variant": "ALL_W", "repeat": rep,
            "witness_scope": "full_grasp_lift_and_taxels", "input_bundle_rel": "frozen_inputs/sharpa_n1.npz",
            "input_bundle_sha256": bsha, "watchdog_timeout_s": 480, "cache_cohort_id": cohort, "cache_role": role,
        }))

    base_cells: list[Stage4CellSpec] = []
    ord_i = 0
    for idx in range(drift_cell_count):
        role: CacheRoleId = "cohort_first_empty" if idx == 0 else "cohort_reuse"
        cid = "S0_BASE__sharpa_n1_s0_600__ALL_W__r0" if idx == 0 else f"S0_BASE__sharpa_n1_s0_600__ALL_W__r0_s{idx}"
        base_cells.append(_mk(ord_i, "phase1a_diphtheria_baseline", cid, "S0_BASE", "diphtheria", "r0", "S0_BASE", role))
        ord_i += 1
    c0 = base_cells[0]
    c1 = _mk(ord_i, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_W__r0", "S4_MJW401", "diphtheria", "r0", "S4_MJW401", "cohort_first_empty")
    ord_i += 1
    c2 = _mk(ord_i, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_W__r1", "S4_MJW401", "diphtheria", "r1", "S4_MJW401", "cohort_reuse")
    ord_i += 1
    c3 = _mk(ord_i, "phase1b_diphtheria_interventions", "S4_MJW401__sharpa_n1_s0_600__ALL_PR__r0", "S4_MJW401", "diphtheria", "r0", "S4_MJW401", "cohort_reuse").model_copy(update={"variant": "ALL_PR"})
    ord_i += 1

    drift_cells: list[Stage4CellSpec] = []
    for idx in range(drift_cell_count):
        drole: CacheRoleId = "cohort_first_empty" if idx == 0 else "cohort_reuse"
        dcid = "S0_BASE__sharpa_n1_s0_600__ALL_W__r2_drift" if idx == 0 else f"S0_BASE__sharpa_n1_s0_600__ALL_W__r2_drift_s{idx}"
        drift_cells.append(_mk(ord_i, "phase1c_diphtheria_post_intervention_drift_screen", dcid, "S0_BASE", "diphtheria", "r2_drift", "S0_BASE_r2_drift", drole))
        ord_i += 1
    c4 = drift_cells[0]
    c_dem = _mk(ord_i, "phase2_demure_observational", "OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r0", "OBS_DEMURE_S0", "demure", "r0", "OBS_DEMURE_S0", "cohort_first_empty")
    ord_i += 1
    c_lav = _mk(ord_i, "phase3_lavender_observational", "OBS_LAVENDER_S0__sharpa_n1_s0_600__ALL_W__r0", "OBS_LAVENDER_S0", "lavender", "r0", "OBS_LAVENDER_S0", "cohort_first_empty")

    all_cells = [*base_cells, c1, c2, c3, *drift_cells, c_dem, c_lav]
    run3_cells = [*base_cells, c1, c2]
    p1c_orders = [c.execution_order for c in drift_cells]

    e_s4_fail = Stage4EdgeSpec(edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID, stratum="within_stack_repeatability", cell_a=c1.cell_id, cell_b=c2.cell_id, expect_exact_match=True, triggers_stop_on_diff=True)
    e_s4_halted = Stage4EdgeSpec(edge_id="within_all_w_vs_pr__S4_MJW401__sharpa_n1_s0_600", stratum="within_stack_w_vs_pr", cell_a=c1.cell_id, cell_b=c3.cell_id, expect_exact_match=True, triggers_stop_on_diff=True)
    drift_edges = [
        Stage4EdgeSpec(
            edge_id="baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2" if idx == 0 else f"baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2_s{idx}",
            stratum="within_stack_baseline_drift_screen",
            cell_a=base_cells[idx].cell_id,
            cell_b=drift_cells[idx].cell_id,
            expect_exact_match=True,
            triggers_stop_on_diff=True,
        )
        for idx in range(drift_cell_count)
    ]
    e_obs = Stage4EdgeSpec(edge_id="obs_demure__sharpa_n1_s0_600__ALL_W__r0", stratum="observational_cross_driver_sku", cell_a=c0.cell_id, cell_b=c_dem.cell_id, expect_exact_match=None, triggers_stop_on_diff=False)
    all_edges = [e_s4_fail, e_s4_halted, *drift_edges, e_obs]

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
    run3_dir = tmp_path / "run3"
    cont_dir = tmp_path / "cont"
    for d in (run3_dir, cont_dir / "diphtheria_phase1c", cont_dir / "demure", cont_dir / "lavender"):
        d.mkdir(parents=True)
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    st_11 = _zero_eleven(nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="sharpa_wave", nworld=nworld)

    def emit_cell(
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
            preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=_sha256_file(pre_p),
            cache_run_id=rid, cache_cohort_id=c.cache_cohort_id, cache_role=c.cache_role,
            xdg_cache_home=f"/sc/caches/{rid}/{c.host}/{c.cache_cohort_id}/xdg",
            cuda_cache_path=f"/sc/caches/{rid}/{c.host}/{c.cache_cohort_id}/cuda",
            xdg_cache_init_entries=px.entries, cuda_cache_init_entries=pc.entries,
            xdg_cache_pre_sha256=px.tree_sha256, cuda_cache_pre_sha256=pc.tree_sha256,
            xdg_cache_pre_manifest_rel=px.manifest_rel, cuda_cache_pre_manifest_rel=pc.manifest_rel,
            xdg_cache_post_entries=qx.entries, cuda_cache_post_entries=qc.entries,
            xdg_cache_post_sha256=qx.tree_sha256, cuda_cache_post_sha256=qc.tree_sha256,
            xdg_cache_post_manifest_rel=qx.manifest_rel, cuda_cache_post_manifest_rel=qc.manifest_rel,
            trace_npz_rel=tr_p.name, trace_npz_sha256=_sha256_file(tr_p),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=_sha256_file(t0_p),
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
                all_finite=True, min_body_com_z_m=0.5, min_moving_coll_geom_z_m=0.01, min_world_cum_contacts=10,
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

    # Emit immutable stopped-prefix Run 3 with original planned_cell_count > completed_cell_count!
    orig_diph_planned = sum(1 for c in all_cells if c.host == "diphtheria")
    r3_rows: list[dict[str, object]] = []
    for bc in base_cells:
        r3_rows.append(emit_cell(bc, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0))
    r3_rows.append(emit_cell(c1, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.0.1", 0.0))
    r3_rows.append(emit_cell(c2, run3_dir, old_csha, old_msha, run3_rid, "615.78.08", "sm_86", "3.12.15", "4.0.1", 1.0e-4))
    (run3_dir / "host_preflight_diphtheria.json").write_text(
        json.dumps({"host": "diphtheria", "contract_sha256": old_csha, "cache_run_id": run3_rid, "planned_cell_count": orig_diph_planned}) + "\n",
        encoding="utf-8",
    )
    (run3_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(r3_rows, indent=2) + "\n", encoding="utf-8")

    r1 = Stage4CellRecord.model_validate_json((run3_dir / f"{c1.cell_id}_record.json").read_text(encoding="utf-8"))
    r2 = Stage4CellRecord.model_validate_json((run3_dir / f"{c2.cell_id}_record.json").read_text(encoding="utf-8"))
    l1 = load_trace_npz_strict(run3_dir / f"{c1.cell_id}_trace.npz", scene="sharpa_wave", expected_steps=steps, expected_nworld=nworld)
    l2 = load_trace_npz_strict(run3_dir / f"{c2.cell_id}_trace.npz", scene="sharpa_wave", expected_steps=steps, expected_nworld=nworld)
    s4_verdict = evaluate_edge_from_loaded(
        edge=e_s4_fail, cell_a=c1, loaded_a=l1, loaded_b=l2, cell_b_label=c2.cell_id,
        t0_sha_a=r1.t0_post_restore_eleven_field_sha256, t0_sha_b=r2.t0_post_restore_eleven_field_sha256,
    )
    assert s4_verdict.stop_triggered and not s4_verdict.edge_passed
    (run3_dir / "host_within_edges_diphtheria.json").write_text(json.dumps([s4_verdict.model_dump()], indent=2) + "\n", encoding="utf-8")
    (run3_dir / "launch_and_exit_receipt_diphtheria.txt").write_text(
        f"host: diphtheria\nexpected_contract_sha256: {old_csha}\norchestrator_exit_code: 4\n",
        encoding="utf-8",
    )
    run3_seal_sha = _write_sha256sums(run3_dir)

    cell_bindings: dict[str, dict[str, str]] = {}
    for c in run3_cells:
        cell_bindings[c.cell_id] = {
            "record_sha256": _sha256_file(run3_dir / f"{c.cell_id}_record.json"),
            "trace_npz_sha256": _sha256_file(run3_dir / f"{c.cell_id}_trace.npz"),
            "t0_state_npz_sha256": _sha256_file(run3_dir / f"{c.cell_id}_t0_state.npz"),
            "preflight_receipt_sha256": _sha256_file(run3_dir / f"{c.cell_id}_preflight_receipt.json"),
        }

    contract_obj: dict[str, object] = {
        "schema_version": "stage4_contract_v5_2_1",
        "common_transitive_wheels_19": common_19,
        "stacks": [
            _sdef("S0_BASE", "diphtheria", "4.1.0", "615.78.08", "sm_86", "3.12.15"),
            _sdef("S4_MJW401", "diphtheria", "4.0.1", "615.78.08", "sm_86", "3.12.15"),
            _sdef("OBS_DEMURE_S0", "demure", "4.1.0", "615.78.08", "sm_86", "3.12.12"),
            _sdef("OBS_LAVENDER_S0", "lavender", "4.1.0", "580.95.05", "sm_75", "3.12.12"),
        ],
        "planned_cells": [c.model_dump() for c in all_cells],
        "planned_edges": [e.model_dump() for e in all_edges],
        "immutable_run3_bindings": {
            "sha256sums_sha256": run3_seal_sha,
            "old_contract_sha256": old_csha,
            "old_harness_manifest_sha256": old_msha,
            "expected_cache_run_id": run3_rid,
            "original_planned_cell_count": orig_diph_planned,
            "completed_cell_count": len(run3_cells),
            "terminal_orchestrator_exit_code": 4,
            "known_failed_required_stop_edge": KNOWN_S4_FAILED_STOP_EDGE_ID,
            "host_preflight_sha256": _sha256_file(run3_dir / "host_preflight_diphtheria.json"),
            "host_cache_chain_sha256": _sha256_file(run3_dir / "host_cache_chain_diphtheria.json"),
            "host_within_edges_sha256": _sha256_file(run3_dir / "host_within_edges_diphtheria.json"),
            "launch_and_exit_receipt_sha256": _sha256_file(run3_dir / "launch_and_exit_receipt_diphtheria.txt"),
            "execution_orders": [c.execution_order for c in run3_cells],
            "cell_bindings": cell_bindings,
        },
        "halted_s4_execution_orders": [c3.execution_order],
        "v5_2_continuation_segments": {
            "diphtheria_phase1c": {"host": "diphtheria", "execution_phase": "phase1c_diphtheria_post_intervention_drift_screen", "host_wall_cap_minutes": 20, "execution_orders": p1c_orders},
            "demure": {"host": "demure", "execution_phase": "phase2_demure_observational", "host_wall_cap_minutes": 25, "execution_orders": [c_dem.execution_order]},
            "lavender": {"host": "lavender", "execution_phase": "phase3_lavender_observational", "host_wall_cap_minutes": 20, "execution_orders": [c_lav.execution_order]},
        },
    }
    cpath = tmp_path / "stage4_contract_v5_2_1.json"
    cpath.write_text(json.dumps(contract_obj, indent=2) + "\n", encoding="utf-8")
    new_csha = _sha256_file(cpath)

    return {
        "assets": assets, "run3_dir": run3_dir, "cont_dir": cont_dir, "cpath": cpath,
        "old_csha": old_csha, "new_csha": new_csha, "new_msha": new_msha, "run3_rid": run3_rid,
        "c0": c0, "c1": c1, "c2": c2, "c3": c3, "c4": c4, "c_dem": c_dem, "c_lav": c_lav,
        "emit_cell": emit_cell, "steps": steps, "nworld": nworld,
    }


def test_26_stopped_prefix_and_continuation_evaluator(tmp_path: pathlib.Path) -> None:
    """Verify strict stopped-prefix validation (planned > completed) without relaxing complete-run checks, subset-chain enforcement, and separated verdicts."""
    fx = _build_fixture(tmp_path, drift_cell_count=1)
    assets = fx["assets"]
    run3_dir = fx["run3_dir"]
    cont_dir = fx["cont_dir"]
    cpath = fx["cpath"]
    assert isinstance(assets, pathlib.Path) and isinstance(run3_dir, pathlib.Path) and isinstance(cont_dir, pathlib.Path) and isinstance(cpath, pathlib.Path)
    new_csha, new_msha, old_csha = str(fx["new_csha"]), str(fx["new_msha"]), str(fx["old_csha"])
    c0, c1, c2, c3, c4, c_dem, c_lav = fx["c0"], fx["c1"], fx["c2"], fx["c3"], fx["c4"], fx["c_dem"], fx["c_lav"]
    assert isinstance(c0, Stage4CellSpec) and isinstance(c1, Stage4CellSpec) and isinstance(c2, Stage4CellSpec)
    assert isinstance(c3, Stage4CellSpec) and isinstance(c4, Stage4CellSpec) and isinstance(c_dem, Stage4CellSpec) and isinstance(c_lav, Stage4CellSpec)
    emit_cell = fx["emit_cell"]
    assert callable(emit_cell)

    # 1. Prove complete-run verify_host_cache_chain STILL REJECTS planned_cell_count (5) != completed (3)!
    r3_recs = {c.cell_id: Stage4CellRecord.model_validate_json((run3_dir / f"{c.cell_id}_record.json").read_text(encoding="utf-8")) for c in (c0, c1, c2)}
    with pytest.raises(ValueError, match="planned_cell_count mismatch"):
        verify_host_cache_chain(host_name="diphtheria", host_cells=[c0, c1, c2], records=r3_recs, host_dir=run3_dir, expected_contract_sha256=old_csha)

    # 2. Prove stopped-prefix validator rejects non-prefix, wrong original planned count, non-stop terminal receipt, earlier stop, and wrong exit code!
    orig_diph = [c0, c1, c2, c3, c4]
    with pytest.raises(ValueError, match="exact leading prefix"):
        verify_stopped_prefix_host_cache_chain(
            host_name="diphtheria", original_host_cells=orig_diph, completed_cells=[c0, c2],
            records=r3_recs, host_dir=run3_dir, expected_contract_sha256=old_csha,
            expected_original_planned_count=5, expected_stop_edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID,
        )
    with pytest.raises(ValueError, match="original planned count mismatch"):
        verify_stopped_prefix_host_cache_chain(
            host_name="diphtheria", original_host_cells=orig_diph, completed_cells=[c0, c1, c2],
            records=r3_recs, host_dir=run3_dir, expected_contract_sha256=old_csha,
            expected_original_planned_count=4, expected_stop_edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID,
        )
    bad_dir = tmp_path / "bad_stopped"
    bad_dir.mkdir()
    for name in ("host_preflight_diphtheria.json", "host_cache_chain_diphtheria.json", "launch_and_exit_receipt_diphtheria.txt"):
        (bad_dir / name).write_bytes((run3_dir / name).read_bytes())
    raw_we = json.loads((run3_dir / "host_within_edges_diphtheria.json").read_text(encoding="utf-8"))
    raw_we[0]["stop_triggered"] = False
    (bad_dir / "host_within_edges_diphtheria.json").write_text(json.dumps(raw_we), encoding="utf-8")
    with pytest.raises(ValueError, match="terminal verdict mismatch"):
        verify_stopped_prefix_host_cache_chain(
            host_name="diphtheria", original_host_cells=orig_diph, completed_cells=[c0, c1, c2],
            records=r3_recs, host_dir=bad_dir, expected_contract_sha256=old_csha,
            expected_original_planned_count=5, expected_stop_edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID,
        )
    raw_we_orig = json.loads((run3_dir / "host_within_edges_diphtheria.json").read_text(encoding="utf-8"))
    (bad_dir / "host_within_edges_diphtheria.json").write_text(json.dumps([raw_we_orig[0], raw_we_orig[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-terminal stop_triggered"):
        verify_stopped_prefix_host_cache_chain(
            host_name="diphtheria", original_host_cells=orig_diph, completed_cells=[c0, c1, c2],
            records=r3_recs, host_dir=bad_dir, expected_contract_sha256=old_csha,
            expected_original_planned_count=5, expected_stop_edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID,
        )
    (bad_dir / "host_within_edges_diphtheria.json").write_bytes((run3_dir / "host_within_edges_diphtheria.json").read_bytes())
    (bad_dir / "launch_and_exit_receipt_diphtheria.txt").write_text(f"expected_contract_sha256: {old_csha}\norchestrator_exit_code: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="orchestrator_exit_code: 4"):
        verify_stopped_prefix_host_cache_chain(
            host_name="diphtheria", original_host_cells=orig_diph, completed_cells=[c0, c1, c2],
            records=r3_recs, host_dir=bad_dir, expected_contract_sha256=old_csha,
            expected_original_planned_count=5, expected_stop_edge_id=KNOWN_S4_FAILED_STOP_EDGE_ID,
        )

    # 2b. Prove baseline-subset verify_immutable_run3_archive STILL validates the complete stopped-prefix cache chain (even for rows outside subset_orders)!
    raw_c = json.loads(cpath.read_text(encoding="utf-8"))
    cells_spec = [Stage4CellSpec.model_validate_json(json.dumps(x)) for x in raw_c["planned_cells"]]
    in_map = {c0.input_bundle_sha256: verify_and_load_frozen_input_bundle(assets / c0.input_bundle_rel, c0.input_bundle_sha256, scene="sharpa_wave", nworld=1, steps=600)}
    sub_recs, sub_loaded, sub_rid = verify_immutable_run3_archive(
        contract_raw=raw_c, all_cells=cells_spec, run3_dir=run3_dir, inputs_by_sha=in_map, verify_all_seal_entries=True, subset_orders={0}
    )
    assert list(sub_recs.keys()) == [c0.cell_id] and len(sub_loaded) == 1 and sub_rid == "v5_diphtheria_run3_id"

    bad_chain_dir = tmp_path / "bad_subset_chain"
    bad_chain_dir.mkdir()
    for src_p in run3_dir.rglob("*"):
        if src_p.is_file() and src_p.name != "SHA256SUMS.txt":
            dst_p = bad_chain_dir / src_p.relative_to(run3_dir)
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_bytes(src_p.read_bytes())
    bc_rows = json.loads((bad_chain_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
    bc_rows[2]["pre_xdg_sha256"] = "0" * 64
    (bad_chain_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(bc_rows), encoding="utf-8")
    raw_c_bad = json.loads(json.dumps(raw_c))
    raw_c_bad["immutable_run3_bindings"]["host_cache_chain_sha256"] = _sha256_file(bad_chain_dir / "host_cache_chain_diphtheria.json")
    raw_c_bad["immutable_run3_bindings"]["sha256sums_sha256"] = _write_sha256sums(bad_chain_dir)
    with pytest.raises(ValueError, match="pre-snapshot disagrees with worker record"):
        verify_immutable_run3_archive(
            contract_raw=raw_c_bad, all_cells=cells_spec, run3_dir=bad_chain_dir, inputs_by_sha=in_map, verify_all_seal_entries=True, subset_orders={0}
        )

    # 3. Valid continuation segments pass evaluation with planned=5 > completed=3 while preserving S4 failure!
    p1c_dir, dem_dir, lav_dir = cont_dir / "diphtheria_phase1c", cont_dir / "demure", cont_dir / "lavender"
    p1c_row = emit_cell(c4, p1c_dir, new_csha, new_msha, "v5_2_p1c_rid", "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)
    (p1c_dir / "host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": new_csha, "cache_run_id": "v5_2_p1c_rid", "planned_cell_count": 1}), encoding="utf-8")
    (p1c_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps([p1c_row]), encoding="utf-8")

    dem_row = emit_cell(c_dem, dem_dir, new_csha, new_msha, "v5_2_dem_rid", "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    (dem_dir / "host_preflight_demure.json").write_text(json.dumps({"host": "demure", "contract_sha256": new_csha, "cache_run_id": "v5_2_dem_rid", "planned_cell_count": 1}), encoding="utf-8")
    (dem_dir / "host_cache_chain_demure.json").write_text(json.dumps([dem_row]), encoding="utf-8")

    lav_row = emit_cell(c_lav, lav_dir, new_csha, new_msha, "v5_2_lav_rid", "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": new_csha, "cache_run_id": "v5_2_lav_rid", "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([lav_row]), encoding="utf-8")

    payload, rc = evaluate_v5_2_continuation_matrix(
        contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
        run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_ok.json",
    )
    assert rc == 0
    assert payload["global_all_119_edges_passed"] is False
    assert payload["known_prior_scientific_failure_edges"] == [KNOWN_S4_FAILED_STOP_EDGE_ID]
    assert payload["continuation_32cells_and_37edges_valid"] is True
    assert payload["unexpected_required_failures"] == []
    assert payload["unexecuted_halted_cells_count"] == 1
    assert payload["unexecuted_halted_edges_count"] == 1

    # 4. New drift failure exits 2 and marks continuation invalid!
    p1c_bad = emit_cell(c4, p1c_dir, new_csha, new_msha, "v5_2_p1c_rid", "615.78.08", "sm_86", "3.12.15", "4.1.0", 2.0e-4)
    (p1c_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps([p1c_bad]), encoding="utf-8")
    p_drift, rc_drift = evaluate_v5_2_continuation_matrix(
        contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
        run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_drift.json",
    )
    assert rc_drift == 2 and p_drift["continuation_32cells_and_37edges_valid"] is False
    assert p_drift["unexpected_required_failures"] == ["baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2"]

    p1c_ok = emit_cell(c4, p1c_dir, new_csha, new_msha, "v5_2_p1c_rid", "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)
    (p1c_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps([p1c_ok]), encoding="utf-8")

    rogue = p1c_dir / f"{c3.cell_id}_record.json"
    rogue.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Rogue record found for halted S4 cell"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_rogue.json",
        )
    rogue.unlink()

    dup_row = emit_cell(c_lav, lav_dir, new_csha, new_msha, "v5_2_dem_rid", "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": new_csha, "cache_run_id": "v5_2_dem_rid", "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([dup_row]), encoding="utf-8")
    with pytest.raises(ValueError, match="mutually distinct"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_dup.json",
        )

    (dem_dir / "host_cache_chain_demure.json").unlink()
    with pytest.raises(FileNotFoundError, match="host cache chain"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_miss.json",
        )

    (run3_dir / "SHA256SUMS.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Immutable Run 3 SHA256SUMS.txt mismatch"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=new_csha, expected_harness_manifest_sha256=new_msha,
            run3_dir=run3_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "out_tamper.json",
        )


def test_27_online_drift_gate_pass_and_stop_exit_4_without_gpu(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise delivered run_host_continuation_segment online drift gate: all 6 drift edges pass, first-cell drift stops before cell 2, and missing-predecessor fails closed."""
    fx = _build_fixture(tmp_path, drift_cell_count=6)
    assets = fx["assets"]
    run3_dir = fx["run3_dir"]
    cpath = fx["cpath"]
    assert isinstance(assets, pathlib.Path) and isinstance(run3_dir, pathlib.Path) and isinstance(cpath, pathlib.Path)
    new_csha = str(fx["new_csha"])
    emit_cell = fx["emit_cell"]
    assert callable(emit_cell)

    hroot = tmp_path / "harness"
    msha = stage_harness(stage_package="navprobe_stage4", out_root=hroot)
    mpath = hroot / MANIFEST_NAME

    with pytest.raises(ValueError, match="Unauthorized continuation segment"):
        run_host_continuation_segment(
            contract_path=cpath, expected_contract_sha256=new_csha, harness_root=hroot, harness_manifest_path=mpath,
            expected_harness_manifest_sha256=msha, segment_id="bad_seg", scratch_root=tmp_path / "sc",
            assets_root=assets, out_dir=tmp_path / "o0", prior_run3_dir=None,
        )
    with pytest.raises(ValueError, match="requires --prior-run3-dir"):
        run_host_continuation_segment(
            contract_path=cpath, expected_contract_sha256=new_csha, harness_root=hroot, harness_manifest_path=mpath,
            expected_harness_manifest_sha256=msha, segment_id="diphtheria_phase1c", scratch_root=tmp_path / "sc",
            assets_root=assets, out_dir=tmp_path / "o1", prior_run3_dir=None,
        )

    fake_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits_for_host("diphtheria").gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=20.0, gpu_util_pct=0,
        mem_used_mib=10.0, mem_free_mib=11900.0, mem_total_mib=12282.0, telemetry_ok=True,
    )
    monkeypatch.setattr(cont_mod, "query_resident_compute_apps", lambda _u: [])
    monkeypatch.setattr(cont_mod, "capture_gpu_telemetry", lambda _u: fake_tel)

    def _run_case(out_name: str, delta: float) -> tuple[int, list[str], pathlib.Path]:
        called: list[str] = []
        scratch = tmp_path / f"scratch_{out_name}"
        out_dir = tmp_path / f"out_{out_name}"

        def _fake_run_cell(
            *,
            cell: Stage4CellSpec,
            expected_contract_sha256: str,
            expected_harness_manifest_sha256: str,
            scratch_root: pathlib.Path,
            out_dir: pathlib.Path,
            cache_run_id: str,
            **kwargs: object,
        ) -> tuple[int, Stage4TimeoutReceipt | None, Stage4VramStopReceipt | None]:
            _ = kwargs
            called.append(cell.cell_id)
            c_base = scratch_root / "caches" / cache_run_id / cell.host / cell.cache_cohort_id
            xdg, cuda = c_base / "xdg", c_base / "cuda"
            xdg.mkdir(parents=True, exist_ok=True)
            cuda.mkdir(parents=True, exist_ok=True)
            emit_cell(cell, out_dir, expected_contract_sha256, expected_harness_manifest_sha256, cache_run_id, "615.78.08", "sm_86", "3.12.15", "4.1.0", delta)
            px = persist_cache_snapshot(cache_dir=xdg, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_xdg_leaves.tsv")
            pc = persist_cache_snapshot(cache_dir=cuda, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_cuda_leaves.tsv")
            (xdg / f"{cell.cell_id}.k").write_bytes(b"kernel")
            (cuda / f"{cell.cell_id}.c").write_bytes(b"cuda")
            qx = persist_cache_snapshot(cache_dir=xdg, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_xdg_leaves.tsv")
            qc = persist_cache_snapshot(cache_dir=cuda, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_cuda_leaves.tsv")
            rec_p = out_dir / f"{cell.cell_id}_record.json"
            rec_d = json.loads(rec_p.read_text(encoding="utf-8"))
            rec_d["xdg_cache_init_entries"] = px.entries
            rec_d["xdg_cache_pre_sha256"] = px.tree_sha256
            rec_d["xdg_cache_pre_manifest_rel"] = px.manifest_rel
            rec_d["cuda_cache_init_entries"] = pc.entries
            rec_d["cuda_cache_pre_sha256"] = pc.tree_sha256
            rec_d["cuda_cache_pre_manifest_rel"] = pc.manifest_rel
            rec_d["xdg_cache_post_entries"] = qx.entries
            rec_d["xdg_cache_post_sha256"] = qx.tree_sha256
            rec_d["xdg_cache_post_manifest_rel"] = qx.manifest_rel
            rec_d["cuda_cache_post_entries"] = qc.entries
            rec_d["cuda_cache_post_sha256"] = qc.tree_sha256
            rec_d["cuda_cache_post_manifest_rel"] = qc.manifest_rel
            rec_p.write_text(json.dumps(rec_d, indent=2) + "\n", encoding="utf-8")
            return 0, None, None

        monkeypatch.setattr(cont_mod, "run_cell_with_guards", _fake_run_cell)
        rc = run_host_continuation_segment(
            contract_path=cpath, expected_contract_sha256=new_csha, harness_root=hroot, harness_manifest_path=mpath,
            expected_harness_manifest_sha256=msha, segment_id="diphtheria_phase1c", scratch_root=scratch,
            assets_root=assets, out_dir=out_dir, prior_run3_dir=run3_dir,
        )
        return rc, called, out_dir

    # Pass path: ALL 6 drift cells complete and ALL 6 intended drift edges evaluate online and pass!
    rc_ok, called_ok, out_ok = _run_case("pass6", 0.0)
    assert rc_ok == 0
    assert len(called_ok) == 6
    we_ok = json.loads((out_ok / "host_within_edges_diphtheria.json").read_text(encoding="utf-8"))
    assert len(we_ok) == 6 and all(v["edge_passed"] is True and v["stop_triggered"] is False for v in we_ok)
    summ_ok = json.loads((out_ok / "host_run_summary_diphtheria.json").read_text(encoding="utf-8"))
    assert summ_ok["all_completed"] is True and summ_ok["online_stop_edges_evaluated"] == 6 and summ_ok["online_stop_edges_passed"] == 6
    assert summ_ok["expected_online_stop_edge_ids"] == summ_ok["evaluated_online_stop_edge_ids"]
    assert len(summ_ok["evaluated_online_stop_edge_ids"]) == 6

    # Stop path: cell 0 drift differs -> immediate exit 4 halt BEFORE launching cells 1..5!
    rc_stop, called_stop, out_stop = _run_case("stop6", 1.0e-4)
    assert rc_stop == 4
    assert called_stop == ["S0_BASE__sharpa_n1_s0_600__ALL_W__r2_drift"]
    we_stop = json.loads((out_stop / "host_within_edges_diphtheria.json").read_text(encoding="utf-8"))
    assert len(we_stop) == 1 and we_stop[0]["edge_id"] == "baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2"
    assert we_stop[0]["stop_triggered"] is True and we_stop[0]["edge_passed"] is False
    assert not (out_stop / "host_run_summary_diphtheria.json").exists()

    # Fail-closed path: required segment stop edge referencing an unloaded predecessor refuses BEFORE launching any worker!
    bad_contract = json.loads(cpath.read_text(encoding="utf-8"))
    bad_contract["planned_edges"].append(
        Stage4EdgeSpec(
            edge_id="drift_missing_predecessor_edge",
            stratum="within_stack_repeatability",
            cell_a="S4_MJW401__sharpa_n1_s0_600__ALL_PR__r0",
            cell_b="S0_BASE__sharpa_n1_s0_600__ALL_W__r2_drift",
            expect_exact_match=True,
            triggers_stop_on_diff=True,
        ).model_dump()
    )
    bad_cp = tmp_path / "bad_missing_pred.json"
    bad_cp.write_text(json.dumps(bad_contract, indent=2) + "\n", encoding="utf-8")
    bad_called: list[str] = []

    def _fail_if_called(**_kw: object) -> tuple[int, Stage4TimeoutReceipt | None, Stage4VramStopReceipt | None]:
        bad_called.append("called")
        return 0, None, None

    monkeypatch.setattr(cont_mod, "run_cell_with_guards", _fail_if_called)
    with pytest.raises(RuntimeError, match="lacks preloaded predecessor"):
        run_host_continuation_segment(
            contract_path=bad_cp, expected_contract_sha256=_sha256_file(bad_cp), harness_root=hroot, harness_manifest_path=mpath,
            expected_harness_manifest_sha256=msha, segment_id="diphtheria_phase1c", scratch_root=tmp_path / "sc_bad",
            assets_root=assets, out_dir=tmp_path / "out_bad", prior_run3_dir=run3_dir,
        )
    assert bad_called == []
    assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules


def test_28_real_immutable_run3_archive_import_cpu_only() -> None:
    """When staged on diphtheria, verify the REAL immutable Run 3 archive (full 66 stopped-prefix AND 16-cell baseline subset) on CPU."""
    scratch = pathlib.Path("/home/corvis/scratch/navprobe-stage4")
    cpath = scratch / "assets" / "stage4_contract_v5_2_3.json"
    run3_dir = scratch / "runs_v5_1" / "diphtheria"
    if not (cpath.is_file() and (run3_dir / "SHA256SUMS.txt").is_file()):
        pytest.skip("Staged v5.2.3 contract or immutable Run 3 archive not present on this host")

    raw = json.loads(cpath.read_text(encoding="utf-8"))
    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    inputs_by_sha = {}
    for c in all_cells:
        if c.input_bundle_sha256 not in inputs_by_sha:
            inputs_by_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                scratch / "assets" / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    base_orders = {c.execution_order for c in all_cells if c.execution_phase == "phase1a_diphtheria_baseline"}
    recs_sub, loaded_sub, rid_sub = verify_immutable_run3_archive(
        contract_raw=raw, all_cells=all_cells, run3_dir=run3_dir,
        inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True, subset_orders=base_orders,
    )
    assert len(recs_sub) == 16 and len(loaded_sub) == 16 and rid_sub == "v5_diphtheria_20261213T074231Z_444b7d43"

    recs_full, loaded_full, rid_full = verify_immutable_run3_archive(
        contract_raw=raw, all_cells=all_cells, run3_dir=run3_dir,
        inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True, subset_orders=None,
    )
    assert len(recs_full) == 66 and len(loaded_full) == 66 and rid_full == rid_sub
    assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules
