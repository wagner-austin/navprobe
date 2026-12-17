"""CPU-only tests for v5.1 persisted cache-leaf manifests, deduplicated blobs, shutdown-write continuity, and mandatory host chain."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pytest
from navprobe_harness.cache_store import (
    CacheRoleId,
    CacheSnapshotReceipt,
    persist_cache_snapshot,
)
from navprobe_stage4.compare import Float32Array
from navprobe_stage4.eval_matrix import main as eval_main
from navprobe_stage4.guards import limits_for_host
from navprobe_stage4.receipts import Stage4PreflightReceipt
from navprobe_stage4.rollout_io import save_t0_state_npz
from navprobe_stage4.schema import (
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    GpuTelemetrySnapshot,
    PhysicalWitnessVerdict,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)


def _zero_fields(n_frames: int, nworld: int) -> dict[str, Float32Array]:
    fdims = SCENE_FIELD_DIMS["unitree_g1_with_hands"]
    return {f: np.zeros((n_frames, nworld, fdims[f]), dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}


def _zero_eleven(nworld: int) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("unitree_g1_with_hands", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}


def test_25_mandatory_chain_dedup_blobs_corruption_and_valid_shutdown_write_continuity(tmp_path: pathlib.Path) -> None:
    """Exercise valid shutdown-write continuity (worker_post != orch_post_exit -> next worker_pre) AND all missing/corrupted cache-audit rejections."""
    dims = SCENE_DIMS["unitree_g1_with_hands"]
    steps, nworld = 100, 9
    limits = limits_for_host("diphtheria")
    assets = tmp_path / "assets"
    (assets / "frozen_inputs").mkdir(parents=True)
    bp = assets / "frozen_inputs/g1.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bp), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bsha = hashlib.sha256(bp.read_bytes()).hexdigest()

    def _mk(order: int, phase: str, cid: str, sid: str, rep: str, cohort: str, role: CacheRoleId) -> Stage4CellSpec:
        return Stage4CellSpec.model_validate_json(json.dumps({
            "execution_order": order, "execution_phase": phase, "cell_id": cid, "stack_id": sid, "host": "diphtheria",
            "scene_key": "g1_n9_s0_100", "scene": "unitree_g1_with_hands", "window": "s0_100",
            "nworld": nworld, "steps": steps, "nconmax": 128, "njmax": 512, "variant": "ALL_W", "repeat": rep,
            "witness_scope": "floor_com_and_contact", "input_bundle_rel": "frozen_inputs/g1.npz",
            "input_bundle_sha256": bsha, "watchdog_timeout_s": 600, "cache_cohort_id": cohort, "cache_role": role,
        }))

    c0 = _mk(0, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r0", "S0_BASE", "r0", "S0_BASE", "cohort_first_empty")
    c1 = _mk(1, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r1", "S0_BASE", "r1", "S0_BASE", "cohort_reuse")
    c2 = _mk(2, "phase1b_diphtheria_interventions", "S2_WARP119__g1_n9_s0_100__ALL_W__r0", "S2_WARP119", "r0", "S2_WARP119", "cohort_first_empty")
    c3 = _mk(3, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", "S0_BASE", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")

    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]

    def _sdef(sid: str, wver: str) -> dict[str, object]:
        return {
            "stack_id": sid, "host": "diphtheria", "gpu_uuid": limits.gpu_uuid,
            "gpu_arch": "sm_86", "driver_version": "615.78.08", "python_version": "3.12.15",
            "warp_version": wver, "mujoco_warp_version": "4.1.0",
            "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
            "warp_pins": {"warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090},
        }

    cp = tmp_path / "contract.json"
    cp.write_text(json.dumps({
        "common_transitive_wheels_19": common_19,
        "stacks": [_sdef("S0_BASE", "1.20.0+cu12"), _sdef("S2_WARP119", "1.19.0+cu12")],
        "planned_cells": [x.model_dump() for x in (c0, c1, c2, c3)],
        "planned_edges": [],
    }), encoding="utf-8")
    c_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    m_sha = "d" * 64
    rdir = tmp_path / "runs" / "diphtheria"
    rdir.mkdir(parents=True)
    run_id = "v5_1_diphtheria_20261213T073500Z_abc12345"

    st_11 = _zero_eleven(nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="unitree_g1_with_hands", nworld=nworld)
    tr_fields = _zero_fields(steps + 1, nworld)
    f7 = compute_final_seven_field_sha256(tr_fields)
    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
        mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
    )
    vg = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
        total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
        wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
    )

    def _emit_cell(
        c: Stage4CellSpec,
        rid: str,
        pre_x: CacheSnapshotReceipt,
        pre_c: CacheSnapshotReceipt,
        post_x: CacheSnapshotReceipt,
        post_c: CacheSnapshotReceipt,
        exit_x: CacheSnapshotReceipt,
        exit_c: CacheSnapshotReceipt,
    ) -> dict[str, object]:
        tr_p = rdir / f"{c.cell_id}_trace.npz"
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
        t0_p = rdir / f"{c.cell_id}_t0_state.npz"
        save_t0_state_npz(t0_p, st_11, st_11)
        pre_p = rdir / f"{c.cell_id}_preflight_receipt.json"
        pre_p.write_text(Stage4PreflightReceipt(
            cell_id=c.cell_id, stack_id=c.stack_id, host=c.host, contract_sha256=c_sha,
            harness_source_manifest_sha256=m_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
            python_version="3.12.15", python_executable="/venv/bin/python", installed_tree_sha256="e" * 64,
            installed_distribution_count=21, warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
            overlay_so_sha256=None, verified_utc_iso="2026-12-13T00:00:00Z",
        ).model_dump_json(indent=2) + "\n", encoding="utf-8")
        wver = "1.20.0+cu12" if c.stack_id == "S0_BASE" else "1.19.0+cu12"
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
            xdg_cache_home=f"/sc/caches/{rid}/diphtheria/{c.cache_cohort_id}/xdg",
            cuda_cache_path=f"/sc/caches/{rid}/diphtheria/{c.cache_cohort_id}/cuda",
            xdg_cache_init_entries=pre_x.entries, cuda_cache_init_entries=pre_c.entries,
            xdg_cache_pre_sha256=pre_x.tree_sha256, cuda_cache_pre_sha256=pre_c.tree_sha256,
            xdg_cache_pre_manifest_rel=pre_x.manifest_rel, cuda_cache_pre_manifest_rel=pre_c.manifest_rel,
            xdg_cache_post_entries=post_x.entries, cuda_cache_post_entries=post_c.entries,
            xdg_cache_post_sha256=post_x.tree_sha256, cuda_cache_post_sha256=post_c.tree_sha256,
            xdg_cache_post_manifest_rel=post_x.manifest_rel, cuda_cache_post_manifest_rel=post_c.manifest_rel,
            trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
            t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
            t0_restore_matched=True, final_seven_field_sha256=f7, step_cursor=steps,
            mj_overflow_union=0, warp_error_union=0, all_finite=True,
            runtime_provenance=RuntimeProvenanceRecord(
                python_executable="/venv/bin/python", python_version="3.12.15", hostname="diphtheria",
                gpu_uuid=limits.gpu_uuid, gpu_name="RTX A2000", gpu_arch="sm_86", driver_version="615.78.08",
                warp_version=wver, warp_cuda_toolkit_version=12090, warp_nvrtc_version="12.9",
                warp_config_mode="release", warp_config_enable_backward=False, warp_config_verify_cuda=False,
                mujoco_version="4.1.0", mujoco_warp_version="4.1.0", numpy_version="2.5.5",
                loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
                overlay_so_sha256=None, overlay_abi_version=None, effective_model_options_sha256="2" * 64,
                effective_model_options={"timestep": 0.002},
            ),
            physical_witness=PhysicalWitnessVerdict(
                passed=True, scene="unitree_g1_with_hands", witness_scope="floor_com_and_contact",
                all_finite=True, min_body_com_z_m=0.5, min_moving_coll_geom_z_m=0.01, min_world_cum_contacts=10,
            ),
            telemetry_pre=ok_tel, telemetry_post=ok_tel, vram_pre=vg, vram_post=vg, passed=True,
        )
        (rdir / f"{c.cell_id}_record.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return {
            "execution_order": c.execution_order, "cell_id": c.cell_id, "cache_run_id": rid,
            "cache_cohort_id": c.cache_cohort_id, "cache_role": c.cache_role,
            "pre_xdg_entries": pre_x.entries, "pre_xdg_sha256": pre_x.tree_sha256, "pre_xdg_manifest_rel": pre_x.manifest_rel,
            "pre_cuda_entries": pre_c.entries, "pre_cuda_sha256": pre_c.tree_sha256, "pre_cuda_manifest_rel": pre_c.manifest_rel,
            "post_exit_xdg_entries": exit_x.entries, "post_exit_xdg_sha256": exit_x.tree_sha256, "post_exit_xdg_manifest_rel": exit_x.manifest_rel,
            "post_exit_cuda_entries": exit_c.entries, "post_exit_cuda_sha256": exit_c.tree_sha256, "post_exit_cuda_manifest_rel": exit_c.manifest_rel,
        }

    # Simulate REAL shutdown-write continuity on S0_BASE cohort:
    # c0 starts empty -> writes k.cubin & ComputeCache/index (v1) -> worker_post snapshots v1 ->
    # on worker exit, CUDA driver overwrites ComputeCache/index (v2) + adds teardown.meta -> orch_post_exit snapshots v2 ->
    # c1 (cohort_reuse) starts with worker_pre == orch_post_exit (v2)! Both v1 and v2 blobs MUST remain in cache_blobs/!
    s0_xdg = tmp_path / "sim_caches" / "S0_BASE" / "xdg"
    s0_cuda = tmp_path / "sim_caches" / "S0_BASE" / "cuda"
    s0_xdg.mkdir(parents=True)
    s0_cuda.mkdir(parents=True)
    c0_pre_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_worker_pre_xdg_leaves.tsv")
    c0_pre_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_worker_pre_cuda_leaves.tsv")
    (s0_xdg / "warp_k.cubin").write_bytes(b"CUBIN_PAYLOAD_A")
    (s0_cuda / "index").write_bytes(b"CUDA_INDEX_V1_IN_WORKER")
    v1_sha = hashlib.sha256(b"CUDA_INDEX_V1_IN_WORKER").hexdigest()
    c0_post_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_worker_post_xdg_leaves.tsv")
    c0_post_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_worker_post_cuda_leaves.tsv")
    # Shutdown flush modifies ComputeCache/index and creates teardown.meta AFTER worker wrote its record!
    (s0_cuda / "index").write_bytes(b"CUDA_INDEX_V2_AFTER_EXIT_FLUSH")
    (s0_cuda / "teardown.meta").write_bytes(b"EXIT_FLUSH_META")
    v2_sha = hashlib.sha256(b"CUDA_INDEX_V2_AFTER_EXIT_FLUSH").hexdigest()
    c0_exit_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_orch_post_exit_xdg_leaves.tsv")
    c0_exit_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c0.cell_id}_orch_post_exit_cuda_leaves.tsv")
    assert c0_post_c.tree_sha256 != c0_exit_c.tree_sha256

    c1_pre_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_worker_pre_xdg_leaves.tsv")
    c1_pre_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_worker_pre_cuda_leaves.tsv")
    c1_post_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_worker_post_xdg_leaves.tsv")
    c1_post_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_worker_post_cuda_leaves.tsv")
    c1_exit_x = persist_cache_snapshot(cache_dir=s0_xdg, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_orch_post_exit_xdg_leaves.tsv")
    c1_exit_c = persist_cache_snapshot(cache_dir=s0_cuda, out_dir=rdir, manifest_rel=f"cache_manifests/{c1.cell_id}_orch_post_exit_cuda_leaves.tsv")

    empty_d = tmp_path / "sim_caches" / "empty"
    empty_d.mkdir(parents=True)
    rows = [_emit_cell(c0, run_id, c0_pre_x, c0_pre_c, c0_post_x, c0_post_c, c0_exit_x, c0_exit_c),
            _emit_cell(c1, run_id, c1_pre_x, c1_pre_c, c1_post_x, c1_post_c, c1_exit_x, c1_exit_c)]
    for cx in (c2, c3):
        px = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_worker_pre_xdg_leaves.tsv")
        pc = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_worker_pre_cuda_leaves.tsv")
        qx = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_worker_post_xdg_leaves.tsv")
        qc = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_worker_post_cuda_leaves.tsv")
        ex = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_orch_post_exit_xdg_leaves.tsv")
        ec = persist_cache_snapshot(cache_dir=empty_d, out_dir=rdir, manifest_rel=f"cache_manifests/{cx.cell_id}_orch_post_exit_cuda_leaves.tsv")
        rows.append(_emit_cell(cx, run_id, px, pc, qx, qc, ex, ec))

    preflight_p = rdir / "host_preflight_diphtheria.json"
    chain_p = rdir / "host_cache_chain_diphtheria.json"
    preflight_p.write_text(json.dumps({"host": "diphtheria", "contract_sha256": c_sha, "cache_run_id": run_id, "planned_cell_count": 4}), encoding="utf-8")
    chain_p.write_text(json.dumps(rows), encoding="utf-8")

    argv = [
        "--contract", str(cp), "--expected-contract-sha256", c_sha, "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--archives-root", str(tmp_path), "--out", str(tmp_path / "v.json"),
    ]
    # 1) Valid shutdown-write continuity PASSES AND both overwritten index payloads (v1 + v2) survive in cache_blobs/!
    assert eval_main(argv) == 0
    assert (rdir / "cache_blobs" / v1_sha[:2] / v1_sha).read_bytes() == b"CUDA_INDEX_V1_IN_WORKER"
    assert (rdir / "cache_blobs" / v2_sha[:2] / v2_sha).read_bytes() == b"CUDA_INDEX_V2_AFTER_EXIT_FLUSH"

    # 2) Missing host_cache_chain_<host>.json MUST fail closed (no silent bypass)!
    chain_p.unlink()
    with pytest.raises(FileNotFoundError, match="Missing mandatory host cache chain"):
        eval_main(argv)
    chain_p.write_text(json.dumps(rows), encoding="utf-8")

    # 3) Missing host_preflight_<host>.json or mismatched run_id MUST fail closed!
    preflight_p.unlink()
    with pytest.raises(FileNotFoundError, match="Missing mandatory host preflight"):
        eval_main(argv)
    preflight_p.write_text(json.dumps({"host": "diphtheria", "contract_sha256": c_sha, "cache_run_id": "WRONG_RUN_ID", "planned_cell_count": 4}), encoding="utf-8")
    with pytest.raises(ValueError, match="!= host preflight"):
        eval_main(argv)
    preflight_p.write_text(json.dumps({"host": "diphtheria", "contract_sha256": c_sha, "cache_run_id": run_id, "planned_cell_count": 4}), encoding="utf-8")

    # 4) Corrupted blob payload in cache_blobs/ MUST fail closed!
    v2_blob = rdir / "cache_blobs" / v2_sha[:2] / v2_sha
    v2_blob.write_bytes(b"TAMPERED_BYTES")
    with pytest.raises(ValueError, match="Corrupted cache leaf blob"):
        eval_main(argv)

    # 5) Missing blob payload in cache_blobs/ MUST fail closed!
    v2_blob.unlink()
    with pytest.raises(FileNotFoundError, match="Missing content-addressed cache leaf blob"):
        eval_main(argv)
    v2_blob.write_bytes(b"CUDA_INDEX_V2_AFTER_EXIT_FLUSH")

    # 6) Corrupted manifest TSV MUST fail closed!
    m_p = rdir / c0_exit_c.manifest_rel
    orig_m = m_p.read_bytes()
    m_p.write_bytes(b"bad\tmanifest\n")
    with pytest.raises(ValueError, match="Cache manifest SHA-256 mismatch"):
        eval_main(argv)
    m_p.write_bytes(orig_m)

    # 7) Broken chain continuity (prev post_exit != next pre) MUST fail closed!
    bad_rows = [dict(r) for r in rows]
    bad_rows[0]["post_exit_cuda_sha256"] = c0_post_c.tree_sha256
    bad_rows[0]["post_exit_cuda_entries"] = c0_post_c.entries
    bad_rows[0]["post_exit_cuda_manifest_rel"] = c0_post_c.manifest_rel
    chain_p.write_text(json.dumps(bad_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Broken cohort cache chain"):
        eval_main(argv)
