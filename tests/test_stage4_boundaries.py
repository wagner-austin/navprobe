"""CPU-only v4 boundary & counterexample tests (ZERO GPU): monitor fail-closed, authoritative bindings, raw preservation."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import pytest

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.eval_matrix import main as eval_main
from navprobe_stage4.guards import (
    limits_for_host,
    snapshot_cache_dir_leaves,
    validate_schedule_and_edges,
    verify_isolated_cell_caches,
)
from navprobe_stage4.orchestrator import run_cell_with_guards
from navprobe_stage4.preflight import extract_expected_stack_pins, verify_live_cell_record_and_artifacts
from navprobe_stage4.rollout_io import (
    RawRolloutBundle,
    build_partial_bundle,
    persist_and_finalize_rollout,
    save_t0_state_npz,
)
from navprobe_stage4.schema import (
    EMPTY_CACHE_TREE_SHA256,
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    CacheRoleId,
    GpuTelemetrySnapshot,
    PhysicalWitnessVerdict,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4FailureReceipt,
    Stage4PreflightReceipt,
    VariantId,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    KinematicWitnessArrays,
    LoadedFrozenInputs,
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)


def _zero_fields(scene: str, n_frames: int, nworld: int) -> dict[str, Float32Array]:
    fdims = SCENE_FIELD_DIMS["sharpa_wave" if scene == "sharpa_wave" else "unitree_g1_with_hands"]
    return {f: np.zeros((n_frames, nworld, fdims[f]), dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}


def _zero_eleven(scene: str, nworld: int) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("sharpa_wave" if scene == "sharpa_wave" else "unitree_g1_with_hands", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}


def _assert_pid_dead(pid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _make_sleep_with_pidfile_cmd(pid_file: pathlib.Path) -> list[str]:
    code = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(30)"
    )
    return [sys.executable, "-c", code]


def _wait_for_pid(pid_file: pathlib.Path) -> int:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if pid_file.is_file():
            txt = pid_file.read_text(encoding="utf-8").strip()
            if txt.isdigit():
                return int(txt)
        time.sleep(0.01)
    raise AssertionError(f"Child did not write pid file {pid_file}")


def test_20_monitor_unhealthy_exception_slow_deadline_and_no_leaked_child(tmp_path: pathlib.Path) -> None:
    """Monitor MUST fail closed on unhealthy telemetry, raised telemetry timeout/exception, or slow deadline overrun with zero surviving child."""
    sha = "a" * 64
    cell = Stage4CellSpec(
        execution_order=0, execution_phase="phase2_demure_observational",
        cell_id="OBS_DEMURE_S0__g1_n9_s0_100__ALL_W__r0", stack_id="OBS_DEMURE_S0", host="demure",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=600,
        cache_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
    )
    limits = limits_for_host("demure")

    # A) Unhealthy telemetry (telemetry_ok=False) -> terminates child immediately, writes Stage4VramStopReceipt, zero surviving PID
    pid_a = tmp_path / "pid_a.txt"
    unhealthy_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=None, mem_clock_mhz=None, temp_c=None, power_w=None, gpu_util_pct=None,
        mem_used_mib=None, mem_free_mib=None, mem_total_mib=None,
        telemetry_ok=False, error="nvidia_smi_exit_1",
    )

    def _tel_unhealthy(_u: str, _t: float) -> GpuTelemetrySnapshot:
        _wait_for_pid(pid_a)
        return unhealthy_tel

    out_a = tmp_path / "out_unhealthy"
    rc_a, t_a, v_a = run_cell_with_guards(
        cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
        expected_harness_manifest_sha256="b" * 64,
        scratch_root=tmp_path / "sc_a", assets_root=tmp_path, out_dir=out_a,
        cache_run_id="run_test20_a",
        host_deadline_monotonic=time.monotonic() + 30.0, poll_interval_s=0.05,
        telemetry_fn=_tel_unhealthy, cmd_override=_make_sleep_with_pidfile_cmd(pid_a),
    )
    assert rc_a != 0 and t_a is None and v_a is not None
    assert v_a.stop_reason == "telemetry_unhealthy"
    assert v_a.observed_mem_used_mib is None
    assert "nvidia_smi_exit_1" in v_a.telemetry_error
    assert (out_a / f"{cell.cell_id}_vram_stop_receipt.json").is_file()
    _assert_pid_dead(int(pid_a.read_text(encoding="utf-8").strip()))

    # B) Raised exception inside telemetry_fn (e.g., TimeoutExpired) -> fails closed, writes receipt, zero surviving PID!
    pid_b = tmp_path / "pid_b.txt"

    def _tel_raises(_u: str, t_s: float) -> GpuTelemetrySnapshot:
        _wait_for_pid(pid_b)
        raise subprocess.TimeoutExpired(cmd=["nvidia-smi"], timeout=t_s)

    out_b = tmp_path / "out_exc"
    rc_b, t_b, v_b = run_cell_with_guards(
        cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
        expected_harness_manifest_sha256="b" * 64,
        scratch_root=tmp_path / "sc_b", assets_root=tmp_path, out_dir=out_b,
        cache_run_id="run_test20_b",
        host_deadline_monotonic=time.monotonic() + 30.0, poll_interval_s=0.05,
        telemetry_fn=_tel_raises, cmd_override=_make_sleep_with_pidfile_cmd(pid_b),
    )
    assert rc_b != 0 and t_b is None and v_b is not None
    assert v_b.stop_reason == "telemetry_exception"
    assert "TimeoutExpired" in v_b.telemetry_error
    assert (out_b / f"{cell.cell_id}_vram_stop_receipt.json").is_file()
    _assert_pid_dead(int(pid_b.read_text(encoding="utf-8").strip()))

    # C) Slow synchronous telemetry crossing deadline -> bounded tel_timeout <= 5.0, terminates immediately after return, zero surviving PID!
    pid_c = tmp_path / "pid_c.txt"
    seen_timeouts: list[float] = []
    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=9000, temp_c=40, power_w=50.0, gpu_util_pct=5,
        mem_used_mib=1000.0, mem_free_mib=23000.0, mem_total_mib=24576.0, telemetry_ok=True,
    )

    def _tel_slow(_u: str, t_s: float) -> GpuTelemetrySnapshot:
        seen_timeouts.append(t_s)
        _wait_for_pid(pid_c)
        time.sleep(0.45)
        return ok_tel

    out_c = tmp_path / "out_slow"
    rc_c, t_c, v_c = run_cell_with_guards(
        cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
        expected_harness_manifest_sha256="b" * 64,
        scratch_root=tmp_path / "sc_c", assets_root=tmp_path, out_dir=out_c,
        cache_run_id="run_test20_c",
        host_deadline_monotonic=time.monotonic() + 0.35, poll_interval_s=0.05,
        telemetry_fn=_tel_slow, cmd_override=_make_sleep_with_pidfile_cmd(pid_c),
    )
    assert rc_c != 0 and t_c is not None and v_c is None
    assert t_c.timeout_reason == "host_wall_cap"
    assert seen_timeouts and all(0.2 <= x <= 5.0 for x in seen_timeouts)
    assert (out_c / f"{cell.cell_id}_timeout_receipt.json").is_file()
    _assert_pid_dead(int(pid_c.read_text(encoding="utf-8").strip()))


def test_21_verifier_rejects_authoritative_pins_none_health_raw_finite_t0_and_nacon(tmp_path: pathlib.Path) -> None:
    """Authoritative contract/manifest/stack-pin checks, NONE_W health, raw finiteness, qpos0/frame-0, and nacon==diff(offsets) MUST fail closed."""
    dims = SCENE_DIMS["unitree_g1_with_hands"]
    steps, nworld = 100, 9
    assets = tmp_path / "assets"
    (assets / "frozen_inputs").mkdir(parents=True)
    bundle_p = assets / "frozen_inputs/g1.npz"
    qpos0 = np.full((nworld, dims["nq"]), 0.25, dtype=np.dtype("<f4"))
    qvel0 = np.full((nworld, dims["nv"]), 0.125, dtype=np.dtype("<f4"))
    ctrl_seq = np.full((steps, nworld, dims["nu"]), 0.05, dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bundle_p), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bundle_sha = hashlib.sha256(bundle_p.read_bytes()).hexdigest()
    expected_inputs = LoadedFrozenInputs(
        qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq,
        logical_env_ids=tuple(range(nworld)), bundle_sha256=bundle_sha,
    )

    def _cell(order: int, phase: str, cid: str, sid: str, variant: VariantId, rep: str, cohort: str, role: CacheRoleId) -> Stage4CellSpec:
        return Stage4CellSpec.model_validate_json(json.dumps({
            "execution_order": order, "execution_phase": phase,
            "cell_id": cid, "stack_id": sid, "host": "diphtheria",
            "scene_key": "g1_n9_s0_100", "scene": "unitree_g1_with_hands", "window": "s0_100",
            "nworld": nworld, "steps": steps, "nconmax": 128, "njmax": 512, "variant": variant, "repeat": rep,
            "witness_scope": "floor_com_and_contact", "input_bundle_rel": "frozen_inputs/g1.npz",
            "input_bundle_sha256": bundle_sha, "watchdog_timeout_s": 600,
            "cache_cohort_id": cohort, "cache_role": role,
        }))

    c_all0 = _cell(0, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r0", "S0_BASE", "ALL_W", "r0", "S0_BASE", "cohort_first_empty")
    c_all1 = _cell(1, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r1", "S0_BASE", "ALL_W", "r1", "S0_BASE", "cohort_reuse")
    c_none = _cell(2, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__NONE_W__r0", "S0_BASE", "NONE_W", "r0", "S0_BASE", "cohort_reuse")
    c_p1b = _cell(3, "phase1b_diphtheria_interventions", "S2_WARP119__g1_n9_s0_100__ALL_W__r0", "S2_WARP119", "ALL_W", "r0", "S2_WARP119", "cohort_first_empty")
    c_p1c = _cell(4, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", "S0_BASE", "ALL_W", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")
    edge = Stage4EdgeSpec(
        edge_id="within_rep__S0_BASE__g1_n9_s0_100__ALL_W__r0_vs_r1",
        stratum="within_stack_repeatability", cell_a=c_all0.cell_id, cell_b=c_all1.cell_id,
        expect_exact_match=True, triggers_stop_on_diff=True,
    )
    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]

    def _sdef(sid: str, wver: str) -> dict[str, object]:
        return {
            "stack_id": sid, "host": "diphtheria", "gpu_uuid": "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            "gpu_arch": "sm_86", "driver_version": "615.78.08", "python_version": "3.12.15",
            "warp_version": wver, "mujoco_warp_version": "4.1.0",
            "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
            "warp_pins": {
                "warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090,
            },
        }

    contract_raw: dict[str, object] = {
        "common_transitive_wheels_19": common_19,
        "stacks": [_sdef("S0_BASE", "1.20.0+cu12"), _sdef("S2_WARP119", "1.19.0+cu12")],
        "planned_cells": [c.model_dump() for c in (c_all0, c_all1, c_none, c_p1b, c_p1c)],
        "planned_edges": [edge.model_dump()],
    }
    contract_p = tmp_path / "contract.json"
    contract_p.write_text(json.dumps(contract_raw), encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()
    m_sha = "d" * 64
    pins = extract_expected_stack_pins(contract_raw, "S0_BASE")
    run_dir = tmp_path / "runs" / "diphtheria"
    run_dir.mkdir(parents=True)

    def _emit_packet(
        cell: Stage4CellSpec,
        *,
        pre_tree_sha: str = "e" * 64,
        pre_warp_so: str = "f" * 64,
        rt_driver: str = "615.78.08",
        phys_passed: bool = True,
        inject_nan_in_trace: bool = False,
        tamper_t0_qpos: bool = False,
        tamper_frame0_qpos: bool = False,
        tamper_nacon: bool = False,
        tamper_nefc_oob: bool = False,
    ) -> Stage4CellRecord:
        st_11 = _zero_eleven("unitree_g1_with_hands", nworld)
        st_11["qpos"] = qpos0.copy()
        st_11["qvel"] = qvel0.copy()
        if tamper_t0_qpos:
            st_11["qpos"][0, 0] = np.float32(9.0)
        t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="unitree_g1_with_hands", nworld=nworld)

        tr_fields = _zero_fields("unitree_g1_with_hands", steps + 1, nworld)
        tr_fields["qpos"][0] = st_11["qpos"].copy()
        tr_fields["qvel"][0] = st_11["qvel"].copy()
        if tamper_frame0_qpos:
            tr_fields["qpos"][0, 0, 0] = np.float32(-7.0)
        if inject_nan_in_trace:
            tr_fields["qpos"][1, 0, 0] = np.float32("nan")

        nefc = np.zeros((steps, nworld), dtype=np.dtype("<i4"))
        if tamper_nefc_oob:
            nefc[0, 0] = 9999
        nacon = np.zeros((steps,), dtype=np.dtype("<i4"))
        if tamper_nacon:
            nacon[0] = 3

        tr_p = run_dir / f"{cell.cell_id}_trace.npz"
        np.savez(
            str(tr_p),
            qpos=tr_fields["qpos"], qvel=tr_fields["qvel"], qacc=tr_fields["qacc"],
            qfrc_smooth=tr_fields["qfrc_smooth"], qfrc_constraint=tr_fields["qfrc_constraint"],
            qacc_warmstart=tr_fields["qacc_warmstart"], sensordata=tr_fields["sensordata"],
            logical_env_ids=lids, applied_ctrl_seq=ctrl_seq,
            mj_overflow_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            warp_error_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            nefc_per_step=nefc, nacon_per_step=nacon,
            contact_offsets=np.zeros((steps + 1,), dtype=np.dtype("<i4")),
            contact_worldid_flat=np.zeros((0,), dtype=np.dtype("<i4")),
            contact_geom_flat=np.zeros((0, 2), dtype=np.dtype("<i4")),
            body_com_z_kin=np.ones((steps + 1, nworld, dims["nbody"] - 1), dtype=np.dtype("<f8")),
            min_moving_coll_geom_z_tw=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
        )
        t0_p = run_dir / f"{cell.cell_id}_t0_state.npz"
        save_t0_state_npz(t0_p, st_11, st_11)

        wver = "1.20.0+cu12" if cell.stack_id == "S0_BASE" else "1.19.0+cu12"
        pre_rec = Stage4PreflightReceipt(
            cell_id=cell.cell_id, stack_id=cell.stack_id, host="diphtheria", contract_sha256=c_sha,
            harness_source_manifest_sha256=m_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
            python_version="3.12.15", python_executable="/venv/bin/python", installed_tree_sha256=pre_tree_sha,
            installed_distribution_count=21, warp_so_sha256=pre_warp_so, warp_clang_so_sha256="1" * 64,
            overlay_so_sha256=None, verified_utc_iso="2026-12-13T00:00:00Z",
        )
        pre_p = run_dir / f"{cell.cell_id}_preflight_receipt.json"
        pre_p.write_text(pre_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tel = GpuTelemetrySnapshot(
            captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=pins.gpu_uuid,
            sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
            mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
        )
        vg = VramGuardVerdict(
            passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
            total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
            wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
        )
        rec = Stage4CellRecord(
            cell_id=cell.cell_id, execution_order=cell.execution_order, execution_phase=cell.execution_phase,
            stack_id=cell.stack_id, host=cell.host, scene_key=cell.scene_key, scene=cell.scene,
            window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant, repeat=cell.repeat,
            process_uuid="u", pid=123, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            elapsed_wall_s=1.0, compile_and_capture_wall_s=0.5, rollout_wall_s=0.5,
            input_bundle_sha256=bundle_sha, scene_closure_sha256=PINNED_SCENE_CLOSURE_SHA256,
            contract_sha256=c_sha, harness_source_manifest_sha256=m_sha,
            preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=hashlib.sha256(pre_p.read_bytes()).hexdigest(),
            cache_run_id="run_diphtheria_test21", cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
            xdg_cache_home=f"/scratch/caches/run_diphtheria_test21/{cell.host}/{cell.cache_cohort_id}/xdg",
            cuda_cache_path=f"/scratch/caches/run_diphtheria_test21/{cell.host}/{cell.cache_cohort_id}/cuda",
            xdg_cache_init_entries=0, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_entries=1, cuda_cache_post_entries=1,
            xdg_cache_post_sha256="3" * 64, cuda_cache_post_sha256="4" * 64,
            trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
            t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
            t0_restore_matched=True, final_seven_field_sha256=compute_final_seven_field_sha256(tr_fields),
            step_cursor=steps, mj_overflow_union=0, warp_error_union=0, all_finite=True,
            runtime_provenance=RuntimeProvenanceRecord(
                python_executable="/venv/bin/python", python_version="3.12.15", hostname="diphtheria",
                gpu_uuid=pins.gpu_uuid, gpu_name="RTX A2000", gpu_arch="sm_86", driver_version=rt_driver,
                warp_version=wver, warp_cuda_toolkit_version=12090, warp_nvrtc_version="12.9",
                warp_config_mode="release", warp_config_enable_backward=False, warp_config_verify_cuda=False,
                mujoco_version="4.1.0", mujoco_warp_version="4.1.0", numpy_version="2.5.5",
                loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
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

    for c in (c_all0, c_all1, c_none, c_p1b, c_p1c):
        _emit_packet(c)
    out_v = tmp_path / "verdicts.json"
    assert eval_main([
        "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
        "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--out", str(out_v),
    ]) == 0

    # Wrong authoritative contract SHA or harness manifest SHA -> fail closed!
    with pytest.raises(ValueError, match="Authoritative contract SHA-256 mismatch"):
        eval_main([
            "--contract", str(contract_p), "--expected-contract-sha256", "0" * 64,
            "--expected-harness-manifest-sha256", m_sha,
            "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--out", str(out_v),
        ])
    with pytest.raises(ValueError, match="harness_source_manifest_sha256 mismatch"):
        eval_main([
            "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
            "--expected-harness-manifest-sha256", "9" * 64,
            "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--out", str(out_v),
        ])

    # Every single direct verifier counterexample MUST raise ValueError/RuntimeError!
    cases: list[tuple[Stage4CellSpec, dict[str, object], type[Exception], str]] = [
        (c_all0, {"pre_tree_sha": "0" * 64}, ValueError, "installed_tree_sha256"),
        (c_all0, {"pre_warp_so": "0" * 64}, ValueError, "warp .so SHA mismatch"),
        (c_all0, {"rt_driver": "999.00.00"}, RuntimeError, "Live driver"),
        (c_none, {"phys_passed": False}, ValueError, "failed execution health gate"),
        (c_all0, {"inject_nan_in_trace": True}, ValueError, "Non-finite values"),
        (c_all0, {"tamper_t0_qpos": True}, ValueError, "t0 post_qpos raw bits mismatch"),
        (c_all0, {"tamper_frame0_qpos": True}, ValueError, "Trace frame 0 qpos raw bits mismatch"),
        (c_all0, {"tamper_nacon": True}, ValueError, "nacon_per_step disagrees"),
        (c_all0, {"tamper_nefc_oob": True}, ValueError, "nefc_per_step out of"),
    ]
    for target_cell, kwargs, exc_cls, pattern in cases:
        rec = _emit_packet(
            target_cell,
            pre_tree_sha=str(kwargs.get("pre_tree_sha", "e" * 64)),
            pre_warp_so=str(kwargs.get("pre_warp_so", "f" * 64)),
            rt_driver=str(kwargs.get("rt_driver", "615.78.08")),
            phys_passed=bool(kwargs.get("phys_passed", True)),
            inject_nan_in_trace=bool(kwargs.get("inject_nan_in_trace", False)),
            tamper_t0_qpos=bool(kwargs.get("tamper_t0_qpos", False)),
            tamper_frame0_qpos=bool(kwargs.get("tamper_frame0_qpos", False)),
            tamper_nacon=bool(kwargs.get("tamper_nacon", False)),
            tamper_nefc_oob=bool(kwargs.get("tamper_nefc_oob", False)),
        )
        with pytest.raises(exc_cls, match=pattern):
            verify_live_cell_record_and_artifacts(
                cell=target_cell, pins=pins, expected_contract_sha256=c_sha, expected_harness_manifest_sha256=m_sha,
                record=rec, cell_dir=run_dir, expected_inputs=expected_inputs,
            )


def test_22_delivered_raw_preservation_boundary_without_gpu(tmp_path: pathlib.Path) -> None:
    """Exercise worker's exact persist_and_finalize_rollout boundary on CPU: post-telemetry crash, mid-rollout crash, and witness crash."""
    dims = SCENE_DIMS["sharpa_wave"]
    steps, nworld = 600, 1
    cell = Stage4CellSpec(
        execution_order=0, execution_phase="phase1a_diphtheria_baseline",
        cell_id="S0_BASE__sharpa_n1_s0_600__ALL_W__r0", stack_id="S0_BASE", host="diphtheria",
        scene_key="sharpa_n1_s0_600", scene="sharpa_wave", window="s0_600",
        nworld=nworld, steps=steps, nconmax=64, njmax=256, variant="ALL_W", repeat="r0",
        witness_scope="full_grasp_lift_and_taxels", input_bundle_rel="frozen_inputs/s.npz",
        input_bundle_sha256="a" * 64, watchdog_timeout_s=480,
        cache_cohort_id="S0_BASE", cache_role="cohort_first_empty",
    )
    st_11 = _zero_eleven("sharpa_wave", nworld)

    def _make_bundle(n_steps: int) -> RawRolloutBundle:
        tr = _zero_fields("sharpa_wave", n_steps + 1, nworld)
        tr["qpos"][n_steps, 0, 0] = np.float32(1.75)
        return RawRolloutBundle(
            trace_np=tr,
            logical_env_ids=np.array([0], dtype=np.dtype("<i4")),
            applied_ctrl_seq=np.ones((n_steps, nworld, dims["nu"]), dtype=np.dtype("<f4")),
            mj_overflow_per_step=np.zeros((n_steps,), dtype=np.dtype("<i4")),
            warp_error_per_step=np.zeros((n_steps,), dtype=np.dtype("<i4")),
            nefc_per_step=np.zeros((n_steps, nworld), dtype=np.dtype("<i4")),
            nacon_per_step=np.zeros((n_steps,), dtype=np.dtype("<i4")),
            contact_offsets=np.zeros((n_steps + 1,), dtype=np.dtype("<i4")),
            contact_worldid_flat=np.zeros((0,), dtype=np.dtype("<i4")),
            contact_geom_flat=np.zeros((0, 2), dtype=np.dtype("<i4")),
        )

    # A) Post-rollout telemetry exception MUST preserve completed raw_rollout.npz and emit typed receipt!
    out_a = tmp_path / "post_tel_fail"
    t0_a = out_a / f"{cell.cell_id}_t0_state.npz"
    save_t0_state_npz(t0_a, st_11, st_11)
    full_b = _make_bundle(steps)
    with pytest.raises(RuntimeError, match="post_tel_wedged"):
        persist_and_finalize_rollout(
            cell=cell, out_dir=out_a, t0_rel_saved=t0_a.name,
            rollout_fn=lambda: (full_b, steps),
            partial_builder_fn=lambda: (None, 0),
            post_telemetry_fn=lambda: (_ for _ in ()).throw(RuntimeError("post_tel_wedged")),
            cpu_witness_fn=lambda _b: KinematicWitnessArrays(
                body_com_z_kin=np.zeros((steps + 1, 1, dims["nbody"] - 1), dtype=np.dtype("<f8")),
                min_moving_coll_geom_z_tw=np.zeros((steps + 1, 1), dtype=np.dtype("<f8")),
                mug_bottom_z_kin=np.zeros((steps + 1, 1), dtype=np.dtype("<f8")),
            ),
        )
    rec_a = Stage4FailureReceipt.model_validate_json((out_a / f"{cell.cell_id}_failure_receipt.json").read_text(encoding="utf-8"))
    assert rec_a.failed_phase == "post_telemetry"
    assert rec_a.completed_steps == steps
    assert rec_a.raw_rollout_npz_rel == f"{cell.cell_id}_raw_rollout.npz"
    assert rec_a.t0_state_npz_rel == t0_a.name
    raw_a = out_a / rec_a.raw_rollout_npz_rel
    assert raw_a.is_file()
    with np.load(str(raw_a), allow_pickle=False) as za:
        assert za["qpos"].shape == (steps + 1, 1, dims["nq"])
        assert float(za["qpos"][steps, 0, 0]) == 1.75

    # B) Mid-rollout exception after 3 steps MUST preserve partial_rollout.npz with exact 3-step prefix!
    out_b = tmp_path / "mid_rollout_fail"
    t0_b = out_b / f"{cell.cell_id}_t0_state.npz"
    save_t0_state_npz(t0_b, st_11, st_11)
    fdims = SCENE_FIELD_DIMS["sharpa_wave"]
    trace_lists: dict[str, list[Float32Array]] = {
        f: [np.zeros((1, fdims[f]), dtype=np.dtype("<f4"))] for f in TRACKED_SEVEN_FIELDS
    }
    applied_ctrls: list[Float32Array] = []
    contact_offsets: list[int] = [0]
    contact_wids: list[Int32Array] = []
    contact_geoms: list[Int32Array] = []
    mj_h = np.zeros((steps,), dtype=np.dtype("<i4"))
    wp_h = np.zeros((steps,), dtype=np.dtype("<i4"))
    nefc_h = np.zeros((steps, 1), dtype=np.dtype("<i4"))
    nacon_h = np.zeros((steps,), dtype=np.dtype("<i4"))
    lids_a = np.array([0], dtype=np.dtype("<i4"))
    done_steps = 0

    def _crashing_rollout() -> tuple[RawRolloutBundle, int]:
        nonlocal done_steps
        for k in range(steps):
            if k == 3:
                raise RuntimeError("cuda_launch_failed_step3")
            for f in TRACKED_SEVEN_FIELDS:
                frame = np.full((1, fdims[f]), float(k + 1), dtype=np.dtype("<f4"))
                trace_lists[f].append(frame)
            applied_ctrls.append(np.full((1, dims["nu"]), 0.5, dtype=np.dtype("<f4")))
            contact_offsets.append(0)
            contact_wids.append(np.zeros((0,), dtype=np.dtype("<i4")))
            contact_geoms.append(np.zeros((0, 2), dtype=np.dtype("<i4")))
            done_steps = k + 1
        return full_b, steps

    def _partial_b() -> tuple[RawRolloutBundle | None, int]:
        return (
            build_partial_bundle(
                completed_steps=done_steps, trace_lists=trace_lists, applied_ctrls=applied_ctrls,
                mj_host=mj_h, wp_host=wp_h, nefc_per_step=nefc_h, nacon_per_step=nacon_h,
                contact_offsets=contact_offsets, contact_wids=contact_wids, contact_geoms=contact_geoms,
                lids_arr=lids_a,
            ),
            done_steps,
        )

    with pytest.raises(RuntimeError, match="cuda_launch_failed_step3"):
        persist_and_finalize_rollout(
            cell=cell, out_dir=out_b, t0_rel_saved=t0_b.name,
            rollout_fn=_crashing_rollout, partial_builder_fn=_partial_b,
            post_telemetry_fn=lambda: None,
            cpu_witness_fn=lambda _b: KinematicWitnessArrays(
                body_com_z_kin=np.zeros((steps + 1, 1, dims["nbody"] - 1), dtype=np.dtype("<f8")),
                min_moving_coll_geom_z_tw=np.zeros((steps + 1, 1), dtype=np.dtype("<f8")),
                mug_bottom_z_kin=np.zeros((steps + 1, 1), dtype=np.dtype("<f8")),
            ),
        )
    rec_b = Stage4FailureReceipt.model_validate_json((out_b / f"{cell.cell_id}_failure_receipt.json").read_text(encoding="utf-8"))
    assert rec_b.failed_phase == "rollout"
    assert rec_b.completed_steps == 3
    assert rec_b.raw_rollout_npz_rel == f"{cell.cell_id}_partial_rollout.npz"
    part_b = out_b / rec_b.raw_rollout_npz_rel
    assert part_b.is_file()
    with np.load(str(part_b), allow_pickle=False) as zb:
        assert zb["qpos"].shape == (4, 1, dims["nq"])
        assert zb["applied_ctrl_seq"].shape == (3, 1, dims["nu"])
        assert zb["contact_offsets"].shape == (4,)
        assert float(zb["qpos"][3, 0, 0]) == 3.0

    # C) CPU witness exception MUST preserve completed raw_rollout.npz and emit failed_phase="cpu_witness"!
    out_c = tmp_path / "cpu_witness_fail"
    t0_c = out_c / f"{cell.cell_id}_t0_state.npz"
    save_t0_state_npz(t0_c, st_11, st_11)
    with pytest.raises(RuntimeError, match="mj_kinematics_crash"):
        persist_and_finalize_rollout(
            cell=cell, out_dir=out_c, t0_rel_saved=t0_c.name,
            rollout_fn=lambda: (full_b, steps),
            partial_builder_fn=lambda: (None, 0),
            post_telemetry_fn=lambda: None,
            cpu_witness_fn=lambda _b: (_ for _ in ()).throw(RuntimeError("mj_kinematics_crash")),
        )
    rec_c = Stage4FailureReceipt.model_validate_json((out_c / f"{cell.cell_id}_failure_receipt.json").read_text(encoding="utf-8"))
    assert rec_c.failed_phase == "cpu_witness"
    assert rec_c.completed_steps == steps
    assert rec_c.raw_rollout_npz_rel == f"{cell.cell_id}_raw_rollout.npz"
    assert (out_c / rec_c.raw_rollout_npz_rel).is_file()


def test_23_real_venv_preflight_passes_cpu_only_all_diphtheria_stacks() -> None:
    """Exercise verify_expected_stack_preflight directly inside all 5 staged diphtheria venvs under CUDA_VISIBLE_DEVICES='' (ZERO GPU)."""
    scratch = pathlib.Path("/home/corvis/scratch/navprobe-stage4")
    cpath = scratch / "assets" / "stage4_contract_v5.json"
    mpath = scratch / "assets" / "harness_source_SHA256SUMS.txt"
    hroot = scratch / "src_navprobe_stage4"
    if not (cpath.is_file() and mpath.is_file() and (scratch / "venvs/S0_BASE/bin/python").is_file()):
        pytest.skip("Staged diphtheria venvs/v5 assets not present on this host")

    c_sha = hashlib.sha256(cpath.read_bytes()).hexdigest()
    m_sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    probe = (
        "import json, pathlib, sys; "
        "from navprobe_stage4.preflight import extract_expected_stack_pins, verify_expected_stack_preflight; "
        "sid = sys.argv[1]; cpath = pathlib.Path(sys.argv[2]); csha = sys.argv[3]; "
        "hroot = pathlib.Path(sys.argv[4]); mpath = pathlib.Path(sys.argv[5]); msha = sys.argv[6]; "
        "assets = pathlib.Path(sys.argv[7]); "
        "raw = json.loads(cpath.read_text(encoding='utf-8')); "
        "pins = extract_expected_stack_pins(raw, sid); "
        "rec = verify_expected_stack_preflight("
        "cell_id=f'{sid}__preflight_probe', pins=pins, assets_root=assets, "
        "contract_path=cpath, expected_contract_sha256=csha, "
        "harness_root=hroot, harness_manifest_path=mpath, expected_harness_manifest_sha256=msha); "
        "assert 'warp' not in sys.modules and 'mujoco_warp' not in sys.modules; "
        "print('PREFLIGHT_OK', rec.stack_id, rec.installed_distribution_count, rec.installed_tree_sha256[:12])"
    )
    for sid in ("S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201", "S4_MJW401"):
        py = scratch / "venvs" / sid / "bin" / "python"
        res = subprocess.run(
            [str(py), "-c", probe, sid, str(cpath), c_sha, str(hroot), str(mpath), m_sha, str(scratch / "assets")],
            env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(hroot / "src"), "PATH": "/usr/bin:/bin"},
            capture_output=True, text=True, timeout=30, check=True,
        )
        assert f"PREFLIGHT_OK {sid} 21 " in res.stdout, f"{sid}: unexpected stdout={res.stdout!r} stderr={res.stderr!r}"


def test_24_option_a_cache_cohort_isolation_and_hash_chain_fail_closed(tmp_path: pathlib.Path) -> None:
    """Option A invariants: zero cross-stack/phase1a-phase1c reuse, strict role order, real subprocess cache reuse, and broken chain rejection."""
    sha = "a" * 64

    def _mk(order: int, phase: str, cid: str, sid: str, rep: str, cohort: str, role: CacheRoleId) -> Stage4CellSpec:
        return Stage4CellSpec.model_validate_json(json.dumps({
            "execution_order": order, "execution_phase": phase, "cell_id": cid, "stack_id": sid, "host": "diphtheria",
            "scene_key": "g1_n9_s0_100", "scene": "unitree_g1_with_hands", "window": "s0_100",
            "nworld": 9, "steps": 100, "nconmax": 128, "njmax": 512, "variant": "ALL_W", "repeat": rep,
            "witness_scope": "floor_com_and_contact", "input_bundle_rel": "frozen_inputs/g1.npz",
            "input_bundle_sha256": sha, "watchdog_timeout_s": 600, "cache_cohort_id": cohort, "cache_role": role,
        }))

    c0 = _mk(0, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r0", "S0_BASE", "r0", "S0_BASE", "cohort_first_empty")
    c1 = _mk(1, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r1", "S0_BASE", "r1", "S0_BASE", "cohort_reuse")
    c2 = _mk(2, "phase1b_diphtheria_interventions", "S2_WARP119__g1_n9_s0_100__ALL_W__r0", "S2_WARP119", "r0", "S2_WARP119", "cohort_first_empty")
    c3 = _mk(3, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", "S0_BASE", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")
    validate_schedule_and_edges([c0, c1, c2, c3], [])

    # 1) Cross-stack cache sharing MUST be rejected!
    with pytest.raises(ValueError, match="Cross-stack/host/phase cache cohort reuse forbidden"):
        validate_schedule_and_edges([c0, c1, c2.model_copy(update={"cache_cohort_id": "S0_BASE", "cache_role": "cohort_reuse"}), c3], [])

    # 2) phase1c r2_drift sharing phase1a S0_BASE cohort MUST be rejected!
    with pytest.raises(ValueError, match="Cross-stack/host/phase cache cohort reuse forbidden"):
        validate_schedule_and_edges([c0, c1, c2, c3.model_copy(update={"cache_cohort_id": "S0_BASE", "cache_role": "cohort_reuse"})], [])

    # 3) Wrong cache_role (reuse on first cell or first_empty on second cell) MUST be rejected!
    with pytest.raises(ValueError, match="Cache role mismatch"):
        validate_schedule_and_edges([c0.model_copy(update={"cache_role": "cohort_reuse"}), c1, c2, c3], [])
    with pytest.raises(ValueError, match="Cache role mismatch"):
        validate_schedule_and_edges([c0, c1.model_copy(update={"cache_role": "cohort_first_empty"}), c2, c3], [])

    # 4) Wrong cohort/host path rejected by verify_isolated_cell_caches!
    xdg_bad = tmp_path / "caches" / "runX" / "diphtheria" / "S2_WARP119" / "xdg"
    cuda_bad = tmp_path / "caches" / "runX" / "diphtheria" / "S2_WARP119" / "cuda"
    xdg_bad.mkdir(parents=True)
    cuda_bad.mkdir(parents=True)
    with pytest.raises(ValueError, match="Cache cohort mismatch"):
        verify_isolated_cell_caches(
            {"XDG_CACHE_HOME": str(xdg_bad), "CUDA_CACHE_PATH": str(cuda_bad)},
            scratch_root=tmp_path, expected_host="diphtheria", expected_cohort_id="S0_BASE", cache_role="cohort_first_empty",
        )

    # 5) Real two-process run_cell_with_guards: cohort_first_empty creates & populates, cohort_reuse sees exact file (not wiped); missing reuse dir fails closed!
    limits = limits_for_host("diphtheria")
    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
        mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
    )
    sc = tmp_path / "scratch_opt_a"
    out = tmp_path / "out_opt_a"
    with pytest.raises(RuntimeError, match="Missing prior cohort cache dir"):
        run_cell_with_guards(
            cell=c1, limits=limits, venv_python=pathlib.Path(sys.executable),
            contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
            harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt", expected_harness_manifest_sha256="b" * 64,
            scratch_root=sc, assets_root=tmp_path, out_dir=out, cache_run_id="run_opt_a",
            host_deadline_monotonic=time.monotonic() + 30.0, telemetry_fn=lambda _u, _t: ok_tel,
            cmd_override=[sys.executable, "-c", "pass"],
        )
    rc0, _, _ = run_cell_with_guards(
        cell=c0, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt", expected_harness_manifest_sha256="b" * 64,
        scratch_root=sc, assets_root=tmp_path, out_dir=out, cache_run_id="run_opt_a",
        host_deadline_monotonic=time.monotonic() + 30.0, telemetry_fn=lambda _u, _t: ok_tel,
        cmd_override=[sys.executable, "-c", "import os, pathlib; (pathlib.Path(os.environ['XDG_CACHE_HOME']) / 'k.cubin').write_bytes(b'cubin0')"],
    )
    assert rc0 == 0
    cnt_after_0, sha_after_0 = snapshot_cache_dir_leaves(sc / "caches" / "run_opt_a" / "diphtheria" / "S0_BASE" / "xdg")
    assert cnt_after_0 == 1 and sha_after_0 != EMPTY_CACHE_TREE_SHA256
    rc1, _, _ = run_cell_with_guards(
        cell=c1, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt", expected_harness_manifest_sha256="b" * 64,
        scratch_root=sc, assets_root=tmp_path, out_dir=out, cache_run_id="run_opt_a",
        host_deadline_monotonic=time.monotonic() + 30.0, telemetry_fn=lambda _u, _t: ok_tel,
        cmd_override=[sys.executable, "-c", "import os, pathlib; assert (pathlib.Path(os.environ['XDG_CACHE_HOME']) / 'k.cubin').read_bytes() == b'cubin0'"],
    )
    assert rc1 == 0

    # 6) eval_matrix rejects broken host_cache_chain_<host>.json (prev_post != curr_pre) and mixed cache_run_id!
    dims = SCENE_DIMS["unitree_g1_with_hands"]
    steps, nworld = 100, 9
    assets = tmp_path / "assets_chain"
    (assets / "frozen_inputs").mkdir(parents=True)
    bp = assets / "frozen_inputs/g1.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bp), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bsha = hashlib.sha256(bp.read_bytes()).hexdigest()
    c0b = c0.model_copy(update={"input_bundle_sha256": bsha})
    c1b = c1.model_copy(update={"input_bundle_sha256": bsha})
    c2b = c2.model_copy(update={"input_bundle_sha256": bsha})
    c3b = c3.model_copy(update={"input_bundle_sha256": bsha})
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

    cp = tmp_path / "contract_chain.json"
    cp.write_text(json.dumps({
        "common_transitive_wheels_19": common_19,
        "stacks": [_sdef("S0_BASE", "1.20.0+cu12"), _sdef("S2_WARP119", "1.19.0+cu12")],
        "planned_cells": [x.model_dump() for x in (c0b, c1b, c2b, c3b)],
        "planned_edges": [],
    }), encoding="utf-8")
    c_sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    m_sha = "d" * 64
    rdir = tmp_path / "runs_chain" / "diphtheria"
    rdir.mkdir(parents=True)
    st_11 = _zero_eleven("unitree_g1_with_hands", nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="unitree_g1_with_hands", nworld=nworld)
    tr_fields = _zero_fields("unitree_g1_with_hands", steps + 1, nworld)
    f7 = compute_final_seven_field_sha256(tr_fields)
    vg = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
        total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
        wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
    )

    def _emit_chain_cell(c: Stage4CellSpec, rid: str, pre_x: str, post_x: str) -> None:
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
            xdg_cache_init_entries=0 if pre_x == EMPTY_CACHE_TREE_SHA256 else 1, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=pre_x, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_entries=1, cuda_cache_post_entries=0,
            xdg_cache_post_sha256=post_x, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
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

    _emit_chain_cell(c0b, "run_ok", EMPTY_CACHE_TREE_SHA256, "7" * 64)
    _emit_chain_cell(c1b, "run_ok", "7" * 64, "7" * 64)
    _emit_chain_cell(c2b, "run_ok", EMPTY_CACHE_TREE_SHA256, "8" * 64)
    _emit_chain_cell(c3b, "run_ok", EMPTY_CACHE_TREE_SHA256, "9" * 64)
    chain_rows = [
        {"cell_id": c0b.cell_id, "cache_run_id": "run_ok", "cache_cohort_id": "S0_BASE", "pre_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_sha256": "7" * 64, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256},
        {"cell_id": c1b.cell_id, "cache_run_id": "run_ok", "cache_cohort_id": "S0_BASE", "pre_xdg_sha256": "7" * 64, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_sha256": "7" * 64, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256},
        {"cell_id": c2b.cell_id, "cache_run_id": "run_ok", "cache_cohort_id": "S2_WARP119", "pre_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_sha256": "8" * 64, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256},
        {"cell_id": c3b.cell_id, "cache_run_id": "run_ok", "cache_cohort_id": "S0_BASE_r2_drift", "pre_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_sha256": "9" * 64, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256},
    ]
    (rdir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain_rows), encoding="utf-8")
    argv = [
        "--contract", str(cp), "--expected-contract-sha256", c_sha, "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs_chain"), "--assets-root", str(assets), "--out", str(tmp_path / "v.json"),
    ]
    assert eval_main(argv) == 0

    # Tampered cohort chain (prev_post != curr_pre) MUST fail closed!
    bad_rows = [dict(r) for r in chain_rows]
    bad_rows[0]["post_exit_xdg_sha256"] = "a" * 64
    (rdir / "host_cache_chain_diphtheria.json").write_text(json.dumps(bad_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Broken cohort cache chain"):
        eval_main(argv)

    # Mixed cache_run_id on the same host MUST fail closed!
    (rdir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain_rows), encoding="utf-8")
    _emit_chain_cell(c1b, "run_stale_prior", "7" * 64, "7" * 64)
    with pytest.raises(ValueError, match="Mixed cache_run_id"):
        eval_main(argv)


