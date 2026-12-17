"""CPU-only tests for Contract v5.2.2: worker LD_LIBRARY_PATH construction, immutable Run 4 import, tamper rejections, and real Run 3+Run 4 archive eval."""

from __future__ import annotations

import json
import pathlib
import sys
import time

import pytest
from navprobe_stage4.continuation import (
    evaluate_v5_2_continuation_matrix,
    run_host_continuation_segment,
)
from navprobe_stage4.continuation_run3 import (
    KNOWN_S4_FAILED_STOP_EDGE_ID,
    verify_immutable_run3_archive,
    verify_immutable_run4_phase1c_archive,
)
from navprobe_stage4.continuation_run5 import verify_immutable_run5_demure_archive
from navprobe_stage4.guards import limits_for_host, parse_nvidia_smi_csv
from navprobe_stage4.orchestrator import (
    DEFAULT_OPENGL_DRIVER_LIB_DIR,
    build_worker_subprocess_env,
    run_cell_with_guards,
)
from navprobe_stage4.schema import (
    GpuTelemetrySnapshot,
    Stage4CellSpec,
    Stage4EdgeSpec,
)
from navprobe_stage4.witness import verify_and_load_frozen_input_bundle
from test_stage4_continuation import _build_fixture, _sha256_file, _write_sha256sums


def test_29_worker_ld_library_path_helper_and_subprocess_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify worker-local LD_LIBRARY_PATH helper (missing/present/duplicate/order) and actual run_cell_with_guards subprocess env (ZERO GPU)."""
    xdg = tmp_path / "xdg"
    cuda = tmp_path / "cuda"
    src = tmp_path / "harness/src"
    fake_drv = tmp_path / "opengl_driver_lib"
    fake_drv.mkdir()

    # 1. libcuda.so.1 absent -> LD_LIBRARY_PATH untouched (unset stays unset; preset stays preset)
    env_unset = build_worker_subprocess_env(
        base_env={"PATH": "/usr/bin", "PYTHONPATH": "/evil/path"},
        xdg_dir=xdg, cuda_dir=cuda, gpu_uuid="GPU-x", harness_src_dir=src, opengl_driver_lib_dir=fake_drv,
    )
    assert "LD_LIBRARY_PATH" not in env_unset
    assert env_unset["PYTHONPATH"] == str(src)

    env_preset_absent = build_worker_subprocess_env(
        base_env={"LD_LIBRARY_PATH": "/opt/a:/opt/b"},
        xdg_dir=xdg, cuda_dir=cuda, gpu_uuid="GPU-x", harness_src_dir=src, opengl_driver_lib_dir=fake_drv,
    )
    assert env_preset_absent["LD_LIBRARY_PATH"] == "/opt/a:/opt/b"

    # 2. libcuda.so.1 present -> appended cleanly without disturbing existing ordering or duplicating
    (fake_drv / "libcuda.so.1").write_bytes(b"elf")
    env_set = build_worker_subprocess_env(
        base_env={},
        xdg_dir=xdg, cuda_dir=cuda, gpu_uuid="GPU-x", harness_src_dir=src, opengl_driver_lib_dir=fake_drv,
    )
    assert env_set["LD_LIBRARY_PATH"] == str(fake_drv)

    env_append = build_worker_subprocess_env(
        base_env={"LD_LIBRARY_PATH": "/opt/a:/opt/b"},
        xdg_dir=xdg, cuda_dir=cuda, gpu_uuid="GPU-x", harness_src_dir=src, opengl_driver_lib_dir=fake_drv,
    )
    assert env_append["LD_LIBRARY_PATH"] == f"/opt/a:/opt/b:{fake_drv}"

    env_dup = build_worker_subprocess_env(
        base_env={"LD_LIBRARY_PATH": f"/opt/a:{fake_drv}:/opt/b"},
        xdg_dir=xdg, cuda_dir=cuda, gpu_uuid="GPU-x", harness_src_dir=src, opengl_driver_lib_dir=fake_drv,
    )
    assert env_dup["LD_LIBRARY_PATH"] == f"/opt/a:{fake_drv}:/opt/b"

    # 3. Actual run_cell_with_guards subprocess env construction (ZERO GPU, captures child os.environ!)
    fx = _build_fixture(tmp_path / "fx", drift_cell_count=1)
    c_dem = fx["c_dem"]
    assert isinstance(c_dem, Stage4CellSpec)
    cap_out = tmp_path / "captured_child_env.json"
    fake_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits_for_host("demure").gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=20.0, gpu_util_pct=0,
        mem_used_mib=100.0, mem_free_mib=22000.0, mem_total_mib=24564.0, telemetry_ok=True,
    )
    monkeypatch.setenv("LD_LIBRARY_PATH", "/custom/first:/custom/second")
    monkeypatch.setenv("PYTHONPATH", "/evil/injected")
    hroot = tmp_path / "hroot"
    (hroot / "src").mkdir(parents=True)
    probe_code = (
        f"import json, os, pathlib; pathlib.Path({str(cap_out)!r}).write_text("
        "json.dumps({'LD_LIBRARY_PATH': os.environ.get('LD_LIBRARY_PATH'), 'PYTHONPATH': os.environ.get('PYTHONPATH'), "
        "'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}), encoding='utf-8')"
    )
    rc, t_rec, v_rec = run_cell_with_guards(
        cell=c_dem, limits=limits_for_host("demure"), venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256="0" * 64,
        harness_root=hroot, harness_manifest_path=tmp_path / "m.txt", expected_harness_manifest_sha256="0" * 64,
        scratch_root=tmp_path / "sc", assets_root=tmp_path / "assets", out_dir=tmp_path / "out",
        cache_run_id="rid_env_test", host_deadline_monotonic=time.monotonic() + 60.0,
        cmd_override=[sys.executable, "-c", probe_code],
        telemetry_fn=lambda _u, _t: fake_tel,
    )
    assert rc == 0 and t_rec is None and v_rec is None
    child_env = json.loads(cap_out.read_text(encoding="utf-8"))
    assert child_env["PYTHONPATH"] == str(hroot / "src")
    assert child_env["CUDA_VISIBLE_DEVICES"] == limits_for_host("demure").gpu_uuid
    if (DEFAULT_OPENGL_DRIVER_LIB_DIR / "libcuda.so.1").is_file():
        assert child_env["LD_LIBRARY_PATH"] == f"/custom/first:/custom/second:{DEFAULT_OPENGL_DRIVER_LIB_DIR}"
    else:
        assert child_env["LD_LIBRARY_PATH"] == "/custom/first:/custom/second"
    assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules


def test_30_v5_2_2_immutable_run4_import_tamper_and_refusals(tmp_path: pathlib.Path) -> None:
    """Exercise v5.2.2 immutable Run 4 (diphtheria_phase1c) import, unauthorized p1c refusal, tamper rejections, and new demure failure exit 2."""
    fx = _build_fixture(tmp_path, drift_cell_count=1)
    assets = fx["assets"]
    run3_dir = fx["run3_dir"]
    cont_dir = fx["cont_dir"]
    cpath_base = fx["cpath"]
    assert isinstance(assets, pathlib.Path) and isinstance(run3_dir, pathlib.Path) and isinstance(cont_dir, pathlib.Path) and isinstance(cpath_base, pathlib.Path)
    c4, c_dem, c_lav = fx["c4"], fx["c_dem"], fx["c_lav"]
    assert isinstance(c4, Stage4CellSpec) and isinstance(c_dem, Stage4CellSpec) and isinstance(c_lav, Stage4CellSpec)
    emit_cell = fx["emit_cell"]
    assert callable(emit_cell)

    # Add a second demure replicate cell + required within-demure stop edge so we can also test unexpected new demure failure!
    c_dem_r1 = c_dem.model_copy(update={
        "execution_order": c_lav.execution_order,
        "cell_id": "OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r1",
        "repeat": "r1",
        "cache_role": "cohort_reuse",
    })
    c_lav_shifted = c_lav.model_copy(update={"execution_order": c_lav.execution_order + 1})

    v521_csha, v521_msha = "7" * 64, "8" * 64
    v522_msha = "9" * 64
    run4_rid = "v5_2_diphtheria_phase1c_run4_id"
    run4_dir = tmp_path / "run4_immutable"
    r4_sub = run4_dir / "diphtheria_phase1c"
    r4_sub.mkdir(parents=True)

    p1c_row = emit_cell(c4, r4_sub, v521_csha, v521_msha, run4_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)
    (r4_sub / "host_preflight_diphtheria.json").write_text(
        json.dumps({"host": "diphtheria", "contract_sha256": v521_csha, "cache_run_id": run4_rid, "planned_cell_count": 1}) + "\n",
        encoding="utf-8",
    )
    (r4_sub / "host_cache_chain_diphtheria.json").write_text(json.dumps([p1c_row], indent=2) + "\n", encoding="utf-8")
    (r4_sub / "host_within_edges_diphtheria.json").write_text("[]\n", encoding="utf-8")
    (r4_sub / "host_run_summary_diphtheria.json").write_text(
        json.dumps({
            "segment_id": "diphtheria_phase1c", "cache_run_id": run4_rid, "all_completed": True,
            "completed_cells": 1, "planned_cells": 1, "online_stop_edges_evaluated": 1, "online_stop_edges_passed": 1,
        }) + "\n",
        encoding="utf-8",
    )
    (r4_sub / "launch_and_exit_receipt_diphtheria.txt").write_text(
        f"host: diphtheria\nexpected_contract_sha256: {v521_csha}\norchestrator_exit_code: 0\n",
        encoding="utf-8",
    )
    run4_seal = _write_sha256sums(run4_dir)

    raw_v522 = json.loads(cpath_base.read_text(encoding="utf-8"))
    raw_v522["schema_version"] = "stage4_contract_v5_2_2"
    raw_v522["planned_cells"] = raw_v522["planned_cells"][:-1] + [c_dem_r1.model_dump(), c_lav_shifted.model_dump()]
    raw_v522["planned_edges"].append(
        Stage4EdgeSpec(
            edge_id="within_rep__OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r0_vs_r1",
            stratum="within_stack_repeatability",
            cell_a=c_dem.cell_id,
            cell_b=c_dem_r1.cell_id,
            expect_exact_match=True,
            triggers_stop_on_diff=True,
        ).model_dump()
    )
    raw_v522["immutable_run4_phase1c_bindings"] = {
        "sha256sums_sha256": run4_seal,
        "old_contract_sha256": v521_csha,
        "old_harness_manifest_sha256": v521_msha,
        "expected_cache_run_id": run4_rid,
        "subdir": "diphtheria_phase1c",
        "execution_orders": [c4.execution_order],
        "expected_drift_edge_ids": ["baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2"],
        "host_preflight_sha256": _sha256_file(r4_sub / "host_preflight_diphtheria.json"),
        "host_cache_chain_sha256": _sha256_file(r4_sub / "host_cache_chain_diphtheria.json"),
        "host_within_edges_sha256": _sha256_file(r4_sub / "host_within_edges_diphtheria.json"),
        "host_run_summary_sha256": _sha256_file(r4_sub / "host_run_summary_diphtheria.json"),
        "launch_and_exit_receipt_sha256": _sha256_file(r4_sub / "launch_and_exit_receipt_diphtheria.txt"),
        "cell_bindings": {
            c4.cell_id: {
                "record_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_record.json"),
                "trace_npz_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_trace.npz"),
                "t0_state_npz_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_t0_state.npz"),
                "preflight_receipt_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_preflight_receipt.json"),
            }
        },
    }
    # v5.2.2 ONLY authorizes demure and lavender prospectively (diphtheria_phase1c removed!)
    raw_v522["v5_2_continuation_segments"] = {
        "demure": {"host": "demure", "execution_phase": "phase2_demure_observational", "host_wall_cap_minutes": 25, "execution_orders": [c_dem.execution_order, c_dem_r1.execution_order]},
        "lavender": {"host": "lavender", "execution_phase": "phase3_lavender_observational", "host_wall_cap_minutes": 20, "execution_orders": [c_lav_shifted.execution_order]},
    }
    cpath = tmp_path / "stage4_contract_v5_2_2.json"
    cpath.write_text(json.dumps(raw_v522, indent=2) + "\n", encoding="utf-8")
    v522_csha = _sha256_file(cpath)

    # 1. Under v5.2.2, attempting to launch diphtheria_phase1c is REFUSED as unauthorized!
    hroot = tmp_path / "h"
    hroot.mkdir()
    (hroot / "s.py").write_text("x=1\n", encoding="utf-8")
    mpath = tmp_path / "m.txt"
    mpath.write_text(f"{_sha256_file(hroot / 's.py')}  s.py\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unauthorized continuation segment"):
        run_host_continuation_segment(
            contract_path=cpath, expected_contract_sha256=v522_csha, harness_root=hroot, harness_manifest_path=mpath,
            expected_harness_manifest_sha256=_sha256_file(mpath), segment_id="diphtheria_phase1c",
            scratch_root=tmp_path / "sc", assets_root=assets, out_dir=tmp_path / "o_unauth", prior_run3_dir=run3_dir,
        )

    # 2. Emit valid live demure (2 cells) and lavender (1 cell) under v5.2.2 pins -> PASSES!
    dem_dir, lav_dir = cont_dir / "demure", cont_dir / "lavender"
    d0 = emit_cell(c_dem, dem_dir, v522_csha, v522_msha, "v5_2_2_dem_rid", "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    d1 = emit_cell(c_dem_r1, dem_dir, v522_csha, v522_msha, "v5_2_2_dem_rid", "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    (dem_dir / "host_preflight_demure.json").write_text(json.dumps({"host": "demure", "contract_sha256": v522_csha, "cache_run_id": "v5_2_2_dem_rid", "planned_cell_count": 2}), encoding="utf-8")
    (dem_dir / "host_cache_chain_demure.json").write_text(json.dumps([d0, d1]), encoding="utf-8")

    l0 = emit_cell(c_lav_shifted, lav_dir, v522_csha, v522_msha, "v5_2_2_lav_rid", "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": v522_csha, "cache_run_id": "v5_2_2_lav_rid", "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([l0]), encoding="utf-8")

    payload, rc = evaluate_v5_2_continuation_matrix(
        contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
        run3_dir=run3_dir, run4_dir=run4_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "ok.json",
    )
    assert rc == 0 and payload["global_all_119_edges_passed"] is False
    assert payload["known_prior_scientific_failure_edges"] == [KNOWN_S4_FAILED_STOP_EDGE_ID]
    assert payload["continuation_32cells_and_37edges_valid"] is True
    assert payload["unexpected_required_failures"] == []

    # 3. Missing --run4-dir refused
    with pytest.raises(ValueError, match="--run4-dir is required"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
            run3_dir=run3_dir, run4_dir=None, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "no4.json",
        )

    # 4. Unexpected new required failure in demure -> exit 2 and continuation invalid!
    d1_bad = emit_cell(c_dem_r1, dem_dir, v522_csha, v522_msha, "v5_2_2_dem_rid", "615.78.08", "sm_86", "3.12.12", "4.1.0", 3.0e-4)
    (dem_dir / "host_cache_chain_demure.json").write_text(json.dumps([d0, d1_bad]), encoding="utf-8")
    p_bad, rc_bad = evaluate_v5_2_continuation_matrix(
        contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
        run3_dir=run3_dir, run4_dir=run4_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "dem_fail.json",
    )
    assert rc_bad == 2 and p_bad["continuation_32cells_and_37edges_valid"] is False
    assert p_bad["unexpected_required_failures"] == ["within_rep__OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r0_vs_r1"]

    # Restore valid demure, then test duplicate run_id with Run 4 -> rejected!
    d1_ok = emit_cell(c_dem_r1, dem_dir, v522_csha, v522_msha, "v5_2_2_dem_rid", "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    (dem_dir / "host_cache_chain_demure.json").write_text(json.dumps([d0, d1_ok]), encoding="utf-8")
    l_dup = emit_cell(c_lav_shifted, lav_dir, v522_csha, v522_msha, run4_rid, "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": v522_csha, "cache_run_id": run4_rid, "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([l_dup]), encoding="utf-8")
    with pytest.raises(ValueError, match="mutually distinct"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
            run3_dir=run3_dir, run4_dir=run4_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "dup4.json",
        )

    # Restore valid lavender, then test tampered Run 4 file + tampered Run 4 SHA256SUMS.txt!
    l0_ok = emit_cell(c_lav_shifted, lav_dir, v522_csha, v522_msha, "v5_2_2_lav_rid", "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": v522_csha, "cache_run_id": "v5_2_2_lav_rid", "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([l0_ok]), encoding="utf-8")

    (r4_sub / "host_run_summary_diphtheria.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Immutable Run 4 file corrupted"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
            run3_dir=run3_dir, run4_dir=run4_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "tamp_file.json",
        )

    (run4_dir / "SHA256SUMS.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Immutable Run 4 SHA256SUMS.txt mismatch"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v522_csha, expected_harness_manifest_sha256=v522_msha,
            run3_dir=run3_dir, run4_dir=run4_dir, continuation_dir=cont_dir, archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "tamp_seal.json",
        )


def test_31_real_sealed_run3_run4_run5_import_and_recomputation_cpu_only() -> None:
    """When staged on diphtheria, verify real immutable Run 3 (66), Run 4 diphtheria_phase1c (6 + 6 drift edges), and Run 5 demure (16 + 9 required edges) on CPU."""
    scratch = pathlib.Path("/home/corvis/scratch/navprobe-stage4")
    cpath = scratch / "assets" / "stage4_contract_v5_2_3.json"
    run3_dir = scratch / "runs_v5_1" / "diphtheria"
    run4_dir = scratch / "runs_v5_2_1_sealed"
    run5_dir = scratch / "runs_v5_2_2_sealed"
    if not (cpath.is_file() and (run3_dir / "SHA256SUMS.txt").is_file() and (run4_dir / "SHA256SUMS.txt").is_file() and (run5_dir / "SHA256SUMS.txt").is_file()):
        pytest.skip("Staged v5.2.3 contract or immutable Run 3 / Run 4 / Run 5 archives not present on this host")

    raw = json.loads(cpath.read_text(encoding="utf-8"))
    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    all_edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    inputs_by_sha = {}
    for c in all_cells:
        if c.input_bundle_sha256 not in inputs_by_sha:
            inputs_by_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                scratch / "assets" / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    r3_recs, r3_loaded, r3_rid = verify_immutable_run3_archive(
        contract_raw=raw, all_cells=all_cells, run3_dir=run3_dir,
        inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True, subset_orders=None,
    )
    r4_recs, _r4_loaded, r4_rid, drift_verdicts = verify_immutable_run4_phase1c_archive(
        contract_raw=raw, all_cells=all_cells, all_edges=all_edges, run4_dir=run4_dir,
        run3_records=r3_recs, run3_loaded=r3_loaded, inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True,
    )
    r5_recs, r5_loaded, r5_rid, dem_verdicts = verify_immutable_run5_demure_archive(
        contract_raw=raw, all_cells=all_cells, all_edges=all_edges, run5_dir=run5_dir,
        inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True,
    )
    assert len(r3_recs) == 66 and len(r4_recs) == 6 and len(r5_recs) == 16 and len(r5_loaded) == 16
    assert len({r3_rid, r4_rid, r5_rid}) == 3
    assert len(drift_verdicts) == 6 and len(dem_verdicts) == 9
    assert all(v.edge_passed and not v.stop_triggered and v.trace_verdict.unequal_float32_words == 0 and v.contact_verdict.differing_world_steps == 0 for v in (*drift_verdicts, *dem_verdicts))
    assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules


def test_32_memory_reserved_telemetry_boundaries_and_inflight_rejection(tmp_path: pathlib.Path) -> None:
    """Exercise 10-column memory.reserved telemetry parser (real lavender row, 16.0 boundary, 16.01 over, 9-col/N/A/neg/NaN/>total) and in-flight worker kill."""
    lav_uuid = limits_for_host("lavender").gpu_uuid
    ts = "2026-12-13T09:34:01Z"

    # 1. Exact real lavender GTX 1630 row (1 + 3730 + 366 = 4097 vs 4096, residual 1.0 MiB <= 16.0 MiB)
    real_lav = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, 366, 4096", lav_uuid, ts)
    assert real_lav.telemetry_ok and real_lav.mem_reserved_mib == 366.0 and real_lav.unavailable_fields == ("power_w",)

    # 2. Exact 16.0 MiB residual boundary passes (1 + 3730 + 381 = 4112 vs 4096 -> diff 16.0)
    exact_16 = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, 381, 4096", lav_uuid, ts)
    assert exact_16.telemetry_ok

    # 3. Just-over 16.01 MiB residual fails closed!
    over_16 = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, 381.01, 4096", lav_uuid, ts)
    assert not over_16.telemetry_ok and "vram_sum_inconsistent" in over_16.error

    # 4. Legacy 9-column row (no reserved column) MUST fail closed — zero silent fallback!
    legacy_9 = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, 4096", lav_uuid, ts)
    assert not legacy_9.telemetry_ok and "expected_10_csv_fields_got_9" in legacy_9.error

    # 5. Missing/[N/A], negative, NaN, Inf, and >total memory.reserved all fail closed!
    na_res = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, [N/A], 4096", lav_uuid, ts)
    assert not na_res.telemetry_ok and "missing_required_vram_fields" in na_res.error

    neg_res = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 4096, -1, 4096", lav_uuid, ts)
    assert not neg_res.telemetry_ok and "negative_or_nonpositive_vram" in neg_res.error

    nan_res = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, NaN, 4096", lav_uuid, ts)
    assert not nan_res.telemetry_ok and "malformed_telemetry_field" in nan_res.error

    inf_res = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 3730, inf, 4096", lav_uuid, ts)
    assert not inf_res.telemetry_ok and "malformed_telemetry_field" in inf_res.error

    gt_res = parse_nvidia_smi_csv(f"{lav_uuid}, 300, 405, 29, [N/A], 0, 1, 0, 5000, 4096", lav_uuid, ts)
    assert not gt_res.telemetry_ok and "vram_exceeds_total" in gt_res.error

    # 6. In-flight rejection & process-group termination via run_cell_with_guards (ZERO GPU!)
    fx = _build_fixture(tmp_path / "fx", drift_cell_count=1)
    c_lav = fx["c_lav"]
    assert isinstance(c_lav, Stage4CellSpec)
    out_dir = tmp_path / "out_inflight"
    hroot = tmp_path / "hroot"
    (hroot / "src").mkdir(parents=True)
    rc, t_rec, v_rec = run_cell_with_guards(
        cell=c_lav, limits=limits_for_host("lavender"), venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256="0" * 64,
        harness_root=hroot, harness_manifest_path=tmp_path / "m.txt", expected_harness_manifest_sha256="0" * 64,
        scratch_root=tmp_path / "sc", assets_root=tmp_path / "assets", out_dir=out_dir,
        cache_run_id="rid_inflight", host_deadline_monotonic=time.monotonic() + 30.0,
        cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"],
        telemetry_fn=lambda _u, _t: over_16,
    )
    assert rc != 0 and t_rec is None and v_rec is not None
    assert v_rec.stop_reason == "telemetry_unhealthy" and "vram_sum_inconsistent" in v_rec.telemetry_error
    assert (out_dir / f"{c_lav.cell_id}_vram_stop_receipt.json").is_file()


def test_33_v5_2_3_immutable_run5_demure_import_and_unauthorized_refusals(tmp_path: pathlib.Path) -> None:
    """Exercise v5.2.3 immutable Run 3+4+5 import (with recomputed demure edge), unauthorized diphtheria/demure launch refusals, and Run 5 tamper checks."""
    fx = _build_fixture(tmp_path, drift_cell_count=1)
    assets = fx["assets"]
    run3_dir = fx["run3_dir"]
    cont_dir = fx["cont_dir"]
    cpath_base = fx["cpath"]
    assert isinstance(assets, pathlib.Path) and isinstance(run3_dir, pathlib.Path) and isinstance(cont_dir, pathlib.Path) and isinstance(cpath_base, pathlib.Path)
    c4, c_dem, c_lav = fx["c4"], fx["c_dem"], fx["c_lav"]
    assert isinstance(c4, Stage4CellSpec) and isinstance(c_dem, Stage4CellSpec) and isinstance(c_lav, Stage4CellSpec)
    emit_cell = fx["emit_cell"]
    assert callable(emit_cell)

    c_dem_r1 = c_dem.model_copy(update={"execution_order": c_lav.execution_order, "cell_id": "OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r1", "repeat": "r1", "cache_role": "cohort_reuse"})
    c_lav_shifted = c_lav.model_copy(update={"execution_order": c_lav.execution_order + 1})

    # Immutable Run 4 (diphtheria_phase1c under v5.2.1 pins)
    v521_csha, v521_msha, run4_rid = "7" * 64, "8" * 64, "v5_2_1_p1c_rid"
    run4_dir = tmp_path / "run4_imm"
    r4_sub = run4_dir / "diphtheria_phase1c"
    r4_sub.mkdir(parents=True)
    p1c_row = emit_cell(c4, r4_sub, v521_csha, v521_msha, run4_rid, "615.78.08", "sm_86", "3.12.15", "4.1.0", 0.0)
    (r4_sub / "host_preflight_diphtheria.json").write_text(json.dumps({"host": "diphtheria", "contract_sha256": v521_csha, "cache_run_id": run4_rid, "planned_cell_count": 1}) + "\n", encoding="utf-8")
    (r4_sub / "host_cache_chain_diphtheria.json").write_text(json.dumps([p1c_row], indent=2) + "\n", encoding="utf-8")
    (r4_sub / "host_within_edges_diphtheria.json").write_text("[]\n", encoding="utf-8")
    (r4_sub / "host_run_summary_diphtheria.json").write_text(json.dumps({"segment_id": "diphtheria_phase1c", "cache_run_id": run4_rid, "all_completed": True, "completed_cells": 1, "planned_cells": 1, "online_stop_edges_evaluated": 1, "online_stop_edges_passed": 1}) + "\n", encoding="utf-8")
    (r4_sub / "launch_and_exit_receipt_diphtheria.txt").write_text(f"host: diphtheria\nexpected_contract_sha256: {v521_csha}\norchestrator_exit_code: 0\n", encoding="utf-8")
    run4_seal = _write_sha256sums(run4_dir)

    # Immutable Run 5 (demure 2 cells under v5.2.2 pins)
    v522_csha, v522_msha, run5_rid = "5" * 64, "6" * 64, "v5_2_2_dem_rid"
    v523_msha = "4" * 64
    run5_dir = tmp_path / "run5_imm"
    r5_sub = run5_dir / "demure"
    r5_sub.mkdir(parents=True)
    d0 = emit_cell(c_dem, r5_sub, v522_csha, v522_msha, run5_rid, "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    d1 = emit_cell(c_dem_r1, r5_sub, v522_csha, v522_msha, run5_rid, "615.78.08", "sm_86", "3.12.12", "4.1.0", 0.0)
    (r5_sub / "host_preflight_demure.json").write_text(json.dumps({"host": "demure", "contract_sha256": v522_csha, "cache_run_id": run5_rid, "planned_cell_count": 2}) + "\n", encoding="utf-8")
    (r5_sub / "host_cache_chain_demure.json").write_text(json.dumps([d0, d1], indent=2) + "\n", encoding="utf-8")
    (r5_sub / "host_within_edges_demure.json").write_text("[]\n", encoding="utf-8")
    (r5_sub / "host_run_summary_demure.json").write_text(json.dumps({"segment_id": "demure", "cache_run_id": run5_rid, "all_completed": True, "completed_cells": 2, "planned_cells": 2, "online_stop_edges_evaluated": 1, "online_stop_edges_passed": 1}) + "\n", encoding="utf-8")
    (r5_sub / "launch_and_exit_receipt_demure.txt").write_text(f"host: demure\nexpected_contract_sha256: {v522_csha}\norchestrator_exit_code: 0\n", encoding="utf-8")
    run5_seal = _write_sha256sums(run5_dir)

    raw_v523 = json.loads(cpath_base.read_text(encoding="utf-8"))
    raw_v523["schema_version"] = "stage4_contract_v5_2_3"
    raw_v523["planned_cells"] = raw_v523["planned_cells"][:-1] + [c_dem_r1.model_dump(), c_lav_shifted.model_dump()]
    dem_edge_id = "within_rep__OBS_DEMURE_S0__sharpa_n1_s0_600__ALL_W__r0_vs_r1"
    raw_v523["planned_edges"].append(
        Stage4EdgeSpec(edge_id=dem_edge_id, stratum="within_stack_repeatability", cell_a=c_dem.cell_id, cell_b=c_dem_r1.cell_id, expect_exact_match=True, triggers_stop_on_diff=True).model_dump()
    )
    raw_v523["immutable_run4_phase1c_bindings"] = {
        "sha256sums_sha256": run4_seal, "old_contract_sha256": v521_csha, "old_harness_manifest_sha256": v521_msha,
        "expected_cache_run_id": run4_rid, "subdir": "diphtheria_phase1c", "execution_orders": [c4.execution_order],
        "expected_drift_edge_ids": ["baseline_drift__S0_BASE__sharpa_n1_s0_600__ALL_W__r0_vs_r2"],
        "host_preflight_sha256": _sha256_file(r4_sub / "host_preflight_diphtheria.json"),
        "host_cache_chain_sha256": _sha256_file(r4_sub / "host_cache_chain_diphtheria.json"),
        "host_within_edges_sha256": _sha256_file(r4_sub / "host_within_edges_diphtheria.json"),
        "host_run_summary_sha256": _sha256_file(r4_sub / "host_run_summary_diphtheria.json"),
        "launch_and_exit_receipt_sha256": _sha256_file(r4_sub / "launch_and_exit_receipt_diphtheria.txt"),
        "cell_bindings": {c4.cell_id: {"record_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_record.json"), "trace_npz_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_trace.npz"), "t0_state_npz_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_t0_state.npz"), "preflight_receipt_sha256": _sha256_file(r4_sub / f"{c4.cell_id}_preflight_receipt.json")}},
    }
    raw_v523["immutable_run5_demure_bindings"] = {
        "sha256sums_sha256": run5_seal, "old_contract_sha256": v522_csha, "old_harness_manifest_sha256": v522_msha,
        "expected_cache_run_id": run5_rid, "subdir": "demure", "execution_orders": [c_dem.execution_order, c_dem_r1.execution_order],
        "expected_required_edge_ids": [dem_edge_id],
        "host_preflight_sha256": _sha256_file(r5_sub / "host_preflight_demure.json"),
        "host_cache_chain_sha256": _sha256_file(r5_sub / "host_cache_chain_demure.json"),
        "host_within_edges_sha256": _sha256_file(r5_sub / "host_within_edges_demure.json"),
        "host_run_summary_sha256": _sha256_file(r5_sub / "host_run_summary_demure.json"),
        "launch_and_exit_receipt_sha256": _sha256_file(r5_sub / "launch_and_exit_receipt_demure.txt"),
        "cell_bindings": {
            c.cell_id: {
                "record_sha256": _sha256_file(r5_sub / f"{c.cell_id}_record.json"),
                "trace_npz_sha256": _sha256_file(r5_sub / f"{c.cell_id}_trace.npz"),
                "t0_state_npz_sha256": _sha256_file(r5_sub / f"{c.cell_id}_t0_state.npz"),
                "preflight_receipt_sha256": _sha256_file(r5_sub / f"{c.cell_id}_preflight_receipt.json"),
            }
            for c in (c_dem, c_dem_r1)
        },
    }
    # v5.2.3 prospectively authorizes ONLY lavender!
    raw_v523["v5_2_continuation_segments"] = {
        "lavender": {"host": "lavender", "execution_phase": "phase3_lavender_observational", "host_wall_cap_minutes": 20, "execution_orders": [c_lav_shifted.execution_order]},
    }
    cpath = tmp_path / "stage4_contract_v5_2_3.json"
    cpath.write_text(json.dumps(raw_v523, indent=2) + "\n", encoding="utf-8")
    v523_csha = _sha256_file(cpath)

    # Unauthorized segment refusals for BOTH diphtheria_phase1c and demure under v5.2.3!
    hroot = tmp_path / "h"
    hroot.mkdir()
    (hroot / "s.py").write_text("x=1\n", encoding="utf-8")
    mpath = tmp_path / "m.txt"
    mpath.write_text(f"{_sha256_file(hroot / 's.py')}  s.py\n", encoding="utf-8")
    for blocked_seg in ("diphtheria_phase1c", "demure"):
        with pytest.raises(ValueError, match="Unauthorized continuation segment"):
            run_host_continuation_segment(
                contract_path=cpath, expected_contract_sha256=v523_csha, harness_root=hroot, harness_manifest_path=mpath,
                expected_harness_manifest_sha256=_sha256_file(mpath), segment_id=blocked_seg,
                scratch_root=tmp_path / "sc", assets_root=assets, out_dir=tmp_path / f"o_{blocked_seg}", prior_run3_dir=run3_dir,
            )

    lav_dir = cont_dir / "lavender"
    l0 = emit_cell(c_lav_shifted, lav_dir, v523_csha, v523_msha, "v5_2_3_lav_rid", "580.95.05", "sm_75", "3.12.12", "4.1.0", 0.0)
    (lav_dir / "host_preflight_lavender.json").write_text(json.dumps({"host": "lavender", "contract_sha256": v523_csha, "cache_run_id": "v5_2_3_lav_rid", "planned_cell_count": 1}), encoding="utf-8")
    (lav_dir / "host_cache_chain_lavender.json").write_text(json.dumps([l0]), encoding="utf-8")

    payload, rc = evaluate_v5_2_continuation_matrix(
        contract_path=cpath, expected_contract_sha256=v523_csha, expected_harness_manifest_sha256=v523_msha,
        run3_dir=run3_dir, run4_dir=run4_dir, run5_dir=run5_dir, continuation_dir=cont_dir,
        archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "v523_ok.json",
    )
    assert rc == 0 and payload["global_all_119_edges_passed"] is False
    assert payload["known_prior_scientific_failure_edges"] == [KNOWN_S4_FAILED_STOP_EDGE_ID]
    assert payload["continuation_32cells_and_37edges_valid"] is True

    with pytest.raises(ValueError, match="--run5-dir is required"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v523_csha, expected_harness_manifest_sha256=v523_msha,
            run3_dir=run3_dir, run4_dir=run4_dir, run5_dir=None, continuation_dir=cont_dir,
            archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "v523_no5.json",
        )

    (r5_sub / "host_run_summary_demure.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Immutable Run 5 file corrupted"):
        evaluate_v5_2_continuation_matrix(
            contract_path=cpath, expected_contract_sha256=v523_csha, expected_harness_manifest_sha256=v523_msha,
            run3_dir=run3_dir, run4_dir=run4_dir, run5_dir=run5_dir, continuation_dir=cont_dir,
            archives_root=tmp_path, assets_root=assets, out_path=tmp_path / "v523_tamp.json",
        )

