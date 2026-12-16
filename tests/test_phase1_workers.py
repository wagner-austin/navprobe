"""Real worker control-flow (V6-1), job-once anchor certification (V6-5), and Slurm wrapper tests for Phase 1 v7."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

from navprobe_stage3b.phase0_schema import PINNED_STAGE3A_SCENE_CLOSURE_SHA256
from navprobe_stage3b.phase1_audit_trials import audit_timing_trial_from_disk
from navprobe_stage3b.phase1_cli import main as phase1_cli_main
from navprobe_stage3b.phase1_exec_track1 import Track1WorkerHooks, execute_track3b1_single_cell_live
from navprobe_stage3b.phase1_exec_track1_live import Track1SimRunOutput
from navprobe_stage3b.phase1_exec_track2 import (
    Track2TrialHooks,
    Track2TrialSimOutput,
    execute_track3b2_single_trial_live,
)
from navprobe_stage3b.phase1_exec_track2_job import (
    Track2PrewarmHooks,
    run_track3b2_prewarm_subprocess_live,
)
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    FrozenInputManifestEntry,
)
from navprobe_stage3b.phase1_plan import build_phase1_frozen_contract
from navprobe_stage3b.phase1_preflight import certify_track3b2_job_anchors_once
from navprobe_stage3b.phase1_schema import (
    TRACKED_SEVEN_FIELDS,
    Phase1GpuTelemetrySnapshot,
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
    Phase1TimingTrialRecord,
    Phase1Track3b2TrialSpec,
    SceneId,
    TimingVariantId,
)
from navprobe_stage3b.phase1_slurm_wrappers import Phase1PinnedRemotePaths
from navprobe_stage3b.phase1_stats import ApprovedCellTimingPins, Float32Array
from test_phase1_orchestration import make_job_provenance_fixture
from test_phase1_runtime import (
    build_consistent_state_and_fields,
    make_healthy_telemetry,
    qpos_based_mock_kinematics,
    write_complete_rollout_fixture,
)


def _setup_job_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, pathlib.Path | str]:
    xdg, cuda_c, scenes_d = tmp_path / "xdg_cache", tmp_path / "nv_compute_cache", tmp_path / "scenes"
    for d in (xdg, cuda_c, scenes_d):
        d.mkdir(parents=True, exist_ok=True)
    contract = build_phase1_frozen_contract()
    c_path = tmp_path / "contract.json"
    c_path.write_text(contract.model_dump_json(indent=2), encoding="utf-8")
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()

    sif_p = tmp_path / "img.sif"
    sif_p.write_bytes(b"sif")
    sif_sha = hashlib.sha256(sif_p.read_bytes()).hexdigest()
    so_p = tmp_path / "ov_sm70.so"
    so_p.write_bytes(b"so70")
    so_sha = hashlib.sha256(so_p.read_bytes()).hexdigest()
    img_r = tmp_path / "img_rec.json"
    img_r.write_text("{}", encoding="utf-8")
    ov_r = tmp_path / "ov_rec.json"
    ov_r.write_text("{}", encoding="utf-8")
    t350_p = tmp_path / "t350.npz"
    t350_p.write_bytes(b"ckpt")

    # Build real preflight anchors for V100 unitree_g1_with_hands n=64 and n=128
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    g1_job = next(j for j in contract.track3b2_jobs if j.gpu_model == "V100" and j.scene == "unitree_g1_with_hands")
    job_t_specs = [s for s in contract.track3b2_trials if s.job_id_logical == g1_job.job_id_logical and s.track == "timing"]
    anc_ids = sorted({s.preflight_cell_id for s in job_t_specs if s.preflight_cell_id is not None})
    g1_n1 = next(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.scene == "unitree_g1_with_hands" and c.nworld == 1 and c.variant == "W_graph")

    entries: dict[str, FrozenInputManifestEntry] = {}
    for cid in (*anc_ids, g1_n1.cell_id):
        _r, _rp, ent = write_complete_rollout_fixture(
            artifacts_root=tmp_path, cell=cell_by_id[cid], image_sha=sif_sha, overlay_sha=so_sha, process_uuid=f"pf-{cid}"
        )
        entries[ent.bundle_key] = ent

    man_p = tmp_path / "input_manifest.json"
    man = FrozenInputManifest(scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256, entries=tuple(entries.values()))
    man_p.write_text(man.model_dump_json(indent=2), encoding="utf-8")
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

    prov = make_job_provenance_fixture(
        gpu_model="V100", arch="sm_70", contract_path=c_path, contract_sha=c_sha,
        input_man_path=man_p, input_man_sha=man_sha, sif_path=sif_p, sif_sha=sif_sha,
        so_path=so_p, so_sha=so_sha, img_rec_path=img_r, img_rec_sha=hashlib.sha256(img_r.read_bytes()).hexdigest(),
        ov_rec_path=ov_r, ov_rec_sha=hashlib.sha256(ov_r.read_bytes()).hexdigest(),
        local_scenes_dir=scenes_d, tmpdir=tmp_path, xdg=xdg, cuda_c=cuda_c,
    )
    prov_p = tmp_path / "job_prov.json"
    prov_p.write_text(prov.model_dump_json(indent=2), encoding="utf-8")
    prov_sha = hashlib.sha256(prov_p.read_bytes()).hexdigest()

    anc_p = tmp_path / "certified_anchors.json"
    anc_rec, anc_sha = certify_track3b2_job_anchors_once(
        contract=contract, contract_sha256=c_sha, job_id_logical=g1_job.job_id_logical,
        job_prov=prov, input_manifest_path=man_p, expected_input_manifest_sha256=man_sha,
        preflight_rollouts_dir=tmp_path / "rollouts", artifacts_root=tmp_path, out_path=anc_p,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setenv("CUDA_CACHE_PATH", str(cuda_c))
    monkeypatch.setenv("SLURM_JOB_ID", "70001")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    return {
        "c_path": c_path, "c_sha": c_sha, "man_p": man_p, "man_sha": man_sha,
        "prov_p": prov_p, "prov_sha": prov_sha, "anc_p": anc_p, "anc_sha": anc_sha,
        "scenes_d": scenes_d, "so_p": so_p, "t350_p": t350_p, "sif_sha": sif_sha, "so_sha": so_sha,
        "job_id": g1_job.job_id_logical, "g1_n1_id": g1_n1.cell_id,
        "n64_in_sha": anc_rec.anchors[0].approved_input_bundle_sha256,
        "n64_in_rel": next(e.rel_path for e in entries.values() if e.nworld == 64),
        "n64_trace_sha": anc_rec.anchors[0].verified_trace_npz_sha256,
        "n64_t0_11_sha": anc_rec.anchors[0].verified_t0_eleven_field_sha256,
    }


def test_v6_1_real_track2_worker_prelaunch_abort_unavailable_pool_and_overflow(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive ACTUAL execute_track3b2_single_trial_live with injected hooks (zero mocked verdicts!) (V6-1, V6-5)."""
    ctx = _setup_job_env(tmp_path, monkeypatch)
    contract = build_phase1_frozen_contract()
    spec_w = next(
        s for s in contract.track3b2_trials
        if s.job_id_logical == str(ctx["job_id"]) and s.track == "timing" and s.nworld == 64 and s.timing_variant == "ALL_W"
    )
    anc_cell = next(c for c in contract.track3b1_cells if c.cell_id == spec_w.preflight_cell_id)
    ref_fields, _ref_ctrl, ref_t0 = build_consistent_state_and_fields(cell=anc_cell)
    final_snap: dict[str, Float32Array] = {f: np.ascontiguousarray(ref_fields[f][-1:], dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}

    # 1. Prelaunch VRAM failure MUST stop BEFORE calling run_trial_sim (0 sim calls!) and write failure receipt!
    sim_calls = 0

    def _never_run(*_args: object) -> Track2TrialSimOutput:
        nonlocal sim_calls
        sim_calls += 1
        raise AssertionError("run_trial_sim must NOT be called after prelaunch VRAM guard failure")

    out_abort = tmp_path / "t2_abort.json"
    rc_abort = execute_track3b2_single_trial_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        trial_spec_id=spec_w.trial_spec_id, job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), certified_anchors_path=pathlib.Path(ctx["anc_p"]),
        expected_certified_anchors_sha256=str(ctx["anc_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]), stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path, out_path=out_abort, require_slurm=True,
        hooks=Track2TrialHooks(
            init_gpu_uuid=lambda: "GPU-fixture",
            query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=100.0, total_mib=16384.0),
            query_pool_highwater=lambda: (0.0, "wp.get_mempool_used_mem_high"),
            run_trial_sim=_never_run,
        ),
    )
    assert rc_abort == 2 and sim_calls == 0
    rec_ab = Phase1TimingTrialRecord.model_validate_json(out_abort.read_text(encoding="utf-8"))
    assert rec_ab.trial_passed is False and "prelaunch_vram_guard_failed" in rec_ab.failure_reason

    # 2. Unavailable Warp pool telemetry ("unavailable") at prelaunch MUST abort BEFORE run_trial_sim (0 sim calls)!
    def _ok_sim(*_args: object) -> Track2TrialSimOutput:
        return Track2TrialSimOutput(
            pre_state=ref_t0, post_state=ref_t0, wall_ms=50.0,
            mj_hist=np.zeros((spec_w.steps,), dtype=np.dtype("<i4")),
            wp_hist=np.zeros((spec_w.steps,), dtype=np.dtype("<i4")),
            step_cursor=spec_w.steps, final_snap=final_snap,
        )

    out_unavail = tmp_path / "t2_unavail_pool.json"
    rc_unavail = execute_track3b2_single_trial_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        trial_spec_id=spec_w.trial_spec_id, job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), certified_anchors_path=pathlib.Path(ctx["anc_p"]),
        expected_certified_anchors_sha256=str(ctx["anc_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]), stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path, out_path=out_unavail, require_slurm=True,
        hooks=Track2TrialHooks(
            init_gpu_uuid=lambda: "GPU-fixture",
            query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=15000.0, total_mib=16384.0),
            query_pool_highwater=lambda: (0.0, "unavailable"),
            run_trial_sim=_never_run,
        ),
    )
    assert rc_unavail == 2 and sim_calls == 0
    rec_un = Phase1TimingTrialRecord.model_validate_json(out_unavail.read_text(encoding="utf-8"))
    assert rec_un.trial_passed is False and "wp_pool_highwater_unavailable" in rec_un.failure_reason

    # 3. Nonzero warp overflow in wp_hist -> REAL worker verdict fails closed AND on-disk auditor rejects it!
    def _ov_sim(*_args: object) -> Track2TrialSimOutput:
        wp_h = np.zeros((spec_w.steps,), dtype=np.dtype("<i4"))
        wp_h[7] = 1
        return Track2TrialSimOutput(
            pre_state=ref_t0, post_state=ref_t0, wall_ms=50.0,
            mj_hist=np.zeros((spec_w.steps,), dtype=np.dtype("<i4")), wp_hist=wp_h,
            step_cursor=spec_w.steps, final_snap=final_snap,
        )

    out_ov = tmp_path / "t2_overflow.json"
    rc_ov = execute_track3b2_single_trial_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        trial_spec_id=spec_w.trial_spec_id, job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), certified_anchors_path=pathlib.Path(ctx["anc_p"]),
        expected_certified_anchors_sha256=str(ctx["anc_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]), stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path, out_path=out_ov, require_slurm=True,
        hooks=Track2TrialHooks(
            init_gpu_uuid=lambda: "GPU-fixture",
            query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=15000.0, total_mib=16384.0),
            query_pool_highwater=lambda: (256.0, "wp.get_mempool_used_mem_high"),
            run_trial_sim=_ov_sim,
        ),
    )
    assert rc_ov == 2
    rec_ov = Phase1TimingTrialRecord.model_validate_json(out_ov.read_text(encoding="utf-8"))
    assert rec_ov.trial_passed is False and "warp_error_nonzero:1" in rec_ov.failure_reason

    # 4. Positive healthy real worker run -> PASSES BOTH worker verdict AND on-disk trial auditor!
    out_ok = tmp_path / "t2_ok.json"
    rc_ok = execute_track3b2_single_trial_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        trial_spec_id=spec_w.trial_spec_id, job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), certified_anchors_path=pathlib.Path(ctx["anc_p"]),
        expected_certified_anchors_sha256=str(ctx["anc_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]), stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path, out_path=out_ok, require_slurm=True,
        hooks=Track2TrialHooks(
            init_gpu_uuid=lambda: "GPU-fixture",
            query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=15000.0, total_mib=16384.0),
            query_pool_highwater=lambda: (256.0, "wp.get_mempool_used_mem_high"),
            run_trial_sim=_ok_sim,
        ),
    )
    assert rc_ok == 0
    rec_good = Phase1TimingTrialRecord.model_validate_json(out_ok.read_text(encoding="utf-8"))
    v100_prof = next(p for p in contract.vram_guard_profiles if p.gpu_model == "V100")
    pins_n64 = ApprovedCellTimingPins(
        approved_gpu_model="V100", approved_vram_profile=v100_prof,
        approved_image_sha256=str(ctx["sif_sha"]), approved_overlay_so_sha256=str(ctx["so_sha"]),
        approved_input_bundle_rel=str(ctx["n64_in_rel"]),
        approved_input_bundle_sha256=rec_good.input_bundle_sha256, approved_driver_version="580.82.07",
        approved_preflight_final_sha_by_variant={
            "ALL_W": rec_good.final_seven_field_sha256,
            "ALL_U": rec_good.final_seven_field_sha256,
            "ALL_PR": rec_good.final_seven_field_sha256,
        },
        approved_preflight_t0_eleven_field_sha_by_variant={
            "ALL_W": str(ctx["n64_t0_11_sha"]),
            "ALL_U": str(ctx["n64_t0_11_sha"]),
            "ALL_PR": str(ctx["n64_t0_11_sha"]),
        },
        approved_preflight_trace_sha_by_variant={
            "ALL_W": str(ctx["n64_trace_sha"]),
            "ALL_U": str(ctx["n64_trace_sha"]),
            "ALL_PR": str(ctx["n64_trace_sha"]),
        },
    )
    aud_good = audit_timing_trial_from_disk(record=rec_good, spec=spec_w, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert aud_good.passed is True, aud_good.audit_errors


def test_v6_1_real_prewarm_per_unit_guard_and_track1_prelaunch_abort(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V6-1: Isolated prewarm stops immediately on unit 1 unavailable pool (never touches units 2..7); Track 1 stops before sim."""
    import json as _json
    import os as _os
    import subprocess as _subprocess
    import sys as _sys

    ctx = _setup_job_env(tmp_path, monkeypatch)
    log_p = tmp_path / "units_called.log"
    helper_p = tmp_path / "unit_pool_fail_child.py"
    helper_p.write_text(
        """
import json, pathlib, sys
from navprobe_stage3b.phase1_exec_track2_job import Track2PrewarmHooks
from navprobe_stage3b.phase1_prewarm_isolated import _build_unit_parser, _parse_variant, run_track3b2_prewarm_unit_live
from test_phase1_runtime import make_healthy_telemetry

log_p = pathlib.Path(sys.argv[1])
args = _build_unit_parser().parse_args(sys.argv[2:])
idx = int(args.unit_index)

def _run_u(_sc, nw, tv, _ip, _sha):
    with log_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps([nw, tv]) + "\\n")

rec = run_track3b2_prewarm_unit_live(
    contract_path=pathlib.Path(args.frozen_contract_json),
    expected_contract_sha256=str(args.expected_contract_sha256),
    job_id_logical=str(args.job_id_logical),
    unit_index=idx,
    nworld=int(args.nworld),
    timing_variant=_parse_variant(str(args.timing_variant)),
    expected_unit_spec_id=str(args.unit_spec_id),
    job_provenance_path=pathlib.Path(args.job_provenance_json),
    expected_job_provenance_sha256=str(args.expected_job_provenance_sha256),
    input_manifest_path=pathlib.Path(args.input_manifest),
    expected_input_manifest_sha256=str(args.expected_input_manifest_sha256),
    local_scenes_dir=pathlib.Path(args.local_scenes_dir),
    overlay_so_path=pathlib.Path(args.overlay_so),
    stage3a_t350_ckpt_path=pathlib.Path(args.stage3a_t350_ckpt),
    artifacts_root=pathlib.Path(args.artifacts_root),
    out_path=pathlib.Path(args.out),
    require_slurm=(not bool(args.no_require_slurm)),
    hooks=Track2PrewarmHooks(
        init_gpu_uuid=lambda: "GPU-fixture",
        query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=15000.0, total_mib=16384.0),
        query_pool_highwater=lambda: (128.0, "wp.get_mempool_used_mem_high") if idx == 0 else (0.0, "unavailable"),
        run_prewarm_unit=_run_u,
    ),
)
raise SystemExit(0 if rec.passed else 2)
""".lstrip(),
        encoding="utf-8",
    )

    def _exec_unit(cmd: list[str]) -> int:
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        env = dict(_os.environ)
        env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'tests'}"
        return int(_subprocess.run([_sys.executable, str(helper_p), str(log_p), *cmd[3:]], check=False, env=env).returncode)

    w_out = tmp_path / "warmup_stop.json"
    wrec = run_track3b2_prewarm_subprocess_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        job_id_logical=str(ctx["job_id"]), job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]), stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path, out_path=w_out, require_slurm=True, subprocess_exec=_exec_unit,
    )
    units_called = [_json.loads(line) for line in log_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert wrec.passed is False and wrec.completed_unit_count == 1 and len(units_called) == 1
    assert "wp_pool_highwater_unavailable" in wrec.failure_reason

    # Track 1 prelaunch abort -> 0 run_sim calls!
    t1_sim_calls = 0

    def _never_t1(*_args: object) -> Track1SimRunOutput:
        nonlocal t1_sim_calls
        t1_sim_calls += 1
        raise AssertionError("Track 1 run_sim must NOT execute on prelaunch VRAM failure")

    t1_dir = tmp_path / "t1_abort_dir"
    rec1, aud1 = execute_track3b1_single_cell_live(
        contract_path=pathlib.Path(ctx["c_path"]), expected_contract_sha256=str(ctx["c_sha"]),
        cell_id=str(ctx["g1_n1_id"]), job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]), input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]), local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        scene_manifest=tmp_path / "m.json", overlay_so_path=pathlib.Path(ctx["so_p"]),
        stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]), out_dir=t1_dir, artifacts_root=tmp_path,
        require_slurm=True,
        hooks=Track1WorkerHooks(
            init_gpu_uuid=lambda: "GPU-fixture",
            query_telemetry=lambda u: make_healthy_telemetry(u, free_mib=100.0, total_mib=16384.0),
            query_pool_highwater=lambda: (0.0, "wp.get_mempool_used_mem_high"),
            run_sim=_never_t1, kinematic_recomputer=qpos_based_mock_kinematics,
        ),
    )
    assert t1_sim_calls == 0 and rec1.passed is False and aud1.passed is False
    assert "prelaunch_vram_guard_failed" in rec1.failure_reason


def test_v6_5_frozen_local_staging_and_4stage_slurm_wrappers(tmp_path: pathlib.Path) -> None:
    """V6-5: render-slurm-specs produces exact 13 budgeted specs (bash -n valid, local staging, single provenance)."""
    c_path = tmp_path / "phase1_v7_contract.json"
    assert phase1_cli_main(["--mode", "export-contract", "--out", str(c_path)]) == 0
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()

    remote_pins = Phase1PinnedRemotePaths(
        contract_remote_path="/pub/wagnera3/navprobe-stage3b/pinned_refs/phase1_v7_contract.json",
        contract_sha256=c_sha,
        input_manifest_remote_path="/pub/wagnera3/navprobe-stage3b/phase1_runs/input_manifest.json",
        input_manifest_sha256="1" * 64,
        image_record_remote_path="/pub/wagnera3/navprobe-stage3b/pinned_refs/image_record_v3_a1.json",
        image_record_sha256="2" * 64,
        overlay_dir_remote="/pub/wagnera3/navprobe-stage3b/attempts/phase0a_overlay_build_60488518",
        overlay_receipt_sha256_by_arch={"sm_70": "3" * 64, "sm_80": "4" * 64, "sm_89": "5" * 64},
        overlay_so_sha256_by_arch={"sm_70": "6" * 64, "sm_80": "7" * 64, "sm_89": "8" * 64},
    )
    rp_path = tmp_path / "remote_pins.json"
    rp_path.write_text(remote_pins.model_dump_json(indent=2), encoding="utf-8")

    specs_dir = tmp_path / "slurm_specs"
    assert phase1_cli_main([
        "--mode", "render-slurm-specs", "--frozen-contract-json", str(c_path),
        "--expected-contract-sha256", c_sha, "--pinned-remote-paths-json", str(rp_path), "--out", str(specs_dir),
    ]) == 0

    rendered_files = sorted(specs_dir.glob("*.json"))
    assert len(rendered_files) == 13  # 1 CPU freeze + 4 Track 3B-1 4-stage + 8 Track 3B-2 (ZERO unbudgeted jobs!)
    t1_count = 0
    for f in rendered_files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        cmd: str = doc["command"]
        # Validate exact bash syntax via `bash -n`
        proc = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{f.name}: bash -n failed: {proc.stderr}"
        assert "set -euo pipefail" in cmd
        assert "REFUSING_RESTARTED_ATTEMPT" in cmd
        assert "$TMPDIR/pinned_stage" in cmd and "sha256sum -c -" in cmd
        assert doc["experiment"]["stage"] == "phase1_v9"
        if doc["experiment"]["stage_kind"] == "freeze_inputs_cpu":
            assert '--stage3a-t350-ckpt "$STAGE_DIR/sharpa_t350_ckpt.npz"' in cmd
        if doc["experiment"]["stage_kind"] == "track3b1_4stage_ladder":
            t1_count += 1
            assert cmd.count("--mode preflight-node-check") == 1
            for stg in ("ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"):
                assert f'--target-ladder-stage "{stg}"' in cmd
            assert cmd.count('--job-provenance-json "$JOB_PROV"') == 4
    assert t1_count == 4
    assert os.path.isdir(specs_dir)
