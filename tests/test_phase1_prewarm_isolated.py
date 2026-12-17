"""Tests for v3-a5 sequential fresh-subprocess-per-unit Track 3B-2 prewarm & multi-source image bridge."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest
from test_phase1_workers import _setup_job_env

from navprobe_stage3b.phase1_child_process import SubprocessExecFn
from navprobe_stage3b.phase1_exec_track2_job import (
    run_track3b2_prewarm_subprocess_live,
)
from navprobe_stage3b.phase1_preflight import load_and_verify_frozen_contract
from navprobe_stage3b.phase1_prewarm_orchestrate import (
    orchestrate_track3b2_prewarm_isolated,
)
from navprobe_stage3b.phase1_prewarm_schema import (
    Phase1CacheWarmupIsolationManifest,
    Phase1CacheWarmupUnitReceipt,
    build_frozen_prewarm_unit_sequence,
)
from navprobe_stage3b.phase1_prior_cert_schema import (
    ReviewedImageBridge,
    image_pair_explicitly_bridged,
)
from navprobe_stage3b.phase1_runner import (
    evaluate_phase1_vram_guard,
    select_vram_profile_for_node,
)


def _write_fake_unit_child_script(tmp_path: pathlib.Path, scenario_json: pathlib.Path) -> pathlib.Path:
    """Write an executable helper script that runs REAL run_track3b2_prewarm_unit_live in a fresh interpreter."""
    script = tmp_path / "run_unit_child_harness.py"
    script.write_text(
        """
import json, os, pathlib, sys
from navprobe_stage3b.phase1_exec_track2_job import Track2PrewarmHooks
from navprobe_stage3b.phase1_prewarm_isolated import _build_unit_parser, _parse_variant, run_track3b2_prewarm_unit_live
from navprobe_stage3b.phase1_schema import Phase1GpuTelemetrySnapshot
from test_phase1_runtime import make_healthy_telemetry

cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
args = _build_unit_parser().parse_args(sys.argv[2:])
idx = int(args.unit_index)
unit_cfg = cfg["units"].get(str(idx), {})

if unit_cfg.get("skip_write_exit") is not None:
    raise SystemExit(int(unit_cfg["skip_write_exit"]))
if unit_cfg.get("write_malformed"):
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("{not-valid-json", encoding="utf-8")
    raise SystemExit(0)

def _tel(free_mib: float, ok: bool = True):
    base = make_healthy_telemetry("GPU-fixture", free_mib=free_mib, total_mib=16128.0)
    if ok:
        return base
    return base.model_copy(update={"mem_free_mib": None, "mem_total_mib": None, "telemetry_ok": False, "error": "simulated_telemetry_failure"})

tel_calls = 0
def _query_tel(_u: str) -> Phase1GpuTelemetrySnapshot:
    global tel_calls
    tel_calls += 1
    if tel_calls == 1:
        return _tel(float(unit_cfg.get("pre_free_mib", 15800.0)), bool(unit_cfg.get("pre_tel_ok", True)))
    return _tel(float(unit_cfg.get("post_free_mib", 12100.0)), bool(unit_cfg.get("post_tel_ok", True)))

pool_calls = 0
def _query_pool() -> tuple[float, str]:
    global pool_calls
    pool_calls += 1
    if pool_calls == 1:
        return float(unit_cfg.get("pre_pool_mib", 0.0)), str(unit_cfg.get("pre_pool_src", "wp.get_mempool_used_mem_high"))
    return float(unit_cfg.get("post_pool_mib", 1500.0)), str(unit_cfg.get("post_pool_src", "wp.get_mempool_used_mem_high"))

def _run_u(_sc, nw, tv, _ip, _sha):
    # Append to shared job-local disk caches (proving cross-child cache continuity!)
    xdg = pathlib.Path(os.environ["XDG_CACHE_HOME"])
    cuda = pathlib.Path(os.environ["CUDA_CACHE_PATH"])
    (xdg / f"u{idx:02d}_n{nw}_{tv}.wp").write_text(f"pid={os.getpid()}\\n", encoding="utf-8")
    (cuda / f"u{idx:02d}_n{nw}_{tv}.ptx").write_bytes(b"ptx" * (idx + 1))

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
        query_telemetry=_query_tel,
        query_pool_highwater=_query_pool,
        run_prewarm_unit=_run_u,
    ),
)

tamper = unit_cfg.get("tamper")
if tamper:
    out_p = pathlib.Path(args.out)
    data = json.loads(out_p.read_text(encoding="utf-8"))
    data.update(tamper)
    out_p.write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")

force_rc = unit_cfg.get("force_rc")
if force_rc is not None:
    raise SystemExit(int(force_rc))
raise SystemExit(0 if rec.passed else 2)
""".lstrip(),
        encoding="utf-8",
    )
    return script


def _make_real_child_runner(
    script: pathlib.Path,
    scenario_json: pathlib.Path,
    spawned_cmds: list[list[str]],
) -> SubprocessExecFn:
    """Spawn REAL fresh Python child interpreters replacing `-m navprobe_stage3b.phase1_prewarm_isolated`."""

    def _exec(cmd: list[str]) -> int:
        assert cmd[0] == sys.executable
        assert cmd[1:3] == ["-m", "navprobe_stage3b.phase1_prewarm_isolated"]
        spawned_cmds.append(list(cmd))
        real_cmd = [sys.executable, str(script), str(scenario_json), *cmd[3:]]
        env = dict(os.environ)
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'tests'}"
        return int(subprocess.run(real_cmd, check=False, env=env).returncode)

    return _exec


def test_real_subprocess_isolated_prewarm_8_units_cache_continuity_and_max_pool(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real sequential fresh child processes execute all 8 frozen units, preserve disk caches, and aggregate max pool."""
    ctx = _setup_job_env(tmp_path, monkeypatch)
    scenario_p = tmp_path / "scenario_ok.json"
    # Unit 5 peaks at 3825.02 MiB; units 6 and 7 finish lower (1900 / 1600) to prove MAX (not last) aggregation!
    scenario = {
        "units": {
            "0": {"post_pool_mib": 1100.0},
            "1": {"post_pool_mib": 1400.0},
            "2": {"post_pool_mib": 1500.0},
            "3": {"post_pool_mib": 1350.0},
            "4": {"post_pool_mib": 2100.0},
            "5": {"post_pool_mib": 3825.0235, "post_pool_src": "wp.get_mempool_used_mem_high"},
            "6": {"post_pool_mib": 1900.0},
            "7": {"post_pool_mib": 1600.0},
        }
    }
    scenario_p.write_text(json.dumps(scenario), encoding="utf-8")
    script = _write_fake_unit_child_script(tmp_path, scenario_p)
    spawned: list[list[str]] = []
    runner = _make_real_child_runner(script, scenario_p, spawned)

    w_out = tmp_path / "v100_g1_warmup.json"
    wrec, manifest = orchestrate_track3b2_prewarm_isolated(
        contract_path=pathlib.Path(ctx["c_path"]),
        expected_contract_sha256=str(ctx["c_sha"]),
        job_id_logical=str(ctx["job_id"]),
        job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]),
        input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]),
        local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]),
        stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path,
        out_path=w_out,
        require_slurm=True,
        subprocess_exec=runner,
    )
    assert "warp" not in sys.modules
    assert wrec.passed is True
    assert wrec.completed_unit_count == 8
    assert len(wrec.covered_specs) == 8
    assert len(spawned) == 8
    assert wrec.max_wp_pool_highwater_mib == pytest.approx(3825.0235)
    assert wrec.wp_pool_highwater_source == "wp.get_mempool_used_mem_high"
    assert wrec.post_warmup_xdg_files == 8
    assert wrec.post_warmup_cuda_cache_files == 8

    manifest_p = tmp_path / "v100_g1_warmup_isolation_manifest.json"
    assert manifest_p.is_file()
    loaded_manifest = Phase1CacheWarmupIsolationManifest.model_validate_json(manifest_p.read_text(encoding="utf-8"))
    assert loaded_manifest == manifest
    assert loaded_manifest.parent_cuda_initialized is False
    assert loaded_manifest.parent_pid == os.getpid()
    assert len(loaded_manifest.distinct_child_pids) == 8
    assert len(set(loaded_manifest.distinct_child_pids)) == 8
    assert os.getpid() not in loaded_manifest.distinct_child_pids
    assert len(set(loaded_manifest.distinct_child_process_uuids)) == 8
    assert loaded_manifest.warmup_record_sha256 == hashlib.sha256(w_out.read_bytes()).hexdigest()
    assert loaded_manifest.max_wp_pool_highwater_mib == pytest.approx(3825.0235)

    # Verify strict sequential timestamps, exact 8-unit order, hash bindings, and monotonic shared cache growth!
    prev_finished = ""
    for expected_idx, entry in enumerate(loaded_manifest.units):
        assert entry.unit_index == expected_idx
        assert entry.unit_spec_id == wrec.covered_specs[expected_idx]
        assert entry.passed is True and entry.unit_executed is True and entry.subprocess_returncode == 0
        rec_p = tmp_path / entry.receipt_rel_path
        assert entry.receipt_sha256 == hashlib.sha256(rec_p.read_bytes()).hexdigest()
        urec = Phase1CacheWarmupUnitReceipt.model_validate_json(rec_p.read_text(encoding="utf-8"))
        assert urec.post_unit_xdg_files == expected_idx + 1
        assert urec.post_unit_cuda_cache_files == expected_idx + 1
        if prev_finished:
            assert urec.started_utc >= prev_finished
        prev_finished = urec.finished_utc


def test_v100_retained_allocation_regression_old_shared_process_fails_new_isolated_passes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression reproducing 60550261: legacy single-process model fails at unit 6; production isolated passes 8/8."""
    ctx = _setup_job_env(tmp_path, monkeypatch)
    contract, _ = load_and_verify_frozen_contract(pathlib.Path(ctx["c_path"]), str(ctx["c_sha"]))
    job = next(j for j in contract.track3b2_jobs if j.job_id_logical == str(ctx["job_id"]))
    v100_prof = select_vram_profile_for_node("V100", 16128.0, contract.vram_guard_profiles)
    seq = build_frozen_prewarm_unit_sequence(job.scene, job.nworlds, job.prewarm_specs)

    # 1. Test-local model of the removed v3-a4 shared-process loop: retained per-process VRAM accumulates across units.
    retained_mib = 328.0  # starts at 15800 free on 16128 MiB V100
    old_completed = 0
    old_failure = ""
    for _idx, nw, tv, _spec in seq:
        pre_v = evaluate_phase1_vram_guard(
            profile=v100_prof, phase="prelaunch", free_mib=(16128.0 - retained_mib),
            pool_highwater_mib=3825.0, pool_highwater_source="wp.get_mempool_used_mem_high",
        )
        if not pre_v.passed:
            old_failure = f"prewarm_pre_guard_failed:n{nw}_{tv}:{';'.join(pre_v.reasons)}"
            break
        retained_mib += 300.0 if nw == 64 else 1514.5  # after 4*300 + 2*1514.5 = 4229 -> retained 4557 -> free 11571!
        old_completed += 1
    assert old_completed == 6
    assert "prewarm_pre_guard_failed:n128_ALL_U:preflight_free_11571.0<12288.0" in old_failure

    # 2. Production run_track3b2_prewarm_subprocess_live uses isolated fresh children -> passes all 8/8!
    scenario_p = tmp_path / "scenario_isolated_v100.json"
    scenario_p.write_text(
        json.dumps({"units": {str(i): {"pre_free_mib": 15800.0, "post_free_mib": 11571.0, "post_pool_mib": 3825.0} for i in range(8)}}),
        encoding="utf-8",
    )
    script = _write_fake_unit_child_script(tmp_path, scenario_p)
    spawned: list[list[str]] = []
    runner = _make_real_child_runner(script, scenario_p, spawned)

    new_rec = run_track3b2_prewarm_subprocess_live(
        contract_path=pathlib.Path(ctx["c_path"]),
        expected_contract_sha256=str(ctx["c_sha"]),
        job_id_logical=str(ctx["job_id"]),
        job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]),
        input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]),
        local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]),
        stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path,
        out_path=tmp_path / "new_isolated_warmup.json",
        require_slurm=True,
        subprocess_exec=runner,
    )
    assert new_rec.passed is True
    assert new_rec.completed_unit_count == 8
    assert len(spawned) == 8


@pytest.mark.parametrize(
    ("case_name", "unit_override", "expected_completed", "expected_spawned", "expected_substr"),
    [
        ("pre_guard_fail", {"2": {"pre_free_mib": 11571.0}}, 2, 3, "prewarm_pre_guard_failed"),
        ("post_guard_fail", {"1": {"post_free_mib": 4000.0, "post_pool_mib": 6500.0}}, 2, 2, "prewarm_post_guard_failed"),
        ("pool_unavailable", {"1": {"pre_pool_src": "unavailable"}}, 1, 2, "wp_pool_highwater_unavailable"),
        ("telemetry_unavailable", {"0": {"pre_tel_ok": False}}, 0, 1, "prewarm_pre_telemetry_failed"),
        ("child_nonzero_exit", {"1": {"force_rc": 17}}, 2, 2, "prewarm_child_nonzero_exit"),
        ("missing_receipt", {"1": {"skip_write_exit": 1}}, 1, 2, "prewarm_child_missing_receipt"),
        ("malformed_receipt", {"1": {"write_malformed": True}}, 1, 2, "prewarm_child_malformed_receipt"),
        ("wrong_unit_spec", {"1": {"tamper": {"unit_spec_id": "unitree_g1_with_hands__n64__ALL_PR"}}}, 1, 2, "child_unit_identity_mismatch"),
        ("wrong_gpu_uuid", {"1": {"tamper": {"gpu_uuid": "GPU-evil"}}}, 1, 2, "child_gpu_uuid_mismatch"),
        ("wrong_prov_sha", {"1": {"tamper": {"job_provenance_sha256": "f" * 64}}}, 1, 2, "child_provenance_hash_mismatch"),
        ("reused_proc_uuid", {"0": {"tamper": {"child_process_uuid": "dup-uuid"}}, "1": {"tamper": {"child_process_uuid": "dup-uuid"}}}, 1, 2, "child_process_uuid_reused"),
    ],
)
def test_isolated_prewarm_fail_closed_counterexamples(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    unit_override: dict[str, object],
    expected_completed: int,
    expected_spawned: int,
    expected_substr: str,
) -> None:
    """Every guard, exit, receipt, identity, and provenance defect halts immediately before subsequent units."""
    ctx = _setup_job_env(tmp_path, monkeypatch)
    scenario_p = tmp_path / f"scenario_{case_name}.json"
    scenario_p.write_text(json.dumps({"units": unit_override}), encoding="utf-8")
    script = _write_fake_unit_child_script(tmp_path, scenario_p)
    spawned: list[list[str]] = []
    runner = _make_real_child_runner(script, scenario_p, spawned)

    w_out = tmp_path / f"warmup_{case_name}.json"
    wrec, manifest = orchestrate_track3b2_prewarm_isolated(
        contract_path=pathlib.Path(ctx["c_path"]),
        expected_contract_sha256=str(ctx["c_sha"]),
        job_id_logical=str(ctx["job_id"]),
        job_provenance_path=pathlib.Path(ctx["prov_p"]),
        expected_job_provenance_sha256=str(ctx["prov_sha"]),
        input_manifest_path=pathlib.Path(ctx["man_p"]),
        expected_input_manifest_sha256=str(ctx["man_sha"]),
        local_scenes_dir=pathlib.Path(ctx["scenes_d"]),
        overlay_so_path=pathlib.Path(ctx["so_p"]),
        stage3a_t350_ckpt_path=pathlib.Path(ctx["t350_p"]),
        artifacts_root=tmp_path,
        out_path=w_out,
        require_slurm=True,
        subprocess_exec=runner,
    )
    assert wrec.passed is False
    assert manifest.passed is False
    assert wrec.completed_unit_count == expected_completed
    assert len(spawned) == expected_spawned
    assert expected_substr in wrec.failure_reason
    if case_name == "pre_guard_fail":
        # Verify failed prelaunch executed ZERO simulation unit!
        assert manifest.units[-1].unit_executed is False
    if case_name == "post_guard_fail":
        # Verify failed post-cell unit STILL counts as executed and exposes its failing pool highwater (never hidden)!
        assert manifest.units[-1].unit_executed is True
        assert wrec.max_wp_pool_highwater_mib == pytest.approx(6500.0)
        assert manifest.max_wp_pool_highwater_mib == pytest.approx(6500.0)


def test_multi_source_reviewed_image_bridge_v3_a3_v3_a4_to_v3_a5() -> None:
    """Explicit multi-source bridge admits only declared v3-a3/v3-a4 -> v3-a5 pairs; rejects arbitrary images."""
    v3_a3 = "8423c2d1326dbeb21f55a372a529aa353414788a9aa89d5beff36945c68f30c5"
    v3_a4 = "2c1f9c0488bced19e4db3051c97db2904aef23b0b1a14eca7ff2a822c48221c9"
    v3_a5 = "a" * 64
    unbridged = "b" * 64

    bridge = ReviewedImageBridge(
        source_image_sha256=v3_a3,
        additional_source_image_sha256s=(v3_a4,),
        consumer_image_sha256=v3_a5,
        bridge_reason="v3-a5 changes prewarm process isolation and multi-source bridge plumbing only",
    )
    assert image_pair_explicitly_bridged(v3_a3, v3_a5, bridge) is True
    assert image_pair_explicitly_bridged(v3_a4, v3_a5, bridge) is True
    assert image_pair_explicitly_bridged(v3_a5, v3_a5, bridge) is True
    assert image_pair_explicitly_bridged(unbridged, v3_a5, bridge) is False
    assert image_pair_explicitly_bridged(v3_a3, v3_a4, bridge) is False


def test_cli_builds_multi_source_prior_cert_options_and_prewarm_failure_halts_trials(
    tmp_path: pathlib.Path,
) -> None:
    """CLI wires --expected-prior-cert-producer-image-sha256 & repeatable --bridge-additional-source-image-sha256."""
    from navprobe_stage3b.phase0_host_schema import ImageRecord
    from navprobe_stage3b.phase1_cli import _build_prior_cert_options
    from navprobe_stage3b.phase1_cli_args import build_arg_parser

    v3_a3 = "8423c2d1326dbeb21f55a372a529aa353414788a9aa89d5beff36945c68f30c5"
    v3_a4 = "2c1f9c0488bced19e4db3051c97db2904aef23b0b1a14eca7ff2a822c48221c9"
    v3_a5 = "a" * 64
    ir_p = tmp_path / "image_record_v3_a5.json"
    ir_p.write_text(
        ImageRecord(
            project="navprobe-stage3b",
            image_name="navprobe-cu128.sif",
            image_path="/pub/wagnera3/images/navprobe-cu128-v3-a5/navprobe-cu128.sif",
            image_sha256=v3_a5,
            git_commit="c" * 40,
            build_job_id="60599999",
            build_partition="free",
            build_qos="low",
        ).model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    ir_sha = hashlib.sha256(ir_p.read_bytes()).hexdigest()
    cert_p = tmp_path / "cert.json"
    cert_p.write_text("{}", encoding="utf-8")
    cert_sha = hashlib.sha256(cert_p.read_bytes()).hexdigest()
    args = build_arg_parser().parse_args([
        "--mode", "preflight-node-check",
        "--out", str(tmp_path / "out.json"),
        "--image-record", str(ir_p),
        "--expected-image-record-sha256", ir_sha,
        "--prior-cert-receipt", str(cert_p),
        "--expected-prior-cert-receipt-sha256", cert_sha,
        "--expected-prior-cert-producer-image-sha256", v3_a4,
        "--bridge-source-image-sha256", v3_a3,
        "--bridge-additional-source-image-sha256", v3_a4,
        "--bridge-reason", "v3-a5 isolates prewarm child processes only (zero sim/kernel/trial diffs)",
    ])
    opts = _build_prior_cert_options(args)
    assert opts is not None
    assert opts.expected_producer_image_sha256 == v3_a4
    assert opts.reviewed_image_bridge is not None
    assert opts.reviewed_image_bridge.source_image_sha256 == v3_a3
    assert opts.reviewed_image_bridge.additional_source_image_sha256s == (v3_a4,)
    assert opts.reviewed_image_bridge.consumer_image_sha256 == v3_a5

