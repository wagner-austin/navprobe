"""CPU-only resume, eval final-state, health fail-fast, online stop-gate subprocess, and tamper-audit tests (ZERO GPU)."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
from typing import Literal

import numpy as np
import pytest
from cpu_backend import CpuMujocoBackend
from navprobe_harness.cache_store import EMPTY_CACHE_TREE_SHA256
from navprobe_harness.staging import MANIFEST_NAME, stage_harness
from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.env_spec import generate_reset_state
from navprobe_stage5.eval_loop import execute_eval_loop
from navprobe_stage5.evaluator import evaluate_stage5_archive
from navprobe_stage5.io_utils import HealthAbortError, sha256_file
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.online_gates import OnlineStopGateError
from navprobe_stage5.orchestrator import run_segment
from navprobe_stage5.schema import (
    EnvConfig,
    EvalRunRecord,
    GpuTelemetrySnapshot,
    HostLimits,
    OnlineStopVerdict,
    PlannedEvalRun,
    PlannedTrainRun,
    PpoConfig,
    RewardConfig,
    RuntimeProvenanceRecord,
    Stage5Contract,
    TrainRunRecord,
    VariantId,
    VramGuardVerdict,
)
from navprobe_stage5.sim_backend import (
    ResumableSimState,
    StepResult,
    resolve_wheel_scene_xml,
)


def _clean_tel(uuid: str = "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4") -> GpuTelemetrySnapshot:
    return GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00+00:00",
        gpu_uuid=uuid, sm_clock_mhz=1200, mem_clock_mhz=6000, temp_c=42, power_w=25.0, gpu_util_pct=0,
        mem_used_mib=100.0, mem_free_mib=11000.0, mem_reserved_mib=900.0, mem_total_mib=12000.0,
        accounting_residual_mib=0.0, telemetry_ok=True, unavailable_fields=(), error="",
    )


def _xml_and_cfg() -> tuple[pathlib.Path, EnvConfig, PpoConfig, RewardConfig]:
    tmp_env = EnvConfig(
        scene_xml_sha256="", nworld=4, rollout_steps_per_update=8, num_updates=2,
        checkpoint_updates=(0, 1, 2), eval_nworld=4, eval_horizon_steps=6,
        eval_frozen_init_rel="eval_init.npz", eval_frozen_init_sha256="b" * 64,
        eval_checkpoint_updates=(1, 2),
    )
    xml_p = resolve_wheel_scene_xml(tmp_env)
    env_cfg = tmp_env.model_copy(update={"scene_xml_sha256": sha256_file(xml_p)})
    return xml_p, env_cfg, PpoConfig(minibatch_size=16, ppo_epochs=2), RewardConfig()


def test_cpu_resume_versus_uninterrupted_bit_exact(tmp_path: pathlib.Path) -> None:
    """Resuming from ckpt_u01.npz into a brand-new CpuMujocoBackend matches uninterrupted 2-update run to 0 bits."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _xml_and_cfg()

    out_full = tmp_path / "full"
    b_full = CpuMujocoBackend(xml_p, nworld=4)
    execute_train_loop(
        backend=b_full, run_id="run_full", seed=1001,
        env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_full,
    )

    out_split = tmp_path / "split"
    b_part1 = CpuMujocoBackend(xml_p, nworld=4)
    execute_train_loop(
        backend=b_part1, run_id="run_p1", seed=1001,
        env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_split,
        start_update=0, end_update=1,
    )
    b_part2 = CpuMujocoBackend(xml_p, nworld=4)
    execute_train_loop(
        backend=b_part2, run_id="run_p2", seed=1001,
        env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_split,
        resume_from_checkpoint=out_split / "runs" / "run_p1" / "ckpt_u01.npz",
        start_update=1, end_update=2,
    )

    cmp_u2 = compare_array_sets(
        load_npz_arrays(str(out_full / "runs" / "run_full" / "ckpt_u02.npz")),
        load_npz_arrays(str(out_split / "runs" / "run_p2" / "ckpt_u02.npz")),
    )
    assert cmp_u2.exact_match is True and cmp_u2.unequal_words == 0

    full_roll = load_npz_arrays(str(out_full / "runs" / "run_full" / "rollouts.npz"))
    p2_roll = load_npz_arrays(str(out_split / "runs" / "run_p2" / "rollouts.npz"))
    for key in ("qpos_next", "qvel_next", "qacc_next", "rewards", "raw_actions", "obs", "final_obs"):
        cmp_k = compare_array_sets({key: full_roll[key][1:2]}, {key: p2_roll[key]})
        assert cmp_k.exact_match is True, f"Resume drift on {key}: {cmp_k}"


def test_health_fail_fast_persists_partial_prefix_and_receipt(tmp_path: pathlib.Path) -> None:
    """ALL health failure (overflow) aborts immediately at its step boundary and persists partial prefix + receipt."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _xml_and_cfg()
    inner = CpuMujocoBackend(xml_p, nworld=4)

    class _OverflowAtStep2Backend:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def qpos0(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
            return inner.qpos0

        @property
        def nq(self) -> int:
            return inner.nq

        @property
        def nv(self) -> int:
            return inner.nv

        @property
        def nu(self) -> int:
            return inner.nu

        @property
        def nworld(self) -> int:
            return inner.nworld

        @property
        def compile_and_capture_wall_s(self) -> float:
            return 0.0

        @property
        def effective_model_options_sha256(self) -> str:
            return inner.effective_model_options_sha256

        def reset_all(
            self, qpos: np.ndarray[tuple[int, ...], np.dtype[np.float32]], qvel: np.ndarray[tuple[int, ...], np.dtype[np.float32]]
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner.reset_all(qpos, qvel)

        def reset_worlds(
            self,
            mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
            qpos_reset: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
            qvel_reset: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner.reset_worlds(mask, qpos_reset, qvel_reset)

        def snapshot_resumable_state(self) -> ResumableSimState:
            return inner.snapshot_resumable_state()

        def restore_resumable_state(
            self, state: ResumableSimState
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner.restore_resumable_state(state)

        def step(self, ctrl: np.ndarray[tuple[int, ...], np.dtype[np.float32]], frame_skip: int) -> StepResult:
            res = inner.step(ctrl, frame_skip)
            idx = self.calls
            self.calls += 1
            if idx == 2:
                return StepResult(
                    qpos=res.qpos, qvel=res.qvel, qacc=res.qacc, qpos_coll=res.qpos_coll,
                    nefc=res.nefc, nacon=res.nacon,
                    contact_worldid=res.contact_worldid, contact_geom=res.contact_geom,
                    per_world_ncon=res.per_world_ncon,
                    per_world_mj_overflow=np.asarray([1, 0, 0, 0], dtype=np.int32),
                    substep_mj_overflow_or=np.asarray([1, 0, 0, 0], dtype=np.int32),
                    substep_warp_error_or=res.substep_warp_error_or,
                    mj_overflow_mask=1, warp_error_mask=0,
                )
            return res

        def wp_pool_highwater_mib(self) -> tuple[float, str]:
            return 0.0, "fake"

        def runtime_provenance(self, p: PpoConfig) -> RuntimeProvenanceRecord:
            return inner.runtime_provenance(p)

        def close(self) -> None:
            return None

    bad_b = _OverflowAtStep2Backend()
    with pytest.raises(HealthAbortError, match="health_abort_u0_t2"):
        execute_train_loop(
            backend=bad_b,
            run_id="abort_run", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
            out_dir=tmp_path, fail_fast_on_health=True,
        )
    assert bad_b.calls == 3  # Stopped immediately at step t=2; never ran steps 3..7 or update 1!
    assert (tmp_path / "runs" / "abort_run" / "prefixes" / "partial_abort_u00_t02.npz").is_file()
    assert (tmp_path / "runs" / "abort_run" / "failure_receipt.json").is_file()


def test_eval_final_state_is_actual_moved_state_and_inactive_ctrl_zero(tmp_path: pathlib.Path) -> None:
    """Eval terminal_or_final_qpos matches actual moved backend state (not init_qpos) & zeros inactive ctrl."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _xml_and_cfg()
    b_train = CpuMujocoBackend(xml_p, nworld=4)
    execute_train_loop(
        backend=b_train, run_id="r0", seed=1001,
        env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path,
    )
    init_qpos = np.stack([generate_reset_state(b_train.qpos0, b_train.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    init_qvel = np.stack([generate_reset_state(b_train.qpos0, b_train.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)
    # Force world 0 above terminate_z_high_m (2.10 m) so it terminates cleanly on step 0 without floor penetration!
    init_qpos[0, 2] = np.float32(2.15)

    b_eval = CpuMujocoBackend(xml_p, nworld=4)
    eres = execute_eval_loop(
        backend=b_eval, eval_id="ev0", checkpoint_path=tmp_path / "runs" / "r0" / "ckpt_u02.npz",
        init_qpos=init_qpos, init_qvel=init_qvel, env_cfg=env_cfg, reward_cfg=reward_cfg,
        ppo_cfg=ppo_cfg, out_dir=tmp_path,
    )
    assert eres.physical_witness.passed is True
    arrs = load_npz_arrays(str(tmp_path / eres.eval_trace_npz_rel))
    live_qp = b_eval.snapshot_resumable_state().qpos
    # World 0 terminated on step 0 -> inactive on steps 1..5 with exact 0.0 ctrl and 0.0 rewards
    assert bool(arrs["terminated_mask"][0]) is True
    assert int(arrs["episode_lengths"][0]) == 1
    assert np.all(arrs["step_ctrl"][1:, 0, :] == 0.0)
    assert np.all(arrs["step_rewards"][1:, 0] == 0.0)
    # Surviving worlds' terminal_or_final_qpos MUST match actual moved backend state and DIFFER from init_qpos!
    for w in range(1, 4):
        if not bool(arrs["terminated_mask"][w]):
            assert np.array_equal(arrs["terminal_or_final_qpos"][w].view(np.uint32), live_qp[w].view(np.uint32))
            assert not np.array_equal(arrs["terminal_or_final_qpos"][w].view(np.uint32), init_qpos[w].view(np.uint32))
    # Exact float64 sum check
    recomp_f64 = np.sum(arrs["step_rewards"].astype(np.float64), axis=0)
    assert np.array_equal(recomp_f64.view(np.uint64), arrs["episode_returns_f64"].view(np.uint64))


def _seg1_contract(tmp_path: pathlib.Path, h_man_sha: str) -> tuple[Stage5Contract, pathlib.Path, str]:
    """A seg1 contract of four ALL_PR train runs naming the staged harness manifest h_man_sha, written to tmp_path."""
    _, env_cfg, ppo_cfg, reward_cfg = _xml_and_cfg()
    planned = (
        PlannedTrainRun(run_order=0, run_id="ALL_PR_s1001_r0", segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r0", cache_cohort_id="ALL_PR", cache_role="cohort_first_empty"),
        PlannedTrainRun(run_order=1, run_id="ALL_PR_s1001_r1", segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r1", cache_cohort_id="ALL_PR", cache_role="cohort_reuse"),
        PlannedTrainRun(run_order=2, run_id="ALL_PR_s2002_r0", segment="seg1_none_and_pr", variant="ALL_PR", seed=2002, repeat="r0", cache_cohort_id="ALL_PR", cache_role="cohort_reuse"),
        PlannedTrainRun(run_order=3, run_id="ALL_PR_s2002_r1", segment="seg1_none_and_pr", variant="ALL_PR", seed=2002, repeat="r1", cache_cohort_id="ALL_PR", cache_role="cohort_reuse"),
    )
    contract = Stage5Contract(
        created_utc="2026-12-13T00:00:00Z", supersedes_contract_v1_sha256="0" * 64,
        supersedes_contract_v2_sha256="9" * 64, supersedes_contract_v3_sha256="8" * 64,
        supersedes_contract_v4_sha256="7" * 64, v4_halt_archive_sha256="6" * 64,
        harness_git_commit="test", harness_source_manifest_sha256=h_man_sha,
        wheelhouse_sha256sums_sha256="1" * 64, venv_manifest_rel="v.json", venv_manifest_sha256="2" * 64,
        venv_files_tsv_rel="v.tsv", venv_files_tsv_sha256="3" * 64, venv_installed_tree_sha256="4" * 64,
        developmental_calibration_rel="d.json", developmental_calibration_sha256="5" * 64,
        training_seeds=(1001, 2002), env=env_cfg, reward=reward_cfg, ppo=ppo_cfg,
        host_limits=HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 10}),
        planned_train_runs=planned, planned_eval_runs=(), scientific_scope_and_disclosures=("test",),
    )
    c_path = tmp_path / "contract.json"
    c_path.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return contract, c_path, sha256_file(c_path)


def _launch_worker(tmp_path: pathlib.Path, harness_root: pathlib.Path, h_man_sha: str, *, staged_path: bool) -> str:
    """Run ``python -m navprobe_stage5.worker`` as the orchestrator does and return the last line it printed to stderr."""
    tmp_path.mkdir()
    _, c_path, c_sha = _seg1_contract(tmp_path, h_man_sha)
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(harness_root / "src"), "PYTHONNOUSERSITE": "1"}
    if not staged_path:
        del env["PYTHONPATH"]
    proc = subprocess.run(
        [
            sys.executable, "-m", "navprobe_stage5.worker", "--mode", "train",
            "--contract", str(c_path), "--expected-contract-sha256", c_sha,
            "--harness-root", str(harness_root), "--harness-manifest", str(harness_root / MANIFEST_NAME),
            "--expected-harness-manifest-sha256", h_man_sha,
            "--preflight-receipt-rel", "p.json", "--preflight-receipt-sha256", "0" * 64,
            "--item-id", "not_a_planned_run", "--scratch-root", str(tmp_path / "scratch"),
            "--assets-root", str(tmp_path / "assets"), "--out-dir", str(tmp_path / "out"),
        ],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode != 0, proc.stdout
    return proc.stderr.strip().splitlines()[-1]


def test_worker_runs_only_a_complete_staged_harness_imported_from_its_root(tmp_path: pathlib.Path) -> None:
    """Every staged harness check passes on a full staged copy, so the worker stops at the next check, the run id."""
    root = tmp_path / "staged"
    h_man_sha = stage_harness(stage_package="navprobe_stage5", out_root=root)
    assert "  src/navprobe_harness/overlay.py\n" in (root / MANIFEST_NAME).read_text(encoding="utf-8")

    assert _launch_worker(tmp_path / "full", root, h_man_sha, staged_path=True) == (
        "ValueError: Unknown train run_id 'not_a_planned_run'"
    )
    assert _launch_worker(tmp_path / "origin", root, h_man_sha, staged_path=False).startswith(
        "navprobe_harness.staging.StagedHarnessError: Module navprobe_stage5 loaded from "
    )
    (root / "src" / "navprobe_harness" / "wheel_kernel.py").unlink()
    assert _launch_worker(tmp_path / "missing", root, h_man_sha, staged_path=True).startswith(
        "navprobe_harness.staging.StagedHarnessError: Missing staged harness file src/navprobe_harness/wheel_kernel.py"
    )


def test_orchestrator_online_stop_gate_halts_before_later_subprocess(tmp_path: pathlib.Path) -> None:
    """Real OS subprocess orchestration halts after injected ALL_PR r0/r1 mismatch; later children NEVER launch."""
    xml_p = _xml_and_cfg()[0]
    harness_root = tmp_path / "harness"
    src_repo = pathlib.Path(__file__).resolve().parents[1] / "src"
    h_man_sha = stage_harness(stage_package="navprobe_stage5", out_root=harness_root)
    h_man = harness_root / MANIFEST_NAME
    _, c_path, c_sha = _seg1_contract(tmp_path, h_man_sha)

    # Child script runs real CPU train loop (shifting seed on ALL_PR_s1001_r1 to inject a real mismatch) + verifies stripped PYTHONPATH!
    marker_dir = tmp_path / "launched_markers"
    marker_dir.mkdir()
    child_script = tmp_path / "fake_worker.py"
    child_script.write_text(
        textwrap.dedent(
            f"""
            import os, pathlib, sys
            assert "INJECTED_BAD_PATH" not in os.environ.get("PYTHONPATH", ""), "Inherited PYTHONPATH leaked!"
            sys.path.insert(0, {str(src_repo)!r})
            sys.path.insert(0, {str(src_repo.parent / "tests")!r})
            from cpu_backend import CpuMujocoBackend
            from navprobe_harness.cache_store import persist_cache_snapshot
            from navprobe_stage5.loops import execute_train_loop
            from navprobe_stage5.schema import GpuTelemetrySnapshot, Stage5Contract, TrainRunRecord, VramGuardVerdict

            item_id, pre_rel, pre_sha, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
            (pathlib.Path({str(marker_dir)!r}) / f"{{item_id}}.started").write_text("1")
            c = Stage5Contract.model_validate_json(pathlib.Path({str(c_path)!r}).read_text())
            plan = next(r for r in c.planned_train_runs if r.run_id == item_id)
            b = CpuMujocoBackend(pathlib.Path({str(xml_p)!r}), nworld=4)
            res = execute_train_loop(backend=b, run_id=item_id, seed=plan.seed, env_cfg=c.env, reward_cfg=c.reward, ppo_cfg=c.ppo, out_dir=out_dir)
            if item_id == "ALL_PR_s1001_r1":
                import numpy as np
                from navprobe_stage5.compare import load_npz_arrays
                from navprobe_stage5.io_utils import save_deterministic_npz, sha256_file
                ck_p = out_dir / res.checkpoint_rels["u02"]
                ck_d = {{k: v.copy() for k, v in load_npz_arrays(str(ck_p)).items()}}
                ck_d["param.log_std"][0] = np.nextafter(ck_d["param.log_std"][0], np.float32(np.inf))
                save_deterministic_npz(ck_p, ck_d)
                res.checkpoint_sha256s["u02"] = sha256_file(ck_p)
            px = persist_cache_snapshot(cache_dir=pathlib.Path(os.environ["XDG_CACHE_HOME"]), out_dir=out_dir, manifest_rel=f"cache_manifests/{{item_id}}_pre_x.tsv")
            pc = persist_cache_snapshot(cache_dir=pathlib.Path(os.environ["CUDA_CACHE_PATH"]), out_dir=out_dir, manifest_rel=f"cache_manifests/{{item_id}}_pre_c.tsv")
            tel = GpuTelemetrySnapshot(captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4", sm_clock_mhz=1, mem_clock_mhz=1, temp_c=40, power_w=20.0, gpu_util_pct=0, mem_used_mib=100.0, mem_free_mib=11000.0, mem_reserved_mib=900.0, mem_total_mib=12000.0, accounting_residual_mib=0.0, telemetry_ok=True, unavailable_fields=())
            vg = VramGuardVerdict(passed=True, host="diphtheria", phase="post_run", total_device_used_mib=100.0, total_device_free_mib=11000.0, wp_pool_highwater_mib=0.0, wp_pool_highwater_source="cpu", reasons=())
            rec = TrainRunRecord(
                run_id=plan.run_id, run_order=plan.run_order, segment=plan.segment, variant=plan.variant,
                seed=plan.seed, repeat=plan.repeat, process_uuid="p", pid=os.getpid(),
                start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
                contract_sha256={c_sha!r}, harness_source_manifest_sha256={h_man_sha!r},
                preflight_receipt_rel=pre_rel, preflight_receipt_sha256=pre_sha,
                cache_run_id="r", cache_cohort_id=plan.cache_cohort_id, cache_role=plan.cache_role,
                xdg_cache_init_entries=px.entries, cuda_cache_init_entries=pc.entries,
                xdg_cache_pre_sha256=px.tree_sha256, cuda_cache_pre_sha256=pc.tree_sha256,
                xdg_cache_pre_manifest_rel=px.manifest_rel, cuda_cache_pre_manifest_rel=pc.manifest_rel,
                xdg_cache_post_entries=px.entries, cuda_cache_post_entries=pc.entries,
                xdg_cache_post_sha256=px.tree_sha256, cuda_cache_post_sha256=pc.tree_sha256,
                xdg_cache_post_manifest_rel=px.manifest_rel, cuda_cache_post_manifest_rel=pc.manifest_rel,
                rollouts_npz_rel=res.rollouts_npz_rel, rollouts_npz_sha256=res.rollouts_npz_sha256,
                metrics_npz_rel=res.metrics_npz_rel, metrics_npz_sha256=res.metrics_npz_sha256,
                checkpoint_rels=res.checkpoint_rels, checkpoint_sha256s=res.checkpoint_sha256s,
                mj_overflow_union=0, mj_fatal_or_unknown_overflow_union=0,
                mj_overflow_summary=res.physical_witness.mj_overflow_summary,
                warp_error_union=0, all_finite=True, physical_witness=res.physical_witness,
                total_resets=res.total_resets, final_episode_indices=res.final_episode_indices,
                timing=res.timing, update_summaries=res.update_summaries,
                runtime_provenance=b.runtime_provenance(c.ppo), telemetry_pre=tel, telemetry_post=tel,
                vram_guard_post=vg, wp_pool_highwater_mib=0.0, passed=True,
            )
            (out_dir / "runs" / item_id / "run_record.json").write_text(rec.model_dump_json(indent=2))
            """
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "orch_out"
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = "INJECTED_BAD_PATH"
    try:
        with pytest.raises(OnlineStopGateError) as exc_info:
            run_segment(
                segment="seg1_none_and_pr", contract_path=c_path, expected_contract_sha256=c_sha,
                harness_root=harness_root, harness_manifest=h_man, expected_harness_manifest_sha256=h_man_sha,
                scratch_root=tmp_path / "scratch", assets_root=tmp_path, out_dir=out_dir,
                telemetry_fn=lambda _t: _clean_tel(), apps_fn=lambda: (),
                worker_cmd_override=lambda _m, iid, prel, psha: [sys.executable, str(child_script), iid, prel, psha, str(out_dir)],
                verify_venv_tree=False,
            )
    finally:
        if old_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pp

    # Verify stop verdict recorded exact completed prefix and skipped items, AND s2002 children NEVER ran!
    v_file = out_dir / "online_stop_verdict_seg1_none_and_pr.json"
    assert v_file.is_file()
    v = OnlineStopVerdict.model_validate_json(v_file.read_text(encoding="utf-8"))
    assert v.completed_items_before_stop == ("ALL_PR_s1001_r0", "ALL_PR_s1001_r1")
    assert v.unstarted_items_skipped == ("ALL_PR_s2002_r0", "ALL_PR_s2002_r1")
    assert exc_info.value.verdict == v
    started = sorted(p.name for p in marker_dir.iterdir())
    assert started == ["ALL_PR_s1001_r0.started", "ALL_PR_s1001_r1.started"]


def test_end_to_end_evaluator_and_coherent_tamper_counterexamples(tmp_path: pathlib.Path) -> None:
    """Full CPU archive passes evaluator, then forged passed=True, altered JSON return, swapped ID, & bad pin all fail."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _xml_and_cfg()
    b0 = CpuMujocoBackend(xml_p, nworld=4)
    init_qp = np.stack([generate_reset_state(b0.qpos0, b0.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    init_qv = np.stack([generate_reset_state(b0.qpos0, b0.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)
    init_p = tmp_path / "eval_init.npz"
    np.savez(init_p, qpos=init_qp, qvel=init_qv)
    env_pinned = env_cfg.model_copy(update={"eval_frozen_init_sha256": sha256_file(init_p)})

    seeds = (1001, 2002)
    variants: tuple[VariantId, ...] = ("NONE_W", "ALL_W", "ALL_PR")
    trains: list[PlannedTrainRun] = []
    evals: list[PlannedEvalRun] = []
    to, eo = 0, 0
    for var in variants:
        seg: Literal["seg1_none_and_pr", "seg2_all_w"] = "seg2_all_w" if var == "ALL_W" else "seg1_none_and_pr"
        first = True
        for s in seeds:
            for rep in ("r0", "r1"):
                rid = f"{var}_s{s}_{rep}"
                trains.append(PlannedTrainRun(run_order=to, run_id=rid, segment=seg, variant=var, seed=s, repeat=rep, cache_cohort_id=var, cache_role="cohort_first_empty" if first else "cohort_reuse"))
                first = False
                to += 1
                for eu in (1, 2):
                    evals.append(PlannedEvalRun(eval_order=eo, eval_id=f"eval_{rid}_u{eu:02d}", source_run_id=rid, source_variant=var, source_seed=s, source_repeat=rep, checkpoint_update=eu, cache_role="cohort_first_empty" if eo == 0 else "cohort_reuse"))
                    eo += 1

    contract = Stage5Contract(
        created_utc="2026-12-13T00:00:00Z", supersedes_contract_v1_sha256="0" * 64,
        supersedes_contract_v2_sha256="9" * 64, supersedes_contract_v3_sha256="8" * 64,
        supersedes_contract_v4_sha256="7" * 64, v4_halt_archive_sha256="6" * 64,
        harness_git_commit="test", harness_source_manifest_sha256="c" * 64,
        wheelhouse_sha256sums_sha256="d" * 64, venv_manifest_rel="v.json", venv_manifest_sha256="e" * 64,
        venv_files_tsv_rel="v.tsv", venv_files_tsv_sha256="f" * 64, venv_installed_tree_sha256="1" * 64,
        developmental_calibration_rel="d.json", developmental_calibration_sha256="2" * 64,
        training_seeds=seeds, bootstrap_resamples=400, env=env_pinned, reward=reward_cfg, ppo=ppo_cfg,
        host_limits=HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30, "seg2_all_w": 60, "seg3_heldout_eval": 30}),
        planned_train_runs=tuple(trains), planned_eval_runs=tuple(evals), scientific_scope_and_disclosures=("test",),
    )
    c_path = tmp_path / "contract.json"
    c_path.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    c_sha = sha256_file(c_path)
    out_dir = tmp_path / "archive"
    out_dir.mkdir()

    pre_shas: dict[str, tuple[str, str]] = {}
    for seg_name in ("seg1_none_and_pr", "seg2_all_w", "seg3_heldout_eval"):
        rel = f"host_preflight_diphtheria_{seg_name}.json"
        p_pre = out_dir / rel
        p_pre.write_text(json.dumps({
            "host": "diphtheria", "gpu_uuid": contract.host_limits.gpu_uuid, "segment": seg_name,
            "contract_sha256": c_sha, "harness_source_manifest_sha256": "c" * 64, "venv_installed_tree_sha256": "1" * 64,
        }), encoding="utf-8")
        pre_shas[seg_name] = (rel, sha256_file(p_pre))

    tel = _clean_tel()
    vg = VramGuardVerdict(passed=True, host="diphtheria", phase="post_run", total_device_used_mib=100.0, total_device_free_mib=11000.0, wp_pool_highwater_mib=0.0, wp_pool_highwater_source="cpu", reasons=())
    for tr in trains:
        b = CpuMujocoBackend(xml_p, nworld=4)
        tres = execute_train_loop(backend=b, run_id=tr.run_id, seed=tr.seed, env_cfg=env_pinned, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_dir)
        if tr.variant == "NONE_W" and tr.seed == 1001 and tr.repeat == "r1":
            from navprobe_stage5.io_utils import save_deterministic_npz
            ck_p = out_dir / tres.checkpoint_rels["u02"]
            ck_d = {k: v.copy() for k, v in load_npz_arrays(str(ck_p)).items()}
            ck_d["param.log_std"][0] = np.nextafter(ck_d["param.log_std"][0], np.float32(np.inf))
            save_deterministic_npz(ck_p, ck_d)
            tres.checkpoint_sha256s["u02"] = sha256_file(ck_p)
        pre_rel, pre_sha = pre_shas[tr.segment]
        trec = TrainRunRecord(
            run_id=tr.run_id, run_order=tr.run_order, segment=tr.segment, variant=tr.variant,
            seed=tr.seed, repeat=tr.repeat, process_uuid="p", pid=1,
            start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            contract_sha256=c_sha, harness_source_manifest_sha256="c" * 64,
            preflight_receipt_rel=pre_rel, preflight_receipt_sha256=pre_sha,
            cache_run_id="r", cache_cohort_id=tr.cache_cohort_id, cache_role=tr.cache_role,
            xdg_cache_init_entries=0, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_pre_manifest_rel="m", cuda_cache_pre_manifest_rel="m",
            xdg_cache_post_entries=0, cuda_cache_post_entries=0,
            xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_manifest_rel="m", cuda_cache_post_manifest_rel="m",
            rollouts_npz_rel=tres.rollouts_npz_rel, rollouts_npz_sha256=tres.rollouts_npz_sha256,
            metrics_npz_rel=tres.metrics_npz_rel, metrics_npz_sha256=tres.metrics_npz_sha256,
            checkpoint_rels=tres.checkpoint_rels, checkpoint_sha256s=tres.checkpoint_sha256s,
            mj_overflow_union=0, mj_fatal_or_unknown_overflow_union=0,
            mj_overflow_summary=tres.physical_witness.mj_overflow_summary,
            warp_error_union=0, all_finite=True, physical_witness=tres.physical_witness,
            total_resets=tres.total_resets, final_episode_indices=tres.final_episode_indices,
            timing=tres.timing, update_summaries=tres.update_summaries,
            runtime_provenance=b.runtime_provenance(ppo_cfg), telemetry_pre=tel, telemetry_post=tel,
            vram_guard_post=vg, wp_pool_highwater_mib=0.0, passed=True,
        )
        (out_dir / "runs" / tr.run_id / "run_record.json").write_text(trec.model_dump_json(indent=2), encoding="utf-8")

    for ev in evals:
        b = CpuMujocoBackend(xml_p, nworld=4)
        ckpt_p = out_dir / "runs" / ev.source_run_id / f"ckpt_u{ev.checkpoint_update:02d}.npz"
        eres = execute_eval_loop(backend=b, eval_id=ev.eval_id, checkpoint_path=ckpt_p, init_qpos=init_qp, init_qvel=init_qv, env_cfg=env_pinned, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_dir)
        pre_rel, pre_sha = pre_shas[ev.segment]
        erec = EvalRunRecord(
            eval_id=ev.eval_id, eval_order=ev.eval_order, source_run_id=ev.source_run_id,
            source_variant=ev.source_variant, source_seed=ev.source_seed, source_repeat=ev.source_repeat,
            checkpoint_update=ev.checkpoint_update, checkpoint_sha256=sha256_file(ckpt_p),
            process_uuid="p", pid=1, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            contract_sha256=c_sha, harness_source_manifest_sha256="c" * 64,
            preflight_receipt_rel=pre_rel, preflight_receipt_sha256=pre_sha,
            eval_frozen_init_sha256=env_pinned.eval_frozen_init_sha256, cache_run_id="r",
            cache_cohort_id=ev.cache_cohort_id, cache_role=ev.cache_role,
            xdg_cache_init_entries=0, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_pre_manifest_rel="m", cuda_cache_pre_manifest_rel="m",
            xdg_cache_post_entries=0, cuda_cache_post_entries=0,
            xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_manifest_rel="m", cuda_cache_post_manifest_rel="m",
            eval_trace_npz_rel=eres.eval_trace_npz_rel, eval_trace_npz_sha256=eres.eval_trace_npz_sha256,
            mj_overflow_union=0, mj_fatal_or_unknown_overflow_union=0,
            mj_overflow_summary=eres.physical_witness.mj_overflow_summary,
            warp_error_union=0, all_finite=True, physical_witness=eres.physical_witness,
            mean_return=eres.mean_return, median_return=eres.median_return, std_return=eres.std_return,
            mean_episode_length=eres.mean_episode_length, terminated_fraction=eres.terminated_fraction,
            eval_wall_s=eres.eval_wall_s, runtime_provenance=b.runtime_provenance(ppo_cfg),
            telemetry_pre=tel, telemetry_post=tel, vram_guard_post=vg, wp_pool_highwater_mib=0.0, passed=True,
        )
        (out_dir / "evals" / ev.eval_id / "eval_record.json").write_text(erec.model_dump_json(indent=2), encoding="utf-8")

    verdict = evaluate_stage5_archive(
        contract_path=c_path, out_dir=out_dir, assets_root=tmp_path, verify_cache_chains=False, check_gpu_runtime_pins=False
    )
    assert verdict.required_exactness_all_passed is True
    assert verdict.none_w_repeat_diverged_count == 1 and verdict.none_w_repeat_exact_count == 1
    assert set(verdict.pairwise_comparisons[0].checkpoint_cmps.keys()) == {"u00", "u01", "u02"}
    assert set(verdict.pairwise_comparisons[0].eval_trace_cmps.keys()) == {"u01", "u02"}
    assert verdict.retrospective_fixed_wall_screen.is_retrospective_screen_from_fixed_update_runs is True

    # Tamper 1: Forged passed=True when mj_overflow_union=1 -> MUST fail closed!
    t1 = tmp_path / "tamper1"
    shutil.copytree(out_dir, t1)
    p1 = t1 / "runs" / "ALL_W_s1001_r0" / "run_record.json"
    d1 = json.loads(p1.read_text())
    d1["mj_overflow_union"] = 1
    p1.write_text(json.dumps(d1))
    with pytest.raises(ValueError, match="Forged or inconsistent passed=True"):
        evaluate_stage5_archive(contract_path=c_path, out_dir=t1, assets_root=tmp_path, verify_cache_chains=False, check_gpu_runtime_pins=False)

    # Tamper 2: Altered JSON mean_return with unchanged raw eval_trace.npz -> MUST fail closed!
    t2 = tmp_path / "tamper2"
    shutil.copytree(out_dir, t2)
    p2 = t2 / "evals" / "eval_ALL_W_s1001_r0_u02" / "eval_record.json"
    d2 = json.loads(p2.read_text())
    d2["mean_return"] = d2["mean_return"] + 5.0
    p2.write_text(json.dumps(d2))
    with pytest.raises(ValueError, match="disagrees with raw recomputed"):
        evaluate_stage5_archive(contract_path=c_path, out_dir=t2, assets_root=tmp_path, verify_cache_chains=False, check_gpu_runtime_pins=False)

    # Tamper 3: Swapped seed identity -> MUST fail closed!
    t3 = tmp_path / "tamper3"
    shutil.copytree(out_dir, t3)
    p3 = t3 / "runs" / "ALL_W_s1001_r0" / "run_record.json"
    d3 = json.loads(p3.read_text())
    d3["seed"] = 9999
    p3.write_text(json.dumps(d3))
    with pytest.raises(ValueError, match="identity/plan mismatch"):
        evaluate_stage5_archive(contract_path=c_path, out_dir=t3, assets_root=tmp_path, verify_cache_chains=False, check_gpu_runtime_pins=False)

    # Tamper 4: Wrong runtime pin (torch_cuda_available=True) -> MUST fail closed!
    t4 = tmp_path / "tamper4"
    shutil.copytree(out_dir, t4)
    p4 = t4 / "runs" / "ALL_W_s1001_r0" / "run_record.json"
    d4 = json.loads(p4.read_text())
    d4["runtime_provenance"]["torch_cuda_available"] = True
    p4.write_text(json.dumps(d4))
    with pytest.raises(ValueError, match="torch_cuda_available must be False"):
        evaluate_stage5_archive(contract_path=c_path, out_dir=t4, assets_root=tmp_path, verify_cache_chains=False, check_gpu_runtime_pins=False)
