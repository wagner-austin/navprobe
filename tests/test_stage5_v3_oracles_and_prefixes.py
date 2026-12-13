"""Stage 5 v3 behavioral counterexample tests: contact/geometry oracle, strict schemas, prefixes, SIGTERM, and r0 online gate."""

from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from navprobe_stage5.checkpoint_audit import (
    verify_checkpoint_strict_schema,
    verify_telemetry_and_vram_recomputed,
)
from navprobe_stage5.compare import load_npz_arrays
from navprobe_stage5.contact_oracle import verify_contact_csr_and_cpu_kinematic_oracle
from navprobe_stage5.cpu_backend import CpuMujocoBackend
from navprobe_stage5.env_spec import generate_reset_state
from navprobe_stage5.eval_loop import execute_eval_loop
from navprobe_stage5.eval_witness import REQUIRED_EVAL_TRACE_KEYS, verify_eval_trace_physical_witness
from navprobe_stage5.io_utils import HealthAbortError, save_deterministic_npz, sha256_file
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.online_gates import check_online_required_train_edges
from navprobe_stage5.schema import (
    EMPTY_CACHE_TREE_SHA256,
    EnvConfig,
    FailureReceipt,
    GpuTelemetrySnapshot,
    HostLimits,
    PlannedTrainRun,
    PpoConfig,
    RewardConfig,
    RuntimeProvenanceRecord,
    Stage5Contract,
    TrainRunRecord,
    VramGuardVerdict,
)
from navprobe_stage5.sim_backend import ResumableSimState, StepResult, resolve_wheel_scene_xml
from navprobe_stage5.witness import REQUIRED_TRAIN_ROLLOUT_KEYS, verify_train_rollouts_physical_witness


def _setup_small_env() -> tuple[pathlib.Path, EnvConfig, PpoConfig, RewardConfig]:
    tmp = EnvConfig(
        scene_xml_sha256="", nworld=4, rollout_steps_per_update=6, num_updates=2,
        checkpoint_updates=(0, 1, 2), eval_nworld=4, eval_horizon_steps=6,
        eval_frozen_init_rel="eval_init.npz", eval_frozen_init_sha256="b" * 64,
        eval_checkpoint_updates=(2,), train_contact_witness_cadence=1, eval_contact_witness_cadence=1,
    )
    xml_p = resolve_wheel_scene_xml(tmp)
    return xml_p, tmp.model_copy(update={"scene_xml_sha256": sha256_file(xml_p)}), PpoConfig(minibatch_size=12, ppo_epochs=2), RewardConfig()


def test_contact_oracle_rejects_wrong_world_bogus_pair_and_dropped_deep_contact(tmp_path: pathlib.Path) -> None:
    """CPU contact/kinematic oracle passes clean runs and rejects wrong-world, bogus-pair, & dropped deep contacts."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _setup_small_env()
    b = CpuMujocoBackend(xml_p, nworld=4)
    tres = execute_train_loop(
        backend=b, run_id="clean", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path
    )
    assert tres.physical_witness.passed is True and tres.physical_witness.contact_csr_ok is True

    arrs = load_npz_arrays(str(tmp_path / tres.rollouts_npz_rel))
    n_steps = env_cfg.num_updates * env_cfg.rollout_steps_per_update
    qp_coll = arrs["qpos_coll"].reshape(n_steps, 4, 28).astype(np.float32)
    c_off = arrs["contact_offsets"].astype(np.int32)
    c_wid = arrs["contact_worldid_flat"].astype(np.int32)
    c_geom = arrs["contact_geom_flat"].astype(np.int32)
    pw_ncon = arrs["per_world_ncon"].reshape(n_steps, 4).astype(np.int32)
    nacon = arrs["nacon_next"].reshape(n_steps).astype(np.int32)

    # 1. Wrong-world attribution: float world 1 up +0.5 m in air while keeping its foot-floor contacts -> MUST FAIL!
    qp_wrong_w = qp_coll.copy()
    qp_wrong_w[0, 1, 2] += np.float32(0.50)
    res_wrong = verify_contact_csr_and_cpu_kinematic_oracle(
        xml_path=xml_p, qpos_coll_flat=qp_wrong_w, contact_offsets=c_off,
        contact_worldid_flat=c_wid, contact_geom_flat=c_geom,
        per_world_ncon_flat=pw_ncon, nacon_flat=nacon, env_cfg=env_cfg, cadence_steps=1,
    )
    assert res_wrong.csr_ok is False and any("contact_geometry_inconsistent" in e for e in res_wrong.errors)

    # 2. Bogus geom pair (floor geom 0 with head geom 2 while standing) -> MUST FAIL!
    c_geom_bogus = c_geom.copy()
    c_geom_bogus[0] = np.asarray([0, 2], dtype=np.int32)
    res_bogus = verify_contact_csr_and_cpu_kinematic_oracle(
        xml_path=xml_p, qpos_coll_flat=qp_coll, contact_offsets=c_off,
        contact_worldid_flat=c_wid, contact_geom_flat=c_geom_bogus,
        per_world_ncon_flat=pw_ncon, nacon_flat=nacon, env_cfg=env_cfg, cadence_steps=1,
    )
    assert res_bogus.csr_ok is False and any("contact_geometry_inconsistent" in e for e in res_bogus.errors)

    # 3. Dropped deep contact: sink world 0 by -0.05 m (deep floor penetration) and zero out world 0 contacts -> MUST FAIL!
    qp_deep = qp_coll.copy()
    qp_deep[0, 0, 2] -= np.float32(0.05)
    c0, c1 = int(c_off[0]), int(c_off[1])
    keep = np.ones(c_wid.shape[0], dtype=np.bool_)
    keep[c0:c1] = c_wid[c0:c1] != 0
    dropped = int(np.count_nonzero(~keep[c0:c1]))
    c_off_drop = c_off.copy()
    c_off_drop[1:] -= dropped
    nacon_drop = nacon.copy()
    nacon_drop[0] -= dropped
    pw_drop = pw_ncon.copy()
    pw_drop[0, 0] = 0
    res_drop = verify_contact_csr_and_cpu_kinematic_oracle(
        xml_path=xml_p, qpos_coll_flat=qp_deep, contact_offsets=c_off_drop,
        contact_worldid_flat=c_wid[keep], contact_geom_flat=c_geom[keep],
        per_world_ncon_flat=pw_drop, nacon_flat=nacon_drop, env_cfg=env_cfg, cadence_steps=1,
    )
    assert res_drop.csr_ok is False and res_drop.missing_deep_contact_count >= 1


def test_eval_health_abort_train_exception_and_sigterm_complete_prefixes(tmp_path: pathlib.Path) -> None:
    """Verify immediate ALL eval health abort, train exception complete prefix, and monitored SIGTERM prefix persistence."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _setup_small_env()
    b0 = CpuMujocoBackend(xml_p, nworld=4)
    execute_train_loop(backend=b0, run_id="seed_r0", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path)
    iqp = np.stack([generate_reset_state(b0.qpos0, b0.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    iqv = np.stack([generate_reset_state(b0.qpos0, b0.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)

    # 1. Eval fail-fast health abort at step 2 -> stops at step 2, never runs 3..5, reopened prefix has ALL 24 eval keys!
    inner_ev = CpuMujocoBackend(xml_p, nworld=4)

    class _EvalOverflowAtStep2:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def qpos0(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
            return inner_ev.qpos0

        @property
        def nq(self) -> int:
            return inner_ev.nq

        @property
        def nv(self) -> int:
            return inner_ev.nv

        @property
        def nu(self) -> int:
            return inner_ev.nu

        @property
        def nworld(self) -> int:
            return inner_ev.nworld

        @property
        def compile_and_capture_wall_s(self) -> float:
            return 0.0

        @property
        def effective_model_options_sha256(self) -> str:
            return inner_ev.effective_model_options_sha256

        def reset_all(
            self, qpos: np.ndarray[tuple[int, ...], np.dtype[np.float32]], qvel: np.ndarray[tuple[int, ...], np.dtype[np.float32]]
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner_ev.reset_all(qpos, qvel)

        def reset_worlds(
            self,
            mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
            qpos_reset: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
            qvel_reset: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner_ev.reset_worlds(mask, qpos_reset, qvel_reset)

        def snapshot_resumable_state(self) -> ResumableSimState:
            return inner_ev.snapshot_resumable_state()

        def restore_resumable_state(
            self, state: ResumableSimState
        ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
            return inner_ev.restore_resumable_state(state)

        def step(self, ctrl: np.ndarray[tuple[int, ...], np.dtype[np.float32]], frame_skip: int) -> StepResult:
            r = inner_ev.step(ctrl, frame_skip)
            i = self.calls
            self.calls += 1
            if i == 2:
                return StepResult(
                    qpos=r.qpos, qvel=r.qvel, qacc=r.qacc, qpos_coll=r.qpos_coll,
                    nefc=r.nefc, nacon=r.nacon, contact_worldid=r.contact_worldid,
                    contact_geom=r.contact_geom, per_world_ncon=r.per_world_ncon,
                    per_world_mj_overflow=np.asarray([1, 0, 0, 0], dtype=np.int32),
                    substep_mj_overflow_or=np.asarray([1, 0, 0, 0], dtype=np.int32),
                    substep_warp_error_or=r.substep_warp_error_or, mj_overflow_mask=1, warp_error_mask=0,
                )
            return r

        def wp_pool_highwater_mib(self) -> tuple[float, str]:
            return 0.0, "fake"

        def runtime_provenance(self, p: PpoConfig) -> RuntimeProvenanceRecord:
            return inner_ev.runtime_provenance(p)

        def close(self) -> None:
            return None

    ev_bad = _EvalOverflowAtStep2()
    with pytest.raises(HealthAbortError, match="eval_health_abort_t2"):
        execute_eval_loop(
            backend=ev_bad, eval_id="ev_abort", checkpoint_path=tmp_path / "runs" / "seed_r0" / "ckpt_u02.npz",
            init_qpos=iqp, init_qvel=iqv, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
            out_dir=tmp_path, fail_fast_on_health=True,
        )
    assert ev_bad.calls == 3  # Halted at step 2; steps 3..5 NEVER executed!
    ev_pref_p = tmp_path / "evals" / "ev_abort" / "prefixes" / "eval_partial_abort_t002.npz"
    assert ev_pref_p.is_file()
    ev_pref = load_npz_arrays(str(ev_pref_p))
    assert set(ev_pref.keys()) == REQUIRED_EVAL_TRACE_KEYS
    assert ev_pref["qpos_next"].shape == (3, 4, 28)
    ev_rec = FailureReceipt.model_validate_json((tmp_path / "evals" / "ev_abort" / "failure_receipt.json").read_text())
    assert ev_rec.partial_steps_completed == 3

    # 2. Train ordinary exception at step 2 -> persists COMPLETE prefix with all RL/reset/contact fields!
    inner_tr = CpuMujocoBackend(xml_p, nworld=4)

    class _TrainCrashAtStep2(_EvalOverflowAtStep2):
        def __init__(self) -> None:
            super().__init__()
            self._inner = inner_tr

        def step(self, ctrl: np.ndarray[tuple[int, ...], np.dtype[np.float32]], frame_skip: int) -> StepResult:
            if self.calls == 2:
                raise RuntimeError("injected_sim_exception_step2")
            self.calls += 1
            return self._inner.step(ctrl, frame_skip)

    tr_bad = _TrainCrashAtStep2()
    with pytest.raises(RuntimeError, match="injected_sim_exception_step2"):
        execute_train_loop(
            backend=tr_bad, run_id="tr_exc", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path
        )
    tr_pref_p = tmp_path / "runs" / "tr_exc" / "prefixes" / "partial_exc_u00_t02.npz"
    assert tr_pref_p.is_file()
    tr_pref = load_npz_arrays(str(tr_pref_p))
    # Every per-step train field (all 30 keys minus update-end next_values) MUST be present!
    assert set(tr_pref.keys()) == (REQUIRED_TRAIN_ROLLOUT_KEYS - {"next_values"})
    assert tr_pref["raw_actions"].shape == (2, 4, 21) and tr_pref["log_probs"].shape == (2, 4)

    # 3. Monitored SIGTERM graceful stop in a real OS subprocess -> persists complete prefix + failure receipt!
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    ready_file = tmp_path / "child_ready.flag"
    sig_script = tmp_path / "sigterm_child.py"
    sig_script.write_text(
        textwrap.dedent(
            f"""
            import pathlib, time
            from navprobe_stage5.cpu_backend import CpuMujocoBackend
            from navprobe_stage5.loops import execute_train_loop
            from navprobe_stage5.schema import EnvConfig, PpoConfig, RewardConfig

            xml_p = pathlib.Path({str(xml_p)!r})
            inner = CpuMujocoBackend(xml_p, nworld=4)
            class _SlowBackend(CpuMujocoBackend):
                def step(self, ctrl, frame_skip):
                    r = super().step(ctrl, frame_skip)
                    pathlib.Path({str(ready_file)!r}).write_text("ready")
                    time.sleep(0.15)
                    return r
            env_cfg = EnvConfig(scene_xml_sha256={sha256_file(xml_p)!r}, nworld=4, rollout_steps_per_update=20, num_updates=2, checkpoint_updates=(0, 2), eval_frozen_init_rel="x", eval_frozen_init_sha256="b"*64)
            execute_train_loop(backend=_SlowBackend(xml_p, nworld=4), run_id="sig_run", seed=1001, env_cfg=env_cfg, reward_cfg=RewardConfig(), ppo_cfg=PpoConfig(minibatch_size=20, ppo_epochs=1), out_dir=pathlib.Path({str(tmp_path)!r}))
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(src_root)
    proc = subprocess.Popen([sys.executable, str(sig_script)], env=env)
    t_wait0 = time.monotonic()
    while not ready_file.is_file() and (time.monotonic() - t_wait0) < 10.0:
        time.sleep(0.02)
    assert ready_file.is_file()
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=10.0)
    assert rc != 0
    sig_rec_p = tmp_path / "runs" / "sig_run" / "failure_receipt.json"
    assert sig_rec_p.is_file()
    sig_rec = FailureReceipt.model_validate_json(sig_rec_p.read_text())
    assert "sigterm_received" in sig_rec.reason and sig_rec.partial_prefix_rel is not None
    assert (tmp_path / sig_rec.partial_prefix_rel).is_file()


def test_strict_schema_reset_init_vram_metrics_and_r0_online_gate_counterexamples(tmp_path: pathlib.Path) -> None:
    """Reject missing RL key, malformed u00/u01 checkpoint, broken continuity, bad eval init, forged VRAM, & bad ALL r0."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _setup_small_env()
    b = CpuMujocoBackend(xml_p, nworld=4)
    tres = execute_train_loop(backend=b, run_id="r0", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path)
    roll = load_npz_arrays(str(tmp_path / tres.rollouts_npz_rel))
    met = load_npz_arrays(str(tmp_path / tres.metrics_npz_rel))

    # 1. Missing RL field (raw_actions deleted) -> ValueError!
    roll_missing = {k: v for k, v in roll.items() if k != "raw_actions"}
    with pytest.raises(ValueError, match="rollouts.npz key mismatch"):
        verify_train_rollouts_physical_witness(
            arrays=roll_missing, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
            nworld=4, num_updates=2, xml_path=xml_p, seed=1001, qpos0=b.qpos0,
        )

    # 2. Malformed checkpoints: u01 missing opt.log_std.step AND u00 carrying unexpected opt.log_std.step!
    ck0 = load_npz_arrays(str(tmp_path / tres.checkpoint_rels["u00"]))
    ck1 = load_npz_arrays(str(tmp_path / tres.checkpoint_rels["u01"]))
    verify_checkpoint_strict_schema(arrays=ck0, update_idx=0, ppo_cfg=ppo_cfg, nworld=4, label="u00_ok")
    verify_checkpoint_strict_schema(arrays=ck1, update_idx=1, ppo_cfg=ppo_cfg, nworld=4, label="u01_ok")
    with pytest.raises(ValueError, match="key mismatch"):
        verify_checkpoint_strict_schema(
            arrays={k: v for k, v in ck1.items() if k != "opt.log_std.step"},
            update_idx=1, ppo_cfg=ppo_cfg, nworld=4, label="u01_bad",
        )
    ck0_extra = dict(ck0)
    ck0_extra["opt.log_std.step"] = np.asarray([1], dtype=np.int64)
    with pytest.raises(ValueError, match="key mismatch"):
        verify_checkpoint_strict_schema(arrays=ck0_extra, update_idx=0, ppo_cfg=ppo_cfg, nworld=4, label="u00_bad")

    # 3. Broken transition continuity across update boundary -> witness fails!
    roll_disc = {k: v.copy() for k, v in roll.items()}
    roll_disc["qpos_pre"][1, 0, 0, 0] = np.nextafter(roll_disc["qpos_pre"][1, 0, 0, 0], np.float32(np.inf))
    v_disc = verify_train_rollouts_physical_witness(
        arrays=roll_disc, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        nworld=4, num_updates=2, xml_path=xml_p, seed=1001, qpos0=b.qpos0,
    )
    assert v_disc.passed is False and v_disc.reset_continuity_ok is False

    # 4. Altered update_summary mean_step_reward with unchanged raw rollouts -> witness fails!
    bad_sum = list(tres.update_summaries)
    bad_sum[0] = bad_sum[0].model_copy(update={"mean_step_reward": bad_sum[0].mean_step_reward + 1.0})
    v_met = verify_train_rollouts_physical_witness(
        arrays=roll, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        nworld=4, num_updates=2, xml_path=xml_p, seed=1001, qpos0=b.qpos0,
        expected_update_summaries=bad_sum, metrics_npz=met,
    )
    assert v_met.passed is False and any("mean_step_reward_mismatch" in e for e in v_met.errors)

    # 5. Mismatched frozen eval init asset -> witness fails!
    iqp = np.stack([generate_reset_state(b.qpos0, b.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    iqv = np.stack([generate_reset_state(b.qpos0, b.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)
    eres = execute_eval_loop(
        backend=CpuMujocoBackend(xml_p, nworld=4), eval_id="ev_init_chk",
        checkpoint_path=tmp_path / tres.checkpoint_rels["u02"],
        init_qpos=iqp, init_qvel=iqv, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path,
    )
    bad_iqp = iqp.copy()
    bad_iqp[0, 2] += np.float32(0.02)
    v_ev, _, _, _, _, _ = verify_eval_trace_physical_witness(
        arrays=load_npz_arrays(str(tmp_path / eres.eval_trace_npz_rel)),
        env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, nworld=4, xml_path=xml_p,
        expected_init_qpos=bad_iqp, expected_init_qvel=iqv,
    )
    assert v_ev.passed is False and any("eval_init_qpos_disagrees" in e for e in v_ev.errors)

    # 6. Forged vram_guard_post.passed=True when raw mem_used_mib exceeds 10240 MiB -> MUST FAIL!
    lim = HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30})
    tel_ok = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=lim.gpu_uuid, sm_clock_mhz=1200, mem_clock_mhz=6000,
        temp_c=40, power_w=20.0, gpu_util_pct=0, mem_used_mib=100.0, mem_free_mib=11000.0, mem_reserved_mib=900.0,
        mem_total_mib=12000.0, accounting_residual_mib=0.0, telemetry_ok=True, unavailable_fields=(),
    )
    tel_over = tel_ok.model_copy(update={"mem_used_mib": 10800.0, "mem_free_mib": 300.0})
    vg_forged = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_run", total_device_used_mib=10800.0,
        total_device_free_mib=300.0, wp_pool_highwater_mib=500.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
    )
    with pytest.raises(ValueError, match="recomputed post_run VRAM guard failed"):
        verify_telemetry_and_vram_recomputed(
            label="forged_vram", limits=lim, telemetry_pre=tel_ok, telemetry_post=tel_over,
            vram_guard_post=vg_forged, wp_pool_highwater_mib=500.0, check_gpu_uuid=True,
        )

    # 7. Online pre-expansion gate on ALL_PR r0 with NO peer yet -> rejects bad VRAM BEFORE r1 launches!
    plan_r0 = PlannedTrainRun(
        run_order=0, run_id="r0", segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r0",
        cache_cohort_id="ALL_PR", cache_role="cohort_first_empty",
    )
    contract = Stage5Contract(
        created_utc="2026-12-13T00:00:00Z", supersedes_contract_v1_sha256="0" * 64,
        supersedes_contract_v2_sha256="9" * 64, harness_git_commit="t", harness_source_manifest_sha256="a" * 64,
        wheelhouse_sha256sums_sha256="b" * 64, venv_manifest_rel="v", venv_manifest_sha256="c" * 64,
        venv_files_tsv_rel="t", venv_files_tsv_sha256="d" * 64, venv_installed_tree_sha256="e" * 64,
        developmental_calibration_rel="d", developmental_calibration_sha256="f" * 64,
        training_seeds=(1001,), env=env_cfg, reward=reward_cfg, ppo=ppo_cfg, host_limits=lim,
        planned_train_runs=(plan_r0,), planned_eval_runs=(), scientific_scope_and_disclosures=("t",),
    )
    bad_rec = TrainRunRecord(
        run_id="r0", run_order=0, segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r0",
        process_uuid="p", pid=1, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
        contract_sha256="0" * 64, harness_source_manifest_sha256="a" * 64,
        preflight_receipt_rel="p.json", preflight_receipt_sha256="0" * 64, cache_run_id="r",
        cache_cohort_id="ALL_PR", cache_role="cohort_first_empty",
        xdg_cache_init_entries=0, cuda_cache_init_entries=0,
        xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_pre_manifest_rel="m", cuda_cache_pre_manifest_rel="m",
        xdg_cache_post_entries=0, cuda_cache_post_entries=0,
        xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_post_manifest_rel="m", cuda_cache_post_manifest_rel="m",
        rollouts_npz_rel=tres.rollouts_npz_rel, rollouts_npz_sha256=tres.rollouts_npz_sha256,
        metrics_npz_rel=tres.metrics_npz_rel, metrics_npz_sha256=tres.metrics_npz_sha256,
        checkpoint_rels=tres.checkpoint_rels, checkpoint_sha256s=tres.checkpoint_sha256s,
        mj_overflow_union=0, warp_error_union=0, all_finite=True, physical_witness=tres.physical_witness,
        total_resets=tres.total_resets, final_episode_indices=tres.final_episode_indices,
        timing=tres.timing, update_summaries=tres.update_summaries,
        runtime_provenance=b.runtime_provenance(ppo_cfg), telemetry_pre=tel_ok, telemetry_post=tel_over,
        vram_guard_post=vg_forged, wp_pool_highwater_mib=500.0, passed=True,
    )
    with pytest.raises(ValueError, match="recomputed post_run VRAM guard failed"):
        check_online_required_train_edges(
            completed_plan=plan_r0, completed_rec=bad_rec, contract=contract, out_dir=tmp_path,
            segment="seg1_none_and_pr", completed_items=["r0"], remaining_items=["r1"],
        )
