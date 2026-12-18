"""Fresh-process receipts, Adam step observation, closed-loop feedback, and failure-prefix tests for Stage 5 extension."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import textwrap
from typing import Literal

import numpy as np
import pytest
import torch
from cpu_backend import CpuMujocoBackend
from cuda_extension_fixtures import (
    make_extension,
    setup_isolated_cache_env,
    small_contract_and_u00,
    write_extension_preflight,
)
from navprobe_harness.staging import stage_harness
from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.cuda_extension_schema import CudaExtensionTrainRunRecord
from navprobe_stage5.cuda_worker import run_cuda_extension_train_live
from navprobe_stage5.io_utils import HealthAbortError, sha256_file
from navprobe_stage5.learner_runtime import (
    DiskLearnerStateObserver,
    LearnerRuntimeConfig,
    restore_u00_checkpoint_without_adam,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    LearnerStepObservation,
    RolloutBatch,
    run_ppo_update,
)
from navprobe_stage5.schema import (
    FailureReceipt,
    PpoConfig,
    RuntimeProvenanceRecord,
)
from navprobe_stage5.sim_backend import ResumableSimState, StepResult
from stage5_receipt_fixtures import clean_telemetry


def test_fresh_process_extension_receipt_and_optimizer_step_observation(
    tmp_path: pathlib.Path,
) -> None:
    """Two fresh processes produce bit-identical raw learner states, receipts, and valid Adam recurrences."""
    harness_root = tmp_path / "staged"
    h_sha = stage_harness(stage_package="navprobe_stage5", out_root=harness_root)
    xml_p, contract, c_path, c_sha, _, u00_sha = small_contract_and_u00(tmp_path)

    src_tests = pathlib.Path(__file__).resolve().parent
    runner = tmp_path / "run_ext_fresh.py"
    runner.write_text(
        textwrap.dedent(
            f"""
            import pathlib, sys
            sys.path.insert(0, {str(src_tests)!r})
            from cpu_backend import CpuMujocoBackend
            from navprobe_stage5.cuda_extension_schema import Stage5CudaLearnerExtension
            from navprobe_stage5.cuda_worker import run_cuda_extension_train_live
            from navprobe_stage5.io_utils import sha256_file
            from navprobe_stage5.schema import Stage5Contract
            from stage5_receipt_fixtures import clean_telemetry

            c_path, ext_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
            pre_rel, pre_sha = sys.argv[3], sys.argv[4]
            scratch, assets = pathlib.Path(sys.argv[5]), pathlib.Path(sys.argv[6])
            out_dir, xml_p = pathlib.Path(sys.argv[7]), pathlib.Path(sys.argv[8])

            contract = Stage5Contract.model_validate_json(c_path.read_text(encoding="utf-8"))
            ext = Stage5CudaLearnerExtension.model_validate_json(ext_path.read_text(encoding="utf-8"))
            rec = run_cuda_extension_train_live(
                contract=contract,
                contract_sha=sha256_file(c_path),
                extension=ext,
                extension_sha=sha256_file(ext_path),
                harness_sha={h_sha!r},
                preflight_rel=pre_rel,
                preflight_sha=pre_sha,
                scratch_root=scratch,
                assets_root=assets,
                out_dir=out_dir,
                backend_factory=lambda env_c: CpuMujocoBackend(xml_p, nworld=env_c.nworld),
                telemetry_fn=lambda _u, _t: clean_telemetry(),
            )
            assert rec.passed is True
            """
        ),
        encoding="utf-8",
    )

    records: list[CudaExtensionTrainRunRecord] = []
    out_dirs: list[pathlib.Path] = []
    for rep in ("r0", "r1"):
        rep_lit: Literal["r0", "r1"] = "r0" if rep == "r0" else "r1"
        run_id = f"ALL_PR_s1001_{rep}_ext"
        ext = make_extension(
            contract=contract,
            contract_sha=c_sha,
            harness_sha=h_sha,
            u00_sha=u00_sha,
            learner_device="cpu",
            run_id=run_id,
            repeat=rep_lit,
        )
        ext_p = tmp_path / f"ext_{rep}.json"
        ext_p.write_text(ext.model_dump_json(indent=2) + "\n", encoding="utf-8")
        out_dir = tmp_path / f"out_{rep}"
        scratch = tmp_path / f"scratch_{rep}"
        pre_rel, pre_sha = write_extension_preflight(
            out_dir=out_dir, contract=contract, contract_sha=c_sha, ext=ext
        )
        cache_env = setup_isolated_cache_env(scratch, contract.host_limits.host, ext.cache_cohort_id)
        proc = subprocess.run(
            [
                sys.executable,
                str(runner),
                str(c_path),
                str(ext_p),
                pre_rel,
                pre_sha,
                str(scratch),
                str(tmp_path / "assets"),
                str(out_dir),
                str(xml_p),
            ],
            env={
                "PATH": os.environ["PATH"],
                "PYTHONPATH": str(harness_root / "src"),
                "PYTHONNOUSERSITE": "1",
                **cache_env,
            },
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        rec_p = out_dir / "runs" / run_id / "cuda_extension_run_record.json"
        rec = CudaExtensionTrainRunRecord.model_validate_json(rec_p.read_text(encoding="utf-8"))
        records.append(rec)
        out_dirs.append(out_dir)

    r0, r1 = records
    assert r0.pid != r1.pid and r0.process_uuid != r1.process_uuid
    assert r0.requested_learner_device == "cpu" and r0.actual_learner_device == "cpu"
    assert r0.optimizer_flags.foreach is False and r0.optimizer_flags.fused is False
    assert r0.optimizer_flags.capturable is False and r0.optimizer_flags.grad_clip_foreach is False
    assert r0.learner_optimizer_step_count == 8
    assert len(r0.learner_optimizer_step_rels) == 8
    assert set(r0.learner_update_rels.keys()) == {"u01", "u02"}
    assert len(r0.loaded_library_sha256_pre) > 0
    assert len(r0.loaded_library_sha256_post) > 0
    u01_meta = load_npz_arrays(str(out_dirs[0] / r0.learner_update_rels["u01"]))
    u02_meta = load_npz_arrays(str(out_dirs[0] / r0.learner_update_rels["u02"]))
    assert int(u01_meta["optimizer_step_start"][0]) == 1
    assert int(u01_meta["optimizer_step_end"][0]) == 4
    assert int(u02_meta["optimizer_step_start"][0]) == 5
    assert int(u02_meta["optimizer_step_end"][0]) == 8

    initial = load_npz_arrays(str(out_dirs[0] / r0.learner_initial_npz_rel))
    param_names = sorted(k.removeprefix("param.") for k in initial if k.startswith("param."))
    assert len(param_names) == 13
    prev = initial
    epoch_parts: list[np.ndarray[tuple[int, ...], np.dtype[np.int64]]] = []
    u_eps = 2.0**-24
    tiny = float(np.finfo(np.float32).tiny)
    for step_idx, rel in enumerate(r0.learner_optimizer_step_rels, start=1):
        p = out_dirs[0] / rel
        assert sha256_file(p) == r0.learner_optimizer_step_sha256s[rel]
        cur = load_npz_arrays(str(p))
        assert bytes(cur["rng.generator_kind_utf8"].tolist()).decode("utf-8") == "cpu_explicit_generator"
        assert float(cur["grad_norm"][0]) >= 0.0
        idx_arr = cur["minibatch_indices"].astype(np.int64, copy=False)
        assert idx_arr.shape == (8,)
        epoch_parts.append(idx_arr)
        if step_idx % 2 == 0:
            assert np.array_equal(np.sort(np.concatenate(epoch_parts)), np.arange(16))
            epoch_parts.clear()
        norm_sq = 0.0
        for name in param_names:
            grad = cur[f"grad.{name}"].astype(np.float64)
            norm_sq += float(np.sum(grad * grad))
            old_m = (
                prev[f"opt.{name}.exp_avg"].astype(np.float64)
                if step_idx > 1
                else np.zeros_like(grad)
            )
            old_v = (
                prev[f"opt.{name}.exp_avg_sq"].astype(np.float64)
                if step_idx > 1
                else np.zeros_like(grad)
            )
            exp_m = 0.9 * old_m + 0.1 * grad
            exp_v = 0.999 * old_v + 0.001 * grad * grad
            m_bound = 8.0 * u_eps * (0.9 * np.abs(old_m) + 0.1 * np.abs(grad)) + 8.0 * tiny
            v_bound = 8.0 * u_eps * (0.999 * np.abs(old_v) + 0.001 * grad * grad) + 8.0 * tiny
            assert bool(
                np.all(np.abs(cur[f"opt.{name}.exp_avg"].astype(np.float64) - exp_m) <= m_bound)
            )
            assert bool(
                np.all(np.abs(cur[f"opt.{name}.exp_avg_sq"].astype(np.float64) - exp_v) <= v_bound)
            )
            delta = (
                contract.ppo.learning_rate
                / (1.0 - 0.9**step_idx)
                * cur[f"opt.{name}.exp_avg"].astype(np.float64)
                / (
                    np.sqrt(cur[f"opt.{name}.exp_avg_sq"].astype(np.float64) / (1.0 - 0.999**step_idx))
                    + contract.ppo.adam_eps
                )
            )
            old_p = prev[f"param.{name}"].astype(np.float64)
            p_bound = 16.0 * u_eps * (np.abs(old_p) + np.abs(delta)) + 16.0 * tiny
            assert bool(
                np.all(np.abs(cur[f"param.{name}"].astype(np.float64) - (old_p - delta)) <= p_bound)
            )
            assert int(cur[f"opt.{name}.step"][0]) == step_idx
            assert float(cur[f"opt.{name}.step_native"][0]) == float(step_idx)
        assert float(np.sqrt(norm_sq)) <= 0.50001
        prev = cur

    assert (
        compare_array_sets(
            load_npz_arrays(str(out_dirs[0] / r0.rollouts_npz_rel)),
            load_npz_arrays(str(out_dirs[1] / r1.rollouts_npz_rel)),
        ).exact_match
        is True
    )
    assert (
        compare_array_sets(
            load_npz_arrays(str(out_dirs[0] / r0.learner_optimizer_step_rels[-1])),
            load_npz_arrays(str(out_dirs[1] / r1.learner_optimizer_step_rels[-1])),
        ).exact_match
        is True
    )


def test_closed_loop_feedback_fails_on_frozen_controls_or_observations(
    tmp_path: pathlib.Path,
) -> None:
    """Prove update 2 uses update 1's updated policy and live observations/controls (rejecting frozen replay)."""
    xml_p, contract, _, _, u00_path, _ = small_contract_and_u00(tmp_path)
    out_live = tmp_path / "live"
    run_dir = out_live / "runs" / "closed_loop"
    rt_cfg = LearnerRuntimeConfig(device_mode="cpu", seed=1001, torch_version=str(torch.__version__))
    obs = DiskLearnerStateObserver(
        out_dir=out_live,
        run_dir=run_dir,
        device_mode="cpu",
        expected_device=torch.device("cpu"),
    )
    res = execute_train_loop(
        backend=CpuMujocoBackend(xml_p, nworld=4),
        run_id="closed_loop",
        seed=1001,
        env_cfg=contract.env,
        reward_cfg=contract.reward,
        ppo_cfg=contract.ppo,
        out_dir=out_live,
        learner_runtime=rt_cfg,
        initial_u00_checkpoint=u00_path,
        learner_observer=obs,
    )
    assert res.learner_observation is not None
    u1 = load_npz_arrays(str(out_live / res.learner_observation.update_rels["u01"]))
    u2 = load_npz_arrays(str(out_live / res.learner_observation.update_rels["u02"]))

    def _s(arr: np.ndarray[tuple[int, ...], np.dtype[np.generic]]) -> str:
        return bytes(arr.astype(np.uint8).tolist()).decode("utf-8")

    assert _s(u1["policy_pre_rollout_sha256_utf8"]) != _s(u1["policy_post_ppo_sha256_utf8"])
    assert _s(u2["policy_pre_rollout_sha256_utf8"]) == _s(u1["policy_post_ppo_sha256_utf8"])
    assert _s(u2["rollout_obs_sha256_utf8"]) != _s(u1["rollout_obs_sha256_utf8"])
    assert _s(u2["rollout_ctrl_sha256_utf8"]) != _s(u1["rollout_ctrl_sha256_utf8"])

    roll = load_npz_arrays(str(out_live / res.rollouts_npz_rel))
    live_u2_qpos = roll["qpos_next"][1]
    live_u2_obs = roll["obs"][1]
    live_u1_ctrl = roll["ctrl"][0]

    # Counterexample 1: substituting frozen update-1 controls into update-2 physics MUST diverge.
    ck1 = load_npz_arrays(str(out_live / res.checkpoint_rels["u01"]))
    b_frozen_ctrl = CpuMujocoBackend(xml_p, nworld=4)
    b_frozen_ctrl.restore_resumable_state(
        ResumableSimState(
            qpos=ck1["sim.qpos"].astype(np.float32),
            qvel=ck1["sim.qvel"].astype(np.float32),
            qacc_warmstart=ck1["sim.qacc_warmstart"].astype(np.float32),
            time=ck1["sim.time"].astype(np.float32),
        )
    )
    frozen_step0 = b_frozen_ctrl.step(live_u1_ctrl[0].astype(np.float32), contract.env.frame_skip)
    assert not np.array_equal(
        frozen_step0.qpos.view(np.uint32), live_u2_qpos[0].astype(np.float32).view(np.uint32)
    )

    # Counterexample 2: evaluating update-1 policy on frozen update-1 obs instead of live update-2 obs diverges.
    m_u1 = ActorCriticMlp(contract.ppo, init_gen=torch.Generator(device="cpu").manual_seed(0))
    with torch.no_grad():
        for name, param in m_u1.named_parameters():
            param.copy_(torch.from_numpy(ck1[f"param.{name}"].astype(np.float32)))
        mean_live_u2 = m_u1.actor_mean(torch.from_numpy(live_u2_obs[0].astype(np.float32))).numpy()
        mean_frozen_u1 = m_u1.actor_mean(
            torch.from_numpy(roll["obs"][0, 0].astype(np.float32))
        ).numpy()
    assert not np.array_equal(mean_live_u2.view(np.uint32), mean_frozen_u1.view(np.uint32))

    # Counterexample 3: evaluating stale u00 policy on live update-2 obs diverges from updated u01 policy.
    ck0 = load_npz_arrays(str(u00_path))
    m_u0 = ActorCriticMlp(contract.ppo, init_gen=torch.Generator(device="cpu").manual_seed(0))
    with torch.no_grad():
        for name, param in m_u0.named_parameters():
            param.copy_(torch.from_numpy(ck0[f"param.{name}"].astype(np.float32)))
        mean_stale_u0 = m_u0.actor_mean(torch.from_numpy(live_u2_obs[0].astype(np.float32))).numpy()
    assert not np.array_equal(mean_live_u2.view(np.uint32), mean_stale_u0.view(np.uint32))


def test_extension_failure_prefix_and_failing_optimizer_state_preserved(
    tmp_path: pathlib.Path,
) -> None:
    """Health aborts and mid-PPO non-finite states persist raw prefixes, failing step NPZ, and receipts before raising."""
    harness_root = tmp_path / "staged"
    h_sha = stage_harness(stage_package="navprobe_stage5", out_root=harness_root)
    xml_p, contract, _, c_sha, u00_path, u00_sha = small_contract_and_u00(tmp_path)

    ext = make_extension(
        contract=contract,
        contract_sha=c_sha,
        harness_sha=h_sha,
        u00_sha=u00_sha,
        learner_device="cpu",
        run_id="abort_health_ext",
    )
    out_dir = tmp_path / "out_abort"
    scratch = tmp_path / "scratch_abort"
    pre_rel, pre_sha = write_extension_preflight(
        out_dir=out_dir, contract=contract, contract_sha=c_sha, ext=ext
    )
    cache_env = setup_isolated_cache_env(scratch, contract.host_limits.host, ext.cache_cohort_id)
    old_env = {k: os.environ.get(k) for k in cache_env}
    os.environ.update(cache_env)
    inner = CpuMujocoBackend(xml_p, nworld=4)

    class _AbortStep2Backend(CpuMujocoBackend):
        def __init__(self) -> None:
            super().__init__(xml_p, nworld=4)
            self._calls = 0

        def step(
            self, ctrl: np.ndarray[tuple[int, ...], np.dtype[np.float32]], frame_skip: int
        ) -> StepResult:
            r = super().step(ctrl, frame_skip)
            idx = self._calls
            self._calls += 1
            if idx == 2:
                return StepResult(
                    qpos=r.qpos,
                    qvel=r.qvel,
                    qacc=r.qacc,
                    qpos_coll=r.qpos_coll,
                    nefc=r.nefc,
                    nacon=r.nacon,
                    contact_worldid=r.contact_worldid,
                    contact_geom=r.contact_geom,
                    per_world_ncon=r.per_world_ncon,
                    per_world_mj_overflow=np.asarray([0, 1, 0, 0], dtype=np.int32),
                    substep_mj_overflow_or=np.asarray([1, 0, 0, 0], dtype=np.int32),
                    substep_warp_error_or=r.substep_warp_error_or,
                    mj_overflow_mask=1,
                    warp_error_mask=0,
                )
            return r

        def runtime_provenance(self, p: PpoConfig) -> RuntimeProvenanceRecord:
            return inner.runtime_provenance(p)

    try:
        with pytest.raises(HealthAbortError):
            run_cuda_extension_train_live(
                contract=contract,
                contract_sha=c_sha,
                extension=ext,
                extension_sha="c" * 64,
                harness_sha=h_sha,
                preflight_rel=pre_rel,
                preflight_sha=pre_sha,
                scratch_root=scratch,
                assets_root=tmp_path / "assets",
                out_dir=out_dir,
                backend_factory=lambda _env_c: _AbortStep2Backend(),
                telemetry_fn=lambda _u, _t: clean_telemetry(),
            )
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    pref_p = out_dir / "runs" / ext.run_id / "prefixes" / "partial_abort_u00_t02.npz"
    assert pref_p.is_file()
    assert load_npz_arrays(str(pref_p))["qpos_next"].shape == (3, 4, 28)
    assert (out_dir / "runs" / ext.run_id / "failure_receipt.json").is_file()
    wfail = FailureReceipt.model_validate_json(
        (out_dir / "failures" / f"{ext.run_id}_worker_failure_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    assert wfail.partial_steps_completed == 3 and wfail.partial_prefix_rel is not None

    # Observer persists failing optimizer step NPZ BEFORE raising on non-finite loss.
    fail_obs_dir = tmp_path / "fail_obs"
    run_dir_b = fail_obs_dir / "runs" / "nan_step"
    obs_b = DiskLearnerStateObserver(
        out_dir=fail_obs_dir,
        run_dir=run_dir_b,
        device_mode="cpu",
        expected_device=torch.device("cpu"),
    )
    rt_b = LearnerRuntimeConfig(device_mode="cpu", seed=1001, torch_version=str(torch.__version__))
    model_b, opt_b, gen_b, env_st_b = restore_u00_checkpoint_without_adam(
        ppo_cfg=contract.ppo, runtime_cfg=rt_b, device=torch.device("cpu"), u00_path=u00_path
    )
    run_ppo_update(
        model=model_b,
        optimizer=opt_b,
        batch=RolloutBatch(
            obs=np.zeros((8, 4, 53), dtype=np.float32),
            raw_actions=np.zeros((8, 4, 21), dtype=np.float32),
            log_probs=np.zeros((8, 4), dtype=np.float32),
            rewards=np.ones((8, 4), dtype=np.float32),
            terminated=np.zeros((8, 4), dtype=np.bool_),
            truncated=np.zeros((8, 4), dtype=np.bool_),
            values=np.zeros((8, 4), dtype=np.float32),
            trunc_bootstrap_values=np.zeros((8, 4), dtype=np.float32),
            next_value=np.zeros((4,), dtype=np.float32),
        ),
        cfg=PpoConfig(minibatch_size=32, ppo_epochs=1),
        shuffle_gen=gen_b,
        single_tensor_ops=True,
    )
    bad_step_obs = LearnerStepObservation(
        update_idx=1,
        epoch_idx=0,
        minibatch_idx=0,
        global_step=1,
        total_loss=torch.tensor(float("nan"), dtype=torch.float32),
        pg_loss=torch.tensor(0.0, dtype=torch.float32),
        value_loss=torch.tensor(0.0, dtype=torch.float32),
        entropy=torch.tensor(0.0, dtype=torch.float32),
        minibatch_indices=torch.arange(16, dtype=torch.int64),
        new_log_probs=torch.zeros((16,), dtype=torch.float32),
        new_values=torch.zeros((16,), dtype=torch.float32),
        grad_norm=0.1,
    )
    with pytest.raises(RuntimeError, match="non-finite array loss"):
        obs_b.record_optimizer_step(
            obs=bad_step_obs, model=model_b, optimizer=opt_b, rng_gen=gen_b, env_state=env_st_b
        )
    retained_fail_step = run_dir_b / "learner_states" / "optimizer_0001.npz"
    assert retained_fail_step.is_file()
    assert bool(np.isnan(load_npz_arrays(str(retained_fail_step))["loss"][0]))
