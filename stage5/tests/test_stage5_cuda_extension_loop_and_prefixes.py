"""End-to-end orchestrator->worker.main fresh-process receipts, delivered rollout-2 feedback, and malformed-step retention tests."""

from __future__ import annotations

import os
import pathlib
import sys
import textwrap
from typing import Literal

import numpy as np
import pytest
import torch
from cpu_backend import CpuMujocoBackend
from cuda_extension_fixtures import (
    make_extension,
    make_measured_test_venv,
    small_contract_and_u00,
)
from navprobe_harness.gpu_host import ResidentComputeProcess
from navprobe_harness.staging import MANIFEST_NAME, stage_harness
from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.cuda_extension_schema import CudaExtensionTrainRunRecord
from navprobe_stage5.cuda_orchestrator import run_cuda_extension_segment
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.learner_observer import DiskLearnerStateObserver
from navprobe_stage5.learner_runtime import (
    LearnerRuntimeConfig,
    build_explicit_adam_optimizer,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    LearnerStepObservation,
    ResumableCheckpointEnvState,
    restore_training_checkpoint_from_npz,
)
from navprobe_stage5.receipts import Stage5CacheChainRow, Stage5SegmentPreflight
from navprobe_stage5.schema import FailureReceipt
from navprobe_stage5.sim_backend import ResumableSimState
from pydantic import TypeAdapter
from stage5_receipt_fixtures import clean_telemetry


def _write_worker_main_di_shim(
    tmp_path: pathlib.Path, *, xml_path: pathlib.Path, fail_item_id: str = ""
) -> pathlib.Path:
    """Thin subprocess shim invoking the declared navprobe_stage5.worker.main with CPU-only DI backend/telemetry."""
    tests_dir = pathlib.Path(__file__).resolve().parent
    shim = tmp_path / "invoke_worker_main.py"
    shim.write_text(
        textwrap.dedent(
            f"""
            import os, pathlib, sys
            assert "INJECTED_BAD_PATH" not in os.environ.get("PYTHONPATH", ""), "PYTHONPATH leaked"
            sys.path.insert(0, {str(tests_dir)!r})
            from cpu_backend import CpuMujocoBackend
            from navprobe_stage5 import worker
            from stage5_receipt_fixtures import clean_telemetry

            argv = sys.argv[1:]
            fail_id = {fail_item_id!r}
            if fail_id and "--item-id" in argv and argv[argv.index("--item-id") + 1] == fail_id:
                sys.stderr.write(f"injected_worker_failure:{{fail_id}}\\n")
                raise SystemExit(7)
            rc = worker.main(
                argv,
                backend_factory=lambda env_cfg: CpuMujocoBackend(pathlib.Path({str(xml_path)!r}), nworld=env_cfg.nworld),
                telemetry_fn=lambda _uuid, _tol: clean_telemetry(),
            )
            raise SystemExit(rc)
            """
        ),
        encoding="utf-8",
    )
    return shim


def test_orchestrator_cuda_closed_loop_fresh_processes_and_adam_observer(
    tmp_path: pathlib.Path,
) -> None:
    """Maintained orchestrator produces real preflight + cache chain and runs paired fresh worker.main processes."""
    harness_root = tmp_path / "staged"
    h_sha = stage_harness(stage_package="navprobe_stage5", out_root=harness_root)
    xml_p, contract, c_path, c_sha, _, u00_sha = small_contract_and_u00(tmp_path)
    _, py_link, venv_sha = make_measured_test_venv(tmp_path)

    ext_paths: list[pathlib.Path] = []
    ext_shas: list[str] = []
    run_ids: list[str] = []
    for rep, role in (("r0", "cohort_first_empty"), ("r1", "cohort_reuse")):
        rep_lit: Literal["r0", "r1"] = "r0" if rep == "r0" else "r1"
        role_lit: Literal["cohort_first_empty", "cohort_reuse"] = (
            "cohort_first_empty" if role == "cohort_first_empty" else "cohort_reuse"
        )
        run_id = f"ALL_PR_s1001_{rep}_ext"
        ext = make_extension(
            contract=contract,
            contract_sha=c_sha,
            harness_sha=h_sha,
            u00_sha=u00_sha,
            learner_device="cpu",
            run_id=run_id,
            repeat=rep_lit,
            cache_role=role_lit,
            venv_sha=venv_sha,
        )
        ext_p = tmp_path / f"ext_{rep}.json"
        ext_p.write_text(ext.model_dump_json(indent=2) + "\n", encoding="utf-8")
        ext_paths.append(ext_p)
        ext_shas.append(sha256_file(ext_p))
        run_ids.append(run_id)

    shim = _write_worker_main_di_shim(tmp_path, xml_path=xml_p)
    out_dir = tmp_path / "orch_out"
    scratch = tmp_path / "scratch"
    old_pp = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = "INJECTED_BAD_PATH"
    try:
        chain_p = run_cuda_extension_segment(
            contract_path=c_path,
            expected_contract_sha256=c_sha,
            extension_paths=ext_paths,
            expected_extension_sha256s=ext_shas,
            harness_root=harness_root,
            harness_manifest=harness_root / MANIFEST_NAME,
            expected_harness_manifest_sha256=h_sha,
            scratch_root=scratch,
            assets_root=tmp_path / "assets",
            out_dir=out_dir,
            python_executable=str(py_link),
            telemetry_fn=lambda _t: clean_telemetry(),
            apps_fn=lambda: (),
            worker_cmd_override=lambda ep, es, iid, prel, psha: [
                sys.executable,
                str(shim),
                "--mode",
                "train",
                "--contract",
                str(c_path),
                "--expected-contract-sha256",
                c_sha,
                "--cuda-extension",
                str(ep),
                "--expected-cuda-extension-sha256",
                es,
                "--harness-root",
                str(harness_root),
                "--harness-manifest",
                str(harness_root / MANIFEST_NAME),
                "--expected-harness-manifest-sha256",
                h_sha,
                "--preflight-receipt-rel",
                prel,
                "--preflight-receipt-sha256",
                psha,
                "--item-id",
                iid,
                "--scratch-root",
                str(scratch),
                "--assets-root",
                str(tmp_path / "assets"),
                "--out-dir",
                str(out_dir),
            ],
            verify_venv_tree=True,
        )
    finally:
        if old_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pp

    preflight_p = out_dir / f"host_preflight_{contract.host_limits.host}_cuda_closed_loop.json"
    assert preflight_p.is_file()
    pre = Stage5SegmentPreflight.model_validate_json(preflight_p.read_text(encoding="utf-8"))
    assert pre.segment == "cuda_closed_loop"
    assert pre.venv_leaf_count == 1 and pre.venv_installed_tree_sha256 == venv_sha
    assert pre.harness_source_manifest_sha256 == h_sha and pre.planned_item_count == 2

    chain = TypeAdapter(list[Stage5CacheChainRow]).validate_json(chain_p.read_text(encoding="utf-8"))
    assert [row.item_id for row in chain] == run_ids
    assert chain[0].cache_role == "cohort_first_empty" and chain[1].cache_role == "cohort_reuse"
    assert (out_dir / "logs" / f"{run_ids[0]}.telemetry.jsonl").is_file()

    r0 = CudaExtensionTrainRunRecord.model_validate_json(
        (out_dir / "runs" / run_ids[0] / "cuda_extension_run_record.json").read_text(encoding="utf-8")
    )
    r1 = CudaExtensionTrainRunRecord.model_validate_json(
        (out_dir / "runs" / run_ids[1] / "cuda_extension_run_record.json").read_text(encoding="utf-8")
    )
    assert r0.pid != r1.pid and r0.process_uuid != r1.process_uuid
    assert r0.requested_learner_device == "cpu" and r0.actual_learner_device == "cpu"
    assert r0.optimizer_flags.foreach is False and r0.optimizer_flags.fused is False
    assert r0.optimizer_flags.capturable is False and r0.optimizer_flags.grad_clip_foreach is False
    assert r0.learner_optimizer_step_count == 8 and len(r0.learner_optimizer_step_rels) == 8
    assert set(r0.learner_update_rels.keys()) == {"u01", "u02"}
    assert len(r0.loaded_library_sha256_pre) > 0 and len(r0.loaded_library_sha256_post) > 0

    u01_meta = load_npz_arrays(str(out_dir / r0.learner_update_rels["u01"]))
    u02_meta = load_npz_arrays(str(out_dir / r0.learner_update_rels["u02"]))
    assert int(u01_meta["optimizer_step_start"][0]) == 1 and int(u01_meta["optimizer_step_end"][0]) == 4
    assert int(u02_meta["optimizer_step_start"][0]) == 5 and int(u02_meta["optimizer_step_end"][0]) == 8

    initial = load_npz_arrays(str(out_dir / r0.learner_initial_npz_rel))
    param_names = sorted(k.removeprefix("param.") for k in initial if k.startswith("param."))
    assert len(param_names) == 13
    prev = initial
    epoch_parts: list[np.ndarray[tuple[int, ...], np.dtype[np.int64]]] = []
    u_eps = 2.0**-24
    tiny = float(np.finfo(np.float32).tiny)
    for step_idx, rel in enumerate(r0.learner_optimizer_step_rels, start=1):
        p = out_dir / rel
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
            old_m = prev[f"opt.{name}.exp_avg"].astype(np.float64) if step_idx > 1 else np.zeros_like(grad)
            old_v = prev[f"opt.{name}.exp_avg_sq"].astype(np.float64) if step_idx > 1 else np.zeros_like(grad)
            exp_m = 0.9 * old_m + 0.1 * grad
            exp_v = 0.999 * old_v + 0.001 * grad * grad
            m_bound = 8.0 * u_eps * (0.9 * np.abs(old_m) + 0.1 * np.abs(grad)) + 8.0 * tiny
            v_bound = 8.0 * u_eps * (0.999 * np.abs(old_v) + 0.001 * grad * grad) + 8.0 * tiny
            assert bool(np.all(np.abs(cur[f"opt.{name}.exp_avg"].astype(np.float64) - exp_m) <= m_bound))
            assert bool(np.all(np.abs(cur[f"opt.{name}.exp_avg_sq"].astype(np.float64) - exp_v) <= v_bound))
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
            assert bool(np.all(np.abs(cur[f"param.{name}"].astype(np.float64) - (old_p - delta)) <= p_bound))
            assert int(cur[f"opt.{name}.step"][0]) == step_idx
            assert float(cur[f"opt.{name}.step_native"][0]) == float(step_idx)
            assert bytes(cur[f"opt.{name}.step_device_utf8"].tolist()).decode("utf-8") == "cpu"
        assert float(np.sqrt(norm_sq)) <= 0.50001
        prev = cur

    assert compare_array_sets(
        load_npz_arrays(str(out_dir / r0.rollouts_npz_rel)),
        load_npz_arrays(str(out_dir / r1.rollouts_npz_rel)),
    ).exact_match is True
    assert compare_array_sets(
        load_npz_arrays(str(out_dir / r0.learner_optimizer_step_rels[-1])),
        load_npz_arrays(str(out_dir / r1.learner_optimizer_step_rels[-1])),
    ).exact_match is True

    # Orchestrator fail-stop: r0 failure halts before r1 launches and writes orchestrator failure receipt
    (tmp_path / "fail_case").mkdir(exist_ok=True)
    fail_shim = _write_worker_main_di_shim(tmp_path / "fail_case", xml_path=xml_p, fail_item_id=run_ids[0])
    fail_out = tmp_path / "orch_fail_out"
    with pytest.raises(RuntimeError, match="CUDA extension worker failed"):
        run_cuda_extension_segment(
            contract_path=c_path,
            expected_contract_sha256=c_sha,
            extension_paths=ext_paths,
            expected_extension_sha256s=ext_shas,
            harness_root=harness_root,
            harness_manifest=harness_root / MANIFEST_NAME,
            expected_harness_manifest_sha256=h_sha,
            scratch_root=tmp_path / "fail_scratch",
            assets_root=tmp_path / "assets",
            out_dir=fail_out,
            python_executable=str(py_link),
            telemetry_fn=lambda _t: clean_telemetry(),
            apps_fn=lambda: (),
            worker_cmd_override=lambda ep, es, iid, prel, psha: [
                sys.executable, str(fail_shim), "--item-id", iid, str(ep), es, prel, psha
            ],
            verify_venv_tree=True,
        )
    assert (fail_out / "failures" / f"{run_ids[0]}_orchestrator_failure_receipt.json").is_file()
    assert not (fail_out / "runs" / run_ids[1]).exists()

    # Orchestrator rejects resident GPU apps and prelaunch VRAM over 512 MiB cap
    with pytest.raises(RuntimeError, match="Resident GPU compute apps"):
        run_cuda_extension_segment(
            contract_path=c_path,
            expected_contract_sha256=c_sha,
            extension_paths=ext_paths[:1],
            expected_extension_sha256s=ext_shas[:1],
            harness_root=harness_root,
            harness_manifest=harness_root / MANIFEST_NAME,
            expected_harness_manifest_sha256=h_sha,
            scratch_root=tmp_path / "apps_scratch",
            assets_root=tmp_path / "assets",
            out_dir=tmp_path / "apps_out",
            python_executable=str(py_link),
            telemetry_fn=lambda _t: clean_telemetry(),
            apps_fn=lambda: (ResidentComputeProcess(pid=99999, process_name="other", used_memory_mib=256.0),),
            verify_venv_tree=True,
        )
    with pytest.raises(RuntimeError, match="extension cap 512.0 MiB"):
        run_cuda_extension_segment(
            contract_path=c_path,
            expected_contract_sha256=c_sha,
            extension_paths=ext_paths[:1],
            expected_extension_sha256s=ext_shas[:1],
            harness_root=harness_root,
            harness_manifest=harness_root / MANIFEST_NAME,
            expected_harness_manifest_sha256=h_sha,
            scratch_root=tmp_path / "vram_scratch",
            assets_root=tmp_path / "assets",
            out_dir=tmp_path / "vram_out",
            python_executable=str(py_link),
            telemetry_fn=lambda _t: clean_telemetry().model_copy(
                update={"mem_used_mib": 700.0, "mem_free_mib": 10400.0}
            ),
            apps_fn=lambda: (),
            verify_venv_tree=True,
        )


def test_closed_loop_feedback_binds_delivered_rollout2_and_rejects_substitutions(
    tmp_path: pathlib.Path,
) -> None:
    """Bind delivered rollout-2 outputs bit-for-bit to restored ckpt_u01 + saved RNG + live obs; reject stale policy/obs/ctrl."""
    xml_p, contract, _, _, u00_path, _ = small_contract_and_u00(tmp_path)
    out_live = tmp_path / "live"
    rt = LearnerRuntimeConfig(device_mode="cpu", seed=1001, torch_version=str(torch.__version__))
    obs_live = DiskLearnerStateObserver(
        out_dir=out_live,
        run_dir=out_live / "runs" / "live_run",
        device_mode="cpu",
        expected_device=torch.device("cpu"),
    )
    res_live = execute_train_loop(
        backend=CpuMujocoBackend(xml_p, nworld=4),
        run_id="live_run",
        seed=1001,
        env_cfg=contract.env,
        reward_cfg=contract.reward,
        ppo_cfg=contract.ppo,
        out_dir=out_live,
        learner_runtime=rt,
        initial_u00_checkpoint=u00_path,
        learner_observer=obs_live,
    )
    roll = load_npz_arrays(str(out_live / res_live.rollouts_npz_rel))
    u1_meta = load_npz_arrays(str(out_live / obs_live.summary().update_rels["u01"]))
    u2_meta = load_npz_arrays(str(out_live / obs_live.summary().update_rels["u02"]))
    p_u1_pre = bytes(u1_meta["policy_pre_rollout_sha256_utf8"].tolist()).decode("utf-8")
    p_u1_post = bytes(u1_meta["policy_post_ppo_sha256_utf8"].tolist()).decode("utf-8")
    p_u2_pre = bytes(u2_meta["policy_pre_rollout_sha256_utf8"].tolist()).decode("utf-8")
    assert p_u1_pre != p_u1_post and p_u2_pre == p_u1_post

    # Independently restore ckpt_u01 (weights + saved explicit generator) and derive first update-2 outputs
    def _sample_with_checkpoint(
        ckpt_path: pathlib.Path,
        rng_state_bytes: np.ndarray[tuple[int, ...], np.dtype[np.uint8]],
        obs_arr: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    ) -> tuple[
        np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    ]:
        g_tmp = torch.Generator(device="cpu").manual_seed(0)
        m = ActorCriticMlp(contract.ppo, init_gen=g_tmp)
        o = build_explicit_adam_optimizer(m, contract.ppo)
        restore_training_checkpoint_from_npz(
            model=m, optimizer=o, rng_gen=g_tmp, npz_path=str(ckpt_path)
        )
        g_eval = torch.Generator(device="cpu")
        g_eval.set_state(torch.from_numpy(rng_state_bytes.copy()))
        with torch.no_grad():
            raw_a, lp, val = m.sample_action(torch.from_numpy(obs_arr), g_eval)
        raw_np = np.ascontiguousarray(raw_a.numpy(), dtype=np.float32)
        ctrl_np = np.ascontiguousarray(np.clip(raw_np, np.float32(-1.0), np.float32(1.0)), dtype=np.float32)
        return raw_np, ctrl_np, np.ascontiguousarray(lp.numpy(), dtype=np.float32), np.ascontiguousarray(val.numpy(), dtype=np.float32)

    u01_ckpt = out_live / res_live.checkpoint_rels["u01"]
    u01_rng_bytes = load_npz_arrays(str(u01_ckpt))["rng.torch_generator_state"].astype(np.uint8, copy=True)
    obs_u2_t0 = roll["obs"][1, 0].astype(np.float32, copy=False)
    obs_u1_t0 = roll["obs"][0, 0].astype(np.float32, copy=False)
    deliv_raw = roll["raw_actions"][1, 0].astype(np.float32, copy=False)
    deliv_ctrl = roll["ctrl"][1, 0].astype(np.float32, copy=False)
    deliv_lp = roll["log_probs"][1, 0].astype(np.float32, copy=False)
    deliv_val = roll["values"][1, 0].astype(np.float32, copy=False)

    # Exact match with live u01 policy + saved RNG + live obs[1, 0]
    exp_raw, exp_ctrl, exp_lp, exp_val = _sample_with_checkpoint(u01_ckpt, u01_rng_bytes, obs_u2_t0)
    assert np.array_equal(exp_raw.view(np.uint32), deliv_raw.view(np.uint32))
    assert np.array_equal(exp_ctrl.view(np.uint32), deliv_ctrl.view(np.uint32))
    assert np.array_equal(exp_lp.view(np.uint32), deliv_lp.view(np.uint32))
    assert np.array_equal(exp_val.view(np.uint32), deliv_val.view(np.uint32))

    # Counterexample 1: substituting stale u00 policy MUST fail against delivered rollout-2 outputs
    stale_pol_raw, _, stale_pol_lp, stale_pol_val = _sample_with_checkpoint(u00_path, u01_rng_bytes, obs_u2_t0)
    assert not np.array_equal(stale_pol_raw.view(np.uint32), deliv_raw.view(np.uint32))
    assert not np.array_equal(stale_pol_lp.view(np.uint32), deliv_lp.view(np.uint32))
    assert not np.array_equal(stale_pol_val.view(np.uint32), deliv_val.view(np.uint32))

    # Counterexample 2: substituting stale u01 observation obs[0, 0] MUST fail against delivered rollout-2 outputs
    stale_obs_raw, _, _, stale_obs_val = _sample_with_checkpoint(u01_ckpt, u01_rng_bytes, obs_u1_t0)
    assert not np.array_equal(stale_obs_raw.view(np.uint32), deliv_raw.view(np.uint32))
    assert not np.array_equal(stale_obs_val.view(np.uint32), deliv_val.view(np.uint32))
    # Evaluating delivered raw_actions under stale obs[0, 0] also disagrees with delivered log_probs
    g_eval_lp = torch.Generator(device="cpu").manual_seed(0)
    m_u01 = ActorCriticMlp(contract.ppo, init_gen=g_eval_lp)
    restore_training_checkpoint_from_npz(
        model=m_u01,
        optimizer=build_explicit_adam_optimizer(m_u01, contract.ppo),
        rng_gen=g_eval_lp,
        npz_path=str(u01_ckpt),
    )
    with torch.no_grad():
        stale_eval_lp_t, _, _ = m_u01.evaluate_actions(
            torch.from_numpy(obs_u1_t0), torch.from_numpy(deliv_raw)
        )
    stale_eval_lp = np.ascontiguousarray(stale_eval_lp_t.numpy(), dtype=np.float32)
    assert not np.array_equal(stale_eval_lp.view(np.uint32), deliv_lp.view(np.uint32))

    # Counterexample 3: restore FULL ckpt_u01 sim state (qpos/qvel/qacc_warmstart/time) into both backends;
    # live controls MUST match delivered rollouts.npz qpos_next/qvel_next bit-for-bit, while stale ctrl[0, 0] MUST diverge.
    u01_arrs = load_npz_arrays(str(u01_ckpt))
    u01_sim_state = ResumableSimState(
        qpos=u01_arrs["sim.qpos"].astype(np.float32, copy=True),
        qvel=u01_arrs["sim.qvel"].astype(np.float32, copy=True),
        qacc_warmstart=u01_arrs["sim.qacc_warmstart"].astype(np.float32, copy=True),
        time=u01_arrs["sim.time"].astype(np.float32, copy=True),
    )
    deliv_qpos_next = roll["qpos_next"][1, 0].astype(np.float32, copy=False)
    deliv_qvel_next = roll["qvel_next"][1, 0].astype(np.float32, copy=False)
    b_live = CpuMujocoBackend(xml_p, nworld=4)
    b_live.restore_resumable_state(u01_sim_state)
    s_live = b_live.step(deliv_ctrl, contract.env.frame_skip)
    assert np.array_equal(s_live.qpos.view(np.uint32), deliv_qpos_next.view(np.uint32))
    assert np.array_equal(s_live.qvel.view(np.uint32), deliv_qvel_next.view(np.uint32))

    b_frozen = CpuMujocoBackend(xml_p, nworld=4)
    b_frozen.restore_resumable_state(u01_sim_state)
    s_frozen = b_frozen.step(roll["ctrl"][0, 0].astype(np.float32), contract.env.frame_skip)
    assert not np.array_equal(s_frozen.qpos.view(np.uint32), deliv_qpos_next.view(np.uint32))
    assert not np.array_equal(s_frozen.qvel.view(np.uint32), deliv_qvel_next.view(np.uint32))


def test_extension_failure_prefix_and_malformed_optimizer_state_preserved(
    tmp_path: pathlib.Path,
) -> None:
    """Non-finite grad AND NaN/fractional/wrong-dtype native Adam steps persist raw state to disk BEFORE raising."""
    xml_p, contract, _, _, u00_path, _ = small_contract_and_u00(tmp_path)
    out_dir = tmp_path / "fail_obs"
    rt = LearnerRuntimeConfig(device_mode="cpu", seed=1001, torch_version=str(torch.__version__))

    class _NaNGradObserver(DiskLearnerStateObserver):
        def record_optimizer_step(
            self,
            *,
            obs: LearnerStepObservation,
            model: ActorCriticMlp,
            optimizer: torch.optim.Adam,
            rng_gen: torch.Generator,
            env_state: ResumableCheckpointEnvState,
        ) -> None:
            if obs.global_step == 1:
                first_param = next(iter(model.parameters()))
                assert first_param.grad is not None
                first_param.grad.fill_(float("nan"))
            super().record_optimizer_step(
                obs=obs, model=model, optimizer=optimizer, rng_gen=rng_gen, env_state=env_state
            )

    observer = _NaNGradObserver(
        out_dir=out_dir,
        run_dir=out_dir / "runs" / "fail_run",
        device_mode="cpu",
        expected_device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="non-finite array grad"):
        execute_train_loop(
            backend=CpuMujocoBackend(xml_p, nworld=4),
            run_id="fail_run",
            seed=1001,
            env_cfg=contract.env,
            reward_cfg=contract.reward,
            ppo_cfg=contract.ppo,
            out_dir=out_dir,
            learner_runtime=rt,
            initial_u00_checkpoint=u00_path,
            learner_observer=observer,
        )

    run_dir = out_dir / "runs" / "fail_run"
    opt_fail_p = run_dir / "learner_states" / "optimizer_0001.npz"
    assert opt_fail_p.is_file()
    opt_arrs = load_npz_arrays(str(opt_fail_p))
    assert any(k.startswith("grad.") and bool(np.any(np.isnan(v))) for k, v in opt_arrs.items())
    prefix_files = list((run_dir / "prefixes").glob("partial_exc_u00_t*.npz"))
    assert len(prefix_files) == 1
    assert (run_dir / "failure_receipt.json").is_file()
    f_rec = FailureReceipt.model_validate_json((run_dir / "failure_receipt.json").read_text(encoding="utf-8"))
    assert f_rec.update_phase == "bootstrap_computed_pre_ppo_complete"

    # Malformed native Adam step regressions (NaN, fractional 1.5, wrong dtype int64):
    # raw native state MUST persist to disk BEFORE raising, and canonical int step MUST NOT be invented/truncated.
    for case_name, bad_step_tensor, expected_match, expect_canonical in (
        ("nan_step", torch.tensor(float("nan"), dtype=torch.float32), "step_native is non-finite", False),
        ("frac_step", torch.tensor(1.5, dtype=torch.float32), "step_native is non-integer", False),
        ("int64_step", torch.tensor(1, dtype=torch.int64), "dtype torch.int64 != torch.float32", True),
    ):
        case_out = tmp_path / f"case_{case_name}"
        gen = torch.Generator(device="cpu").manual_seed(1001)
        model = ActorCriticMlp(contract.ppo, init_gen=gen)
        opt = build_explicit_adam_optimizer(model, contract.ppo)
        dummy_obs = torch.zeros((2, contract.ppo.obs_dim), dtype=torch.float32)
        val_sum = model.critic_value(dummy_obs).sum() + model.actor_mean(dummy_obs).sum() + model.log_std.sum()
        opt.zero_grad(set_to_none=False)
        torch.autograd.backward(val_sum)
        opt.step()
        first_name, first_param = next(iter(model.named_parameters()))
        opt.state[first_param]["step"] = bad_step_tensor
        case_obs = DiskLearnerStateObserver(
            out_dir=case_out,
            run_dir=case_out / "runs" / case_name,
            device_mode="cpu",
            expected_device=torch.device("cpu"),
        )
        dummy_env = ResumableCheckpointEnvState(
            episode_indices=np.zeros((1,), dtype=np.int64),
            episode_lengths=np.zeros((1,), dtype=np.int32),
            episode_returns=np.zeros((1,), dtype=np.float64),
            total_resets=0,
            sim_qpos=np.zeros((1, 28), dtype=np.float32),
            sim_qvel=np.zeros((1, 27), dtype=np.float32),
            sim_qacc_warmstart=np.zeros((1, 27), dtype=np.float32),
            sim_time=np.zeros((1,), dtype=np.float32),
        )
        step_obs = LearnerStepObservation(
            update_idx=1,
            epoch_idx=0,
            minibatch_idx=0,
            global_step=1,
            total_loss=torch.tensor(0.5, dtype=torch.float32),
            pg_loss=torch.tensor(0.2, dtype=torch.float32),
            value_loss=torch.tensor(0.3, dtype=torch.float32),
            entropy=torch.tensor(1.0, dtype=torch.float32),
            minibatch_indices=torch.arange(2, dtype=torch.int64),
            new_log_probs=torch.zeros((2,), dtype=torch.float32),
            new_values=torch.zeros((2,), dtype=torch.float32),
            grad_norm=0.25,
        )
        with pytest.raises(RuntimeError, match=expected_match):
            case_obs.record_optimizer_step(
                obs=step_obs, model=model, optimizer=opt, rng_gen=gen, env_state=dummy_env
            )
        retained_p = case_out / "runs" / case_name / "learner_states" / "optimizer_0001.npz"
        assert retained_p.is_file(), f"Failing step state was NOT persisted for {case_name}"
        retained = load_npz_arrays(str(retained_p))
        assert f"opt.{first_name}.step_native" in retained
        assert (f"opt.{first_name}.step" in retained) is expect_canonical
        if case_name == "nan_step":
            assert bool(np.isnan(retained[f"opt.{first_name}.step_native"][0]))
        elif case_name == "frac_step":
            assert float(retained[f"opt.{first_name}.step_native"][0]) == pytest.approx(1.5)
        elif case_name == "int64_step":
            assert bytes(retained[f"opt.{first_name}.step_dtype_utf8"].tolist()).decode("utf-8") == "torch.int64"
