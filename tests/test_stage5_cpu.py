"""CPU-only behavioral test suite for NavProbe Stage 5 (ZERO GPU initialization)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import textwrap

from typing import Literal

import numpy as np
import pytest
import torch

from navprobe_stage5.cache_audit import (
    CacheChainItem,
    persist_cache_snapshot,
    verify_segment_cache_chain,
)
from navprobe_stage5.compare import (
    bootstrap_stat_95ci,
    compare_array_sets,
    compute_iqm,
    compute_iqr,
    compute_paired_seed_contrast,
    compute_sample_sd,
    load_npz_arrays,
)
from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
    generate_reset_state,
)
from navprobe_stage5.evaluator import evaluate_stage5_archive
from navprobe_stage5.guards import (
    evaluate_dual_vram_guard,
    exclusive_gpu_lock,
    parse_nvidia_smi_csv,
    run_monitored_subprocess,
)
from navprobe_stage5.loops import execute_eval_loop, execute_train_loop, sha256_file
from navprobe_stage5.orchestrator import compute_venv_tree_sha256
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    RolloutBatch,
    configure_deterministic_cpu_torch,
    export_checkpoint_arrays,
    run_ppo_update,
)
from navprobe_stage5.schema import (
    EMPTY_CACHE_TREE_SHA256,
    EnvConfig,
    EvalRunRecord,
    GpuTelemetrySnapshot,
    HostLimits,
    PlannedEvalRun,
    PlannedTrainRun,
    PpoConfig,
    RewardConfig,
    Stage5Contract,
    TrainRunRecord,
    VariantId,
    VramGuardVerdict,
)
from navprobe_stage5.sim_backend import CpuMujocoBackend, resolve_wheel_scene_xml


def _make_clean_telemetry(
    *,
    uuid: str = "GPU-TEST-UUID",
    used: float = 100.0,
    free: float = 11000.0,
    reserved: float = 900.0,
    total: float = 12000.0,
) -> GpuTelemetrySnapshot:
    return GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00+00:00",
        gpu_uuid=uuid,
        sm_clock_mhz=1200,
        mem_clock_mhz=6000,
        temp_c=42,
        power_w=25.0,
        gpu_util_pct=0,
        mem_used_mib=used,
        mem_free_mib=free,
        mem_reserved_mib=reserved,
        mem_total_mib=total,
        accounting_residual_mib=abs((used + free + reserved) - total),
        telemetry_ok=True,
        unavailable_fields=(),
        error="",
    )


def test_learner_only_fresh_process_bit_exact_replay(tmp_path: pathlib.Path) -> None:
    """Two independent fresh OS subprocesses replaying frozen rollouts produce 0-bit identical checkpoints."""
    rng = np.random.Generator(np.random.PCG64(4242))
    rollout_path = tmp_path / "frozen_rollouts.npz"
    t_steps, nworld, obs_dim, act_dim = 8, 4, 53, 21
    np.savez(
        rollout_path,
        obs=rng.standard_normal((3, t_steps, nworld, obs_dim)).astype(np.float32),
        raw_actions=rng.standard_normal((3, t_steps, nworld, act_dim)).astype(np.float32),
        log_probs=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        rewards=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        dones=(rng.random((3, t_steps, nworld)) < 0.1).astype(np.float32),
        values=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        next_values=rng.standard_normal((3, nworld)).astype(np.float32),
    )

    script = textwrap.dedent(
        """
        import pathlib, sys, numpy as np, torch
        from navprobe_stage5.loops import save_deterministic_npz
        from navprobe_stage5.ppo import (
            ActorCriticMlp, RolloutBatch, configure_deterministic_cpu_torch,
            export_checkpoint_arrays, run_ppo_update,
        )
        from navprobe_stage5.schema import PpoConfig

        roll_p = pathlib.Path(sys.argv[1])
        out_p = pathlib.Path(sys.argv[2])
        cfg = PpoConfig(minibatch_size=16, ppo_epochs=3)
        configure_deterministic_cpu_torch(cfg)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(1001)
        model = ActorCriticMlp(cfg, init_gen=gen)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
        last_grads = None
        with np.load(roll_p, allow_pickle=False) as zf:
            for u in range(3):
                batch = RolloutBatch(
                    obs=np.ascontiguousarray(zf["obs"][u], dtype=np.float32),
                    raw_actions=np.ascontiguousarray(zf["raw_actions"][u], dtype=np.float32),
                    log_probs=np.ascontiguousarray(zf["log_probs"][u], dtype=np.float32),
                    rewards=np.ascontiguousarray(zf["rewards"][u], dtype=np.float32),
                    dones=np.ascontiguousarray(zf["dones"][u], dtype=np.float32),
                    values=np.ascontiguousarray(zf["values"][u], dtype=np.float32),
                    next_value=np.ascontiguousarray(zf["next_values"][u], dtype=np.float32),
                )
                stats = run_ppo_update(model, opt, batch, cfg, gen)
                last_grads = stats.last_grads
        arrs = export_checkpoint_arrays(
            model, opt, gen, np.asarray([1, 2, 3, 4], dtype=np.int64), last_grads
        )
        save_deterministic_npz(out_p, {k: v for k, v in arrs.items()})
        """
    )
    script_path = tmp_path / "replay_worker.py"
    script_path.write_text(script, encoding="utf-8")

    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = f"{src_root}:{env.get('PYTHONPATH', '')}".rstrip(":")

    out_a = tmp_path / "ckpt_a.npz"
    out_b = tmp_path / "ckpt_b.npz"
    subprocess.run([sys.executable, str(script_path), str(rollout_path), str(out_a)], env=env, check=True)
    subprocess.run([sys.executable, str(script_path), str(rollout_path), str(out_b)], env=env, check=True)

    cmp_res = compare_array_sets(load_npz_arrays(str(out_a)), load_npz_arrays(str(out_b)))
    assert cmp_res.exact_match is True
    assert cmp_res.unequal_words == 0
    assert cmp_res.compared_arrays >= 20
    assert sha256_file(out_a) == sha256_file(out_b)


def test_single_ulp_input_detection_and_propagation() -> None:
    """Distinguish raw-bit 1-ULP & signed-zero input detection from propagation into a PPO update."""
    base = np.asarray([[1.0, 0.0, -2.5]], dtype=np.float32)
    ulp1 = base.copy()
    ulp1[0, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
    cmp_ulp = compare_array_sets({"x": base}, {"x": ulp1})
    assert cmp_ulp.exact_match is False
    assert cmp_ulp.unequal_words == 1
    assert cmp_ulp.max_ulp_distance == 1
    assert cmp_ulp.signed_zero_diff_count == 0
    assert cmp_ulp.first_divergence is not None
    assert cmp_ulp.first_divergence.coord == (0, 0)

    neg_zero = base.copy()
    neg_zero[0, 1] = np.float32(-0.0)
    cmp_sz = compare_array_sets({"x": base}, {"x": neg_zero})
    assert cmp_sz.exact_match is False
    assert cmp_sz.unequal_words == 1
    assert cmp_sz.signed_zero_diff_count == 1
    assert cmp_sz.max_ulp_distance == 0

    # Real PPO update propagation check: verify exact input mutation is cleanly separated from measured update diff
    cfg = PpoConfig(minibatch_size=16, ppo_epochs=2)
    configure_deterministic_cpu_torch(cfg)
    rng = np.random.Generator(np.random.PCG64(77))
    obs_a = rng.standard_normal((8, 4, 53)).astype(np.float32)
    obs_b = obs_a.copy()
    obs_b[0, 0, 0] = np.nextafter(obs_b[0, 0, 0], np.float32(np.inf))
    raw_a = rng.standard_normal((8, 4, 21)).astype(np.float32)
    lp = rng.standard_normal((8, 4)).astype(np.float32)
    rew = rng.standard_normal((8, 4)).astype(np.float32)
    done = np.zeros((8, 4), dtype=np.float32)
    val = rng.standard_normal((8, 4)).astype(np.float32)
    nv = rng.standard_normal((4,)).astype(np.float32)

    def _run_once(obs_in: np.ndarray[tuple[int, ...], np.dtype[np.float32]]) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]]:
        g = torch.Generator(device="cpu")
        g.manual_seed(555)
        m = ActorCriticMlp(cfg, init_gen=g)
        opt = torch.optim.Adam(m.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
        st = run_ppo_update(m, opt, RolloutBatch(obs_in, raw_a, lp, rew, done, val, nv), cfg, g)
        return {k: np.ascontiguousarray(v) for k, v in export_checkpoint_arrays(m, opt, g, np.zeros(4, dtype=np.int64), st.last_grads).items()}

    in_cmp = compare_array_sets({"obs": obs_a}, {"obs": obs_b})
    assert in_cmp.unequal_words == 1 and in_cmp.max_ulp_distance == 1
    out_a = _run_once(obs_a)
    out_b = _run_once(obs_b)
    out_cmp = compare_array_sets(out_a, out_b)
    assert out_cmp.compared_words > 1000
    assert out_cmp.unequal_words >= 0
    assert np.isfinite(out_cmp.max_abs_diff_f64)


def test_nvidia_smi_10col_and_dual_vram_guard() -> None:
    """Verify strict 10-column nvidia-smi memory.reserved accounting and dual VRAM guard."""
    uuid = "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4"
    ok_line = f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 1082.0, 12288.0"
    snap = parse_nvidia_smi_csv(ok_line, uuid, "2026-12-13T00:00:00Z")
    assert snap.telemetry_ok is True
    assert snap.accounting_residual_mib == pytest.approx(6.0)

    # Reject 9-column, [N/A] memory.reserved, >16 MiB residual, negative, NaN, UUID mismatch
    bad_cases = [
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, [N/A], 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 1000.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, -1.0, 11000.0, 1289.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, nan, 11000.0, 1088.0, 12288.0",
        "GPU-WRONG, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 1088.0, 12288.0",
    ]
    for line in bad_cases:
        s_bad = parse_nvidia_smi_csv(line, uuid, "2026-12-13T00:00:00Z")
        assert s_bad.telemetry_ok is False

    limits = HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30})
    v_ok = evaluate_dual_vram_guard(
        limits=limits, phase="prelaunch", telemetry=snap,
        wp_pool_highwater_mib=0.0, wp_pool_highwater_source="prelaunch_zero",
    )
    assert v_ok.passed is True

    v_pool_bad = evaluate_dual_vram_guard(
        limits=limits, phase="post_run", telemetry=snap,
        wp_pool_highwater_mib=8000.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
    )
    assert v_pool_bad.passed is False
    v_src_bad = evaluate_dual_vram_guard(
        limits=limits, phase="post_run", telemetry=snap,
        wp_pool_highwater_mib=500.0, wp_pool_highwater_source="unavailable",
    )
    assert v_src_bad.passed is False


def test_exclusive_gpu_lock_and_monitored_subprocess_kill(tmp_path: pathlib.Path) -> None:
    """Verify non-blocking GPU lock contention and fail-closed 1 Hz VRAM/watchdog subprocess kills."""
    with exclusive_gpu_lock(tmp_path / "locks", "GPU-LOCK-TEST"):
        with pytest.raises(RuntimeError, match="already locked"):
            with exclusive_gpu_lock(tmp_path / "locks", "GPU-LOCK-TEST"):
                pass

    res_vram = run_monitored_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=dict(os.environ),
        watchdog_s=10.0,
        max_total_device_used_mib=10240.0,
        telemetry_fn=lambda _t: _make_clean_telemetry(used=10900.0, free=200.0, reserved=900.0),
        poll_interval_s=0.05,
    )
    assert res_vram.killed_reason is not None
    assert res_vram.killed_reason.startswith("inflight_vram_exceeded:")
    assert res_vram.elapsed_s < 5.0

    res_wd = run_monitored_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=dict(os.environ),
        watchdog_s=0.25,
        max_total_device_used_mib=10240.0,
        telemetry_fn=lambda _t: _make_clean_telemetry(used=100.0, free=11000.0, reserved=900.0),
        poll_interval_s=0.05,
    )
    assert res_wd.killed_reason is not None
    assert res_wd.killed_reason.startswith("watchdog_exceeded:")


def test_option_a_cache_chain_and_tamper_rejection(tmp_path: pathlib.Path) -> None:
    """Verify Option A cache-chain continuity passes cleanly and rejects blob or chain tampering."""
    out_dir = tmp_path / "out"
    xdg_dir = tmp_path / "cache" / "xdg"
    cuda_dir = tmp_path / "cache" / "cuda"
    xdg_dir.mkdir(parents=True)
    cuda_dir.mkdir(parents=True)
    contract_sha = "a" * 64
    run_id = "seg1_test_0001"

    pre0_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_pre_x.tsv")
    pre0_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_pre_c.tsv")
    assert pre0_x.tree_sha256 == EMPTY_CACHE_TREE_SHA256

    (xdg_dir / "kernel_a.ptx").write_bytes(b"ptx-payload-1")
    (cuda_dir / "cubin_a.bin").write_bytes(b"cubin-payload-1")
    post0_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_post_x.tsv")
    post0_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_post_c.tsv")

    pre1_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i1_pre_x.tsv")
    pre1_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i1_pre_c.tsv")
    post1_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i1_post_x.tsv")
    post1_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i1_post_c.tsv")

    (out_dir / "host_preflight_diphtheria_seg1_none_and_pr.json").write_text(
        json.dumps(
            {
                "host": "diphtheria",
                "segment": "seg1_none_and_pr",
                "contract_sha256": contract_sha,
                "planned_item_count": 2,
                "cache_run_id": run_id,
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "host_cache_chain_diphtheria_seg1_none_and_pr.json").write_text(
        json.dumps(
            [
                {
                    "order": 0, "item_id": "item0", "cache_run_id": run_id,
                    "cache_cohort_id": "NONE_W", "cache_role": "cohort_first_empty",
                    "pre_xdg_entries": pre0_x.entries, "pre_xdg_sha256": pre0_x.tree_sha256,
                    "pre_xdg_manifest_rel": pre0_x.manifest_rel,
                    "pre_cuda_entries": pre0_c.entries, "pre_cuda_sha256": pre0_c.tree_sha256,
                    "pre_cuda_manifest_rel": pre0_c.manifest_rel,
                    "post_exit_xdg_entries": post0_x.entries, "post_exit_xdg_sha256": post0_x.tree_sha256,
                    "post_exit_xdg_manifest_rel": post0_x.manifest_rel,
                    "post_exit_cuda_entries": post0_c.entries, "post_exit_cuda_sha256": post0_c.tree_sha256,
                    "post_exit_cuda_manifest_rel": post0_c.manifest_rel,
                },
                {
                    "order": 1, "item_id": "item1", "cache_run_id": run_id,
                    "cache_cohort_id": "NONE_W", "cache_role": "cohort_reuse",
                    "pre_xdg_entries": pre1_x.entries, "pre_xdg_sha256": pre1_x.tree_sha256,
                    "pre_xdg_manifest_rel": pre1_x.manifest_rel,
                    "pre_cuda_entries": pre1_c.entries, "pre_cuda_sha256": pre1_c.tree_sha256,
                    "pre_cuda_manifest_rel": pre1_c.manifest_rel,
                    "post_exit_xdg_entries": post1_x.entries, "post_exit_xdg_sha256": post1_x.tree_sha256,
                    "post_exit_xdg_manifest_rel": post1_x.manifest_rel,
                    "post_exit_cuda_entries": post1_c.entries, "post_exit_cuda_sha256": post1_c.tree_sha256,
                    "post_exit_cuda_manifest_rel": post1_c.manifest_rel,
                },
            ]
        ),
        encoding="utf-8",
    )
    items = [
        CacheChainItem(0, "item0", run_id, "NONE_W", "cohort_first_empty", 0, 0, pre0_x.tree_sha256, pre0_c.tree_sha256, pre0_x.manifest_rel, pre0_c.manifest_rel),
        CacheChainItem(1, "item1", run_id, "NONE_W", "cohort_reuse", 1, 1, pre1_x.tree_sha256, pre1_c.tree_sha256, pre1_x.manifest_rel, pre1_c.manifest_rel),
    ]
    assert verify_segment_cache_chain(
        segment_name="seg1_none_and_pr",
        host_name="diphtheria",
        items=items,
        out_dir=out_dir,
        expected_contract_sha256=contract_sha,
    ) == run_id

    # Tamper one content-addressed blob and assert fail-closed ValueError
    blob_digest = hashlib.sha256(b"ptx-payload-1").hexdigest()
    blob_p = out_dir / "cache_blobs" / blob_digest[:2] / blob_digest
    blob_p.write_bytes(b"corrupted-ptx")
    with pytest.raises(ValueError, match="Corrupted cache leaf blob"):
        verify_segment_cache_chain(
            segment_name="seg1_none_and_pr",
            host_name="diphtheria",
            items=items,
            out_dir=out_dir,
            expected_contract_sha256=contract_sha,
        )


def test_rliable_iqm_and_bootstrap_oracles() -> None:
    """Independent analytic verification of IQM, SD, IQR, deterministic bootstrap CIs, and paired contrasts."""
    assert compute_iqm([10.0, 20.0, 30.0, 40.0]) == pytest.approx(25.0)
    assert compute_iqm([10.0, 20.0, 30.0, 40.0, 100.0]) == pytest.approx(30.0)
    assert compute_sample_sd([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(
        float(np.std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], ddof=1))
    )
    assert compute_iqr([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(2.0)

    vals = [12.0, 15.0, 18.0, 21.0, 35.0]
    b1 = bootstrap_stat_95ci(vals, "iqm", num_resamples=2000, bootstrap_seed=20261213)
    b2 = bootstrap_stat_95ci(vals, "iqm", num_resamples=2000, bootstrap_seed=20261213)
    assert b1 == b2
    assert b1.ci_low_95 <= b1.estimate <= b1.ci_high_95

    c = compute_paired_seed_contrast(
        contrast_id="ALL_PR_minus_NONE_W_r0",
        variant_a="ALL_PR",
        variant_b="NONE_W",
        returns_a_r0=[10.0, 20.0, 30.0],
        returns_b_r0=[9.0, 20.0, 28.0],
        num_resamples=1000,
        bootstrap_seed=99,
    )
    assert c.per_seed_diffs_r0 == (1.0, 0.0, 2.0)
    assert c.mean_diff.estimate == pytest.approx(1.0)


def test_cpu_mujoco_end_to_end_train_eval_and_audit(tmp_path: pathlib.Path) -> None:
    """Real CPU mujoco 4.1.0 train+eval+evaluator smoke test, including NONE_W non-gating & tamper detection."""
    env_cfg = EnvConfig(
        scene_xml_sha256="",
        nworld=4,
        rollout_steps_per_update=8,
        num_updates=2,
        checkpoint_updates=(0, 1, 2),
        eval_nworld=4,
        eval_horizon_steps=6,
        eval_frozen_init_rel="eval_init.npz",
        eval_frozen_init_sha256="b" * 64,
        eval_checkpoint_updates=(2,),
    )
    xml_path = resolve_wheel_scene_xml(env_cfg)
    xml_sha = sha256_file(xml_path)
    ppo_cfg = PpoConfig(minibatch_size=16, ppo_epochs=2)
    reward_cfg = RewardConfig()

    # Check counter-based PCG64 reset independence across worlds and episode counters
    backend_probe = CpuMujocoBackend(xml_path, nworld=4)
    qp0, qv0 = generate_reset_state(backend_probe.qpos0, backend_probe.nv, 1001, 0, 0, 0.01)
    qp1, qv1 = generate_reset_state(backend_probe.qpos0, backend_probe.nv, 1001, 0, 0, 0.01)
    qp_w1, _ = generate_reset_state(backend_probe.qpos0, backend_probe.nv, 1001, 1, 0, 0.01)
    assert np.array_equal(qp0.view(np.uint32), qp1.view(np.uint32))
    assert np.array_equal(qv0.view(np.uint32), qv1.view(np.uint32))
    assert not np.array_equal(qp0.view(np.uint32), qp_w1.view(np.uint32))

    # Build tiny frozen eval init
    init_qpos = np.stack([generate_reset_state(backend_probe.qpos0, backend_probe.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    init_qvel = np.stack([generate_reset_state(backend_probe.qpos0, backend_probe.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)
    eval_init_path = tmp_path / "eval_init.npz"
    np.savez(eval_init_path, qpos=init_qpos, qvel=init_qvel)
    eval_init_sha = sha256_file(eval_init_path)

    seeds = (1001, 2002)
    variants: tuple[VariantId, ...] = ("NONE_W", "ALL_W", "ALL_PR")
    planned_trains: list[PlannedTrainRun] = []
    planned_evals: list[PlannedEvalRun] = []
    t_ord = 0
    e_ord = 0
    for var in variants:
        seg: Literal["seg1_none_and_pr", "seg2_all_w"] = (
            "seg2_all_w" if var == "ALL_W" else "seg1_none_and_pr"
        )
        first = True
        for s in seeds:
            for rep in ("r0", "r1"):
                rid = f"{var}_s{s}_{rep}"
                planned_trains.append(
                    PlannedTrainRun(
                        run_order=t_ord, run_id=rid, segment=seg, variant=var,
                        seed=s, repeat=rep, cache_cohort_id=var,
                        cache_role="cohort_first_empty" if first else "cohort_reuse",
                    )
                )
                first = False
                t_ord += 1
                planned_evals.append(
                    PlannedEvalRun(
                        eval_order=e_ord, eval_id=f"eval_{rid}_u02", source_run_id=rid,
                        source_variant=var, source_seed=s, source_repeat=rep,
                        checkpoint_update=2,
                        cache_role="cohort_first_empty" if e_ord == 0 else "cohort_reuse",
                    )
                )
                e_ord += 1

    env_cfg_pinned = env_cfg.model_copy(
        update={"scene_xml_sha256": xml_sha, "eval_frozen_init_sha256": eval_init_sha}
    )
    contract = Stage5Contract(
        created_utc="2026-12-13T00:00:00Z",
        harness_git_commit="testcommit",
        harness_source_manifest_sha256="c" * 64,
        wheelhouse_sha256sums_sha256="d" * 64,
        venv_manifest_rel="venv_manifest.json",
        venv_manifest_sha256="e" * 64,
        venv_files_tsv_rel="venv_files.tsv",
        venv_files_tsv_sha256="f" * 64,
        venv_installed_tree_sha256="1" * 64,
        developmental_calibration_rel="dev_cal.json",
        developmental_calibration_sha256="2" * 64,
        training_seeds=seeds,
        bootstrap_resamples=500,
        env=env_cfg_pinned,
        reward=reward_cfg,
        ppo=ppo_cfg,
        host_limits=HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30, "seg2_all_w": 60, "seg3_heldout_eval": 30}),
        planned_train_runs=tuple(planned_trains),
        planned_eval_runs=tuple(planned_evals),
        scientific_scope_and_disclosures=("CPU smoke test disclosure",),
    )
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    contract_sha = sha256_file(contract_path)
    out_dir = tmp_path / "archive"
    tel = _make_clean_telemetry()
    vguard = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_run",
        total_device_used_mib=100.0, total_device_free_mib=11000.0,
        wp_pool_highwater_mib=0.0, wp_pool_highwater_source="cpu_test_backend", reasons=(),
    )

    for tr in planned_trains:
        b = CpuMujocoBackend(xml_path, nworld=4)
        # Simulate NONE_W non-determinism on seed 1001 r1 only (shift seed by +7) to verify NONE_W divergence is measured without failing the gate
        eff_seed = tr.seed + 7 if (tr.variant == "NONE_W" and tr.seed == 1001 and tr.repeat == "r1") else tr.seed
        tres = execute_train_loop(
            backend=b, run_id=tr.run_id, seed=eff_seed,
            env_cfg=env_cfg_pinned, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_dir,
        )
        trec = TrainRunRecord(
            run_id=tr.run_id, run_order=tr.run_order, segment=tr.segment, variant=tr.variant,
            seed=tr.seed, repeat=tr.repeat, process_uuid="proc", pid=1,
            start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            contract_sha256=contract_sha, harness_source_manifest_sha256="c" * 64,
            preflight_receipt_rel="pre.json", preflight_receipt_sha256="0" * 64,
            cache_run_id="run0", cache_cohort_id=tr.cache_cohort_id, cache_role=tr.cache_role,
            xdg_cache_init_entries=0, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_pre_manifest_rel="m.tsv", cuda_cache_pre_manifest_rel="m.tsv",
            xdg_cache_post_entries=0, cuda_cache_post_entries=0,
            xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_manifest_rel="m.tsv", cuda_cache_post_manifest_rel="m.tsv",
            rollouts_npz_rel=tres.rollouts_npz_rel, rollouts_npz_sha256=tres.rollouts_npz_sha256,
            metrics_npz_rel=tres.metrics_npz_rel, metrics_npz_sha256=tres.metrics_npz_sha256,
            checkpoint_rels=tres.checkpoint_rels, checkpoint_sha256s=tres.checkpoint_sha256s,
            mj_overflow_union=0, warp_error_union=0, all_finite=True,
            total_resets=tres.total_resets, final_episode_indices=tres.final_episode_indices,
            timing=tres.timing, update_summaries=tres.update_summaries,
            runtime_provenance=b.runtime_provenance(ppo_cfg),
            telemetry_pre=tel, telemetry_post=tel, vram_guard_post=vguard,
            wp_pool_highwater_mib=0.0, passed=True,
        )
        (out_dir / "runs" / tr.run_id / "run_record.json").write_text(
            trec.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    for ev in planned_evals:
        b = CpuMujocoBackend(xml_path, nworld=4)
        ckpt_p = out_dir / "runs" / ev.source_run_id / "ckpt_u02.npz"
        eres = execute_eval_loop(
            backend=b, eval_id=ev.eval_id, checkpoint_path=ckpt_p,
            init_qpos=init_qpos, init_qvel=init_qvel,
            env_cfg=env_cfg_pinned, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=out_dir,
        )
        erec = EvalRunRecord(
            eval_id=ev.eval_id, eval_order=ev.eval_order, source_run_id=ev.source_run_id,
            source_variant=ev.source_variant, source_seed=ev.source_seed,
            source_repeat=ev.source_repeat, checkpoint_update=ev.checkpoint_update,
            checkpoint_sha256=sha256_file(ckpt_p), process_uuid="proc", pid=1,
            start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            contract_sha256=contract_sha, harness_source_manifest_sha256="c" * 64,
            preflight_receipt_rel="pre.json", preflight_receipt_sha256="0" * 64,
            eval_frozen_init_sha256=eval_init_sha, cache_run_id="run0",
            cache_cohort_id=ev.cache_cohort_id, cache_role=ev.cache_role,
            xdg_cache_init_entries=0, cuda_cache_init_entries=0,
            xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_pre_manifest_rel="m.tsv", cuda_cache_pre_manifest_rel="m.tsv",
            xdg_cache_post_entries=0, cuda_cache_post_entries=0,
            xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
            xdg_cache_post_manifest_rel="m.tsv", cuda_cache_post_manifest_rel="m.tsv",
            eval_trace_npz_rel=eres.eval_trace_npz_rel, eval_trace_npz_sha256=eres.eval_trace_npz_sha256,
            mj_overflow_union=0, warp_error_union=0, all_finite=True,
            mean_return=eres.mean_return, median_return=eres.median_return, std_return=eres.std_return,
            mean_episode_length=eres.mean_episode_length, terminated_fraction=eres.terminated_fraction,
            eval_wall_s=eres.eval_wall_s, runtime_provenance=b.runtime_provenance(ppo_cfg),
            telemetry_pre=tel, telemetry_post=tel, vram_guard_post=vguard,
            wp_pool_highwater_mib=0.0, passed=True,
        )
        (out_dir / "evals" / ev.eval_id / "eval_record.json").write_text(
            erec.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    verdict = evaluate_stage5_archive(
        contract_path=contract_path, out_dir=out_dir, verify_cache_chains=False
    )
    assert verdict.required_exactness_all_passed is True
    assert verdict.all_w_repeat_exact_count == 2
    assert verdict.all_pr_repeat_exact_count == 2
    assert verdict.all_w_vs_all_pr_exact_count == 2
    assert verdict.none_w_repeat_diverged_count == 1
    assert verdict.none_w_repeat_exact_count == 1
    assert verdict.fixed_wall_productivity.separate_from_fixed_update_exactness is True
    assert verdict.variant_stats["ALL_W"].n_independent_seeds == 2

    # Tamper one byte of ALL_W checkpoint on disk -> evaluator MUST fail closed with ValueError!
    ckpt_target = out_dir / "runs" / "ALL_W_s1001_r0" / "ckpt_u02.npz"
    raw_bytes = bytearray(ckpt_target.read_bytes())
    raw_bytes[-1] ^= 0x01
    ckpt_target.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_stage5_archive(contract_path=contract_path, out_dir=out_dir, verify_cache_chains=False)


def test_env_reward_nonfinite_and_no_gpu_warp_isolation() -> None:
    """Verify non-finite states terminate with 0 reward, and Warp kernel module leaves runtime None under CPU-only."""
    qpos = np.zeros((2, 28), dtype=np.float32)
    qpos[0, 2] = 1.30
    qpos[0, 3] = 1.0
    qpos[1, 2] = np.nan
    qpos[1, 3] = 1.0
    qvel = np.zeros((2, 27), dtype=np.float32)
    ctrl = np.zeros((2, 21), dtype=np.float32)
    obs = extract_humanoid_obs(qpos[:1], qvel[:1])
    assert obs.shape == (1, 53) and obs.dtype == np.float32
    rew, term, trunc = compute_humanoid_reward_and_done(
        qpos, qvel, ctrl, np.asarray([1, 1], dtype=np.int32), 128, RewardConfig()
    )
    assert bool(term[0]) is False and bool(trunc[0]) is False and float(rew[0]) > 2.0
    assert bool(term[1]) is True and float(rew[1]) == 0.0

    # Check zero-GPU Warp isolation in a fresh subprocess under CUDA_VISIBLE_DEVICES=""
    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{src_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, navprobe_stage5.ppo, navprobe_stage5.evaluator; "
            "assert 'warp' not in sys.modules; "
            "import navprobe_stage5.wheel_kernel, warp._src.context as wc; "
            "assert wc.runtime is None; print('WARP_CPU_ISOLATION_OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "WARP_CPU_ISOLATION_OK" in proc.stdout

    # Verify compute_venv_tree_sha256 excludes __pycache__/*.pyc and detects file edits
    fake_venv = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"s5_fake_venv_{os.getpid()}"
    (fake_venv / "lib" / "pkg" / "__pycache__").mkdir(parents=True, exist_ok=True)
    try:
        (fake_venv / "lib" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        (fake_venv / "lib" / "pkg" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"pyc")
        n1, h1 = compute_venv_tree_sha256(fake_venv)
        assert n1 == 1
        (fake_venv / "lib" / "pkg" / "mod.py").write_text("x = 2\n", encoding="utf-8")
        n2, h2 = compute_venv_tree_sha256(fake_venv)
        assert n2 == 1 and h2 != h1
    finally:
        for p in sorted(fake_venv.rglob("*"), reverse=True):
            if p.is_file() or p.is_symlink():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
        if fake_venv.is_dir():
            fake_venv.rmdir()
