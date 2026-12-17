"""CPU-only math oracles, PPO/GAE/Adam algebra, rliable IQM, telemetry, pipe-drain, and cache-chain tests (ZERO GPU)."""

from __future__ import annotations

import hashlib
import os
import pathlib
import signal
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from navprobe_harness.cache_store import EMPTY_CACHE_TREE_SHA256, persist_cache_snapshot
from navprobe_harness.gpu_host import exclusive_gpu_lock
from navprobe_stage5.cache_audit import CacheChainItem, verify_segment_cache_chain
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
)
from navprobe_stage5.guards import (
    evaluate_dual_vram_guard,
    parse_nvidia_smi_csv,
    run_monitored_subprocess,
)
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.orchestrator import compute_venv_tree_sha256
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    RolloutBatch,
    compute_gae,
    configure_deterministic_cpu_torch,
    run_ppo_update,
)
from navprobe_stage5.receipts import write_cache_chain
from navprobe_stage5.schema import (
    GpuTelemetrySnapshot,
    HostLimits,
    PpoConfig,
    RewardConfig,
)
from process_group_fixtures import SurvivorProbe
from scipy.stats import trim_mean
from stage5_receipt_fixtures import (
    cache_chain_row,
    clean_telemetry,
    write_segment_preflight,
)


def test_independent_gae_terminal_truncation_boundary_and_async_resets() -> None:
    """Verify exact GAE algebra across truncation (delta=8.9), true terminal, rollout boundary, and async multi-world."""
    # Exact independent example: reward=1, V=2, final_V=10, gamma=0.99, truncated=True, terminated=False -> delta=8.9
    rewards = np.asarray([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    values = np.asarray([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]], dtype=np.float32)
    terminated = np.asarray([[False, True, False], [False, False, False]], dtype=np.bool_)
    truncated = np.asarray([[True, False, False], [False, False, False]], dtype=np.bool_)
    trunc_boot = np.asarray([[10.0, 99.0, 99.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    next_value = np.asarray([3.0, 3.0, 3.0], dtype=np.float32)
    gamma, lam = 0.99, 0.95

    adv, ret = compute_gae(
        rewards=rewards, values=values, terminated=terminated, truncated=truncated,
        trunc_bootstrap_values=trunc_boot, next_value=next_value, gamma=gamma, gae_lambda=lam,
    )
    # Step 1 (rollout boundary t=T-1) for all 3 worlds: delta1 = 5 + 0.99*3 - 4 = 3.97
    d1 = 5.0 + gamma * 3.0 - 4.0
    for w in range(3):
        assert float(adv[1, w]) == pytest.approx(d1, abs=1e-5)
    # World 0 at t=0: TRUNCATED -> bootstraps V_final=10.0, does NOT bleed d1 across reset!
    assert float(adv[0, 0]) == pytest.approx(1.0 + gamma * 10.0 - 2.0, abs=1e-5)
    assert float(adv[0, 0]) == pytest.approx(8.9, abs=1e-5)
    # World 1 at t=0: TRUE TERMINAL -> 0.0 bootstrap, does NOT bleed d1!
    assert float(adv[0, 1]) == pytest.approx(1.0 - 2.0, abs=1e-5)
    # World 2 at t=0: CONTINUING -> bootstraps V[1,2]=4.0 AND recurses gamma*lam*d1!
    expected_w2_t0 = (1.0 + gamma * 4.0 - 2.0) + gamma * lam * d1
    assert float(adv[0, 2]) == pytest.approx(expected_w2_t0, abs=1e-5)
    assert np.allclose(ret, adv + values, atol=1e-6)


def _independent_numpy_ppo_loss(
    params: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
    obs: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    act: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    old_lp: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    adv: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ret: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    cfg: PpoConfig,
) -> tuple[float, float, float, float, np.ndarray[tuple[int, ...], np.dtype[np.float64]]]:
    """100% independent pure-NumPy float64 PPO-Clip + value + entropy forward & loss oracle."""
    h_a = np.tanh(obs @ params["actor_l0.weight"].T + params["actor_l0.bias"])
    h_a = np.tanh(h_a @ params["actor_l1.weight"].T + params["actor_l1.bias"])
    mean = h_a @ params["actor_head.weight"].T + params["actor_head.bias"]

    h_c = np.tanh(obs @ params["critic_l0.weight"].T + params["critic_l0.bias"])
    h_c = np.tanh(h_c @ params["critic_l1.weight"].T + params["critic_l1.bias"])
    val = (h_c @ params["critic_head.weight"].T + params["critic_head.bias"]).reshape(-1)

    log_std = params["log_std"]
    z = (act - mean) * np.exp(-log_std)
    new_lp = np.sum(-0.5 * (z * z + 2.0 * log_std + np.log(2.0 * np.pi)), axis=-1)
    entropy = float(np.sum(0.5 * (1.0 + np.log(2.0 * np.pi)) + log_std))

    ratio = np.exp(new_lp - old_lp)
    clipped = np.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
    pg_loss = float(np.mean(np.maximum(-adv * ratio, -adv * clipped)))
    v_loss = float(0.5 * np.mean((val - ret) ** 2))
    total = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
    return total, pg_loss, v_loss, entropy, ratio


def test_independent_ppo_loss_grad_and_adam_first_step_algebra() -> None:
    """Independent pure-NumPy PPO clipped/unclipped loss, central finite-diff grads, grad-clip, and Adam step-1 oracle."""
    for case_name, max_gn in (("unclipped_grad", 100.0), ("active_grad_clip", 0.05)):
        cfg = PpoConfig(
            obs_dim=4, act_dim=2, hidden_dim=4, ppo_epochs=1, minibatch_size=4,
            normalize_advantages=False, learning_rate=1e-3, adam_eps=1e-5, max_grad_norm=max_gn,
            clip_eps=0.2, vf_coef=0.5, ent_coef=0.005,
        )
        configure_deterministic_cpu_torch(cfg)
        g = torch.Generator(device="cpu")
        g.manual_seed(123)
        model = ActorCriticMlp(cfg, init_gen=g)

        obs_np = np.asarray(
            [[0.2, -0.3, 0.5, 0.1], [-0.4, 0.1, 0.2, -0.6], [0.7, 0.2, -0.1, 0.3], [-0.2, 0.4, 0.6, -0.5]],
            dtype=np.float32,
        )
        act_np = np.asarray([[0.1, -0.2], [0.3, 0.0], [-0.2, 0.4], [0.0, -0.1]], dtype=np.float32)

        #Snapshot initial parameters in float64 BEFORE calling run_ppo_update
        p0: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]] = {
            name: param.detach().numpy().astype(np.float64).copy()
            for name, param in model.named_parameters()
        }
        # Compute exact initial log_probs independently, then offset old_lp so BOTH clipped & unclipped branches trigger!
        # Sample 0: adv > 0, ratio = exp(+0.37) ~ 1.448 > 1.2 (CLIPPED)
        # Sample 1: adv > 0, ratio = exp(+0.05) ~ 1.051 in [0.8, 1.2] (UNCLIPPED)
        # Sample 2: adv < 0, ratio = exp(-0.43) ~ 0.651 < 0.8 (CLIPPED)
        # Sample 3: adv < 0, ratio = exp(-0.05) ~ 0.951 in [0.8, 1.2] (UNCLIPPED)
        with torch.no_grad():
            lp0_np = model.evaluate_actions(torch.from_numpy(obs_np), torch.from_numpy(act_np))[0].numpy()
        offsets = np.asarray([0.37, 0.05, -0.43, -0.05], dtype=np.float32)
        old_lp_np = (lp0_np - offsets).astype(np.float32)

        # Choose rewards/values with terminated=True so GAE adv == rewards - values exactly (+1.5, +1.2, -1.5, -1.2)
        values_np = np.asarray([[0.2, 0.3], [0.4, 0.5]], dtype=np.float32)
        rewards_np = np.asarray([[1.7, 1.5], [-1.1, -0.7]], dtype=np.float32)
        term_np = np.ones((2, 2), dtype=np.bool_)
        trunc_np = np.zeros((2, 2), dtype=np.bool_)
        adv_oracle = (rewards_np - values_np).reshape(-1).astype(np.float64)
        ret_oracle = rewards_np.reshape(-1).astype(np.float64)

        _tot_l, pg_l, v_l, ent_l, ratios = _independent_numpy_ppo_loss(
            p0, obs_np.astype(np.float64), act_np.astype(np.float64),
            old_lp_np.astype(np.float64), adv_oracle, ret_oracle, cfg,
        )
        assert ratios[0] > 1.2 and 0.8 < ratios[1] < 1.2 and ratios[2] < 0.8 and 0.8 < ratios[3] < 1.2

        # Compute independent central finite-difference gradients for EVERY scalar parameter!
        eps_fd = 1e-5
        fd_grads: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float64]]] = {}
        for name, arr in p0.items():
            g_arr = np.zeros_like(arr)
            flat = g_arr.reshape(-1)
            for idx in range(arr.size):
                p_plus = {k: v.copy() for k, v in p0.items()}
                p_minus = {k: v.copy() for k, v in p0.items()}
                p_plus[name].reshape(-1)[idx] += eps_fd
                p_minus[name].reshape(-1)[idx] -= eps_fd
                lp_val = _independent_numpy_ppo_loss(
                    p_plus, obs_np.astype(np.float64), act_np.astype(np.float64),
                    old_lp_np.astype(np.float64), adv_oracle, ret_oracle, cfg,
                )[0]
                lm_val = _independent_numpy_ppo_loss(
                    p_minus, obs_np.astype(np.float64), act_np.astype(np.float64),
                    old_lp_np.astype(np.float64), adv_oracle, ret_oracle, cfg,
                )[0]
                flat[idx] = (lp_val - lm_val) / (2.0 * eps_fd)
            fd_grads[name] = g_arr

        fd_total_norm = float(np.sqrt(sum(float(np.sum(g_a * g_a)) for g_a in fd_grads.values())))
        if case_name == "active_grad_clip":
            assert fd_total_norm > max_gn * 2.0, f"Expected active clip, got norm {fd_total_norm}"
        clip_scale = min(1.0, max_gn / (fd_total_norm + 1e-6))

        batch = RolloutBatch(
            obs=obs_np.reshape(2, 2, 4), raw_actions=act_np.reshape(2, 2, 2),
            log_probs=old_lp_np.reshape(2, 2), rewards=rewards_np,
            terminated=term_np, truncated=trunc_np, values=values_np,
            trunc_bootstrap_values=np.zeros((2, 2), dtype=np.float32),
            next_value=np.zeros((2,), dtype=np.float32),
        )
        opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
        stats = run_ppo_update(model, opt, batch, cfg, g)

        # 1. Verify PPO policy_loss, value_loss, entropy, and pre-clip grad_norm against independent NumPy oracle
        assert stats.policy_loss == pytest.approx(pg_l, abs=1e-5)
        assert stats.value_loss == pytest.approx(v_l, abs=1e-5)
        assert stats.entropy == pytest.approx(ent_l, abs=1e-5)
        assert stats.grad_norm_mean == pytest.approx(fd_total_norm, rel=1e-3)
        assert stats.clip_fraction == pytest.approx(0.5, abs=1e-6)  # Exactly 2 of 4 samples outside [0.8, 1.2]!

        # 2. Verify EVERY parameter's gradient and delivered Adam step-1 update against independent FD oracle!
        for name, param in model.named_parameters():
            exp_g = fd_grads[name] * clip_scale
            assert np.allclose(stats.last_grads[name].astype(np.float64), exp_g, atol=2e-4, rtol=2e-3), (
                f"{case_name}: grad mismatch on {name}"
            )
            # Exact Adam step-1 update computed ONLY from independent finite-difference gradients:
            exp_w1 = p0[name] - cfg.learning_rate * (exp_g / (np.abs(exp_g) + cfg.adam_eps))
            got_w1 = param.detach().numpy().astype(np.float64)
            assert np.allclose(got_w1, exp_w1, atol=2e-5), f"{case_name}: Adam weight mismatch on {name}"


def test_learner_only_fresh_process_bit_exact_replay(tmp_path: pathlib.Path) -> None:
    """Two independent fresh OS subprocesses replaying frozen rollouts produce 0-bit identical checkpoints."""
    rng = np.random.Generator(np.random.PCG64(4242))
    rollout_path = tmp_path / "frozen_rollouts.npz"
    t_steps, nworld, obs_dim, act_dim = 8, 4, 53, 21
    term = rng.random((3, t_steps, nworld)) < 0.05
    trunc = (~term) & (rng.random((3, t_steps, nworld)) < 0.05)
    np.savez(
        rollout_path,
        obs=rng.standard_normal((3, t_steps, nworld, obs_dim)).astype(np.float32),
        raw_actions=rng.standard_normal((3, t_steps, nworld, act_dim)).astype(np.float32),
        log_probs=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        rewards=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        terminated=term.astype(np.bool_),
        truncated=trunc.astype(np.bool_),
        values=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        trunc_bootstrap_values=rng.standard_normal((3, t_steps, nworld)).astype(np.float32),
        next_values=rng.standard_normal((3, nworld)).astype(np.float32),
    )

    script = textwrap.dedent(
        """
        import pathlib, sys, numpy as np, torch
        from navprobe_stage5.io_utils import save_deterministic_npz
        from navprobe_stage5.ppo import (
            ActorCriticMlp, ResumableCheckpointEnvState, RolloutBatch,
            configure_deterministic_cpu_torch, export_checkpoint_arrays, run_ppo_update,
        )
        from navprobe_stage5.schema import PpoConfig

        roll_p, out_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
        cfg = PpoConfig(minibatch_size=16, ppo_epochs=3)
        configure_deterministic_cpu_torch(cfg)
        gen = torch.Generator(device="cpu"); gen.manual_seed(1001)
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
                    terminated=np.ascontiguousarray(zf["terminated"][u], dtype=np.bool_),
                    truncated=np.ascontiguousarray(zf["truncated"][u], dtype=np.bool_),
                    values=np.ascontiguousarray(zf["values"][u], dtype=np.float32),
                    trunc_bootstrap_values=np.ascontiguousarray(zf["trunc_bootstrap_values"][u], dtype=np.float32),
                    next_value=np.ascontiguousarray(zf["next_values"][u], dtype=np.float32),
                )
                last_grads = run_ppo_update(model, opt, batch, cfg, gen).last_grads
        env_st = ResumableCheckpointEnvState(
            episode_indices=np.asarray([1, 2, 3, 4], dtype=np.int64),
            episode_lengths=np.asarray([5, 6, 7, 8], dtype=np.int32),
            episode_returns=np.asarray([1.5, 2.5, 3.5, 4.5], dtype=np.float64),
            total_resets=10,
            sim_qpos=np.zeros((4, 28), dtype=np.float32),
            sim_qvel=np.zeros((4, 27), dtype=np.float32),
            sim_qacc_warmstart=np.zeros((4, 27), dtype=np.float32),
            sim_time=np.zeros((4,), dtype=np.float32),
        )
        arrs = export_checkpoint_arrays(model, opt, gen, env_st, last_grads)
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
    env["PYTHONPATH"] = str(src_root)

    out_a, out_b = tmp_path / "ckpt_a.npz", tmp_path / "ckpt_b.npz"
    subprocess.run([sys.executable, str(script_path), str(rollout_path), str(out_a)], env=env, check=True)
    subprocess.run([sys.executable, str(script_path), str(rollout_path), str(out_b)], env=env, check=True)

    cmp_res = compare_array_sets(load_npz_arrays(str(out_a)), load_npz_arrays(str(out_b)))
    assert cmp_res.exact_match is True and cmp_res.unequal_words == 0 and cmp_res.nonfinite_count_a == 0
    assert sha256_file(out_a) == sha256_file(out_b)


def test_single_ulp_signed_zero_and_same_nan_rejection() -> None:
    """Verify 1-ULP detection, signed-zero detection, same-NaN rejection, and finite PPO update measurement."""
    base = np.asarray([[1.0, 0.0, -2.5]], dtype=np.float32)
    ulp1 = base.copy()
    ulp1[0, 0] = np.nextafter(np.float32(1.0), np.float32(2.0))
    cmp_ulp = compare_array_sets({"x": base}, {"x": ulp1})
    assert cmp_ulp.exact_match is False and cmp_ulp.unequal_words == 1 and cmp_ulp.max_ulp_distance == 1

    neg_zero = base.copy()
    neg_zero[0, 1] = np.float32(-0.0)
    cmp_sz = compare_array_sets({"x": base}, {"x": neg_zero})
    assert cmp_sz.exact_match is False and cmp_sz.signed_zero_diff_count == 1 and cmp_sz.max_ulp_distance == 0

    # Same-NaN tensors MUST NOT pass exact_match even though their uint32 bits are equal!
    nan_arr = np.asarray([[1.0, np.nan]], dtype=np.float32)
    cmp_nan = compare_array_sets({"x": nan_arr}, {"x": nan_arr.copy()})
    assert cmp_nan.unequal_words == 0
    assert cmp_nan.nonfinite_count_a == 1 and cmp_nan.nonfinite_count_b == 1
    assert cmp_nan.exact_match is False


def test_rliable_scipy_floor_iqm_asymmetric_n5_and_bootstrap() -> None:
    """Verify exact rliable/scipy floor-trimmed IQM on asymmetric n=5 [0,1,2,20,100] == 23/3 in point & bootstrap."""
    asym = [0.0, 1.0, 2.0, 20.0, 100.0]
    expected_iqm = 23.0 / 3.0
    assert compute_iqm(asym) == pytest.approx(expected_iqm, abs=1e-12)
    assert compute_iqm(asym) == pytest.approx(float(trim_mean(asym, 0.25)), abs=1e-12)
    assert compute_iqm([10.0, 20.0, 30.0, 40.0]) == pytest.approx(25.0)
    assert compute_sample_sd([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(
        float(np.std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], ddof=1))
    )
    assert compute_iqr([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(2.0)

    b1 = bootstrap_stat_95ci(asym, "iqm", num_resamples=2000, bootstrap_seed=20261213)
    b2 = bootstrap_stat_95ci(asym, "iqm", num_resamples=2000, bootstrap_seed=20261213)
    assert b1 == b2
    assert b1.estimate == pytest.approx(expected_iqm, abs=1e-12)
    assert b1.ci_low_95 <= b1.estimate <= b1.ci_high_95

    c = compute_paired_seed_contrast(
        contrast_id="ALL_PR_minus_NONE_W_r0", variant_a="ALL_PR", variant_b="NONE_W",
        returns_a_r0=[10.0, 20.0, 30.0], returns_b_r0=[9.0, 20.0, 28.0],
        num_resamples=1000, bootstrap_seed=99,
    )
    assert c.per_seed_diffs_r0 == (1.0, 0.0, 2.0) and c.mean_diff.estimate == pytest.approx(1.0)


def test_nvidia_smi_10col_dual_vram_live_pipe_drain_and_telemetry_exception(tmp_path: pathlib.Path) -> None:
    """Verify 10-col VRAM guard, lock, verbose >256 KiB pipe draining (no deadlock), and telemetry exception kill."""
    uuid = "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4"
    ok_line = f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 1082.0, 12288.0"
    snap = parse_nvidia_smi_csv(ok_line, uuid, "2026-12-13T00:00:00Z")
    assert snap.telemetry_ok is True and snap.accounting_residual_mib == pytest.approx(6.0)
    for bad in (
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, [N/A], 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, 200.0, 11000.0, 1000.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, -1.0, 11000.0, 1289.0, 12288.0",
        f"{uuid}, 1200, 6000, 42, 25.5, 0, nan, 11000.0, 1088.0, 12288.0",
    ):
        assert parse_nvidia_smi_csv(bad, uuid, "2026-12-13T00:00:00Z").telemetry_ok is False

    limits = HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30})
    assert evaluate_dual_vram_guard(
        limits=limits, phase="prelaunch", telemetry=snap,
        wp_pool_highwater_mib=0.0, wp_pool_highwater_source="prelaunch_zero",
    ).passed is True
    assert evaluate_dual_vram_guard(
        limits=limits, phase="post_run", telemetry=snap,
        wp_pool_highwater_mib=8000.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
    ).passed is False

    with (
        exclusive_gpu_lock(tmp_path / "locks", "GPU-LOCK-TEST"),
        pytest.raises(RuntimeError, match="already locked"),
        exclusive_gpu_lock(tmp_path / "locks", "GPU-LOCK-TEST"),
    ):
        pass

    # Verbose child writing >256 KiB to BOTH stdout and stderr must NOT deadlock on 64 KiB pipe buffer!
    res_verbose = run_monitored_subprocess(
        [sys.executable, "-c", "import sys; sys.stdout.write('A'*300000); sys.stderr.write('B'*300000)"],
        env=dict(os.environ),
        watchdog_s=10.0,
        max_total_device_used_mib=10240.0,
        telemetry_fn=lambda _t: clean_telemetry(),
        poll_interval_s=0.05,
        stdout_log_path=tmp_path / "verbose.out",
        stderr_log_path=tmp_path / "verbose.err",
    )
    assert res_verbose.returncode == 0 and res_verbose.killed_reason is None
    assert len(res_verbose.stdout) == 300000 and len(res_verbose.stderr) == 300000

    # Injected exception inside telemetry_fn kills child cleanly and reports inflight_telemetry_exception
    def _boom(_t: float) -> GpuTelemetrySnapshot:
        raise OSError("simulated_nvidia_smi_crash")

    res_exc = run_monitored_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=dict(os.environ),
        watchdog_s=10.0,
        max_total_device_used_mib=10240.0,
        telemetry_fn=_boom,
        poll_interval_s=0.05,
    )
    assert res_exc.killed_reason is not None and "inflight_telemetry_exception:OSError" in res_exc.killed_reason
    assert res_exc.elapsed_s < 5.0


@pytest.mark.parametrize("mode", ["exit", "hang"])
def test_monitored_subprocess_ends_the_whole_group_on_every_exit(tmp_path: pathlib.Path, mode: str) -> None:
    """A child the worker left running ignoring SIGTERM is killed whether the worker exits or a guard stops it.

    "exit": the worker exits 3 by itself and the call keeps that status with no kill reason.
    "hang": the telemetry guard stops the worker, which the call reports as before.
    """

    probe = SurvivorProbe(tmp_path)

    def _telemetry_fails(_t: float) -> GpuTelemetrySnapshot:
        probe.survivor_started()  # stop the worker only once its child is running
        raise OSError("simulated_nvidia_smi_crash")

    gone = False
    try:
        res = run_monitored_subprocess(
            probe.argv(mode),
            env=dict(os.environ),
            watchdog_s=60.0,
            max_total_device_used_mib=10240.0,
            telemetry_fn=(lambda _t: clean_telemetry()) if mode == "exit" else _telemetry_fails,
            poll_interval_s=0.01,
        )
        probe.survivor_started()
        gone = probe.survivor_gone()
        assert gone, "the worker's SIGTERM-ignoring child outlived run_monitored_subprocess"
        if mode == "exit":
            assert (res.returncode, res.killed_reason) == (3, None)
        else:
            assert res.killed_reason is not None and res.killed_reason.startswith("inflight_telemetry_exception:OSError")
            assert res.returncode == -signal.SIGTERM
    finally:
        probe.close(survivor_gone=gone)


def test_option_a_cache_chain_warp_isolation_and_venv_tree_hash(tmp_path: pathlib.Path) -> None:
    """Verify Option A cache chain + blob tamper rejection, non-finite reward, venv tree hash, and zero-GPU Warp isolation."""
    out_dir = tmp_path / "out"
    xdg_dir, cuda_dir = tmp_path / "cache" / "xdg", tmp_path / "cache" / "cuda"
    xdg_dir.mkdir(parents=True)
    cuda_dir.mkdir(parents=True)
    contract_sha, run_id = "a" * 64, "seg1_test_0001"

    pre0_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_pre_x.tsv")
    pre0_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_pre_c.tsv")
    (xdg_dir / "k.ptx").write_bytes(b"ptx-1")
    (cuda_dir / "c.bin").write_bytes(b"cubin-1")
    post0_x = persist_cache_snapshot(cache_dir=xdg_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_post_x.tsv")
    post0_c = persist_cache_snapshot(cache_dir=cuda_dir, out_dir=out_dir, manifest_rel="cache_manifests/i0_post_c.tsv")
    write_segment_preflight(
        out_dir, segment="seg1_none_and_pr", contract_sha256=contract_sha, cache_run_id=run_id, planned_item_count=1
    )
    write_cache_chain(
        out_dir / "host_cache_chain_diphtheria_seg1_none_and_pr.json",
        [cache_chain_row(
            order=0, item_id="item0", cache_run_id=run_id, cache_cohort_id="NONE_W", cache_role="cohort_first_empty",
            pre=(pre0_x, pre0_c), post_exit=(post0_x, post0_c),
        )],
    )
    items = [CacheChainItem(0, "item0", run_id, "NONE_W", "cohort_first_empty", 0, 0, EMPTY_CACHE_TREE_SHA256, EMPTY_CACHE_TREE_SHA256, pre0_x.manifest_rel, pre0_c.manifest_rel)]
    assert verify_segment_cache_chain(segment_name="seg1_none_and_pr", host_name="diphtheria", items=items, out_dir=out_dir, expected_contract_sha256=contract_sha) == run_id

    blob_d = hashlib.sha256(b"ptx-1").hexdigest()
    (out_dir / "cache_blobs" / blob_d[:2] / blob_d).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Corrupted cache leaf blob"):
        verify_segment_cache_chain(segment_name="seg1_none_and_pr", host_name="diphtheria", items=items, out_dir=out_dir, expected_contract_sha256=contract_sha)

    qpos = np.zeros((2, 28), dtype=np.float32)
    qpos[0, 2], qpos[0, 3], qpos[1, 2], qpos[1, 3] = 1.30, 1.0, np.nan, 1.0
    rew, term, _ = compute_humanoid_reward_and_done(
        qpos, np.zeros((2, 27), dtype=np.float32), np.zeros((2, 21), dtype=np.float32),
        np.asarray([1, 1], dtype=np.int32), 128, RewardConfig(),
    )
    assert extract_humanoid_obs(qpos[:1], np.zeros((1, 27), dtype=np.float32)).shape == (1, 53)
    assert bool(term[1]) is True and float(rew[1]) == 0.0

    fake_venv = tmp_path / "fake_venv"
    (fake_venv / "lib" / "pkg" / "__pycache__").mkdir(parents=True)
    (fake_venv / "lib" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (fake_venv / "lib" / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
    n1, h1 = compute_venv_tree_sha256(fake_venv)
    (fake_venv / "lib" / "pkg" / "mod.py").write_text("x = 2\n", encoding="utf-8")
    n2, h2 = compute_venv_tree_sha256(fake_venv)
    assert n1 == 1 and n2 == 1 and h1 != h2

    src_root = pathlib.Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(src_root)
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, navprobe_stage5.ppo, navprobe_stage5.evaluator; assert 'warp' not in sys.modules; import navprobe_harness.wheel_kernel, warp._src.context as wc; assert wc.runtime is None; print('OK')"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "OK" in proc.stdout
