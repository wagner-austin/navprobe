"""Backend-agnostic closed-loop PPO training and greedy held-out evaluation loops."""

from __future__ import annotations

import hashlib
import io
import pathlib
import time
import zipfile
from dataclasses import dataclass

import numpy as np
from numpy.lib.format import write_array
from numpy.typing import NDArray
import torch

from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
    generate_batch_reset_states,
    generate_reset_state,
)
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    RolloutBatch,
    configure_deterministic_cpu_torch,
    export_checkpoint_arrays,
    load_policy_weights_from_npz,
    run_ppo_update,
)
from navprobe_stage5.schema import (
    EnvConfig,
    PpoConfig,
    RewardConfig,
    TimingDecomposition,
    UpdateMetricSummary,
)
from navprobe_stage5.sim_backend import VectorSimBackend


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_deterministic_npz(
    path: pathlib.Path,
    arrays: dict[str, NDArray[np.float32] | NDArray[np.float64] | NDArray[np.int32] | NDArray[np.int64] | NDArray[np.uint8] | NDArray[np.bool_]],
) -> None:
    """Write an uncompressed .npz with sorted keys and fixed ZIP timestamp for bit-identical archival."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays.keys()):
            buf = io.BytesIO()
            write_array(buf, np.ascontiguousarray(arrays[k]), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, buf.getvalue())


def verify_harness_source_manifest(
    harness_root: pathlib.Path,
    manifest_path: pathlib.Path,
    expected_manifest_sha256: str,
) -> str:
    """Verify staged harness manifest SHA-256 and every listed source file under harness_root."""
    actual_msha = sha256_file(manifest_path)
    if actual_msha != expected_manifest_sha256:
        raise ValueError(
            f"Harness manifest SHA-256 mismatch: {actual_msha} != {expected_manifest_sha256}"
        )
    root = harness_root.resolve()
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {ln!r}")
        expected_digest, rel = parts[0], parts[1].lstrip("./")
        fp = (root / rel).resolve()
        if not fp.is_relative_to(root) or not fp.is_file():
            raise FileNotFoundError(f"Missing staged harness file {rel} under {root}")
        got = sha256_file(fp)
        if got != expected_digest:
            raise ValueError(
                f"Harness file digest mismatch for {rel}: {got} != {expected_digest}"
            )
    return actual_msha


@dataclass(frozen=True)
class TrainExecutionResult:
    rollouts_npz_rel: str
    rollouts_npz_sha256: str
    metrics_npz_rel: str
    metrics_npz_sha256: str
    checkpoint_rels: dict[str, str]
    checkpoint_sha256s: dict[str, str]
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    total_resets: int
    final_episode_indices: tuple[int, ...]
    timing: TimingDecomposition
    update_summaries: tuple[UpdateMetricSummary, ...]


def execute_train_loop(
    *,
    backend: VectorSimBackend,
    run_id: str,
    seed: int,
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    out_dir: pathlib.Path,
) -> TrainExecutionResult:
    """Run closed-loop PPO training on backend and write canonical raw rollouts, metrics, and checkpoints."""
    configure_deterministic_cpu_torch(ppo_cfg)
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(seed)
    model = ActorCriticMlp(ppo_cfg, init_gen=rng_gen)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=ppo_cfg.learning_rate, eps=ppo_cfg.adam_eps
    )

    nworld = backend.nworld
    t_steps = env_cfg.rollout_steps_per_update
    n_updates = env_cfg.num_updates
    episode_indices = np.zeros((nworld,), dtype=np.int64)
    ep_returns = np.zeros((nworld,), dtype=np.float64)
    ep_lengths = np.zeros((nworld,), dtype=np.int32)

    qpos_init, qvel_init = generate_batch_reset_states(
        qpos0=backend.qpos0,
        nv=backend.nv,
        seed=seed,
        episode_indices=episode_indices,
        noise_scale=env_cfg.reset_noise_scale,
    )
    t_reset0 = time.monotonic()
    qpos_cur, qvel_cur = backend.reset_all(qpos_init, qvel_init)
    sim_reset_s = time.monotonic() - t_reset0
    obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)

    ckpt_rels: dict[str, str] = {}
    ckpt_shas: dict[str, str] = {}
    io_s = 0.0

    def _save_ckpt(upd_idx: int, grads: dict[str, NDArray[np.float32]] | None) -> None:
        nonlocal io_s
        if upd_idx not in env_cfg.checkpoint_updates:
            return
        t0 = time.monotonic()
        tag = f"u{upd_idx:02d}"
        c_path = run_dir / f"ckpt_{tag}.npz"
        arrs = export_checkpoint_arrays(model, optimizer, rng_gen, episode_indices, grads)
        save_deterministic_npz(c_path, {k: v for k, v in arrs.items()})
        ckpt_rels[tag] = c_path.relative_to(out_dir).as_posix()
        ckpt_shas[tag] = sha256_file(c_path)
        io_s += time.monotonic() - t0

    _save_ckpt(0, None)

    all_obs = np.zeros((n_updates, t_steps, nworld, ppo_cfg.obs_dim), dtype=np.float32)
    all_raw_act = np.zeros((n_updates, t_steps, nworld, ppo_cfg.act_dim), dtype=np.float32)
    all_ctrl = np.zeros((n_updates, t_steps, nworld, ppo_cfg.act_dim), dtype=np.float32)
    all_lp = np.zeros((n_updates, t_steps, nworld), dtype=np.float32)
    all_rew = np.zeros((n_updates, t_steps, nworld), dtype=np.float32)
    all_done = np.zeros((n_updates, t_steps, nworld), dtype=np.float32)
    all_val = np.zeros((n_updates, t_steps, nworld), dtype=np.float32)
    all_next_val = np.zeros((n_updates, nworld), dtype=np.float32)

    sim_step_s = 0.0
    policy_infer_s = 0.0
    ppo_update_s = 0.0
    mj_overflow_union = 0
    warp_error_union = 0
    all_finite = True
    total_resets = 0
    summaries: list[UpdateMetricSummary] = []

    t_train0 = time.monotonic()
    for upd in range(n_updates):
        comp_rets: list[float] = []
        comp_lens: list[int] = []

        for step_t in range(t_steps):
            all_obs[upd, step_t] = obs_cur
            t_inf0 = time.monotonic()
            with torch.no_grad():
                obs_t = torch.from_numpy(obs_cur)
                raw_a_t, lp_t, val_t = model.sample_action(obs_t, rng_gen)
                raw_a_np = np.ascontiguousarray(raw_a_t.numpy(), dtype=np.float32)
                ctrl_np = np.ascontiguousarray(
                    np.clip(raw_a_np, np.float32(-1.0), np.float32(1.0)), dtype=np.float32
                )
                lp_np = np.ascontiguousarray(lp_t.numpy(), dtype=np.float32)
                val_np = np.ascontiguousarray(val_t.numpy(), dtype=np.float32)
            policy_infer_s += time.monotonic() - t_inf0

            t_sim0 = time.monotonic()
            sres = backend.step(ctrl_np, env_cfg.frame_skip)
            sim_step_s += time.monotonic() - t_sim0

            mj_overflow_union |= sres.mj_overflow_mask
            warp_error_union |= sres.warp_error_mask
            if not (bool(np.all(np.isfinite(sres.qpos))) and bool(np.all(np.isfinite(sres.qvel)))):
                all_finite = False

            ep_lengths += 1
            rew_np, term_mask, trunc_mask = compute_humanoid_reward_and_done(
                qpos_next=sres.qpos,
                qvel_next=sres.qvel,
                ctrl=ctrl_np,
                ep_len_after_step=ep_lengths,
                max_episode_steps=env_cfg.max_episode_steps,
                cfg=reward_cfg,
            )
            done_mask = term_mask | trunc_mask
            ep_returns += rew_np.astype(np.float64)

            all_raw_act[upd, step_t] = raw_a_np
            all_ctrl[upd, step_t] = ctrl_np
            all_lp[upd, step_t] = lp_np
            all_rew[upd, step_t] = rew_np
            all_done[upd, step_t] = done_mask.astype(np.float32)
            all_val[upd, step_t] = val_np

            if bool(np.any(done_mask)):
                qp_reset = np.zeros_like(sres.qpos)
                qv_reset = np.zeros_like(sres.qvel)
                for w in range(nworld):
                    if bool(done_mask[w]):
                        comp_rets.append(float(ep_returns[w]))
                        comp_lens.append(int(ep_lengths[w]))
                        ep_returns[w] = 0.0
                        ep_lengths[w] = 0
                        episode_indices[w] += 1
                        total_resets += 1
                        qp_w, qv_w = generate_reset_state(
                            qpos0=backend.qpos0,
                            nv=backend.nv,
                            seed=seed,
                            world_id=w,
                            episode_idx=int(episode_indices[w]),
                            noise_scale=env_cfg.reset_noise_scale,
                        )
                        qp_reset[w] = qp_w
                        qv_reset[w] = qv_w
                t_r0 = time.monotonic()
                qpos_cur, qvel_cur = backend.reset_worlds(done_mask, qp_reset, qv_reset)
                sim_reset_s += time.monotonic() - t_r0
            else:
                qpos_cur, qvel_cur = sres.qpos, sres.qvel
            obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)

        t_inf0 = time.monotonic()
        with torch.no_grad():
            next_v_np = np.ascontiguousarray(
                model.critic_value(torch.from_numpy(obs_cur)).numpy(), dtype=np.float32
            )
        policy_infer_s += time.monotonic() - t_inf0
        all_next_val[upd] = next_v_np

        t_ppo0 = time.monotonic()
        ppo_stats = run_ppo_update(
            model=model,
            optimizer=optimizer,
            batch=RolloutBatch(
                obs=all_obs[upd],
                raw_actions=all_raw_act[upd],
                log_probs=all_lp[upd],
                rewards=all_rew[upd],
                dones=all_done[upd],
                values=all_val[upd],
                next_value=next_v_np,
            ),
            cfg=ppo_cfg,
            shuffle_gen=rng_gen,
        )
        ppo_update_s += time.monotonic() - t_ppo0

        upd_num = upd + 1
        _save_ckpt(upd_num, ppo_stats.last_grads)
        summaries.append(
            UpdateMetricSummary(
                update_idx=upd_num,
                completed_episodes=len(comp_rets),
                mean_episode_return=float(np.mean(comp_rets)) if comp_rets else None,
                mean_episode_length=float(np.mean(comp_lens)) if comp_lens else None,
                mean_step_reward=float(np.mean(all_rew[upd])),
                policy_loss=ppo_stats.policy_loss,
                value_loss=ppo_stats.value_loss,
                entropy=ppo_stats.entropy,
                approx_kl=ppo_stats.approx_kl,
                clip_fraction=ppo_stats.clip_fraction,
                grad_norm_mean=ppo_stats.grad_norm_mean,
                cumulative_train_wall_s=time.monotonic() - t_train0,
            )
        )

    total_train_s = time.monotonic() - t_train0
    t_io0 = time.monotonic()
    rollouts_path = run_dir / "rollouts.npz"
    save_deterministic_npz(
        rollouts_path,
        {
            "obs": all_obs,
            "raw_actions": all_raw_act,
            "ctrl": all_ctrl,
            "log_probs": all_lp,
            "rewards": all_rew,
            "dones": all_done,
            "values": all_val,
            "next_values": all_next_val,
        },
    )
    metrics_path = run_dir / "metrics.npz"
    save_deterministic_npz(
        metrics_path,
        {
            "update_idx": np.asarray([s.update_idx for s in summaries], dtype=np.int64),
            "completed_episodes": np.asarray(
                [s.completed_episodes for s in summaries], dtype=np.int64
            ),
            "mean_episode_return": np.asarray(
                [
                    np.nan if s.mean_episode_return is None else s.mean_episode_return
                    for s in summaries
                ],
                dtype=np.float64,
            ),
            "mean_step_reward": np.asarray(
                [s.mean_step_reward for s in summaries], dtype=np.float64
            ),
            "policy_loss": np.asarray([s.policy_loss for s in summaries], dtype=np.float64),
            "value_loss": np.asarray([s.value_loss for s in summaries], dtype=np.float64),
            "entropy": np.asarray([s.entropy for s in summaries], dtype=np.float64),
            "approx_kl": np.asarray([s.approx_kl for s in summaries], dtype=np.float64),
            "clip_fraction": np.asarray([s.clip_fraction for s in summaries], dtype=np.float64),
            "grad_norm_mean": np.asarray(
                [s.grad_norm_mean for s in summaries], dtype=np.float64
            ),
            "cumulative_train_wall_s": np.asarray(
                [s.cumulative_train_wall_s for s in summaries], dtype=np.float64
            ),
        },
    )
    io_s += time.monotonic() - t_io0

    env_steps_total = n_updates * t_steps * nworld
    sim_substeps_total = env_steps_total * env_cfg.frame_skip
    timing = TimingDecomposition(
        compile_and_capture_wall_s=backend.compile_and_capture_wall_s,
        sim_step_wall_s=sim_step_s,
        sim_reset_wall_s=sim_reset_s,
        policy_infer_wall_s=policy_infer_s,
        ppo_update_wall_s=ppo_update_s,
        io_checkpoint_wall_s=io_s,
        total_train_wall_s=total_train_s,
        env_steps_total=env_steps_total,
        sim_substeps_total=sim_substeps_total,
        env_steps_per_sec=float(env_steps_total / max(total_train_s, 1e-9)),
    )
    return TrainExecutionResult(
        rollouts_npz_rel=rollouts_path.relative_to(out_dir).as_posix(),
        rollouts_npz_sha256=sha256_file(rollouts_path),
        metrics_npz_rel=metrics_path.relative_to(out_dir).as_posix(),
        metrics_npz_sha256=sha256_file(metrics_path),
        checkpoint_rels=ckpt_rels,
        checkpoint_sha256s=ckpt_shas,
        mj_overflow_union=mj_overflow_union,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        total_resets=total_resets,
        final_episode_indices=tuple(int(x) for x in episode_indices.tolist()),
        timing=timing,
        update_summaries=tuple(summaries),
    )


@dataclass(frozen=True)
class EvalExecutionResult:
    eval_trace_npz_rel: str
    eval_trace_npz_sha256: str
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    mean_return: float
    median_return: float
    std_return: float
    mean_episode_length: float
    terminated_fraction: float
    eval_wall_s: float


def execute_eval_loop(
    *,
    backend: VectorSimBackend,
    eval_id: str,
    checkpoint_path: pathlib.Path,
    init_qpos: NDArray[np.float32],
    init_qvel: NDArray[np.float32],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    out_dir: pathlib.Path,
) -> EvalExecutionResult:
    """Evaluate a frozen checkpoint greedily (actor_mean clipped to [-1, 1]) on frozen initial states."""
    configure_deterministic_cpu_torch(ppo_cfg)
    eval_dir = out_dir / "evals" / eval_id
    eval_dir.mkdir(parents=True, exist_ok=True)

    dummy_gen = torch.Generator(device="cpu")
    dummy_gen.manual_seed(0)
    model = ActorCriticMlp(ppo_cfg, init_gen=dummy_gen)
    load_policy_weights_from_npz(model, str(checkpoint_path))
    model.eval()

    nworld = backend.nworld
    horizon = env_cfg.eval_horizon_steps
    qpos_cur, qvel_cur = backend.reset_all(init_qpos, init_qvel)
    obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)

    active = np.ones((nworld,), dtype=np.bool_)
    ep_ret = np.zeros((nworld,), dtype=np.float64)
    ep_len = np.zeros((nworld,), dtype=np.int32)
    ever_terminated = np.zeros((nworld,), dtype=np.bool_)

    step_rewards = np.zeros((horizon, nworld), dtype=np.float32)
    step_active = np.zeros((horizon, nworld), dtype=np.bool_)
    step_ctrl = np.zeros((horizon, nworld, ppo_cfg.act_dim), dtype=np.float32)
    mj_overflow_union = 0
    warp_error_union = 0
    all_finite = True

    t0 = time.monotonic()
    for t in range(horizon):
        with torch.no_grad():
            mean_t = model.actor_mean(torch.from_numpy(obs_cur))
            ctrl_np = np.ascontiguousarray(
                np.clip(mean_t.numpy(), np.float32(-1.0), np.float32(1.0)), dtype=np.float32
            )
        step_ctrl[t] = ctrl_np
        step_active[t] = active
        sres = backend.step(ctrl_np, env_cfg.frame_skip)
        mj_overflow_union |= sres.mj_overflow_mask
        warp_error_union |= sres.warp_error_mask
        if not (bool(np.all(np.isfinite(sres.qpos))) and bool(np.all(np.isfinite(sres.qvel)))):
            all_finite = False

        ep_len_probe = ep_len + active.astype(np.int32)
        rew_np, term_mask, _ = compute_humanoid_reward_and_done(
            qpos_next=sres.qpos,
            qvel_next=sres.qvel,
            ctrl=ctrl_np,
            ep_len_after_step=ep_len_probe,
            max_episode_steps=horizon,
            cfg=reward_cfg,
        )
        masked_rew = np.where(active, rew_np, np.float32(0.0)).astype(np.float32)
        step_rewards[t] = masked_rew
        ep_ret += masked_rew.astype(np.float64)
        ep_len = np.where(active, ep_len + 1, ep_len)
        newly_term = active & term_mask
        ever_terminated |= newly_term
        active = active & (~term_mask)
        obs_cur = extract_humanoid_obs(sres.qpos, sres.qvel)
    eval_wall_s = time.monotonic() - t0

    trace_path = eval_dir / "eval_trace.npz"
    save_deterministic_npz(
        trace_path,
        {
            "episode_returns": ep_ret.astype(np.float32),
            "episode_lengths": ep_len.astype(np.int32),
            "terminated_mask": ever_terminated.astype(np.bool_),
            "step_rewards": step_rewards,
            "step_active": step_active,
            "step_ctrl": step_ctrl,
            "final_qpos": qpos_cur,
        },
    )
    return EvalExecutionResult(
        eval_trace_npz_rel=trace_path.relative_to(out_dir).as_posix(),
        eval_trace_npz_sha256=sha256_file(trace_path),
        mj_overflow_union=mj_overflow_union,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        mean_return=float(np.mean(ep_ret)),
        median_return=float(np.median(ep_ret)),
        std_return=float(np.std(ep_ret, ddof=1)) if nworld > 1 else 0.0,
        mean_episode_length=float(np.mean(ep_len)),
        terminated_fraction=float(np.mean(ever_terminated.astype(np.float64))),
        eval_wall_s=eval_wall_s,
    )
