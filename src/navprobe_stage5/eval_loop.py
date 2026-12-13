"""Greedy held-out evaluation loop with full native state capture and exact float64 return accounting."""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import torch

from navprobe_stage5.env_spec import compute_humanoid_reward_and_done, extract_humanoid_obs
from navprobe_stage5.loops import NpzArray, save_deterministic_npz, sha256_file
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    configure_deterministic_cpu_torch,
    load_policy_weights_from_npz,
)
from navprobe_stage5.schema import EnvConfig, PhysicalWitnessVerdict, PpoConfig, RewardConfig
from navprobe_stage5.sim_backend import VectorSimBackend
from navprobe_stage5.witness import verify_eval_trace_physical_witness


@dataclass(frozen=True)
class EvalExecutionResult:
    eval_trace_npz_rel: str
    eval_trace_npz_sha256: str
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    physical_witness: PhysicalWitnessVerdict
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
    """Evaluate a frozen checkpoint greedily on frozen initial states with native state & exact f64 returns."""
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
    fskip = env_cfg.frame_skip
    qpos_cur, qvel_cur = backend.reset_all(init_qpos, init_qvel)
    obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)

    active = np.ones((nworld,), dtype=np.bool_)
    ep_ret = np.zeros((nworld,), dtype=np.float64)
    ep_len = np.zeros((nworld,), dtype=np.int32)
    ever_terminated = np.zeros((nworld,), dtype=np.bool_)
    term_or_final_qpos = np.zeros((nworld, 28), dtype=np.float32)
    term_or_final_qvel = np.zeros((nworld, 27), dtype=np.float32)

    qpos_pre_all = np.zeros((horizon, nworld, 28), dtype=np.float32)
    qvel_pre_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    qpos_next_all = np.zeros((horizon, nworld, 28), dtype=np.float32)
    qvel_next_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    qacc_next_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    nefc_all = np.zeros((horizon, nworld), dtype=np.int32)
    nacon_all = np.zeros((horizon,), dtype=np.int32)
    pw_ov_all = np.zeros((horizon, nworld), dtype=np.int32)
    sub_mj_ov_all = np.zeros((horizon, fskip), dtype=np.int32)
    sub_wp_err_all = np.zeros((horizon, fskip), dtype=np.int32)
    step_rewards = np.zeros((horizon, nworld), dtype=np.float32)
    step_active = np.zeros((horizon, nworld), dtype=np.bool_)
    step_term = np.zeros((horizon, nworld), dtype=np.bool_)
    step_ctrl = np.zeros((horizon, nworld, ppo_cfg.act_dim), dtype=np.float32)

    mj_overflow_union = 0
    warp_error_union = 0
    all_finite = True

    t0 = time.monotonic()
    for t in range(horizon):
        qpos_pre_all[t] = qpos_cur
        qvel_pre_all[t] = qvel_cur
        with torch.no_grad():
            mean_t = model.actor_mean(torch.from_numpy(obs_cur))
            ctrl_raw = np.clip(mean_t.numpy(), np.float32(-1.0), np.float32(1.0)).astype(
                np.float32
            )
        # Explicitly zero control on already-terminated inactive worlds so post-terminal actions are canonical 0.
        ctrl_np = np.ascontiguousarray(
            np.where(active[:, None], ctrl_raw, np.float32(0.0)), dtype=np.float32
        )
        step_ctrl[t] = ctrl_np
        step_active[t] = active

        sres = backend.step(ctrl_np, fskip)
        qpos_next_all[t] = sres.qpos
        qvel_next_all[t] = sres.qvel
        qacc_next_all[t] = sres.qacc
        nefc_all[t] = sres.nefc
        nacon_all[t] = sres.nacon
        pw_ov_all[t] = sres.per_world_mj_overflow
        sub_mj_ov_all[t] = sres.substep_mj_overflow_or
        sub_wp_err_all[t] = sres.substep_warp_error_or

        mj_overflow_union |= sres.mj_overflow_mask
        warp_error_union |= sres.warp_error_mask
        if not (
            bool(np.all(np.isfinite(sres.qpos)))
            and bool(np.all(np.isfinite(sres.qvel)))
            and bool(np.all(np.isfinite(sres.qacc)))
        ):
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
        newly_term = active & term_mask
        step_rewards[t] = masked_rew
        step_term[t] = newly_term
        ep_ret += masked_rew.astype(np.float64)
        ep_len = np.where(active, ep_len + 1, ep_len)
        term_or_final_qpos = np.where(active[:, None], sres.qpos, term_or_final_qpos).astype(
            np.float32
        )
        term_or_final_qvel = np.where(active[:, None], sres.qvel, term_or_final_qvel).astype(
            np.float32
        )

        ever_terminated |= newly_term
        active = active & (~term_mask)
        qpos_cur, qvel_cur = sres.qpos, sres.qvel
        obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)
    eval_wall_s = time.monotonic() - t0

    trace_map: dict[str, NpzArray] = {
        "qpos_pre": qpos_pre_all,
        "qvel_pre": qvel_pre_all,
        "qpos_next": qpos_next_all,
        "qvel_next": qvel_next_all,
        "qacc_next": qacc_next_all,
        "terminal_or_final_qpos": term_or_final_qpos,
        "terminal_or_final_qvel": term_or_final_qvel,
        "nefc_next": nefc_all,
        "nacon_next": nacon_all,
        "per_world_mj_overflow": pw_ov_all,
        "substep_mj_overflow_or": sub_mj_ov_all,
        "substep_warp_error_or": sub_wp_err_all,
        "episode_returns_f64": ep_ret.astype(np.float64),
        "episode_lengths": ep_len.astype(np.int32),
        "terminated_mask": ever_terminated.astype(np.bool_),
        "step_rewards": step_rewards,
        "step_active": step_active,
        "step_terminated": step_term,
        "step_ctrl": step_ctrl,
    }
    trace_path = eval_dir / "eval_trace.npz"
    save_deterministic_npz(trace_path, trace_map)
    phys, mean_r, med_r, std_r, mean_l, term_f = verify_eval_trace_physical_witness(
        arrays=trace_map,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        ppo_cfg=ppo_cfg,
        nworld=nworld,
    )
    return EvalExecutionResult(
        eval_trace_npz_rel=trace_path.relative_to(out_dir).as_posix(),
        eval_trace_npz_sha256=sha256_file(trace_path),
        mj_overflow_union=mj_overflow_union,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        physical_witness=phys,
        mean_return=mean_r,
        median_return=med_r,
        std_return=std_r,
        mean_episode_length=mean_l,
        terminated_fraction=term_f,
        eval_wall_s=eval_wall_s,
    )
