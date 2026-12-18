"""Pre-allocated Stage 5 training rollout buffer, atomic step commits, and verified prefix/final NPZ writers."""

from __future__ import annotations

import pathlib
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
    generate_reset_state,
)
from navprobe_stage5.io_utils import (
    NpzArray,
    save_deterministic_npz,
    slice_verified_contact_csr,
)
from navprobe_stage5.ppo import ActorCriticMlp
from navprobe_stage5.schema import EnvConfig, RewardConfig, UpdateMetricSummary
from navprobe_stage5.sim_backend import StepResult, VectorSimBackend


class TrainRolloutBuffer:
    """Pre-allocated native + contact CSR + RL rollout buffers with atomic step commits and prefix dumps."""

    def __init__(
        self,
        *,
        n_run_upds: int,
        t_steps: int,
        nworld: int,
        frame_skip: int,
        obs_dim: int,
        act_dim: int,
    ) -> None:
        self.all_qp_pre = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
        self.all_qv_pre = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
        self.all_qp_next = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
        self.all_qv_next = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
        self.all_qa_next = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
        self.all_qp_post = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
        self.all_qv_post = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
        self.all_qp_coll = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
        self.all_nefc = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
        self.all_nacon = np.zeros((n_run_upds, t_steps), dtype=np.int32)
        self.all_pw_ncon = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
        self.all_pw_ov = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
        self.all_sub_mj_ov = np.zeros((n_run_upds, t_steps, frame_skip), dtype=np.int32)
        self.all_sub_wp_err = np.zeros((n_run_upds, t_steps, frame_skip), dtype=np.int32)
        self.all_ep_idx_pre = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int64)
        self.all_ep_len_after = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)

        self.all_obs = np.zeros((n_run_upds, t_steps, nworld, obs_dim), dtype=np.float32)
        self.all_fobs = np.zeros((n_run_upds, t_steps, nworld, obs_dim), dtype=np.float32)
        self.all_raw_act = np.zeros((n_run_upds, t_steps, nworld, act_dim), dtype=np.float32)
        self.all_ctrl = np.zeros((n_run_upds, t_steps, nworld, act_dim), dtype=np.float32)
        self.all_lp = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
        self.all_rew = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
        self.all_term = np.zeros((n_run_upds, t_steps, nworld), dtype=np.bool_)
        self.all_trunc = np.zeros((n_run_upds, t_steps, nworld), dtype=np.bool_)
        self.all_val = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
        self.all_trunc_boot = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
        self.all_next_val = np.zeros((n_run_upds, nworld), dtype=np.float32)
        self.lids = np.arange(nworld, dtype=np.int32)

        self.c_offsets_all: list[int] = [0]
        self.c_wids_all: list[NDArray[np.int32]] = []
        self.c_geoms_all: list[NDArray[np.int32]] = []
        self.u_c_off: list[int] = [0]
        self.u_c_wids: list[NDArray[np.int32]] = []
        self.u_c_geoms: list[NDArray[np.int32]] = []

    def begin_update(self) -> None:
        self.u_c_off = [0]
        self.u_c_wids = []
        self.u_c_geoms = []

    def commit_step(
        self,
        *,
        local_u: int,
        step_t: int,
        qp_pre: NDArray[np.float32],
        qv_pre: NDArray[np.float32],
        ep_idx_pre: NDArray[np.int64],
        obs_pre: NDArray[np.float32],
        sres: StepResult,
        ep_len_after: NDArray[np.int32],
        final_obs: NDArray[np.float32],
        raw_actions: NDArray[np.float32],
        ctrl: NDArray[np.float32],
        log_probs: NDArray[np.float32],
        rewards: NDArray[np.float32],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
        values: NDArray[np.float32],
        trunc_boot: NDArray[np.float32],
        qp_post: NDArray[np.float32],
        qv_post: NDArray[np.float32],
    ) -> None:
        self.all_qp_pre[local_u, step_t] = qp_pre
        self.all_qv_pre[local_u, step_t] = qv_pre
        self.all_ep_idx_pre[local_u, step_t] = ep_idx_pre
        self.all_obs[local_u, step_t] = obs_pre
        self.all_qp_next[local_u, step_t] = sres.qpos
        self.all_qv_next[local_u, step_t] = sres.qvel
        self.all_qa_next[local_u, step_t] = sres.qacc
        self.all_qp_coll[local_u, step_t] = sres.qpos_coll
        self.all_nefc[local_u, step_t] = sres.nefc
        self.all_nacon[local_u, step_t] = sres.nacon
        self.all_pw_ncon[local_u, step_t] = sres.per_world_ncon
        self.all_pw_ov[local_u, step_t] = sres.per_world_mj_overflow
        self.all_sub_mj_ov[local_u, step_t] = sres.substep_mj_overflow_or
        self.all_sub_wp_err[local_u, step_t] = sres.substep_warp_error_or
        self.all_ep_len_after[local_u, step_t] = ep_len_after
        self.all_fobs[local_u, step_t] = final_obs
        self.all_raw_act[local_u, step_t] = raw_actions
        self.all_ctrl[local_u, step_t] = ctrl
        self.all_lp[local_u, step_t] = log_probs
        self.all_rew[local_u, step_t] = rewards
        self.all_term[local_u, step_t] = terminated
        self.all_trunc[local_u, step_t] = truncated
        self.all_val[local_u, step_t] = values
        self.all_trunc_boot[local_u, step_t] = trunc_boot
        self.all_qp_post[local_u, step_t] = qp_post
        self.all_qv_post[local_u, step_t] = qv_post
        self.c_offsets_all.append(self.c_offsets_all[-1] + sres.nacon)
        self.c_wids_all.append(sres.contact_worldid)
        self.c_geoms_all.append(sres.contact_geom)
        self.u_c_off.append(self.u_c_off[-1] + sres.nacon)
        self.u_c_wids.append(sres.contact_worldid)
        self.u_c_geoms.append(sres.contact_geom)

    def persist_update_prefix(
        self,
        *,
        prefix_dir: pathlib.Path,
        out_dir: pathlib.Path,
        local_u: int,
        steps_done: int,
        tag: str,
        next_values_available: bool,
        ppo_update_completed: bool,
        update_phase: str,
    ) -> str:
        p = prefix_dir / f"{tag}.npz"
        off_arr, cw_cat, cg_cat = slice_verified_contact_csr(
            label="Train",
            steps_done=steps_done,
            offsets=self.u_c_off,
            worldids=self.u_c_wids,
            geoms=self.u_c_geoms,
        )
        payload: dict[str, NpzArray] = {
            "qpos_pre": self.all_qp_pre[local_u, :steps_done],
            "qvel_pre": self.all_qv_pre[local_u, :steps_done],
            "qpos_next": self.all_qp_next[local_u, :steps_done],
            "qvel_next": self.all_qv_next[local_u, :steps_done],
            "qacc_next": self.all_qa_next[local_u, :steps_done],
            "qpos_post_reset": self.all_qp_post[local_u, :steps_done],
            "qvel_post_reset": self.all_qv_post[local_u, :steps_done],
            "qpos_coll": self.all_qp_coll[local_u, :steps_done],
            "nefc_next": self.all_nefc[local_u, :steps_done],
            "nacon_next": self.all_nacon[local_u, :steps_done],
            "per_world_ncon": self.all_pw_ncon[local_u, :steps_done],
            "contact_offsets": off_arr,
            "contact_worldid_flat": cw_cat,
            "contact_geom_flat": cg_cat,
            "per_world_mj_overflow": self.all_pw_ov[local_u, :steps_done],
            "substep_mj_overflow_or": self.all_sub_mj_ov[local_u, :steps_done],
            "substep_warp_error_or": self.all_sub_wp_err[local_u, :steps_done],
            "episode_idx_pre": self.all_ep_idx_pre[local_u, :steps_done],
            "ep_len_after_step": self.all_ep_len_after[local_u, :steps_done],
            "logical_world_ids": self.lids,
            "obs": self.all_obs[local_u, :steps_done],
            "final_obs": self.all_fobs[local_u, :steps_done],
            "raw_actions": self.all_raw_act[local_u, :steps_done],
            "ctrl": self.all_ctrl[local_u, :steps_done],
            "log_probs": self.all_lp[local_u, :steps_done],
            "rewards": self.all_rew[local_u, :steps_done],
            "terminated": self.all_term[local_u, :steps_done],
            "truncated": self.all_trunc[local_u, :steps_done],
            "values": self.all_val[local_u, :steps_done],
            "trunc_bootstrap_values": self.all_trunc_boot[local_u, :steps_done],
            "prefix_completed_steps": np.asarray([steps_done], dtype=np.int32),
            "prefix_next_values_available": np.asarray([next_values_available], dtype=np.bool_),
            "prefix_ppo_update_completed": np.asarray([ppo_update_completed], dtype=np.bool_),
            "prefix_update_phase_utf8": np.frombuffer(
                update_phase.encode("utf-8"), dtype=np.uint8
            ).copy(),
        }
        if next_values_available:
            payload["next_values"] = self.all_next_val[local_u]
        save_deterministic_npz(p, payload)
        return p.relative_to(out_dir).as_posix()

    def build_rollout_map(self) -> dict[str, NpzArray]:
        c_wid_cat = (
            np.concatenate(self.c_wids_all, axis=0)
            if self.c_wids_all
            else np.zeros((0,), dtype=np.int32)
        )
        c_geom_cat = (
            np.concatenate(self.c_geoms_all, axis=0)
            if self.c_geoms_all
            else np.zeros((0, 2), dtype=np.int32)
        )
        return {
            "qpos_pre": self.all_qp_pre,
            "qvel_pre": self.all_qv_pre,
            "qpos_next": self.all_qp_next,
            "qvel_next": self.all_qv_next,
            "qacc_next": self.all_qa_next,
            "qpos_post_reset": self.all_qp_post,
            "qvel_post_reset": self.all_qv_post,
            "qpos_coll": self.all_qp_coll,
            "nefc_next": self.all_nefc,
            "nacon_next": self.all_nacon,
            "per_world_ncon": self.all_pw_ncon,
            "contact_offsets": np.asarray(self.c_offsets_all, dtype=np.int32),
            "contact_worldid_flat": c_wid_cat,
            "contact_geom_flat": c_geom_cat,
            "per_world_mj_overflow": self.all_pw_ov,
            "substep_mj_overflow_or": self.all_sub_mj_ov,
            "substep_warp_error_or": self.all_sub_wp_err,
            "episode_idx_pre": self.all_ep_idx_pre,
            "ep_len_after_step": self.all_ep_len_after,
            "logical_world_ids": self.lids,
            "obs": self.all_obs,
            "final_obs": self.all_fobs,
            "raw_actions": self.all_raw_act,
            "ctrl": self.all_ctrl,
            "log_probs": self.all_lp,
            "rewards": self.all_rew,
            "terminated": self.all_term,
            "truncated": self.all_trunc,
            "values": self.all_val,
            "trunc_bootstrap_values": self.all_trunc_boot,
            "next_values": self.all_next_val,
        }


def build_metrics_map(summaries: Sequence[UpdateMetricSummary]) -> dict[str, NpzArray]:
    return {
        "update_idx": np.asarray([s.update_idx for s in summaries], dtype=np.int64),
        "completed_episodes": np.asarray([s.completed_episodes for s in summaries], dtype=np.int64),
        "mean_episode_return": np.asarray(
            [np.nan if s.mean_episode_return is None else s.mean_episode_return for s in summaries],
            dtype=np.float64,
        ),
        "mean_step_reward": np.asarray([s.mean_step_reward for s in summaries], dtype=np.float64),
        "policy_loss": np.asarray([s.policy_loss for s in summaries], dtype=np.float64),
        "value_loss": np.asarray([s.value_loss for s in summaries], dtype=np.float64),
        "entropy": np.asarray([s.entropy for s in summaries], dtype=np.float64),
        "approx_kl": np.asarray([s.approx_kl for s in summaries], dtype=np.float64),
        "clip_fraction": np.asarray([s.clip_fraction for s in summaries], dtype=np.float64),
        "grad_norm_mean": np.asarray([s.grad_norm_mean for s in summaries], dtype=np.float64),
        "cumulative_loop_wall_s": np.asarray(
            [s.cumulative_loop_wall_s for s in summaries], dtype=np.float64
        ),
    }


def tensor_to_f32_host(tensor: torch.Tensor, device: torch.device) -> NDArray[np.float32]:
    if tensor.device != device:
        raise RuntimeError(f"Learner output tensor on {tensor.device} != expected {device}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32)


@dataclass(frozen=True)
class RolloutStepOutcome:
    sres: StepResult
    step_finite: bool
    next_qp_cur: NDArray[np.float32]
    next_qv_cur: NDArray[np.float32]
    next_obs_cur: NDArray[np.float32]
    next_ep_returns: NDArray[np.float64]
    next_ep_lengths: NDArray[np.int32]
    next_ep_indices: NDArray[np.int64]
    next_total_resets: int
    comp_rets: tuple[float, ...]
    comp_lens: tuple[int, ...]
    policy_infer_s: float
    sim_step_s: float
    sim_reset_s: float


def execute_rollout_step(
    *,
    buf: TrainRolloutBuffer,
    backend: VectorSimBackend,
    model: ActorCriticMlp,
    rng_gen: torch.Generator,
    device: torch.device,
    strict_finite_policy: bool,
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    seed: int,
    local_u: int,
    abs_u: int,
    step_t: int,
    qpos_cur: NDArray[np.float32],
    qvel_cur: NDArray[np.float32],
    obs_cur: NDArray[np.float32],
    episode_indices: NDArray[np.int64],
    ep_lengths: NDArray[np.int32],
    ep_returns: NDArray[np.float64],
    total_resets: int,
) -> RolloutStepOutcome:
    """Execute one synchronized policy->physics->reward->reset rollout transition and commit it atomically."""
    nworld = backend.nworld
    fskip = env_cfg.frame_skip
    ep_idx_pre = episode_indices.copy()

    t_inf0 = time.monotonic()
    with torch.no_grad():
        raw_a_t, lp_t, val_t = model.sample_action(torch.from_numpy(obs_cur).to(device), rng_gen)
        raw_a_np = tensor_to_f32_host(raw_a_t, device)
        ctrl_np = np.ascontiguousarray(
            np.clip(raw_a_np, np.float32(-1.0), np.float32(1.0)), dtype=np.float32
        )
        lp_np = tensor_to_f32_host(lp_t, device)
        val_np = tensor_to_f32_host(val_t, device)
    policy_infer_s = time.monotonic() - t_inf0
    if strict_finite_policy and not (
        bool(np.all(np.isfinite(raw_a_np)))
        and bool(np.all(np.isfinite(lp_np)))
        and bool(np.all(np.isfinite(val_np)))
    ):
        raise RuntimeError(f"Non-finite policy sample output at update {abs_u} step {step_t}")

    t_sim0 = time.monotonic()
    sres = backend.step(ctrl_np, fskip)
    sim_step_s = time.monotonic() - t_sim0

    step_finite = (
        bool(np.all(np.isfinite(sres.qpos)))
        and bool(np.all(np.isfinite(sres.qvel)))
        and bool(np.all(np.isfinite(sres.qacc)))
    )
    ep_len_after = (ep_lengths + 1).astype(np.int32)
    rew_np, term_mask, trunc_mask = compute_humanoid_reward_and_done(
        qpos_next=sres.qpos,
        qvel_next=sres.qvel,
        ctrl=ctrl_np,
        ep_len_after_step=ep_len_after,
        max_episode_steps=env_cfg.max_episode_steps,
        cfg=reward_cfg,
    )
    final_obs_np = extract_humanoid_obs(sres.qpos, sres.qvel)
    trunc_boot_np = np.zeros((nworld,), dtype=np.float32)
    if bool(np.any(trunc_mask)):
        t_bi0 = time.monotonic()
        with torch.no_grad():
            v_final = tensor_to_f32_host(
                model.critic_value(torch.from_numpy(final_obs_np).to(device)), device
            )
        policy_infer_s += time.monotonic() - t_bi0
        trunc_boot_np = np.where(trunc_mask, v_final, np.float32(0.0)).astype(np.float32)

    done_mask = term_mask | trunc_mask
    next_ep_returns = ep_returns + rew_np.astype(np.float64)
    next_ep_lengths = ep_len_after.copy()
    next_ep_indices = episode_indices.copy()
    next_total_resets = total_resets
    step_comp_rets: list[float] = []
    step_comp_lens: list[int] = []
    sim_reset_s = 0.0
    if bool(np.any(done_mask)):
        qp_reset = np.zeros_like(sres.qpos)
        qv_reset = np.zeros_like(sres.qvel)
        for w in range(nworld):
            if bool(done_mask[w]):
                step_comp_rets.append(float(next_ep_returns[w]))
                step_comp_lens.append(int(next_ep_lengths[w]))
                next_ep_returns[w] = 0.0
                next_ep_lengths[w] = 0
                next_ep_indices[w] += 1
                next_total_resets += 1
                qp_w, qv_w = generate_reset_state(
                    qpos0=backend.qpos0,
                    nv=backend.nv,
                    seed=seed,
                    world_id=w,
                    episode_idx=int(next_ep_indices[w]),
                    noise_scale=env_cfg.reset_noise_scale,
                )
                qp_reset[w] = qp_w
                qv_reset[w] = qv_w
        t_r0 = time.monotonic()
        next_qp_cur, next_qv_cur = backend.reset_worlds(done_mask, qp_reset, qv_reset)
        sim_reset_s = time.monotonic() - t_r0
    else:
        next_qp_cur, next_qv_cur = sres.qpos, sres.qvel
    next_obs_cur = extract_humanoid_obs(next_qp_cur, next_qv_cur)

    buf.commit_step(
        local_u=local_u,
        step_t=step_t,
        qp_pre=qpos_cur,
        qv_pre=qvel_cur,
        ep_idx_pre=ep_idx_pre,
        obs_pre=obs_cur,
        sres=sres,
        ep_len_after=ep_len_after,
        final_obs=final_obs_np,
        raw_actions=raw_a_np,
        ctrl=ctrl_np,
        log_probs=lp_np,
        rewards=rew_np,
        terminated=term_mask,
        truncated=trunc_mask,
        values=val_np,
        trunc_boot=trunc_boot_np,
        qp_post=next_qp_cur,
        qv_post=next_qv_cur,
    )
    return RolloutStepOutcome(
        sres=sres,
        step_finite=step_finite,
        next_qp_cur=next_qp_cur,
        next_qv_cur=next_qv_cur,
        next_obs_cur=next_obs_cur,
        next_ep_returns=next_ep_returns,
        next_ep_lengths=next_ep_lengths,
        next_ep_indices=next_ep_indices,
        next_total_resets=next_total_resets,
        comp_rets=tuple(step_comp_rets),
        comp_lens=tuple(step_comp_lens),
        policy_infer_s=policy_infer_s,
        sim_step_s=sim_step_s,
        sim_reset_s=sim_reset_s,
    )
