"""Physical correctness witnesses and independent raw-array reward/obs recomputation for Stage 5."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
)
from navprobe_stage5.schema import (
    EnvConfig,
    PhysicalWitnessVerdict,
    PpoConfig,
    RewardConfig,
)


def _arr_f32(arrays: Mapping[str, NDArray[np.generic]], key: str) -> NDArray[np.float32]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype("<f4"):
        raise ValueError(f"Array {key!r}: expected <f4, got {a.dtype}")
    return a.astype(np.float32, copy=False)


def _arr_f64(arrays: Mapping[str, NDArray[np.generic]], key: str) -> NDArray[np.float64]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype("<f8"):
        raise ValueError(f"Array {key!r}: expected <f8, got {a.dtype}")
    return a.astype(np.float64, copy=False)


def _arr_i32(arrays: Mapping[str, NDArray[np.generic]], key: str) -> NDArray[np.int32]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype("<i4"):
        raise ValueError(f"Array {key!r}: expected <i4, got {a.dtype}")
    return a.astype(np.int32, copy=False)


def _arr_bool(arrays: Mapping[str, NDArray[np.generic]], key: str) -> NDArray[np.bool_]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype("bool"):
        raise ValueError(f"Array {key!r}: expected bool, got {a.dtype}")
    return a.astype(np.bool_, copy=False)


def verify_train_rollouts_physical_witness(
    *,
    arrays: Mapping[str, NDArray[np.generic]],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    nworld: int,
    num_updates: int,
) -> PhysicalWitnessVerdict:
    """Independently audit raw training rollouts: shapes, finiteness, native witnesses, and 0-bit obs/reward recompute."""
    t_steps = env_cfg.rollout_steps_per_update
    fskip = env_cfg.frame_skip
    errors: list[str] = []

    qpos_pre = _arr_f32(arrays, "qpos_pre")
    qvel_pre = _arr_f32(arrays, "qvel_pre")
    qpos_next = _arr_f32(arrays, "qpos_next")
    qvel_next = _arr_f32(arrays, "qvel_next")
    qacc_next = _arr_f32(arrays, "qacc_next")
    qpos_post = _arr_f32(arrays, "qpos_post_reset")
    qvel_post = _arr_f32(arrays, "qvel_post_reset")
    nefc_next = _arr_i32(arrays, "nefc_next")
    nacon_next = _arr_i32(arrays, "nacon_next")
    pw_ov = _arr_i32(arrays, "per_world_mj_overflow")
    sub_mj_ov = _arr_i32(arrays, "substep_mj_overflow_or")
    sub_wp_err = _arr_i32(arrays, "substep_warp_error_or")
    obs = _arr_f32(arrays, "obs")
    final_obs = _arr_f32(arrays, "final_obs")
    ctrl = _arr_f32(arrays, "ctrl")
    rewards = _arr_f32(arrays, "rewards")
    terminated = _arr_bool(arrays, "terminated")
    truncated = _arr_bool(arrays, "truncated")
    ep_len_after = _arr_i32(arrays, "ep_len_after_step")
    lids = _arr_i32(arrays, "logical_world_ids")

    expected_shapes: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = (
        ("qpos_pre", qpos_pre.shape, (num_updates, t_steps, nworld, 28)),
        ("qvel_pre", qvel_pre.shape, (num_updates, t_steps, nworld, 27)),
        ("qpos_next", qpos_next.shape, (num_updates, t_steps, nworld, 28)),
        ("qvel_next", qvel_next.shape, (num_updates, t_steps, nworld, 27)),
        ("qacc_next", qacc_next.shape, (num_updates, t_steps, nworld, 27)),
        ("qpos_post_reset", qpos_post.shape, (num_updates, t_steps, nworld, 28)),
        ("qvel_post_reset", qvel_post.shape, (num_updates, t_steps, nworld, 27)),
        ("nefc_next", nefc_next.shape, (num_updates, t_steps, nworld)),
        ("nacon_next", nacon_next.shape, (num_updates, t_steps)),
        ("per_world_mj_overflow", pw_ov.shape, (num_updates, t_steps, nworld)),
        ("substep_mj_overflow_or", sub_mj_ov.shape, (num_updates, t_steps, fskip)),
        ("substep_warp_error_or", sub_wp_err.shape, (num_updates, t_steps, fskip)),
        ("obs", obs.shape, (num_updates, t_steps, nworld, ppo_cfg.obs_dim)),
        ("final_obs", final_obs.shape, (num_updates, t_steps, nworld, ppo_cfg.obs_dim)),
        ("ctrl", ctrl.shape, (num_updates, t_steps, nworld, ppo_cfg.act_dim)),
        ("rewards", rewards.shape, (num_updates, t_steps, nworld)),
        ("terminated", terminated.shape, (num_updates, t_steps, nworld)),
        ("truncated", truncated.shape, (num_updates, t_steps, nworld)),
        ("ep_len_after_step", ep_len_after.shape, (num_updates, t_steps, nworld)),
        ("logical_world_ids", lids.shape, (nworld,)),
    )
    for k, got, exp in expected_shapes:
        if got != exp:
            errors.append(f"shape_mismatch:{k}:{got}!={exp}")
    if not np.array_equal(lids, np.arange(nworld, dtype=np.int32)):
        errors.append("logical_world_ids_not_canonical_0_to_nworld_minus_1")

    float_arrays = (
        ("qpos_pre", qpos_pre),
        ("qvel_pre", qvel_pre),
        ("qpos_next", qpos_next),
        ("qvel_next", qvel_next),
        ("qacc_next", qacc_next),
        ("qpos_post_reset", qpos_post),
        ("qvel_post_reset", qvel_post),
        ("obs", obs),
        ("final_obs", final_obs),
        ("ctrl", ctrl),
        ("rewards", rewards),
    )
    all_fin = True
    for k, arr in float_arrays:
        if not bool(np.all(np.isfinite(arr))):
            all_fin = False
            errors.append(f"nonfinite:{k}")

    mj_ov_u = int(np.bitwise_or.reduce(pw_ov.reshape(-1))) | int(
        np.bitwise_or.reduce(sub_mj_ov.reshape(-1))
    )
    wp_err_u = int(np.bitwise_or.reduce(sub_wp_err.reshape(-1)))
    if mj_ov_u != 0:
        errors.append(f"mj_overflow_union={mj_ov_u}")
    if wp_err_u != 0:
        errors.append(f"warp_error_union={wp_err_u}")

    quats = np.concatenate(
        (
            qpos_pre[..., 3:7].reshape(-1, 4),
            qpos_next[..., 3:7].reshape(-1, 4),
            qpos_post[..., 3:7].reshape(-1, 4),
        ),
        axis=0,
    ).astype(np.float64)
    qnorms = np.linalg.norm(quats, axis=1)
    max_qerr = float(np.max(np.abs(qnorms - 1.0))) if bool(np.all(np.isfinite(qnorms))) else float("inf")
    if not np.isfinite(max_qerr) or max_qerr > 1e-3:
        errors.append(f"quat_norm_err_exceeded:{max_qerr:.6g}")

    max_nefc = int(np.max(nefc_next))
    max_nacon = int(np.max(nacon_next))
    max_qvel = float(np.max(np.abs(qvel_next))) if all_fin else float("inf")
    max_dq = float(np.max(np.abs(qpos_next - qpos_pre))) if all_fin else float("inf")
    if max_nefc <= 0:
        errors.append("no_active_constraints_nefc_zero")
    if max_nacon <= 0:
        errors.append("no_active_contacts_nacon_zero")
    if not np.isfinite(max_qvel) or max_qvel <= 0.05:
        errors.append(f"trivial_motion_max_qvel={max_qvel:.6g}")
    if not np.isfinite(max_dq) or max_dq <= 1e-5:
        errors.append(f"trivial_motion_max_dq={max_dq:.6g}")

    obs_exact = True
    rew_exact = True
    if not any(e.startswith("shape_mismatch:") for e in errors):
        flat_n = num_updates * t_steps * nworld
        rec_obs = extract_humanoid_obs(
            qpos_pre.reshape(flat_n, 28), qvel_pre.reshape(flat_n, 27)
        ).reshape(obs.shape)
        rec_fobs = extract_humanoid_obs(
            qpos_next.reshape(flat_n, 28), qvel_next.reshape(flat_n, 27)
        ).reshape(final_obs.shape)
        if not (
            np.array_equal(rec_obs.view(np.uint32), obs.view(np.uint32))
            and np.array_equal(rec_fobs.view(np.uint32), final_obs.view(np.uint32))
        ):
            obs_exact = False
            errors.append("recomputed_obs_mismatch")

        rec_r, rec_term, rec_trunc = compute_humanoid_reward_and_done(
            qpos_next=qpos_next.reshape(flat_n, 28),
            qvel_next=qvel_next.reshape(flat_n, 27),
            ctrl=ctrl.reshape(flat_n, ppo_cfg.act_dim),
            ep_len_after_step=ep_len_after.reshape(flat_n),
            max_episode_steps=env_cfg.max_episode_steps,
            cfg=reward_cfg,
        )
        if not (
            np.array_equal(rec_r.reshape(rewards.shape).view(np.uint32), rewards.view(np.uint32))
            and np.array_equal(rec_term.reshape(terminated.shape), terminated)
            and np.array_equal(rec_trunc.reshape(truncated.shape), truncated)
        ):
            rew_exact = False
            errors.append("recomputed_reward_or_done_mismatch")
        if bool(np.any(terminated & truncated)):
            rew_exact = False
            errors.append("terminated_and_truncated_overlap")

    return PhysicalWitnessVerdict(
        passed=(len(errors) == 0),
        all_native_finite=all_fin,
        mj_overflow_union=mj_ov_u,
        warp_error_union=wp_err_u,
        max_quat_norm_err=max_qerr if np.isfinite(max_qerr) else -1.0,
        max_nefc_observed=max_nefc,
        max_nacon_observed=max_nacon,
        max_abs_qvel_observed=max_qvel if np.isfinite(max_qvel) else -1.0,
        max_qpos_step_delta=max_dq if np.isfinite(max_dq) else -1.0,
        reward_recompute_exact=rew_exact,
        obs_recompute_exact=obs_exact,
        errors=tuple(errors),
    )


def verify_eval_trace_physical_witness(
    *,
    arrays: Mapping[str, NDArray[np.generic]],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    nworld: int,
) -> tuple[PhysicalWitnessVerdict, float, float, float, float, float]:
    """Independently audit raw eval_trace.npz and recompute exact float64 return/length summaries."""
    h = env_cfg.eval_horizon_steps
    fskip = env_cfg.frame_skip
    errors: list[str] = []

    qpos_pre = _arr_f32(arrays, "qpos_pre")
    qvel_pre = _arr_f32(arrays, "qvel_pre")
    qpos_next = _arr_f32(arrays, "qpos_next")
    qvel_next = _arr_f32(arrays, "qvel_next")
    qacc_next = _arr_f32(arrays, "qacc_next")
    term_final_qp = _arr_f32(arrays, "terminal_or_final_qpos")
    term_final_qv = _arr_f32(arrays, "terminal_or_final_qvel")
    nefc_next = _arr_i32(arrays, "nefc_next")
    nacon_next = _arr_i32(arrays, "nacon_next")
    pw_ov = _arr_i32(arrays, "per_world_mj_overflow")
    sub_mj_ov = _arr_i32(arrays, "substep_mj_overflow_or")
    sub_wp_err = _arr_i32(arrays, "substep_warp_error_or")
    step_ctrl = _arr_f32(arrays, "step_ctrl")
    step_rewards = _arr_f32(arrays, "step_rewards")
    step_active = _arr_bool(arrays, "step_active")
    step_term = _arr_bool(arrays, "step_terminated")
    ep_ret_f64 = _arr_f64(arrays, "episode_returns_f64")
    ep_len = _arr_i32(arrays, "episode_lengths")
    ever_term = _arr_bool(arrays, "terminated_mask")

    for k, got, exp in (
        ("qpos_pre", qpos_pre.shape, (h, nworld, 28)),
        ("qvel_pre", qvel_pre.shape, (h, nworld, 27)),
        ("qpos_next", qpos_next.shape, (h, nworld, 28)),
        ("qvel_next", qvel_next.shape, (h, nworld, 27)),
        ("qacc_next", qacc_next.shape, (h, nworld, 27)),
        ("terminal_or_final_qpos", term_final_qp.shape, (nworld, 28)),
        ("terminal_or_final_qvel", term_final_qv.shape, (nworld, 27)),
        ("nefc_next", nefc_next.shape, (h, nworld)),
        ("nacon_next", nacon_next.shape, (h,)),
        ("per_world_mj_overflow", pw_ov.shape, (h, nworld)),
        ("substep_mj_overflow_or", sub_mj_ov.shape, (h, fskip)),
        ("substep_warp_error_or", sub_wp_err.shape, (h, fskip)),
        ("step_ctrl", step_ctrl.shape, (h, nworld, ppo_cfg.act_dim)),
        ("step_rewards", step_rewards.shape, (h, nworld)),
        ("step_active", step_active.shape, (h, nworld)),
        ("step_terminated", step_term.shape, (h, nworld)),
        ("episode_returns_f64", ep_ret_f64.shape, (nworld,)),
        ("episode_lengths", ep_len.shape, (nworld,)),
        ("terminated_mask", ever_term.shape, (nworld,)),
    ):
        if got != exp:
            errors.append(f"shape_mismatch:{k}:{got}!={exp}")

    all_fin = True
    for k, arr in (
        ("qpos_pre", qpos_pre),
        ("qvel_pre", qvel_pre),
        ("qpos_next", qpos_next),
        ("qvel_next", qvel_next),
        ("qacc_next", qacc_next),
        ("terminal_or_final_qpos", term_final_qp),
        ("terminal_or_final_qvel", term_final_qv),
        ("step_ctrl", step_ctrl),
        ("step_rewards", step_rewards),
        ("episode_returns_f64", ep_ret_f64),
    ):
        if not bool(np.all(np.isfinite(arr))):
            all_fin = False
            errors.append(f"nonfinite:{k}")

    mj_ov_u = int(np.bitwise_or.reduce(pw_ov.reshape(-1))) | int(
        np.bitwise_or.reduce(sub_mj_ov.reshape(-1))
    )
    wp_err_u = int(np.bitwise_or.reduce(sub_wp_err.reshape(-1)))
    if mj_ov_u != 0:
        errors.append(f"mj_overflow_union={mj_ov_u}")
    if wp_err_u != 0:
        errors.append(f"warp_error_union={wp_err_u}")

    active_quats = qpos_next[step_active][:, 3:7].astype(np.float64)
    qnorms = np.linalg.norm(active_quats, axis=1) if active_quats.size > 0 else np.ones(1)
    max_qerr = float(np.max(np.abs(qnorms - 1.0))) if bool(np.all(np.isfinite(qnorms))) else float("inf")
    if not np.isfinite(max_qerr) or max_qerr > 1e-3:
        errors.append(f"quat_norm_err_exceeded:{max_qerr:.6g}")

    max_nefc = int(np.max(nefc_next))
    max_nacon = int(np.max(nacon_next))
    max_qvel = float(np.max(np.abs(qvel_next))) if all_fin else float("inf")
    max_dq = float(np.max(np.abs(qpos_next - qpos_pre))) if all_fin else float("inf")
    if max_nefc <= 0:
        errors.append("no_active_constraints_nefc_zero")
    if max_nacon <= 0:
        errors.append("no_active_contacts_nacon_zero")
    if not np.isfinite(max_dq) or max_dq <= 1e-5:
        errors.append(f"trivial_motion_max_dq={max_dq:.6g}")

    rew_exact = True
    if not any(e.startswith("shape_mismatch:") for e in errors):
        rec_active = np.ones((nworld,), dtype=np.bool_)
        rec_ep_ret = np.zeros((nworld,), dtype=np.float64)
        rec_ep_len = np.zeros((nworld,), dtype=np.int32)
        rec_ever_term = np.zeros((nworld,), dtype=np.bool_)
        for t in range(h):
            if not np.array_equal(step_active[t], rec_active):
                rew_exact = False
                errors.append(f"eval_active_mask_mismatch_t{t}")
                break
            inactive = ~rec_active
            if bool(np.any(inactive)) and bool(np.any(step_ctrl[t][inactive] != 0.0)):
                rew_exact = False
                errors.append(f"inactive_world_nonzero_ctrl_t{t}")
                break
            r_raw, t_mask, _ = compute_humanoid_reward_and_done(
                qpos_next=qpos_next[t],
                qvel_next=qvel_next[t],
                ctrl=step_ctrl[t],
                ep_len_after_step=rec_ep_len + rec_active.astype(np.int32),
                max_episode_steps=h,
                cfg=reward_cfg,
            )
            masked_r = np.where(rec_active, r_raw, np.float32(0.0)).astype(np.float32)
            masked_term = rec_active & t_mask
            if not (
                np.array_equal(masked_r.view(np.uint32), step_rewards[t].view(np.uint32))
                and np.array_equal(masked_term, step_term[t])
            ):
                rew_exact = False
                errors.append(f"eval_reward_or_term_mismatch_t{t}")
                break
            rec_ep_ret += masked_r.astype(np.float64)
            rec_ep_len = np.where(rec_active, rec_ep_len + 1, rec_ep_len)
            rec_ever_term |= masked_term
            rec_active = rec_active & (~t_mask)
        if not np.array_equal(rec_ep_ret.view(np.uint64), ep_ret_f64.view(np.uint64)):
            rew_exact = False
            errors.append("eval_episode_returns_f64_recompute_mismatch")
        if not np.array_equal(rec_ep_len, ep_len):
            rew_exact = False
            errors.append("eval_episode_lengths_recompute_mismatch")
        if not np.array_equal(rec_ever_term, ever_term):
            rew_exact = False
            errors.append("eval_terminated_mask_recompute_mismatch")
        # Verify terminal_or_final_qpos/qvel match exact step (ep_len[w] - 1)
        for w in range(nworld):
            last_t = int(ep_len[w]) - 1
            if last_t < 0 or last_t >= h:
                rew_exact = False
                errors.append(f"invalid_ep_len_w{w}:{ep_len[w]}")
                break
            if not (
                np.array_equal(term_final_qp[w].view(np.uint32), qpos_next[last_t, w].view(np.uint32))
                and np.array_equal(term_final_qv[w].view(np.uint32), qvel_next[last_t, w].view(np.uint32))
            ):
                rew_exact = False
                errors.append(f"terminal_or_final_state_mismatch_w{w}_t{last_t}")
                break

    mean_ret = float(np.mean(ep_ret_f64))
    med_ret = float(np.median(ep_ret_f64))
    std_ret = float(np.std(ep_ret_f64, ddof=1)) if nworld > 1 else 0.0
    mean_len = float(np.mean(ep_len.astype(np.float64)))
    term_frac = float(np.mean(ever_term.astype(np.float64)))
    verdict = PhysicalWitnessVerdict(
        passed=(len(errors) == 0),
        all_native_finite=all_fin,
        mj_overflow_union=mj_ov_u,
        warp_error_union=wp_err_u,
        max_quat_norm_err=max_qerr if np.isfinite(max_qerr) else -1.0,
        max_nefc_observed=max_nefc,
        max_nacon_observed=max_nacon,
        max_abs_qvel_observed=max_qvel if np.isfinite(max_qvel) else -1.0,
        max_qpos_step_delta=max_dq if np.isfinite(max_dq) else -1.0,
        reward_recompute_exact=rew_exact,
        obs_recompute_exact=True,
        errors=tuple(errors),
    )
    return verdict, mean_ret, med_ret, std_ret, mean_len, term_frac
