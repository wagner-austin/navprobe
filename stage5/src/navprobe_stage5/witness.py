"""Strict raw schema, reset/continuity, metrics recomputation, and CPU kinematic/contact witness verification."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.contact_oracle import verify_contact_csr_and_cpu_kinematic_oracle
from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
    generate_batch_reset_states,
    generate_reset_state,
)
from navprobe_stage5.overflow import (
    overflow_errors_from_summary,
    summarize_mj_overflow_arrays,
)
from navprobe_stage5.schema import (
    EnvConfig,
    PhysicalWitnessVerdict,
    PpoConfig,
    RewardConfig,
    UpdateMetricSummary,
)

REQUIRED_TRAIN_ROLLOUT_KEYS: frozenset[str] = frozenset(
    {
        "qpos_pre", "qvel_pre", "qpos_next", "qvel_next", "qacc_next",
        "qpos_post_reset", "qvel_post_reset", "qpos_coll",
        "nefc_next", "nacon_next", "per_world_ncon",
        "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
        "per_world_mj_overflow", "substep_mj_overflow_or", "substep_warp_error_or",
        "episode_idx_pre", "ep_len_after_step", "logical_world_ids",
        "obs", "final_obs", "raw_actions", "ctrl", "log_probs",
        "rewards", "terminated", "truncated", "values", "trunc_bootstrap_values", "next_values",
    }
)


def _req(arrays: Mapping[str, NDArray[np.generic]], key: str, dtype_str: str) -> NDArray[np.generic]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype(dtype_str):
        raise ValueError(f"Array {key!r}: expected {dtype_str}, got {a.dtype}")
    return a


def verify_train_rollouts_physical_witness(
    *,
    arrays: Mapping[str, NDArray[np.generic]],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    nworld: int,
    num_updates: int,
    xml_path: pathlib.Path,
    seed: int | None = None,
    qpos0: NDArray[np.float64] | None = None,
    expected_total_resets: int | None = None,
    expected_final_episode_indices: tuple[int, ...] | None = None,
    expected_update_summaries: Sequence[UpdateMetricSummary] | None = None,
    metrics_npz: Mapping[str, NDArray[np.generic]] | None = None,
    check_initial_reset_match: bool = True,
) -> PhysicalWitnessVerdict:
    """Strictly audit FULL rollouts.npz schema, finiteness, continuity, resets, metrics, and CPU contact oracle."""
    t_steps = env_cfg.rollout_steps_per_update
    fskip = env_cfg.frame_skip
    errors: list[str] = []

    got_keys = set(arrays.keys())
    if got_keys != REQUIRED_TRAIN_ROLLOUT_KEYS:
        missing = sorted(REQUIRED_TRAIN_ROLLOUT_KEYS - got_keys)
        extra = sorted(got_keys - REQUIRED_TRAIN_ROLLOUT_KEYS)
        raise ValueError(f"rollouts.npz key mismatch: missing={missing}, extra={extra}")

    qpos_pre = _req(arrays, "qpos_pre", "<f4").astype(np.float32, copy=False)
    qvel_pre = _req(arrays, "qvel_pre", "<f4").astype(np.float32, copy=False)
    qpos_next = _req(arrays, "qpos_next", "<f4").astype(np.float32, copy=False)
    qvel_next = _req(arrays, "qvel_next", "<f4").astype(np.float32, copy=False)
    qacc_next = _req(arrays, "qacc_next", "<f4").astype(np.float32, copy=False)
    qpos_post = _req(arrays, "qpos_post_reset", "<f4").astype(np.float32, copy=False)
    qvel_post = _req(arrays, "qvel_post_reset", "<f4").astype(np.float32, copy=False)
    qpos_coll = _req(arrays, "qpos_coll", "<f4").astype(np.float32, copy=False)
    nefc_next = _req(arrays, "nefc_next", "<i4").astype(np.int32, copy=False)
    nacon_next = _req(arrays, "nacon_next", "<i4").astype(np.int32, copy=False)
    pw_ncon = _req(arrays, "per_world_ncon", "<i4").astype(np.int32, copy=False)
    c_off = _req(arrays, "contact_offsets", "<i4").astype(np.int32, copy=False)
    c_wid = _req(arrays, "contact_worldid_flat", "<i4").astype(np.int32, copy=False)
    c_geom = _req(arrays, "contact_geom_flat", "<i4").astype(np.int32, copy=False)
    pw_ov = _req(arrays, "per_world_mj_overflow", "<i4").astype(np.int32, copy=False)
    sub_mj_ov = _req(arrays, "substep_mj_overflow_or", "<i4").astype(np.int32, copy=False)
    sub_wp_err = _req(arrays, "substep_warp_error_or", "<i4").astype(np.int32, copy=False)
    ep_idx_pre = _req(arrays, "episode_idx_pre", "<i8").astype(np.int64, copy=False)
    ep_len_after = _req(arrays, "ep_len_after_step", "<i4").astype(np.int32, copy=False)
    lids = _req(arrays, "logical_world_ids", "<i4").astype(np.int32, copy=False)
    obs = _req(arrays, "obs", "<f4").astype(np.float32, copy=False)
    final_obs = _req(arrays, "final_obs", "<f4").astype(np.float32, copy=False)
    raw_act = _req(arrays, "raw_actions", "<f4").astype(np.float32, copy=False)
    ctrl = _req(arrays, "ctrl", "<f4").astype(np.float32, copy=False)
    log_probs = _req(arrays, "log_probs", "<f4").astype(np.float32, copy=False)
    rewards = _req(arrays, "rewards", "<f4").astype(np.float32, copy=False)
    terminated = _req(arrays, "terminated", "bool").astype(np.bool_, copy=False)
    truncated = _req(arrays, "truncated", "bool").astype(np.bool_, copy=False)
    values = _req(arrays, "values", "<f4").astype(np.float32, copy=False)
    trunc_boot = _req(arrays, "trunc_bootstrap_values", "<f4").astype(np.float32, copy=False)
    next_vals = _req(arrays, "next_values", "<f4").astype(np.float32, copy=False)

    u_t_w = (num_updates, t_steps, nworld)
    for k, got, exp in (
        ("qpos_pre", qpos_pre.shape, (*u_t_w, 28)),
        ("qvel_pre", qvel_pre.shape, (*u_t_w, 27)),
        ("qpos_next", qpos_next.shape, (*u_t_w, 28)),
        ("qvel_next", qvel_next.shape, (*u_t_w, 27)),
        ("qacc_next", qacc_next.shape, (*u_t_w, 27)),
        ("qpos_post_reset", qpos_post.shape, (*u_t_w, 28)),
        ("qvel_post_reset", qvel_post.shape, (*u_t_w, 27)),
        ("qpos_coll", qpos_coll.shape, (*u_t_w, 28)),
        ("nefc_next", nefc_next.shape, u_t_w),
        ("nacon_next", nacon_next.shape, (num_updates, t_steps)),
        ("per_world_ncon", pw_ncon.shape, u_t_w),
        ("per_world_mj_overflow", pw_ov.shape, u_t_w),
        ("substep_mj_overflow_or", sub_mj_ov.shape, (num_updates, t_steps, fskip)),
        ("substep_warp_error_or", sub_wp_err.shape, (num_updates, t_steps, fskip)),
        ("episode_idx_pre", ep_idx_pre.shape, u_t_w),
        ("ep_len_after_step", ep_len_after.shape, u_t_w),
        ("logical_world_ids", lids.shape, (nworld,)),
        ("obs", obs.shape, (*u_t_w, ppo_cfg.obs_dim)),
        ("final_obs", final_obs.shape, (*u_t_w, ppo_cfg.obs_dim)),
        ("raw_actions", raw_act.shape, (*u_t_w, ppo_cfg.act_dim)),
        ("ctrl", ctrl.shape, (*u_t_w, ppo_cfg.act_dim)),
        ("log_probs", log_probs.shape, u_t_w),
        ("rewards", rewards.shape, u_t_w),
        ("terminated", terminated.shape, u_t_w),
        ("truncated", truncated.shape, u_t_w),
        ("values", values.shape, u_t_w),
        ("trunc_bootstrap_values", trunc_boot.shape, u_t_w),
        ("next_values", next_vals.shape, (num_updates, nworld)),
    ):
        if got != exp:
            errors.append(f"shape_mismatch:{k}:{got}!={exp}")
    if not np.array_equal(lids, np.arange(nworld, dtype=np.int32)):
        errors.append("logical_world_ids_not_canonical")

    all_fin = True
    for k, arr in (
        ("qpos_pre", qpos_pre), ("qvel_pre", qvel_pre), ("qpos_next", qpos_next),
        ("qvel_next", qvel_next), ("qacc_next", qacc_next), ("qpos_post_reset", qpos_post),
        ("qvel_post_reset", qvel_post), ("qpos_coll", qpos_coll),
        ("obs", obs), ("final_obs", final_obs), ("raw_actions", raw_act), ("ctrl", ctrl),
        ("log_probs", log_probs), ("rewards", rewards), ("values", values),
        ("trunc_bootstrap_values", trunc_boot), ("next_values", next_vals),
    ):
        if not bool(np.all(np.isfinite(arr))):
            all_fin = False
            errors.append(f"nonfinite:{k}")

    ov_sum = summarize_mj_overflow_arrays(pw_ov, sub_mj_ov)
    mj_ov_u = ov_sum.raw_union
    wp_err_u = int(np.bitwise_or.reduce(sub_wp_err.reshape(-1)))
    errors.extend(overflow_errors_from_summary(ov_sum))
    if wp_err_u != 0:
        errors.append(f"warp_error_union={wp_err_u}")

    quats = np.concatenate(
        (qpos_pre[..., 3:7].reshape(-1, 4), qpos_next[..., 3:7].reshape(-1, 4), qpos_post[..., 3:7].reshape(-1, 4)),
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
    reset_cont_ok = True
    n_tot_steps = num_updates * t_steps
    if not any(e.startswith("shape_mismatch:") for e in errors):
        # 1. Bind ctrl == clip(raw_actions, -1, 1) bit-for-bit
        exp_ctrl = np.clip(raw_act, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
        if not np.array_equal(ctrl.view(np.uint32), exp_ctrl.view(np.uint32)):
            rew_exact = False
            errors.append("ctrl_not_clipped_raw_actions")

        # 2. Exact obs / final_obs / reward / terminated / truncated recomputation
        flat_n = n_tot_steps * nworld
        rec_obs = extract_humanoid_obs(qpos_pre.reshape(flat_n, 28), qvel_pre.reshape(flat_n, 27)).reshape(obs.shape)
        rec_fobs = extract_humanoid_obs(qpos_next.reshape(flat_n, 28), qvel_next.reshape(flat_n, 27)).reshape(final_obs.shape)
        if not (
            np.array_equal(rec_obs.view(np.uint32), obs.view(np.uint32))
            and np.array_equal(rec_fobs.view(np.uint32), final_obs.view(np.uint32))
        ):
            obs_exact = False
            errors.append("recomputed_obs_mismatch")

        rec_r, rec_term, rec_trunc = compute_humanoid_reward_and_done(
            qpos_next=qpos_next.reshape(flat_n, 28), qvel_next=qvel_next.reshape(flat_n, 27),
            ctrl=ctrl.reshape(flat_n, ppo_cfg.act_dim), ep_len_after_step=ep_len_after.reshape(flat_n),
            max_episode_steps=env_cfg.max_episode_steps, cfg=reward_cfg,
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

        # 3. Full transition continuity across steps AND update boundaries + non-reset post==next
        qp_pre_s = qpos_pre.reshape(n_tot_steps, nworld, 28)
        qv_pre_s = qvel_pre.reshape(n_tot_steps, nworld, 27)
        qp_next_s = qpos_next.reshape(n_tot_steps, nworld, 28)
        qv_next_s = qvel_next.reshape(n_tot_steps, nworld, 27)
        qp_post_s = qpos_post.reshape(n_tot_steps, nworld, 28)
        qv_post_s = qvel_post.reshape(n_tot_steps, nworld, 27)
        done_s = (terminated | truncated).reshape(n_tot_steps, nworld)
        ep_idx_s = ep_idx_pre.reshape(n_tot_steps, nworld)

        if n_tot_steps > 1 and not (
            np.array_equal(qp_post_s[:-1].view(np.uint32), qp_pre_s[1:].view(np.uint32))
            and np.array_equal(qv_post_s[:-1].view(np.uint32), qv_pre_s[1:].view(np.uint32))
        ):
            reset_cont_ok = False
            errors.append("transition_state_continuity_broken")
        non_done = ~done_s
        if bool(np.any(non_done)):
            if not (
                np.array_equal(qp_post_s[non_done].view(np.uint32), qp_next_s[non_done].view(np.uint32))
                and np.array_equal(qv_post_s[non_done].view(np.uint32), qv_next_s[non_done].view(np.uint32))
            ):
                reset_cont_ok = False
                errors.append("non_reset_post_state_differs_from_next")

        # 4. Bind initial state, reset counters, and every post-reset state to exact PCG64([seed, w, ep_idx])
        cur_ep_idx = ep_idx_s[0].copy()
        if check_initial_reset_match and seed is not None and qpos0 is not None:
            if not np.array_equal(cur_ep_idx, np.zeros((nworld,), dtype=np.int64)):
                reset_cont_ok = False
                errors.append("initial_episode_indices_nonzero")
            exp_qp0, exp_qv0 = generate_batch_reset_states(qpos0, 27, seed, cur_ep_idx, env_cfg.reset_noise_scale)
            if not (
                np.array_equal(qp_pre_s[0].view(np.uint32), exp_qp0.view(np.uint32))
                and np.array_equal(qv_pre_s[0].view(np.uint32), exp_qv0.view(np.uint32))
            ):
                reset_cont_ok = False
                errors.append("initial_state_disagrees_with_seed_reset")
        for s_i in range(n_tot_steps):
            if not np.array_equal(ep_idx_s[s_i], cur_ep_idx):
                reset_cont_ok = False
                errors.append(f"episode_idx_counter_mismatch_step_{s_i}")
                break
            if bool(np.any(done_s[s_i])):
                for w in range(nworld):
                    if bool(done_s[s_i, w]):
                        cur_ep_idx[w] += 1
                        if seed is not None and qpos0 is not None:
                            eqp, eqv = generate_reset_state(qpos0, 27, seed, w, int(cur_ep_idx[w]), env_cfg.reset_noise_scale)
                            if not (
                                np.array_equal(qp_post_s[s_i, w].view(np.uint32), eqp.view(np.uint32))
                                and np.array_equal(qv_post_s[s_i, w].view(np.uint32), eqv.view(np.uint32))
                            ):
                                reset_cont_ok = False
                                errors.append(f"post_reset_state_mismatch_s{s_i}_w{w}")
                                break
                if not reset_cont_ok:
                    break

        tot_res_raw = int(np.count_nonzero(done_s))
        if expected_total_resets is not None and tot_res_raw != expected_total_resets:
            reset_cont_ok = False
            errors.append(f"total_resets_mismatch:{tot_res_raw}!={expected_total_resets}")
        if expected_final_episode_indices is not None and tuple(int(x) for x in cur_ep_idx.tolist()) != expected_final_episode_indices:
            reset_cont_ok = False
            errors.append("final_episode_indices_mismatch")

        # 5. Recompute update_summaries & metrics.npz directly from raw rewards/dones
        if expected_update_summaries is not None or metrics_npz is not None:
            run_ret = np.zeros((nworld,), dtype=np.float64)
            run_len = np.zeros((nworld,), dtype=np.int32)
            for u in range(num_updates):
                u_rets: list[float] = []
                u_lens: list[int] = []
                for t in range(t_steps):
                    run_ret += rewards[u, t].astype(np.float64)
                    run_len += 1
                    d_ut = terminated[u, t] | truncated[u, t]
                    for w in range(nworld):
                        if bool(d_ut[w]):
                            u_rets.append(float(run_ret[w]))
                            u_lens.append(int(run_len[w]))
                            run_ret[w] = 0.0
                            run_len[w] = 0
                raw_comp = len(u_rets)
                raw_mret = float(np.mean(u_rets)) if u_rets else None
                raw_mlen = float(np.mean(u_lens)) if u_lens else None
                raw_msr = float(np.mean(rewards[u]))
                if expected_update_summaries is not None:
                    us = expected_update_summaries[u]
                    if us.completed_episodes != raw_comp:
                        errors.append(f"update_{u+1}_completed_episodes_mismatch:{us.completed_episodes}!={raw_comp}")
                    if (us.mean_episode_return is None) != (raw_mret is None) or (
                        us.mean_episode_return is not None and raw_mret is not None and not math.isclose(us.mean_episode_return, raw_mret, abs_tol=1e-9)
                    ):
                        errors.append(f"update_{u+1}_mean_episode_return_mismatch")
                    if (us.mean_episode_length is None) != (raw_mlen is None) or (
                        us.mean_episode_length is not None and raw_mlen is not None and not math.isclose(us.mean_episode_length, raw_mlen, abs_tol=1e-9)
                    ):
                        errors.append(f"update_{u+1}_mean_episode_length_mismatch")
                    if not math.isclose(us.mean_step_reward, raw_msr, abs_tol=1e-6):
                        errors.append(f"update_{u+1}_mean_step_reward_mismatch")
                if metrics_npz is not None:
                    m_comp = int(np.asarray(metrics_npz["completed_episodes"], dtype=np.int64)[u])
                    m_ret = float(np.asarray(metrics_npz["mean_episode_return"], dtype=np.float64)[u])
                    m_sr = float(np.asarray(metrics_npz["mean_step_reward"], dtype=np.float64)[u])
                    if m_comp != raw_comp:
                        errors.append(f"metrics_npz_u{u+1}_completed_mismatch")
                    if raw_mret is None:
                        if not math.isnan(m_ret):
                            errors.append(f"metrics_npz_u{u+1}_expected_nan_for_zero_completed")
                    elif not math.isclose(m_ret, raw_mret, abs_tol=1e-9):
                        errors.append(f"metrics_npz_u{u+1}_mean_ep_return_mismatch")
                    if not math.isclose(m_sr, raw_msr, abs_tol=1e-6):
                        errors.append(f"metrics_npz_u{u+1}_mean_step_reward_mismatch")

    # 6. Time-aligned CPU kinematic & per-world contact-consistency oracle at qpos_coll
    c_res = verify_contact_csr_and_cpu_kinematic_oracle(
        xml_path=xml_path,
        qpos_coll_flat=qpos_coll.reshape(n_tot_steps, nworld, 28),
        contact_offsets=c_off,
        contact_worldid_flat=c_wid,
        contact_geom_flat=c_geom,
        per_world_ncon_flat=pw_ncon.reshape(n_tot_steps, nworld),
        nacon_flat=nacon_next.reshape(n_tot_steps),
        env_cfg=env_cfg,
        cadence_steps=env_cfg.train_contact_witness_cadence,
    )
    errors.extend(c_res.errors)

    return PhysicalWitnessVerdict(
        passed=(len(errors) == 0),
        all_native_finite=all_fin,
        mj_overflow_union=mj_ov_u,
        mj_overflow_summary=ov_sum,
        warp_error_union=wp_err_u,
        max_quat_norm_err=max_qerr if np.isfinite(max_qerr) else -1.0,
        max_nefc_observed=max_nefc,
        max_nacon_observed=max_nacon,
        max_abs_qvel_observed=max_qvel if np.isfinite(max_qvel) else -1.0,
        max_qpos_step_delta=max_dq if np.isfinite(max_dq) else -1.0,
        min_moving_geom_z_m=c_res.min_moving_geom_z_m,
        max_recorded_contact_dist_m=c_res.max_recorded_contact_dist_m,
        missing_deep_contact_count=c_res.missing_deep_contact_count,
        contact_csr_ok=c_res.csr_ok,
        reset_continuity_ok=reset_cont_ok,
        reward_recompute_exact=rew_exact,
        obs_recompute_exact=obs_exact,
        errors=tuple(errors),
    )
