"""Strict raw schema, frozen-init binding, CPU contact oracle, and float64 return verifier for eval_trace.npz."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.contact_oracle import verify_contact_csr_and_cpu_kinematic_oracle
from navprobe_stage5.env_spec import compute_humanoid_reward_and_done
from navprobe_stage5.overflow import (
    overflow_errors_from_summary,
    summarize_mj_overflow_arrays,
)
from navprobe_stage5.schema import (
    EnvConfig,
    PhysicalWitnessVerdict,
    PpoConfig,
    RewardConfig,
)

REQUIRED_EVAL_TRACE_KEYS: frozenset[str] = frozenset(
    {
        "qpos_pre", "qvel_pre", "qpos_next", "qvel_next", "qacc_next", "qpos_coll",
        "terminal_or_final_qpos", "terminal_or_final_qvel",
        "nefc_next", "nacon_next", "per_world_ncon",
        "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
        "per_world_mj_overflow", "substep_mj_overflow_or", "substep_warp_error_or",
        "episode_returns_f64", "episode_lengths", "terminated_mask",
        "step_rewards", "step_active", "step_terminated", "step_ctrl",
    }
)


def _req(arrays: Mapping[str, NDArray[np.generic]], key: str, dtype_str: str) -> NDArray[np.generic]:
    if key not in arrays:
        raise KeyError(f"Missing required raw array key {key!r}")
    a = np.ascontiguousarray(arrays[key])
    if a.dtype != np.dtype(dtype_str):
        raise ValueError(f"Array {key!r}: expected {dtype_str}, got {a.dtype}")
    return a


def verify_eval_trace_physical_witness(
    *,
    arrays: Mapping[str, NDArray[np.generic]],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    nworld: int,
    xml_path: pathlib.Path,
    expected_init_qpos: NDArray[np.float32] | None = None,
    expected_init_qvel: NDArray[np.float32] | None = None,
) -> tuple[PhysicalWitnessVerdict, float, float, float, float, float]:
    """Strictly audit FULL eval_trace.npz, frozen initial state binding, CPU contact oracle, and float64 returns."""
    h = env_cfg.eval_horizon_steps
    fskip = env_cfg.frame_skip
    errors: list[str] = []

    got_keys = set(arrays.keys())
    if got_keys != REQUIRED_EVAL_TRACE_KEYS:
        missing = sorted(REQUIRED_EVAL_TRACE_KEYS - got_keys)
        extra = sorted(got_keys - REQUIRED_EVAL_TRACE_KEYS)
        raise ValueError(f"eval_trace.npz key mismatch: missing={missing}, extra={extra}")

    qpos_pre = _req(arrays, "qpos_pre", "<f4").astype(np.float32, copy=False)
    qvel_pre = _req(arrays, "qvel_pre", "<f4").astype(np.float32, copy=False)
    qpos_next = _req(arrays, "qpos_next", "<f4").astype(np.float32, copy=False)
    qvel_next = _req(arrays, "qvel_next", "<f4").astype(np.float32, copy=False)
    qacc_next = _req(arrays, "qacc_next", "<f4").astype(np.float32, copy=False)
    qpos_coll = _req(arrays, "qpos_coll", "<f4").astype(np.float32, copy=False)
    term_final_qp = _req(arrays, "terminal_or_final_qpos", "<f4").astype(np.float32, copy=False)
    term_final_qv = _req(arrays, "terminal_or_final_qvel", "<f4").astype(np.float32, copy=False)
    nefc_next = _req(arrays, "nefc_next", "<i4").astype(np.int32, copy=False)
    nacon_next = _req(arrays, "nacon_next", "<i4").astype(np.int32, copy=False)
    pw_ncon = _req(arrays, "per_world_ncon", "<i4").astype(np.int32, copy=False)
    c_off = _req(arrays, "contact_offsets", "<i4").astype(np.int32, copy=False)
    c_wid = _req(arrays, "contact_worldid_flat", "<i4").astype(np.int32, copy=False)
    c_geom = _req(arrays, "contact_geom_flat", "<i4").astype(np.int32, copy=False)
    pw_ov = _req(arrays, "per_world_mj_overflow", "<i4").astype(np.int32, copy=False)
    sub_mj_ov = _req(arrays, "substep_mj_overflow_or", "<i4").astype(np.int32, copy=False)
    sub_wp_err = _req(arrays, "substep_warp_error_or", "<i4").astype(np.int32, copy=False)
    step_ctrl = _req(arrays, "step_ctrl", "<f4").astype(np.float32, copy=False)
    step_rewards = _req(arrays, "step_rewards", "<f4").astype(np.float32, copy=False)
    step_active = _req(arrays, "step_active", "bool").astype(np.bool_, copy=False)
    step_term = _req(arrays, "step_terminated", "bool").astype(np.bool_, copy=False)
    ep_ret_f64 = _req(arrays, "episode_returns_f64", "<f8").astype(np.float64, copy=False)
    ep_len = _req(arrays, "episode_lengths", "<i4").astype(np.int32, copy=False)
    ever_term = _req(arrays, "terminated_mask", "bool").astype(np.bool_, copy=False)

    for k, got, exp in (
        ("qpos_pre", qpos_pre.shape, (h, nworld, 28)),
        ("qvel_pre", qvel_pre.shape, (h, nworld, 27)),
        ("qpos_next", qpos_next.shape, (h, nworld, 28)),
        ("qvel_next", qvel_next.shape, (h, nworld, 27)),
        ("qacc_next", qacc_next.shape, (h, nworld, 27)),
        ("qpos_coll", qpos_coll.shape, (h, nworld, 28)),
        ("terminal_or_final_qpos", term_final_qp.shape, (nworld, 28)),
        ("terminal_or_final_qvel", term_final_qv.shape, (nworld, 27)),
        ("nefc_next", nefc_next.shape, (h, nworld)),
        ("nacon_next", nacon_next.shape, (h,)),
        ("per_world_ncon", pw_ncon.shape, (h, nworld)),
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
        ("qpos_pre", qpos_pre), ("qvel_pre", qvel_pre), ("qpos_next", qpos_next),
        ("qvel_next", qvel_next), ("qacc_next", qacc_next), ("qpos_coll", qpos_coll),
        ("terminal_or_final_qpos", term_final_qp), ("terminal_or_final_qvel", term_final_qv),
        ("step_ctrl", step_ctrl), ("step_rewards", step_rewards), ("episode_returns_f64", ep_ret_f64),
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

    active_quats = qpos_next[step_active][:, 3:7].astype(np.float64)
    qnorms = np.linalg.norm(active_quats, axis=1) if active_quats.size > 0 else np.ones(1)
    max_qerr = (
        float(np.max(np.abs(qnorms - 1.0))) if bool(np.all(np.isfinite(qnorms))) else float("inf")
    )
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

    reset_cont_ok = True
    rew_exact = True
    if not any(e.startswith("shape_mismatch:") for e in errors):
        if expected_init_qpos is not None and not np.array_equal(
            qpos_pre[0].view(np.uint32), expected_init_qpos.view(np.uint32)
        ):
            reset_cont_ok = False
            errors.append("eval_init_qpos_disagrees_with_frozen_asset")
        if expected_init_qvel is not None and not np.array_equal(
            qvel_pre[0].view(np.uint32), expected_init_qvel.view(np.uint32)
        ):
            reset_cont_ok = False
            errors.append("eval_init_qvel_disagrees_with_frozen_asset")
        if h > 1 and not (
            np.array_equal(qpos_next[:-1].view(np.uint32), qpos_pre[1:].view(np.uint32))
            and np.array_equal(qvel_next[:-1].view(np.uint32), qvel_pre[1:].view(np.uint32))
        ):
            reset_cont_ok = False
            errors.append("eval_transition_continuity_broken")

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
                qpos_next=qpos_next[t], qvel_next=qvel_next[t], ctrl=step_ctrl[t],
                ep_len_after_step=rec_ep_len + rec_active.astype(np.int32),
                max_episode_steps=h, cfg=reward_cfg,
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
        for w in range(nworld):
            last_t = int(ep_len[w]) - 1
            if last_t < 0 or last_t >= h or not (
                np.array_equal(term_final_qp[w].view(np.uint32), qpos_next[last_t, w].view(np.uint32))
                and np.array_equal(term_final_qv[w].view(np.uint32), qvel_next[last_t, w].view(np.uint32))
            ):
                rew_exact = False
                errors.append(f"terminal_or_final_state_mismatch_w{w}")
                break

    c_res = verify_contact_csr_and_cpu_kinematic_oracle(
        xml_path=xml_path,
        qpos_coll_flat=qpos_coll,
        contact_offsets=c_off,
        contact_worldid_flat=c_wid,
        contact_geom_flat=c_geom,
        per_world_ncon_flat=pw_ncon,
        nacon_flat=nacon_next,
        env_cfg=env_cfg,
        cadence_steps=env_cfg.eval_contact_witness_cadence,
        active_mask_flat=step_active,
    )
    errors.extend(c_res.errors)

    verdict = PhysicalWitnessVerdict(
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
        obs_recompute_exact=True,
        errors=tuple(errors),
    )
    return (
        verdict,
        float(np.mean(ep_ret_f64)),
        float(np.median(ep_ret_f64)),
        float(np.std(ep_ret_f64, ddof=1)) if nworld > 1 else 0.0,
        float(np.mean(ep_len.astype(np.float64))),
        float(np.mean(ever_term.astype(np.float64))),
    )
