"""Backend-agnostic closed-loop PPO training with full native/contact CSR retention, complete prefixes, and SIGTERM safety."""

from __future__ import annotations

import pathlib
import signal
import time
import types
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from navprobe_stage5.env_spec import (
    compute_humanoid_reward_and_done,
    extract_humanoid_obs,
    generate_batch_reset_states,
    generate_reset_state,
)
from navprobe_stage5.io_utils import (
    HealthAbortError,
    NpzArray,
    save_deterministic_npz,
    sha256_file,
    slice_verified_contact_csr,
    write_failure_receipt,
)
from navprobe_stage5.overflow import step_arrays_have_fatal_or_invalid_mj_overflow
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    ResumableCheckpointEnvState,
    RolloutBatch,
    configure_deterministic_cpu_torch,
    export_checkpoint_arrays,
    restore_training_checkpoint_from_npz,
    run_ppo_update,
)
from navprobe_stage5.schema import (
    EnvConfig,
    PhysicalWitnessVerdict,
    PpoConfig,
    RewardConfig,
    TimingDecomposition,
    UpdateMetricSummary,
)
from navprobe_stage5.sim_backend import (
    ResumableSimState,
    VectorSimBackend,
    resolve_wheel_scene_xml,
)
from navprobe_stage5.witness import verify_train_rollouts_physical_witness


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
    physical_witness: PhysicalWitnessVerdict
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
    xml_path: pathlib.Path | None = None,
    fail_fast_on_health: bool = True,
    resume_from_checkpoint: pathlib.Path | None = None,
    start_update: int = 0,
    end_update: int | None = None,
) -> TrainExecutionResult:
    """Run closed-loop PPO training with full native + contact CSR retention and complete failure prefixes."""
    configure_deterministic_cpu_torch(ppo_cfg)
    resolved_xml = xml_path if xml_path is not None else resolve_wheel_scene_xml(env_cfg)
    run_dir = out_dir / "runs" / run_id
    prefix_dir = run_dir / "prefixes"
    prefix_dir.mkdir(parents=True, exist_ok=True)

    t_loop0 = time.monotonic()
    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(seed)
    model = ActorCriticMlp(ppo_cfg, init_gen=rng_gen)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=ppo_cfg.learning_rate, eps=ppo_cfg.adam_eps
    )

    nworld = backend.nworld
    t_steps = env_cfg.rollout_steps_per_update
    fskip = env_cfg.frame_skip
    stop_upd = env_cfg.num_updates if end_update is None else end_update
    n_run_upds = stop_upd - start_update
    if n_run_upds <= 0:
        raise ValueError(f"Invalid update range [{start_update}, {stop_upd})")

    t_init0 = time.monotonic()
    if resume_from_checkpoint is not None:
        restored = restore_training_checkpoint_from_npz(
            model=model, optimizer=optimizer, rng_gen=rng_gen, npz_path=str(resume_from_checkpoint)
        )
        episode_indices = restored.episode_indices.copy()
        ep_lengths = restored.episode_lengths.copy()
        ep_returns = restored.episode_returns.copy()
        total_resets = restored.total_resets
        qpos_cur, qvel_cur = backend.restore_resumable_state(
            ResumableSimState(
                qpos=restored.sim_qpos, qvel=restored.sim_qvel,
                qacc_warmstart=restored.sim_qacc_warmstart, time=restored.sim_time,
            )
        )
    else:
        episode_indices = np.zeros((nworld,), dtype=np.int64)
        ep_returns = np.zeros((nworld,), dtype=np.float64)
        ep_lengths = np.zeros((nworld,), dtype=np.int32)
        total_resets = 0
        qpos_init, qvel_init = generate_batch_reset_states(
            qpos0=backend.qpos0, nv=backend.nv, seed=seed,
            episode_indices=episode_indices, noise_scale=env_cfg.reset_noise_scale,
        )
        qpos_cur, qvel_cur = backend.reset_all(qpos_init, qvel_init)

    obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)
    ckpt_rels: dict[str, str] = {}
    ckpt_shas: dict[str, str] = {}
    io_s = 0.0

    def _save_ckpt(upd_idx: int, grads: dict[str, NDArray[np.float32]] | None, *, count_io: bool) -> None:
        nonlocal io_s
        if upd_idx not in env_cfg.checkpoint_updates:
            return
        t0 = time.monotonic()
        sim_snap = backend.snapshot_resumable_state()
        env_st = ResumableCheckpointEnvState(
            episode_indices=episode_indices, episode_lengths=ep_lengths,
            episode_returns=ep_returns, total_resets=total_resets,
            sim_qpos=sim_snap.qpos, sim_qvel=sim_snap.qvel,
            sim_qacc_warmstart=sim_snap.qacc_warmstart, sim_time=sim_snap.time,
        )
        tag = f"u{upd_idx:02d}"
        c_path = run_dir / f"ckpt_{tag}.npz"
        arrs = export_checkpoint_arrays(model, optimizer, rng_gen, env_st, grads)
        save_deterministic_npz(c_path, {k: v for k, v in arrs.items()})
        ckpt_rels[tag] = c_path.relative_to(out_dir).as_posix()
        ckpt_shas[tag] = sha256_file(c_path)
        if count_io:
            io_s += time.monotonic() - t0

    if start_update == 0:
        _save_ckpt(0, None, count_io=False)
    init_reset_ckpt0_s = time.monotonic() - t_init0

    # Pre-allocate full native + contact CSR + RL arrays
    all_qp_pre = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
    all_qv_pre = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
    all_qp_next = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
    all_qv_next = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
    all_qa_next = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
    all_qp_post = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
    all_qv_post = np.zeros((n_run_upds, t_steps, nworld, 27), dtype=np.float32)
    all_qp_coll = np.zeros((n_run_upds, t_steps, nworld, 28), dtype=np.float32)
    all_nefc = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
    all_nacon = np.zeros((n_run_upds, t_steps), dtype=np.int32)
    all_pw_ncon = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
    all_pw_ov = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)
    all_sub_mj_ov = np.zeros((n_run_upds, t_steps, fskip), dtype=np.int32)
    all_sub_wp_err = np.zeros((n_run_upds, t_steps, fskip), dtype=np.int32)
    all_ep_idx_pre = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int64)
    all_ep_len_after = np.zeros((n_run_upds, t_steps, nworld), dtype=np.int32)

    all_obs = np.zeros((n_run_upds, t_steps, nworld, ppo_cfg.obs_dim), dtype=np.float32)
    all_fobs = np.zeros((n_run_upds, t_steps, nworld, ppo_cfg.obs_dim), dtype=np.float32)
    all_raw_act = np.zeros((n_run_upds, t_steps, nworld, ppo_cfg.act_dim), dtype=np.float32)
    all_ctrl = np.zeros((n_run_upds, t_steps, nworld, ppo_cfg.act_dim), dtype=np.float32)
    all_lp = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
    all_rew = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
    all_term = np.zeros((n_run_upds, t_steps, nworld), dtype=np.bool_)
    all_trunc = np.zeros((n_run_upds, t_steps, nworld), dtype=np.bool_)
    all_val = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
    all_trunc_boot = np.zeros((n_run_upds, t_steps, nworld), dtype=np.float32)
    all_next_val = np.zeros((n_run_upds, nworld), dtype=np.float32)
    lids = np.arange(nworld, dtype=np.int32)

    c_offsets_all: list[int] = [0]
    c_wids_all: list[NDArray[np.int32]] = []
    c_geoms_all: list[NDArray[np.int32]] = []

    sim_step_s = 0.0
    sim_reset_s = 0.0
    policy_infer_s = 0.0
    ppo_update_s = 0.0
    mj_overflow_union = 0
    warp_error_union = 0
    all_finite = True
    summaries: list[UpdateMetricSummary] = []

    sigterm_flag = [False]
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum: int, _frame: types.FrameType | None) -> None:
        sigterm_flag[0] = True

    def _persist_complete_update_prefix(
        local_u: int, steps_done: int, u_c_off: list[int], u_c_wids: list[NDArray[np.int32]],
        u_c_geoms: list[NDArray[np.int32]], tag: str, *,
        next_values_available: bool, ppo_update_completed: bool, update_phase: str,
    ) -> str:
        nonlocal io_s
        t0 = time.monotonic()
        p = prefix_dir / f"{tag}.npz"
        off_arr, cw_cat, cg_cat = slice_verified_contact_csr(
            label="Train", steps_done=steps_done, offsets=u_c_off, worldids=u_c_wids, geoms=u_c_geoms,
        )
        payload: dict[str, NpzArray] = {
            "qpos_pre": all_qp_pre[local_u, :steps_done], "qvel_pre": all_qv_pre[local_u, :steps_done],
            "qpos_next": all_qp_next[local_u, :steps_done], "qvel_next": all_qv_next[local_u, :steps_done],
            "qacc_next": all_qa_next[local_u, :steps_done], "qpos_post_reset": all_qp_post[local_u, :steps_done],
            "qvel_post_reset": all_qv_post[local_u, :steps_done], "qpos_coll": all_qp_coll[local_u, :steps_done],
            "nefc_next": all_nefc[local_u, :steps_done], "nacon_next": all_nacon[local_u, :steps_done],
            "per_world_ncon": all_pw_ncon[local_u, :steps_done], "contact_offsets": off_arr,
            "contact_worldid_flat": cw_cat, "contact_geom_flat": cg_cat,
            "per_world_mj_overflow": all_pw_ov[local_u, :steps_done],
            "substep_mj_overflow_or": all_sub_mj_ov[local_u, :steps_done],
            "substep_warp_error_or": all_sub_wp_err[local_u, :steps_done],
            "episode_idx_pre": all_ep_idx_pre[local_u, :steps_done],
            "ep_len_after_step": all_ep_len_after[local_u, :steps_done], "logical_world_ids": lids,
            "obs": all_obs[local_u, :steps_done], "final_obs": all_fobs[local_u, :steps_done],
            "raw_actions": all_raw_act[local_u, :steps_done], "ctrl": all_ctrl[local_u, :steps_done],
            "log_probs": all_lp[local_u, :steps_done], "rewards": all_rew[local_u, :steps_done],
            "terminated": all_term[local_u, :steps_done], "truncated": all_trunc[local_u, :steps_done],
            "values": all_val[local_u, :steps_done], "trunc_bootstrap_values": all_trunc_boot[local_u, :steps_done],
            "prefix_completed_steps": np.asarray([steps_done], dtype=np.int32),
            "prefix_next_values_available": np.asarray([next_values_available], dtype=np.bool_),
            "prefix_ppo_update_completed": np.asarray([ppo_update_completed], dtype=np.bool_),
            "prefix_update_phase_utf8": np.frombuffer(update_phase.encode("utf-8"), dtype=np.uint8).copy(),
        }
        if next_values_available:
            payload["next_values"] = all_next_val[local_u]
        save_deterministic_npz(p, payload)
        io_s += time.monotonic() - t0
        return p.relative_to(out_dir).as_posix()

    def _write_abort_receipt(
        phase: str, reason: str, pref_rel: str, upds_done: int, steps_done: int, *,
        update_phase: str, next_values_available: bool, ppo_update_completed: bool,
    ) -> None:
        write_failure_receipt(
            dest_dir=run_dir, segment="train_loop", item_id=run_id, failed_phase=phase, reason=reason,
            partial_prefix_rel=pref_rel, partial_updates_completed=upds_done,
            partial_steps_completed=steps_done, update_phase=update_phase,
            next_values_available=next_values_available, ppo_update_completed=ppo_update_completed,
        )

    signal.signal(signal.SIGTERM, _on_sigterm)
    cur_local_u = 0
    cur_steps_done = 0
    cur_next_values_available = False
    cur_ppo_update_completed = False
    cur_update_phase = "rollout_in_progress"
    u_c_off: list[int] = [0]
    u_c_wids: list[NDArray[np.int32]] = []
    u_c_geoms: list[NDArray[np.int32]] = []

    try:
        for local_u in range(n_run_upds):
            cur_local_u = local_u
            cur_steps_done = 0
            cur_next_values_available = False
            cur_ppo_update_completed = False
            cur_update_phase = "rollout_in_progress"
            u_c_off = [0]
            u_c_wids = []
            u_c_geoms = []
            abs_u = start_update + local_u
            comp_rets: list[float] = []
            comp_lens: list[int] = []

            for step_t in range(t_steps):
                if sigterm_flag[0]:
                    pref_rel = _persist_complete_update_prefix(
                        local_u, cur_steps_done, u_c_off, u_c_wids, u_c_geoms,
                        f"partial_sigterm_u{abs_u:02d}_t{cur_steps_done:02d}",
                        next_values_available=False, ppo_update_completed=False,
                        update_phase="rollout_sigterm",
                    )
                    reason = f"sigterm_received_before_u{abs_u}_t{step_t}"
                    _write_abort_receipt(
                        f"update_{abs_u}_step_{step_t}", reason, pref_rel, local_u, cur_steps_done,
                        update_phase="rollout_sigterm", next_values_available=False, ppo_update_completed=False,
                    )
                    raise HealthAbortError(reason, pref_rel, local_u, cur_steps_done)

                qp_pre_step = qpos_cur
                qv_pre_step = qvel_cur
                ep_idx_pre_step = episode_indices.copy()
                obs_pre_step = obs_cur

                t_inf0 = time.monotonic()
                with torch.no_grad():
                    raw_a_t, lp_t, val_t = model.sample_action(torch.from_numpy(obs_pre_step), rng_gen)
                    raw_a_np = np.ascontiguousarray(raw_a_t.numpy(), dtype=np.float32)
                    ctrl_np = np.ascontiguousarray(
                        np.clip(raw_a_np, np.float32(-1.0), np.float32(1.0)), dtype=np.float32
                    )
                    lp_np = np.ascontiguousarray(lp_t.numpy(), dtype=np.float32)
                    val_np = np.ascontiguousarray(val_t.numpy(), dtype=np.float32)
                policy_infer_s += time.monotonic() - t_inf0

                t_sim0 = time.monotonic()
                sres = backend.step(ctrl_np, fskip)
                sim_step_s += time.monotonic() - t_sim0

                step_finite = (
                    bool(np.all(np.isfinite(sres.qpos)))
                    and bool(np.all(np.isfinite(sres.qvel)))
                    and bool(np.all(np.isfinite(sres.qacc)))
                )
                ep_len_after_step = (ep_lengths + 1).astype(np.int32)
                rew_np, term_mask, trunc_mask = compute_humanoid_reward_and_done(
                    qpos_next=sres.qpos, qvel_next=sres.qvel, ctrl=ctrl_np,
                    ep_len_after_step=ep_len_after_step, max_episode_steps=env_cfg.max_episode_steps, cfg=reward_cfg,
                )
                final_obs_np = extract_humanoid_obs(sres.qpos, sres.qvel)
                trunc_boot_np = np.zeros((nworld,), dtype=np.float32)
                if bool(np.any(trunc_mask)):
                    t_bi0 = time.monotonic()
                    with torch.no_grad():
                        v_final = np.ascontiguousarray(
                            model.critic_value(torch.from_numpy(final_obs_np)).numpy(), dtype=np.float32
                        )
                    policy_infer_s += time.monotonic() - t_bi0
                    trunc_boot_np = np.where(trunc_mask, v_final, np.float32(0.0)).astype(np.float32)

                done_mask = term_mask | trunc_mask
                next_ep_returns = ep_returns + rew_np.astype(np.float64)
                next_ep_lengths = ep_len_after_step.copy()
                next_ep_indices = episode_indices.copy()
                next_total_resets = total_resets
                step_comp_rets: list[float] = []
                step_comp_lens: list[int] = []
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
                                qpos0=backend.qpos0, nv=backend.nv, seed=seed,
                                world_id=w, episode_idx=int(next_ep_indices[w]),
                                noise_scale=env_cfg.reset_noise_scale,
                            )
                            qp_reset[w] = qp_w
                            qv_reset[w] = qv_w
                    t_r0 = time.monotonic()
                    next_qp_cur, next_qv_cur = backend.reset_worlds(done_mask, qp_reset, qv_reset)
                    sim_reset_s += time.monotonic() - t_r0
                else:
                    next_qp_cur, next_qv_cur = sres.qpos, sres.qvel
                next_obs_cur = extract_humanoid_obs(next_qp_cur, next_qv_cur)

                # Atomic step commit: all state arrays, contact CSR, counters, and cur_steps_done advance together.
                all_qp_pre[local_u, step_t] = qp_pre_step
                all_qv_pre[local_u, step_t] = qv_pre_step
                all_ep_idx_pre[local_u, step_t] = ep_idx_pre_step
                all_obs[local_u, step_t] = obs_pre_step
                all_qp_next[local_u, step_t] = sres.qpos
                all_qv_next[local_u, step_t] = sres.qvel
                all_qa_next[local_u, step_t] = sres.qacc
                all_qp_coll[local_u, step_t] = sres.qpos_coll
                all_nefc[local_u, step_t] = sres.nefc
                all_nacon[local_u, step_t] = sres.nacon
                all_pw_ncon[local_u, step_t] = sres.per_world_ncon
                all_pw_ov[local_u, step_t] = sres.per_world_mj_overflow
                all_sub_mj_ov[local_u, step_t] = sres.substep_mj_overflow_or
                all_sub_wp_err[local_u, step_t] = sres.substep_warp_error_or
                all_ep_len_after[local_u, step_t] = ep_len_after_step
                all_fobs[local_u, step_t] = final_obs_np
                all_raw_act[local_u, step_t] = raw_a_np
                all_ctrl[local_u, step_t] = ctrl_np
                all_lp[local_u, step_t] = lp_np
                all_rew[local_u, step_t] = rew_np
                all_term[local_u, step_t] = term_mask
                all_trunc[local_u, step_t] = trunc_mask
                all_val[local_u, step_t] = val_np
                all_trunc_boot[local_u, step_t] = trunc_boot_np
                all_qp_post[local_u, step_t] = next_qp_cur
                all_qv_post[local_u, step_t] = next_qv_cur
                c_offsets_all.append(c_offsets_all[-1] + sres.nacon)
                c_wids_all.append(sres.contact_worldid)
                c_geoms_all.append(sres.contact_geom)
                u_c_off.append(u_c_off[-1] + sres.nacon)
                u_c_wids.append(sres.contact_worldid)
                u_c_geoms.append(sres.contact_geom)
                mj_overflow_union |= sres.mj_overflow_mask
                warp_error_union |= sres.warp_error_mask
                if not step_finite:
                    all_finite = False
                ep_returns = next_ep_returns
                ep_lengths = next_ep_lengths
                episode_indices = next_ep_indices
                total_resets = next_total_resets
                comp_rets.extend(step_comp_rets)
                comp_lens.extend(step_comp_lens)
                qpos_cur, qvel_cur, obs_cur = next_qp_cur, next_qv_cur, next_obs_cur
                cur_steps_done = step_t + 1

                if fail_fast_on_health and (
                    step_arrays_have_fatal_or_invalid_mj_overflow(
                        sres.per_world_mj_overflow, sres.substep_mj_overflow_or, sres.mj_overflow_mask
                    )
                    or sres.warp_error_mask != 0
                    or not step_finite
                ):
                    pref_rel = _persist_complete_update_prefix(
                        local_u, cur_steps_done, u_c_off, u_c_wids, u_c_geoms,
                        f"partial_abort_u{abs_u:02d}_t{step_t:02d}",
                        next_values_available=False, ppo_update_completed=False,
                        update_phase="rollout_health_abort",
                    )
                    reason = (
                        f"health_abort_u{abs_u}_t{step_t}:mj_ov={sres.mj_overflow_mask},"
                        f"wp_err={sres.warp_error_mask},finite={step_finite}"
                    )
                    _write_abort_receipt(
                        f"update_{abs_u}_step_{step_t}", reason, pref_rel, local_u, cur_steps_done,
                        update_phase="rollout_health_abort", next_values_available=False, ppo_update_completed=False,
                    )
                    raise HealthAbortError(reason, pref_rel, local_u, cur_steps_done)

            cur_update_phase = "rollout_complete_pre_bootstrap"
            t_inf0 = time.monotonic()
            with torch.no_grad():
                next_v_np = np.ascontiguousarray(
                    model.critic_value(torch.from_numpy(obs_cur)).numpy(), dtype=np.float32
                )
            policy_infer_s += time.monotonic() - t_inf0
            all_next_val[local_u] = next_v_np
            cur_next_values_available = True
            cur_update_phase = "bootstrap_computed_pre_ppo_complete"

            t_ppo0 = time.monotonic()
            ppo_stats = run_ppo_update(
                model=model, optimizer=optimizer,
                batch=RolloutBatch(
                    obs=all_obs[local_u], raw_actions=all_raw_act[local_u], log_probs=all_lp[local_u],
                    rewards=all_rew[local_u], terminated=all_term[local_u], truncated=all_trunc[local_u],
                    values=all_val[local_u], trunc_bootstrap_values=all_trunc_boot[local_u], next_value=next_v_np,
                ),
                cfg=ppo_cfg, shuffle_gen=rng_gen,
            )
            ppo_update_s += time.monotonic() - t_ppo0
            cur_ppo_update_completed = True
            cur_update_phase = "ppo_complete_pre_prefix_seal"

            upd_num = abs_u + 1
            _save_ckpt(upd_num, ppo_stats.last_grads, count_io=True)
            _persist_complete_update_prefix(
                local_u, t_steps, u_c_off, u_c_wids, u_c_geoms, f"update_{upd_num:02d}",
                next_values_available=True, ppo_update_completed=True, update_phase="ppo_update_complete",
            )
            summaries.append(
                UpdateMetricSummary(
                    update_idx=upd_num, completed_episodes=len(comp_rets),
                    mean_episode_return=float(np.mean(comp_rets)) if comp_rets else None,
                    mean_episode_length=float(np.mean(comp_lens)) if comp_lens else None,
                    mean_step_reward=float(np.mean(all_rew[local_u])),
                    policy_loss=ppo_stats.policy_loss, value_loss=ppo_stats.value_loss,
                    entropy=ppo_stats.entropy, approx_kl=ppo_stats.approx_kl,
                    clip_fraction=ppo_stats.clip_fraction, grad_norm_mean=ppo_stats.grad_norm_mean,
                    cumulative_loop_wall_s=time.monotonic() - t_loop0,
                )
            )
    except HealthAbortError:
        raise
    except Exception as exc:
        pref_rel = _persist_complete_update_prefix(
            cur_local_u, cur_steps_done, u_c_off, u_c_wids, u_c_geoms,
            f"partial_exc_u{start_update + cur_local_u:02d}_t{cur_steps_done:02d}",
            next_values_available=cur_next_values_available,
            ppo_update_completed=cur_ppo_update_completed,
            update_phase=cur_update_phase,
        )
        _write_abort_receipt(
            f"exception_u{start_update + cur_local_u}_t{cur_steps_done}",
            f"{type(exc).__name__}:{exc}", pref_rel, cur_local_u, cur_steps_done,
            update_phase=cur_update_phase,
            next_values_available=cur_next_values_available,
            ppo_update_completed=cur_ppo_update_completed,
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    c_wid_cat = np.concatenate(c_wids_all, axis=0) if c_wids_all else np.zeros((0,), dtype=np.int32)
    c_geom_cat = np.concatenate(c_geoms_all, axis=0) if c_geoms_all else np.zeros((0, 2), dtype=np.int32)
    rollout_map: dict[str, NpzArray] = {
        "qpos_pre": all_qp_pre, "qvel_pre": all_qv_pre, "qpos_next": all_qp_next,
        "qvel_next": all_qv_next, "qacc_next": all_qa_next,
        "qpos_post_reset": all_qp_post, "qvel_post_reset": all_qv_post, "qpos_coll": all_qp_coll,
        "nefc_next": all_nefc, "nacon_next": all_nacon, "per_world_ncon": all_pw_ncon,
        "contact_offsets": np.asarray(c_offsets_all, dtype=np.int32),
        "contact_worldid_flat": c_wid_cat, "contact_geom_flat": c_geom_cat,
        "per_world_mj_overflow": all_pw_ov, "substep_mj_overflow_or": all_sub_mj_ov,
        "substep_warp_error_or": all_sub_wp_err, "episode_idx_pre": all_ep_idx_pre,
        "ep_len_after_step": all_ep_len_after, "logical_world_ids": lids,
        "obs": all_obs, "final_obs": all_fobs, "raw_actions": all_raw_act, "ctrl": all_ctrl,
        "log_probs": all_lp, "rewards": all_rew, "terminated": all_term, "truncated": all_trunc,
        "values": all_val, "trunc_bootstrap_values": all_trunc_boot, "next_values": all_next_val,
    }
    metrics_map: dict[str, NpzArray] = {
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
        "cumulative_loop_wall_s": np.asarray([s.cumulative_loop_wall_s for s in summaries], dtype=np.float64),
    }

    t_io0 = time.monotonic()
    rollouts_path = run_dir / "rollouts.npz"
    save_deterministic_npz(rollouts_path, rollout_map)
    metrics_path = run_dir / "metrics.npz"
    save_deterministic_npz(metrics_path, metrics_map)
    for pref in prefix_dir.glob("update_*.npz"):
        pref.unlink()
    if prefix_dir.is_dir() and not any(prefix_dir.iterdir()):
        prefix_dir.rmdir()
    io_s += time.monotonic() - t_io0

    loop_total_s = time.monotonic() - t_loop0
    disjoint_sum = init_reset_ckpt0_s + sim_step_s + sim_reset_s + policy_infer_s + ppo_update_s + io_s
    loop_overhead_s = max(0.0, loop_total_s - disjoint_sum)

    phys = verify_train_rollouts_physical_witness(
        arrays=rollout_map, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        nworld=nworld, num_updates=n_run_upds, xml_path=resolved_xml,
        seed=seed, qpos0=backend.qpos0,
        expected_total_resets=total_resets if start_update == 0 else None,
        expected_final_episode_indices=tuple(int(x) for x in episode_indices.tolist()),
        expected_update_summaries=summaries if start_update == 0 else None,
        metrics_npz=metrics_map if start_update == 0 else None,
        check_initial_reset_match=(start_update == 0),
    )
    world_transitions = n_run_upds * t_steps * nworld
    vector_phys_steps = n_run_upds * t_steps * fskip
    world_phys_substeps = world_transitions * fskip
    timing = TimingDecomposition(
        compile_and_capture_wall_s=backend.compile_and_capture_wall_s,
        initial_reset_and_ckpt0_wall_s=init_reset_ckpt0_s,
        sim_step_wall_s=sim_step_s, sim_reset_wall_s=sim_reset_s,
        policy_infer_wall_s=policy_infer_s, ppo_update_wall_s=ppo_update_s,
        io_checkpoint_and_rollout_wall_s=io_s, loop_overhead_wall_s=loop_overhead_s,
        loop_total_wall_s=loop_total_s,
        end_to_end_train_wall_s=backend.compile_and_capture_wall_s + loop_total_s,
        world_transitions_total=world_transitions, vector_physics_steps_total=vector_phys_steps,
        world_physics_substeps_total=world_phys_substeps,
        world_transitions_per_sec_loop=float(world_transitions / max(loop_total_s, 1e-9)),
    )
    return TrainExecutionResult(
        rollouts_npz_rel=rollouts_path.relative_to(out_dir).as_posix(),
        rollouts_npz_sha256=sha256_file(rollouts_path),
        metrics_npz_rel=metrics_path.relative_to(out_dir).as_posix(),
        metrics_npz_sha256=sha256_file(metrics_path),
        checkpoint_rels=ckpt_rels, checkpoint_sha256s=ckpt_shas,
        mj_overflow_union=phys.mj_overflow_union, warp_error_union=warp_error_union,
        all_finite=all_finite, physical_witness=phys, total_resets=total_resets,
        final_episode_indices=tuple(int(x) for x in episode_indices.tolist()),
        timing=timing, update_summaries=tuple(summaries),
    )
