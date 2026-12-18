"""Backend-agnostic closed-loop PPO training with full native/contact CSR retention, explicit device placement, and SIGTERM safety."""

from __future__ import annotations

import pathlib
import signal
import time
import types

import numpy as np
import torch

from navprobe_stage5.io_utils import HealthAbortError, write_failure_receipt
from navprobe_stage5.learner_observer import DiskLearnerStateObserver
from navprobe_stage5.learner_runtime import (
    LearnerRuntimeConfig,
    compute_policy_params_sha256,
)
from navprobe_stage5.overflow import step_arrays_have_fatal_or_invalid_mj_overflow
from navprobe_stage5.ppo import RolloutBatch, run_ppo_update
from navprobe_stage5.schema import (
    EnvConfig,
    PpoConfig,
    RewardConfig,
    UpdateMetricSummary,
)
from navprobe_stage5.sim_backend import VectorSimBackend, resolve_wheel_scene_xml
from navprobe_stage5.train_loop_setup import (
    TrainExecutionResult,
    execute_observed_ppo_update,
    finalize_train_execution,
    initialize_train_state,
    save_train_checkpoint,
    snapshot_env_state,
)
from navprobe_stage5.train_rollout_buffer import (
    TrainRolloutBuffer,
    execute_rollout_step,
    tensor_to_f32_host,
)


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
    learner_runtime: LearnerRuntimeConfig | None = None,
    initial_u00_checkpoint: pathlib.Path | None = None,
    learner_observer: DiskLearnerStateObserver | None = None,
) -> TrainExecutionResult:
    """Run closed-loop PPO training with full native + contact CSR retention and complete failure prefixes."""
    resolved_xml = xml_path if xml_path is not None else resolve_wheel_scene_xml(env_cfg)
    run_dir = out_dir / "runs" / run_id
    prefix_dir = run_dir / "prefixes"
    prefix_dir.mkdir(parents=True, exist_ok=True)

    t_loop0 = time.monotonic()
    nworld = backend.nworld
    t_steps = env_cfg.rollout_steps_per_update
    fskip = env_cfg.frame_skip
    stop_upd = env_cfg.num_updates if end_update is None else end_update
    n_run_upds = stop_upd - start_update
    if n_run_upds <= 0:
        raise ValueError(f"Invalid update range [{start_update}, {stop_upd})")

    t_init0 = time.monotonic()
    state = initialize_train_state(
        backend=backend,
        seed=seed,
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        learner_runtime=learner_runtime,
        resume_from_checkpoint=resume_from_checkpoint,
        initial_u00_checkpoint=initial_u00_checkpoint,
    )
    device = state.device
    ckpt_rels: dict[str, str] = {}
    ckpt_shas: dict[str, str] = {}
    io_s = 0.0

    if learner_observer is not None:
        learner_observer.record_initial(
            model=state.model,
            optimizer=state.optimizer,
            rng_gen=state.rng_gen,
            env_state=snapshot_env_state(
                backend=backend,
                episode_indices=state.episode_indices,
                ep_lengths=state.ep_lengths,
                ep_returns=state.ep_returns,
                total_resets=state.total_resets,
            ),
        )
    if start_update == 0:
        save_train_checkpoint(
            upd_idx=0,
            grads=None,
            env_cfg=env_cfg,
            backend=backend,
            state=state,
            learner_runtime=learner_runtime,
            run_dir=run_dir,
            out_dir=out_dir,
            ckpt_rels=ckpt_rels,
            ckpt_shas=ckpt_shas,
        )
    init_reset_ckpt0_s = time.monotonic() - t_init0

    buf = TrainRolloutBuffer(
        n_run_upds=n_run_upds,
        t_steps=t_steps,
        nworld=nworld,
        frame_skip=fskip,
        obs_dim=ppo_cfg.obs_dim,
        act_dim=ppo_cfg.act_dim,
    )
    sim_step_s = 0.0
    sim_reset_s = 0.0
    policy_infer_s = 0.0
    ppo_update_s = 0.0
    warp_error_union = 0
    all_finite = True
    summaries: list[UpdateMetricSummary] = []

    sigterm_flag = [False]
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum: int, _frame: types.FrameType | None) -> None:
        sigterm_flag[0] = True

    def _persist_prefix(
        local_u: int,
        steps_done: int,
        tag: str,
        *,
        next_values_available: bool,
        ppo_update_completed: bool,
        update_phase: str,
    ) -> str:
        nonlocal io_s
        t0 = time.monotonic()
        rel = buf.persist_update_prefix(
            prefix_dir=prefix_dir,
            out_dir=out_dir,
            local_u=local_u,
            steps_done=steps_done,
            tag=tag,
            next_values_available=next_values_available,
            ppo_update_completed=ppo_update_completed,
            update_phase=update_phase,
        )
        io_s += time.monotonic() - t0
        return rel

    def _write_abort_receipt(
        phase: str,
        reason: str,
        pref_rel: str,
        upds_done: int,
        steps_done: int,
        *,
        update_phase: str,
        next_values_available: bool,
        ppo_update_completed: bool,
    ) -> None:
        write_failure_receipt(
            dest_dir=run_dir,
            segment="train_loop",
            item_id=run_id,
            failed_phase=phase,
            reason=reason,
            partial_prefix_rel=pref_rel,
            partial_updates_completed=upds_done,
            partial_steps_completed=steps_done,
            update_phase=update_phase,
            next_values_available=next_values_available,
            ppo_update_completed=ppo_update_completed,
        )

    signal.signal(signal.SIGTERM, _on_sigterm)
    cur_local_u = 0
    cur_steps_done = 0
    cur_next_values_available = False
    cur_ppo_update_completed = False
    cur_update_phase = "rollout_in_progress"
    opt_steps_total = 0

    try:
        for local_u in range(n_run_upds):
            cur_local_u = local_u
            cur_steps_done = 0
            cur_next_values_available = False
            cur_ppo_update_completed = False
            cur_update_phase = "rollout_in_progress"
            buf.begin_update()
            abs_u = start_update + local_u
            comp_rets: list[float] = []
            comp_lens: list[int] = []
            policy_pre_rollout_sha = (
                compute_policy_params_sha256(state.model) if learner_observer is not None else ""
            )

            for step_t in range(t_steps):
                if sigterm_flag[0]:
                    pref_rel = _persist_prefix(
                        local_u,
                        cur_steps_done,
                        f"partial_sigterm_u{abs_u:02d}_t{cur_steps_done:02d}",
                        next_values_available=False,
                        ppo_update_completed=False,
                        update_phase="rollout_sigterm",
                    )
                    reason = f"sigterm_received_before_u{abs_u}_t{step_t}"
                    _write_abort_receipt(
                        f"update_{abs_u}_step_{step_t}",
                        reason,
                        pref_rel,
                        local_u,
                        cur_steps_done,
                        update_phase="rollout_sigterm",
                        next_values_available=False,
                        ppo_update_completed=False,
                    )
                    raise HealthAbortError(reason, pref_rel, local_u, cur_steps_done)

                step_out = execute_rollout_step(
                    buf=buf,
                    backend=backend,
                    model=state.model,
                    rng_gen=state.rng_gen,
                    device=device,
                    strict_finite_policy=(learner_runtime is not None),
                    env_cfg=env_cfg,
                    reward_cfg=reward_cfg,
                    seed=seed,
                    local_u=local_u,
                    abs_u=abs_u,
                    step_t=step_t,
                    qpos_cur=state.qpos_cur,
                    qvel_cur=state.qvel_cur,
                    obs_cur=state.obs_cur,
                    episode_indices=state.episode_indices,
                    ep_lengths=state.ep_lengths,
                    ep_returns=state.ep_returns,
                    total_resets=state.total_resets,
                )
                policy_infer_s += step_out.policy_infer_s
                sim_step_s += step_out.sim_step_s
                sim_reset_s += step_out.sim_reset_s
                warp_error_union |= step_out.sres.warp_error_mask
                if not step_out.step_finite:
                    all_finite = False
                state.ep_returns = step_out.next_ep_returns
                state.ep_lengths = step_out.next_ep_lengths
                state.episode_indices = step_out.next_ep_indices
                state.total_resets = step_out.next_total_resets
                comp_rets.extend(step_out.comp_rets)
                comp_lens.extend(step_out.comp_lens)
                state.qpos_cur = step_out.next_qp_cur
                state.qvel_cur = step_out.next_qv_cur
                state.obs_cur = step_out.next_obs_cur
                cur_steps_done = step_t + 1

                sres = step_out.sres
                if fail_fast_on_health and (
                    step_arrays_have_fatal_or_invalid_mj_overflow(
                        sres.per_world_mj_overflow, sres.substep_mj_overflow_or, sres.mj_overflow_mask
                    )
                    or sres.warp_error_mask != 0
                    or not step_out.step_finite
                ):
                    pref_rel = _persist_prefix(
                        local_u,
                        cur_steps_done,
                        f"partial_abort_u{abs_u:02d}_t{step_t:02d}",
                        next_values_available=False,
                        ppo_update_completed=False,
                        update_phase="rollout_health_abort",
                    )
                    reason = (
                        f"health_abort_u{abs_u}_t{step_t}:mj_ov={sres.mj_overflow_mask},"
                        f"wp_err={sres.warp_error_mask},finite={step_out.step_finite}"
                    )
                    _write_abort_receipt(
                        f"update_{abs_u}_step_{step_t}",
                        reason,
                        pref_rel,
                        local_u,
                        cur_steps_done,
                        update_phase="rollout_health_abort",
                        next_values_available=False,
                        ppo_update_completed=False,
                    )
                    raise HealthAbortError(reason, pref_rel, local_u, cur_steps_done)

            cur_update_phase = "rollout_complete_pre_bootstrap"
            t_inf0 = time.monotonic()
            with torch.no_grad():
                next_v_np = tensor_to_f32_host(
                    state.model.critic_value(torch.from_numpy(state.obs_cur).to(device)), device
                )
            policy_infer_s += time.monotonic() - t_inf0
            buf.all_next_val[local_u] = next_v_np
            cur_next_values_available = True
            cur_update_phase = "bootstrap_computed_pre_ppo_complete"

            upd_num = abs_u + 1
            if learner_runtime is None and learner_observer is None:
                t_ppo0 = time.monotonic()
                ppo_stats = run_ppo_update(
                    model=state.model,
                    optimizer=state.optimizer,
                    batch=RolloutBatch(
                        obs=buf.all_obs[local_u],
                        raw_actions=buf.all_raw_act[local_u],
                        log_probs=buf.all_lp[local_u],
                        rewards=buf.all_rew[local_u],
                        terminated=buf.all_term[local_u],
                        truncated=buf.all_trunc[local_u],
                        values=buf.all_val[local_u],
                        trunc_bootstrap_values=buf.all_trunc_boot[local_u],
                        next_value=next_v_np,
                    ),
                    cfg=ppo_cfg,
                    shuffle_gen=state.rng_gen,
                )
                ppo_update_s += time.monotonic() - t_ppo0
            else:
                ppo_stats, ppo_s = execute_observed_ppo_update(
                    backend=backend,
                    state=state,
                    buf=buf,
                    ppo_cfg=ppo_cfg,
                    local_u=local_u,
                    upd_num=upd_num,
                    next_v_np=next_v_np,
                    opt_steps_total=opt_steps_total,
                    learner_runtime=learner_runtime,
                    learner_observer=learner_observer,
                    policy_pre_rollout_sha=policy_pre_rollout_sha,
                    should_stop=lambda: sigterm_flag[0],
                )
                ppo_update_s += ppo_s
            opt_steps_total += ppo_cfg.ppo_epochs * ((t_steps * nworld) // ppo_cfg.minibatch_size)
            cur_ppo_update_completed = True
            cur_update_phase = "ppo_complete_pre_prefix_seal"

            io_s += save_train_checkpoint(
                upd_idx=upd_num,
                grads=ppo_stats.last_grads,
                env_cfg=env_cfg,
                backend=backend,
                state=state,
                learner_runtime=learner_runtime,
                run_dir=run_dir,
                out_dir=out_dir,
                ckpt_rels=ckpt_rels,
                ckpt_shas=ckpt_shas,
            )
            _persist_prefix(
                local_u,
                t_steps,
                f"update_{upd_num:02d}",
                next_values_available=True,
                ppo_update_completed=True,
                update_phase="ppo_update_complete",
            )
            summaries.append(
                UpdateMetricSummary(
                    update_idx=upd_num,
                    completed_episodes=len(comp_rets),
                    mean_episode_return=float(np.mean(comp_rets)) if comp_rets else None,
                    mean_episode_length=float(np.mean(comp_lens)) if comp_lens else None,
                    mean_step_reward=float(np.mean(buf.all_rew[local_u])),
                    policy_loss=ppo_stats.policy_loss,
                    value_loss=ppo_stats.value_loss,
                    entropy=ppo_stats.entropy,
                    approx_kl=ppo_stats.approx_kl,
                    clip_fraction=ppo_stats.clip_fraction,
                    grad_norm_mean=ppo_stats.grad_norm_mean,
                    cumulative_loop_wall_s=time.monotonic() - t_loop0,
                )
            )
    except HealthAbortError:
        raise
    except Exception as exc:
        pref_rel = _persist_prefix(
            cur_local_u,
            cur_steps_done,
            f"partial_exc_u{start_update + cur_local_u:02d}_t{cur_steps_done:02d}",
            next_values_available=cur_next_values_available,
            ppo_update_completed=cur_ppo_update_completed,
            update_phase=cur_update_phase,
        )
        _write_abort_receipt(
            f"exception_u{start_update + cur_local_u}_t{cur_steps_done}",
            f"{type(exc).__name__}:{exc}",
            pref_rel,
            cur_local_u,
            cur_steps_done,
            update_phase=cur_update_phase,
            next_values_available=cur_next_values_available,
            ppo_update_completed=cur_ppo_update_completed,
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    return finalize_train_execution(
        backend=backend,
        state=state,
        buf=buf,
        summaries=summaries,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        ppo_cfg=ppo_cfg,
        resolved_xml=resolved_xml,
        seed=seed,
        start_update=start_update,
        n_run_upds=n_run_upds,
        run_dir=run_dir,
        prefix_dir=prefix_dir,
        out_dir=out_dir,
        ckpt_rels=ckpt_rels,
        ckpt_shas=ckpt_shas,
        t_loop0=t_loop0,
        init_reset_ckpt0_s=init_reset_ckpt0_s,
        sim_step_s=sim_step_s,
        sim_reset_s=sim_reset_s,
        policy_infer_s=policy_infer_s,
        ppo_update_s=ppo_update_s,
        io_s=io_s,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        learner_observer=learner_observer,
    )
