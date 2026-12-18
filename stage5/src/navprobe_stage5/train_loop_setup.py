"""Cohesive Stage 5 training loop initialization, checkpoint saving, and final physical-witness sealing."""

from __future__ import annotations

import pathlib
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from navprobe_stage5.env_spec import extract_humanoid_obs, generate_batch_reset_states
from navprobe_stage5.io_utils import save_deterministic_npz, sha256_file
from navprobe_stage5.learner_observer import (
    DiskLearnerStateObserver,
    LearnerObservationSummary,
)
from navprobe_stage5.learner_runtime import (
    LearnerRuntimeConfig,
    build_explicit_adam_optimizer,
    checkpoint_metadata_arrays,
    compute_policy_params_sha256,
    configure_deterministic_learner_torch,
    restore_u00_checkpoint_without_adam,
)
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    LearnerStepObservation,
    PpoUpdateStats,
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
from navprobe_stage5.sim_backend import ResumableSimState, VectorSimBackend
from navprobe_stage5.train_rollout_buffer import TrainRolloutBuffer, build_metrics_map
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
    learner_observation: LearnerObservationSummary | None = None
    parameter_devices: tuple[str, ...] = ()
    optimizer_step_devices: tuple[str, ...] = ()


@dataclass
class InitializedTrainState:
    device: torch.device
    model: ActorCriticMlp
    optimizer: torch.optim.Adam
    rng_gen: torch.Generator
    episode_indices: NDArray[np.int64]
    ep_lengths: NDArray[np.int32]
    ep_returns: NDArray[np.float64]
    total_resets: int
    qpos_cur: NDArray[np.float32]
    qvel_cur: NDArray[np.float32]
    obs_cur: NDArray[np.float32]


def snapshot_env_state(
    *,
    backend: VectorSimBackend,
    episode_indices: NDArray[np.int64],
    ep_lengths: NDArray[np.int32],
    ep_returns: NDArray[np.float64],
    total_resets: int,
) -> ResumableCheckpointEnvState:
    sim_snap = backend.snapshot_resumable_state()
    return ResumableCheckpointEnvState(
        episode_indices=episode_indices,
        episode_lengths=ep_lengths,
        episode_returns=ep_returns,
        total_resets=total_resets,
        sim_qpos=sim_snap.qpos,
        sim_qvel=sim_snap.qvel,
        sim_qacc_warmstart=sim_snap.qacc_warmstart,
        sim_time=sim_snap.time,
    )


def initialize_train_state(
    *,
    backend: VectorSimBackend,
    seed: int,
    env_cfg: EnvConfig,
    ppo_cfg: PpoConfig,
    learner_runtime: LearnerRuntimeConfig | None,
    resume_from_checkpoint: pathlib.Path | None,
    initial_u00_checkpoint: pathlib.Path | None,
) -> InitializedTrainState:
    """Configure deterministic torch and initialize or restore model, optimizer, RNG, and simulator state."""
    if initial_u00_checkpoint is not None and resume_from_checkpoint is not None:
        raise ValueError("Pass either initial_u00_checkpoint or resume_from_checkpoint, not both")

    if learner_runtime is None:
        configure_deterministic_cpu_torch(ppo_cfg)
        device = torch.device("cpu")
    else:
        device = configure_deterministic_learner_torch(ppo_cfg, learner_runtime)

    nworld = backend.nworld
    if initial_u00_checkpoint is not None:
        active_rt = (
            learner_runtime
            if learner_runtime is not None
            else LearnerRuntimeConfig(
                device_mode="cpu", seed=seed, torch_version=str(torch.__version__)
            )
        )
        model, optimizer, rng_gen, restored_u00 = restore_u00_checkpoint_without_adam(
            ppo_cfg=ppo_cfg,
            runtime_cfg=active_rt,
            device=device,
            u00_path=initial_u00_checkpoint,
        )
        episode_indices = restored_u00.episode_indices.copy()
        ep_lengths = restored_u00.episode_lengths.copy()
        ep_returns = restored_u00.episode_returns.copy()
        total_resets = restored_u00.total_resets
        qpos_cur, qvel_cur = backend.restore_resumable_state(
            ResumableSimState(
                qpos=restored_u00.sim_qpos,
                qvel=restored_u00.sim_qvel,
                qacc_warmstart=restored_u00.sim_qacc_warmstart,
                time=restored_u00.sim_time,
            )
        )
    elif resume_from_checkpoint is not None:
        if learner_runtime is not None and learner_runtime.device_mode == "cuda":
            raise ValueError(
                "CUDA learner mode does not support resuming from a trained checkpoint; "
                "supply initial_u00_checkpoint without Adam history"
            )
        rng_gen = torch.Generator(device="cpu")
        rng_gen.manual_seed(seed)
        model = ActorCriticMlp(ppo_cfg, init_gen=rng_gen)
        optimizer = (
            build_explicit_adam_optimizer(model, ppo_cfg)
            if learner_runtime is not None
            else torch.optim.Adam(model.parameters(), lr=ppo_cfg.learning_rate, eps=ppo_cfg.adam_eps)
        )
        restored = restore_training_checkpoint_from_npz(
            model=model, optimizer=optimizer, rng_gen=rng_gen, npz_path=str(resume_from_checkpoint)
        )
        episode_indices = restored.episode_indices.copy()
        ep_lengths = restored.episode_lengths.copy()
        ep_returns = restored.episode_returns.copy()
        total_resets = restored.total_resets
        qpos_cur, qvel_cur = backend.restore_resumable_state(
            ResumableSimState(
                qpos=restored.sim_qpos,
                qvel=restored.sim_qvel,
                qacc_warmstart=restored.sim_qacc_warmstart,
                time=restored.sim_time,
            )
        )
    else:
        cpu_init_gen = torch.Generator(device="cpu")
        cpu_init_gen.manual_seed(seed)
        model = ActorCriticMlp(ppo_cfg, init_gen=cpu_init_gen)
        if learner_runtime is None:
            rng_gen = cpu_init_gen
            optimizer = torch.optim.Adam(
                model.parameters(), lr=ppo_cfg.learning_rate, eps=ppo_cfg.adam_eps
            )
        else:
            model.to(device)
            optimizer = build_explicit_adam_optimizer(model, ppo_cfg)
            rng_gen = torch.Generator(device=device)
            rng_gen.manual_seed(seed)
        episode_indices = np.zeros((nworld,), dtype=np.int64)
        ep_returns = np.zeros((nworld,), dtype=np.float64)
        ep_lengths = np.zeros((nworld,), dtype=np.int32)
        total_resets = 0
        qpos_init, qvel_init = generate_batch_reset_states(
            qpos0=backend.qpos0,
            nv=backend.nv,
            seed=seed,
            episode_indices=episode_indices,
            noise_scale=env_cfg.reset_noise_scale,
        )
        qpos_cur, qvel_cur = backend.reset_all(qpos_init, qvel_init)

    return InitializedTrainState(
        device=device,
        model=model,
        optimizer=optimizer,
        rng_gen=rng_gen,
        episode_indices=episode_indices,
        ep_lengths=ep_lengths,
        ep_returns=ep_returns,
        total_resets=total_resets,
        qpos_cur=qpos_cur,
        qvel_cur=qvel_cur,
        obs_cur=extract_humanoid_obs(qpos_cur, qvel_cur),
    )


def save_train_checkpoint(
    *,
    upd_idx: int,
    grads: dict[str, NDArray[np.float32]] | None,
    env_cfg: EnvConfig,
    backend: VectorSimBackend,
    state: InitializedTrainState,
    learner_runtime: LearnerRuntimeConfig | None,
    run_dir: pathlib.Path,
    out_dir: pathlib.Path,
    ckpt_rels: dict[str, str],
    ckpt_shas: dict[str, str],
) -> float:
    """Save a canonical checkpoint NPZ when upd_idx is scheduled; return elapsed I/O seconds."""
    if upd_idx not in env_cfg.checkpoint_updates:
        return 0.0
    t0 = time.monotonic()
    env_st = snapshot_env_state(
        backend=backend,
        episode_indices=state.episode_indices,
        ep_lengths=state.ep_lengths,
        ep_returns=state.ep_returns,
        total_resets=state.total_resets,
    )
    tag = f"u{upd_idx:02d}"
    c_path = run_dir / f"ckpt_{tag}.npz"
    extra = (
        checkpoint_metadata_arrays(update_idx=upd_idx, device_mode=learner_runtime.device_mode)
        if learner_runtime is not None
        else None
    )
    arrs = export_checkpoint_arrays(
        state.model, state.optimizer, state.rng_gen, env_st, grads, extra_arrays=extra
    )
    save_deterministic_npz(c_path, {k: v for k, v in arrs.items()})
    ckpt_rels[tag] = c_path.relative_to(out_dir).as_posix()
    ckpt_shas[tag] = sha256_file(c_path)
    return time.monotonic() - t0


def execute_observed_ppo_update(
    *,
    backend: VectorSimBackend,
    state: InitializedTrainState,
    buf: TrainRolloutBuffer,
    ppo_cfg: PpoConfig,
    local_u: int,
    upd_num: int,
    next_v_np: NDArray[np.float32],
    opt_steps_total: int,
    learner_runtime: LearnerRuntimeConfig | None,
    learner_observer: DiskLearnerStateObserver | None,
    policy_pre_rollout_sha: str,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[PpoUpdateStats, float]:
    """Run one PPO update with optional per-step/per-update disk observation; returns (stats, elapsed_s)."""
    policy_pre_ppo_sha = (
        compute_policy_params_sha256(state.model) if learner_observer is not None else ""
    )
    ppo_batch = RolloutBatch(
        obs=buf.all_obs[local_u],
        raw_actions=buf.all_raw_act[local_u],
        log_probs=buf.all_lp[local_u],
        rewards=buf.all_rew[local_u],
        terminated=buf.all_term[local_u],
        truncated=buf.all_trunc[local_u],
        values=buf.all_val[local_u],
        trunc_bootstrap_values=buf.all_trunc_boot[local_u],
        next_value=next_v_np,
    )
    t0 = time.monotonic()
    if learner_runtime is None and learner_observer is None:
        ppo_stats = run_ppo_update(
            model=state.model,
            optimizer=state.optimizer,
            batch=ppo_batch,
            cfg=ppo_cfg,
            shuffle_gen=state.rng_gen,
        )
    else:
        step_obs_cb = None
        if learner_observer is not None:
            env_snap = snapshot_env_state(
                backend=backend,
                episode_indices=state.episode_indices,
                ep_lengths=state.ep_lengths,
                ep_returns=state.ep_returns,
                total_resets=state.total_resets,
            )

            def _observe(obs_step: LearnerStepObservation) -> None:
                learner_observer.record_optimizer_step(
                    obs=obs_step,
                    model=state.model,
                    optimizer=state.optimizer,
                    rng_gen=state.rng_gen,
                    env_state=env_snap,
                )

            step_obs_cb = _observe
        ppo_stats = run_ppo_update(
            model=state.model,
            optimizer=state.optimizer,
            batch=ppo_batch,
            cfg=ppo_cfg,
            shuffle_gen=state.rng_gen,
            single_tensor_ops=(learner_runtime is not None),
            step_observer=step_obs_cb,
            on_advantages_ready=(
                learner_observer.record_update_advantages if learner_observer is not None else None
            ),
            update_idx=upd_num,
            step_counter_start=opt_steps_total,
            should_stop=should_stop,
        )
    elapsed_s = time.monotonic() - t0
    if learner_observer is not None:
        steps_in_update = ppo_cfg.ppo_epochs * (
            (buf.all_obs.shape[1] * backend.nworld) // ppo_cfg.minibatch_size
        )
        learner_observer.record_update_summary(
            update_num=upd_num,
            optimizer_step_start=opt_steps_total + 1,
            optimizer_step_end=opt_steps_total + steps_in_update,
            next_values=next_v_np,
            rollout_obs=buf.all_obs[local_u],
            rollout_ctrl=buf.all_ctrl[local_u],
            rollout_raw_actions=buf.all_raw_act[local_u],
            policy_pre_rollout_sha256=policy_pre_rollout_sha,
            policy_pre_ppo_sha256=policy_pre_ppo_sha,
            policy_post_ppo_sha256=compute_policy_params_sha256(state.model),
        )
    return ppo_stats, elapsed_s


def finalize_train_execution(
    *,
    backend: VectorSimBackend,
    state: InitializedTrainState,
    buf: TrainRolloutBuffer,
    summaries: list[UpdateMetricSummary],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    resolved_xml: pathlib.Path,
    seed: int,
    start_update: int,
    n_run_upds: int,
    run_dir: pathlib.Path,
    prefix_dir: pathlib.Path,
    out_dir: pathlib.Path,
    ckpt_rels: dict[str, str],
    ckpt_shas: dict[str, str],
    t_loop0: float,
    init_reset_ckpt0_s: float,
    sim_step_s: float,
    sim_reset_s: float,
    policy_infer_s: float,
    ppo_update_s: float,
    io_s: float,
    warp_error_union: int,
    all_finite: bool,
    learner_observer: DiskLearnerStateObserver | None,
) -> TrainExecutionResult:
    """Persist rollouts/metrics NPZs, run the physical witness, and assemble TrainExecutionResult."""
    rollout_map = buf.build_rollout_map()
    metrics_map = build_metrics_map(summaries)
    t_io0 = time.monotonic()
    rollouts_path = run_dir / "rollouts.npz"
    save_deterministic_npz(rollouts_path, rollout_map)
    metrics_path = run_dir / "metrics.npz"
    save_deterministic_npz(metrics_path, metrics_map)
    for pref in prefix_dir.glob("update_*.npz"):
        pref.unlink()
    if prefix_dir.is_dir() and not any(prefix_dir.iterdir()):
        prefix_dir.rmdir()
    io_total_s = io_s + (time.monotonic() - t_io0)

    loop_total_s = time.monotonic() - t_loop0
    disjoint_sum = (
        init_reset_ckpt0_s + sim_step_s + sim_reset_s + policy_infer_s + ppo_update_s + io_total_s
    )
    loop_overhead_s = max(0.0, loop_total_s - disjoint_sum)

    phys = verify_train_rollouts_physical_witness(
        arrays=rollout_map,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        ppo_cfg=ppo_cfg,
        nworld=backend.nworld,
        num_updates=n_run_upds,
        xml_path=resolved_xml,
        seed=seed,
        qpos0=backend.qpos0,
        expected_total_resets=state.total_resets if start_update == 0 else None,
        expected_final_episode_indices=tuple(int(x) for x in state.episode_indices.tolist()),
        expected_update_summaries=summaries if start_update == 0 else None,
        metrics_npz=metrics_map if start_update == 0 else None,
        check_initial_reset_match=(start_update == 0),
    )
    t_steps = env_cfg.rollout_steps_per_update
    fskip = env_cfg.frame_skip
    world_transitions = n_run_upds * t_steps * backend.nworld
    timing = TimingDecomposition(
        compile_and_capture_wall_s=backend.compile_and_capture_wall_s,
        initial_reset_and_ckpt0_wall_s=init_reset_ckpt0_s,
        sim_step_wall_s=sim_step_s,
        sim_reset_wall_s=sim_reset_s,
        policy_infer_wall_s=policy_infer_s,
        ppo_update_wall_s=ppo_update_s,
        io_checkpoint_and_rollout_wall_s=io_total_s,
        loop_overhead_wall_s=loop_overhead_s,
        loop_total_wall_s=loop_total_s,
        end_to_end_train_wall_s=backend.compile_and_capture_wall_s + loop_total_s,
        world_transitions_total=world_transitions,
        vector_physics_steps_total=n_run_upds * t_steps * fskip,
        world_physics_substeps_total=world_transitions * fskip,
        world_transitions_per_sec_loop=float(world_transitions / max(loop_total_s, 1e-9)),
    )
    param_devices = tuple(str(p.device) for p in state.model.parameters())
    opt_step_devices: list[str] = []
    for p in state.model.parameters():
        st = state.optimizer.state.get(p)
        if st and "step" in st:
            st_val = st["step"]
            opt_step_devices.append(
                str(st_val.device) if isinstance(st_val, torch.Tensor) else "cpu"
            )
    return TrainExecutionResult(
        rollouts_npz_rel=rollouts_path.relative_to(out_dir).as_posix(),
        rollouts_npz_sha256=sha256_file(rollouts_path),
        metrics_npz_rel=metrics_path.relative_to(out_dir).as_posix(),
        metrics_npz_sha256=sha256_file(metrics_path),
        checkpoint_rels=ckpt_rels,
        checkpoint_sha256s=ckpt_shas,
        mj_overflow_union=phys.mj_overflow_union,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        physical_witness=phys,
        total_resets=state.total_resets,
        final_episode_indices=tuple(int(x) for x in state.episode_indices.tolist()),
        timing=timing,
        update_summaries=tuple(summaries),
        learner_observation=learner_observer.summary() if learner_observer is not None else None,
        parameter_devices=param_devices,
        optimizer_step_devices=tuple(opt_step_devices),
    )
