"""Pure deterministic environment observation, reward, termination, and reset math."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.schema import RewardConfig


def extract_humanoid_obs(
    qpos: NDArray[np.float32],
    qvel: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Extract stateless 53-D float32 observation [qpos[:, 2:], clip(qvel, -10, 10) * 0.1]."""
    if qpos.ndim != 2 or qpos.shape[1] != 28:
        raise ValueError(f"Expected qpos shape (N, 28), got {qpos.shape}")
    if qvel.ndim != 2 or qvel.shape[1] != 27 or qvel.shape[0] != qpos.shape[0]:
        raise ValueError(f"Expected qvel shape ({qpos.shape[0]}, 27), got {qvel.shape}")
    qpos_part = qpos[:, 2:].astype(np.float32, copy=False)
    qvel_part = (np.clip(qvel.astype(np.float32, copy=False), -10.0, 10.0) * np.float32(0.1)).astype(
        np.float32, copy=False
    )
    out = np.concatenate((qpos_part, qvel_part), axis=1).astype(np.float32, copy=False)
    return np.ascontiguousarray(out, dtype=np.float32)


def torso_upright_cosine(quat_wxyz: NDArray[np.float32]) -> NDArray[np.float32]:
    """Compute world-z alignment R[2, 2] = 1 - 2*(x^2 + y^2) from MuJoCo [w, x, y, z] quat."""
    if quat_wxyz.ndim != 2 or quat_wxyz.shape[1] != 4:
        raise ValueError(f"Expected quat shape (N, 4), got {quat_wxyz.shape}")
    qx = quat_wxyz[:, 1].astype(np.float32, copy=False)
    qy = quat_wxyz[:, 2].astype(np.float32, copy=False)
    return (np.float32(1.0) - np.float32(2.0) * (qx * qx + qy * qy)).astype(np.float32, copy=False)


def compute_humanoid_reward_and_done(
    qpos_next: NDArray[np.float32],
    qvel_next: NDArray[np.float32],
    ctrl: NDArray[np.float32],
    ep_len_after_step: NDArray[np.int32],
    max_episode_steps: int,
    cfg: RewardConfig,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_]]:
    """Compute float32 reward, terminated mask, and truncated mask deterministically."""
    z = qpos_next[:, 2].astype(np.float32, copy=False)
    upright = torso_upright_cosine(qpos_next[:, 3:7])

    finite_qpos = np.all(np.isfinite(qpos_next), axis=1)
    finite_qvel = np.all(np.isfinite(qvel_next), axis=1)
    finite_mask = finite_qpos & finite_qvel

    terminated = (
        (z < np.float32(cfg.terminate_z_low_m))
        | (z > np.float32(cfg.terminate_z_high_m))
        | (~finite_mask)
    )
    truncated = (~terminated) & (ep_len_after_step >= max_episode_steps)

    alive = (~terminated).astype(np.float32)
    z_norm = np.clip(
        (z - np.float32(cfg.height_low_m)) / np.float32(cfg.height_span_m),
        np.float32(0.0),
        np.float32(1.0),
    )
    up_clipped = np.clip(upright, np.float32(0.0), np.float32(1.0))
    ctrl_sq = np.sum(ctrl.astype(np.float32, copy=False) ** 2, axis=1, dtype=np.float32)
    joint_qvel_sq = np.sum(
        qvel_next[:, 6:].astype(np.float32, copy=False) ** 2, axis=1, dtype=np.float32
    )

    reward = (
        np.float32(cfg.alive_bonus) * alive
        + np.float32(cfg.height_weight) * z_norm
        + np.float32(cfg.upright_weight) * up_clipped
        - np.float32(cfg.ctrl_cost_weight) * ctrl_sq
        - np.float32(cfg.qvel_cost_weight) * joint_qvel_sq
    ).astype(np.float32)
    reward = np.where(finite_mask, reward, np.float32(0.0)).astype(np.float32)
    return (
        np.ascontiguousarray(reward, dtype=np.float32),
        np.ascontiguousarray(terminated, dtype=np.bool_),
        np.ascontiguousarray(truncated, dtype=np.bool_),
    )


def generate_reset_state(
    qpos0: NDArray[np.float64],
    nv: int,
    seed: int,
    world_id: int,
    episode_idx: int,
    noise_scale: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Counter-based deterministic PCG64([seed, world_id, episode_idx]) initial state."""
    if qpos0.ndim != 1 or qpos0.shape[0] != 28:
        raise ValueError(f"Expected qpos0 shape (28,), got {qpos0.shape}")
    if nv != 27:
        raise ValueError(f"Expected nv == 27, got {nv}")
    if seed < 0 or world_id < 0 or episode_idx < 0:
        raise ValueError(f"Negative counter in reset state: {(seed, world_id, episode_idx)}")
    if noise_scale < 0.0:
        raise ValueError(f"Negative noise_scale: {noise_scale}")

    rng = np.random.Generator(np.random.PCG64([seed, world_id, episode_idx]))
    qp = qpos0.astype(np.float64, copy=True)
    if noise_scale > 0.0:
        qp += rng.uniform(-noise_scale, noise_scale, size=qpos0.shape[0])
    quat = qp[3:7]
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError(f"Invalid quaternion norm during reset: {norm}")
    qp[3:7] = quat / norm
    qv = (
        rng.uniform(-noise_scale, noise_scale, size=nv)
        if noise_scale > 0.0
        else np.zeros(nv, dtype=np.float64)
    )
    return (
        np.ascontiguousarray(qp.astype(np.float32), dtype=np.float32),
        np.ascontiguousarray(qv.astype(np.float32), dtype=np.float32),
    )


def generate_batch_reset_states(
    qpos0: NDArray[np.float64],
    nv: int,
    seed: int,
    episode_indices: NDArray[np.int64],
    noise_scale: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Generate initial (qpos, qvel) batch for all worlds from per-world episode counters."""
    nworld = int(episode_indices.shape[0])
    qpos_out = np.zeros((nworld, qpos0.shape[0]), dtype=np.float32)
    qvel_out = np.zeros((nworld, nv), dtype=np.float32)
    for w in range(nworld):
        qp, qv = generate_reset_state(
            qpos0=qpos0,
            nv=nv,
            seed=seed,
            world_id=w,
            episode_idx=int(episode_indices[w]),
            noise_scale=noise_scale,
        )
        qpos_out[w] = qp
        qvel_out[w] = qv
    return qpos_out, qvel_out
