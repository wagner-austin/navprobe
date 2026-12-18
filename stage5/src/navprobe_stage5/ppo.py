"""Deterministic single-threaded CPU PyTorch PPO-Clip + GAE learner (separate terminated/truncated bootstrap)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from navprobe_stage5.schema import PpoConfig

CheckpointArray = (
    NDArray[np.float32] | NDArray[np.float64] | NDArray[np.int32] | NDArray[np.int64] | NDArray[np.uint8]
)


def configure_deterministic_cpu_torch(cfg: PpoConfig) -> None:
    """Enforce single-threaded deterministic CPU PyTorch execution with fail-closed checks."""
    os.environ["OMP_NUM_THREADS"] = str(cfg.torch_num_threads)
    os.environ["MKL_NUM_THREADS"] = str(cfg.torch_num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.torch_num_threads)
    torch.set_num_threads(cfg.torch_num_threads)
    if torch.get_num_interop_threads() != cfg.torch_num_interop_threads:
        torch.set_num_interop_threads(cfg.torch_num_interop_threads)
    torch.use_deterministic_algorithms(cfg.torch_deterministic_algorithms, warn_only=False)
    if torch.cuda.is_available():
        raise RuntimeError(
            "Stage 5 PPO learner requires CPU-only PyTorch (torch.cuda.is_available() must be False)"
        )
    if torch.get_num_threads() != cfg.torch_num_threads:
        raise RuntimeError(
            f"Expected torch num_threads={cfg.torch_num_threads}, got {torch.get_num_threads()}"
        )
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("torch.are_deterministic_algorithms_enabled() returned False")


class ActorCriticMlp(nn.Module):
    """Separate actor/critic tanh MLPs with state-independent Gaussian log_std."""

    def __init__(self, cfg: PpoConfig, init_gen: torch.Generator) -> None:
        super().__init__()
        self.obs_dim = cfg.obs_dim
        self.act_dim = cfg.act_dim
        self.actor_l0 = nn.Linear(cfg.obs_dim, cfg.hidden_dim)
        self.actor_l1 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.actor_head = nn.Linear(cfg.hidden_dim, cfg.act_dim)
        self.critic_l0 = nn.Linear(cfg.obs_dim, cfg.hidden_dim)
        self.critic_l1 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.critic_head = nn.Linear(cfg.hidden_dim, 1)
        self.log_std = nn.Parameter(
            torch.full((cfg.act_dim,), cfg.init_log_std, dtype=torch.float32)
        )
        sqrt2 = math.sqrt(2.0)
        for lin, gain in (
            (self.actor_l0, sqrt2),
            (self.actor_l1, sqrt2),
            (self.actor_head, 0.01),
            (self.critic_l0, sqrt2),
            (self.critic_l1, sqrt2),
            (self.critic_head, 1.0),
        ):
            nn.init.orthogonal_(lin.weight, gain=gain, generator=init_gen)
            nn.init.zeros_(lin.bias)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.device != self.log_std.device:
            raise RuntimeError(
                f"actor_mean obs on {obs.device} != model device {self.log_std.device}"
            )
        h = torch.tanh(nn.functional.linear(obs, self.actor_l0.weight, self.actor_l0.bias))
        h = torch.tanh(nn.functional.linear(h, self.actor_l1.weight, self.actor_l1.bias))
        return nn.functional.linear(h, self.actor_head.weight, self.actor_head.bias)

    def critic_value(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.device != self.log_std.device:
            raise RuntimeError(
                f"critic_value obs on {obs.device} != model device {self.log_std.device}"
            )
        h = torch.tanh(nn.functional.linear(obs, self.critic_l0.weight, self.critic_l0.bias))
        h = torch.tanh(nn.functional.linear(h, self.critic_l1.weight, self.critic_l1.bias))
        return nn.functional.linear(h, self.critic_head.weight, self.critic_head.bias).squeeze(-1)

    def sample_action(
        self, obs: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        eps = torch.randn(mean.shape, generator=gen, dtype=torch.float32, device=mean.device)
        raw_action = mean + std * eps
        log_prob = gaussian_log_prob(raw_action, mean, self.log_std)
        value = self.critic_value(obs)
        return raw_action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, raw_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if raw_action.device != self.log_std.device:
            raise RuntimeError(
                f"evaluate_actions raw_action on {raw_action.device} != model device {self.log_std.device}"
            )
        mean = self.actor_mean(obs)
        log_prob = gaussian_log_prob(raw_action, mean, self.log_std)
        half_log_2pi = 0.5 * (1.0 + math.log(2.0 * math.pi))
        entropy = (half_log_2pi + self.log_std).sum()
        value = self.critic_value(obs)
        return log_prob, entropy, value


def gaussian_log_prob(
    raw_action: torch.Tensor,
    mean: torch.Tensor,
    log_std: torch.Tensor,
) -> torch.Tensor:
    inv_std = torch.exp(-log_std)
    z = (raw_action - mean) * inv_std
    log_2pi = math.log(2.0 * math.pi)
    per_dim = -0.5 * (z * z + 2.0 * log_std + log_2pi)
    return per_dim.sum(dim=-1)


@dataclass(frozen=True)
class RolloutBatch:
    obs: NDArray[np.float32]  # (T, N, obs_dim)
    raw_actions: NDArray[np.float32]  # (T, N, act_dim)
    log_probs: NDArray[np.float32]  # (T, N)
    rewards: NDArray[np.float32]  # (T, N)
    terminated: NDArray[np.bool_]  # (T, N) true environment termination (no bootstrap)
    truncated: NDArray[np.bool_]  # (T, N) external time-limit truncation (bootstrap from final obs)
    values: NDArray[np.float32]  # (T, N)
    trunc_bootstrap_values: NDArray[np.float32]  # (T, N) critic value of pre-reset final_obs
    next_value: NDArray[np.float32]  # (N,) critic value of post-rollout obs at t = T


@dataclass(frozen=True)
class LearnerStepObservation:
    """Per-minibatch detached tensors delivered to an observer immediately after optimizer.step()."""

    update_idx: int
    epoch_idx: int
    minibatch_idx: int
    global_step: int
    total_loss: torch.Tensor
    pg_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy: torch.Tensor
    minibatch_indices: torch.Tensor
    new_log_probs: torch.Tensor
    new_values: torch.Tensor
    grad_norm: float


@dataclass(frozen=True)
class PpoUpdateStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    grad_norm_mean: float
    last_grads: dict[str, NDArray[np.float32]]


@dataclass(frozen=True)
class ResumableCheckpointEnvState:
    episode_indices: NDArray[np.int64]
    episode_lengths: NDArray[np.int32]
    episode_returns: NDArray[np.float64]
    total_resets: int
    sim_qpos: NDArray[np.float32]
    sim_qvel: NDArray[np.float32]
    sim_qacc_warmstart: NDArray[np.float32]
    sim_time: NDArray[np.float32]


def compute_gae(
    *,
    rewards: NDArray[np.float32],
    values: NDArray[np.float32],
    terminated: NDArray[np.bool_],
    truncated: NDArray[np.bool_],
    trunc_bootstrap_values: NDArray[np.float32],
    next_value: NDArray[np.float32],
    gamma: float,
    gae_lambda: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute float32 GAE with separate terminated (0 bootstrap) vs truncated (final-obs bootstrap) masks."""
    if bool(np.any(terminated & truncated)):
        raise ValueError("terminated and truncated masks must be mutually exclusive")
    t_steps, nworld = rewards.shape
    advantages = np.zeros((t_steps, nworld), dtype=np.float32)
    last_gae = np.zeros(nworld, dtype=np.float32)
    g = np.float32(gamma)
    lam = np.float32(gae_lambda)
    zero = np.float32(0.0)
    one = np.float32(1.0)

    for t in range(t_steps - 1, -1, -1):
        term_t = terminated[t]
        trunc_t = truncated[t]
        done_t = term_t | trunc_t
        non_done = np.where(done_t, zero, one).astype(np.float32)
        next_v_cont = next_value if t == t_steps - 1 else values[t + 1]
        # True terminal -> 0.0; external time-limit truncation -> pre-reset V(final_obs); else V(s_{t+1})
        next_v_eff = np.where(
            term_t,
            zero,
            np.where(trunc_t, trunc_bootstrap_values[t], next_v_cont),
        ).astype(np.float32)
        delta = (rewards[t] + g * next_v_eff - values[t]).astype(np.float32)
        last_gae = (delta + g * lam * non_done * last_gae).astype(np.float32)
        advantages[t] = last_gae
    returns = (advantages + values).astype(np.float32)
    return (
        np.ascontiguousarray(advantages, dtype=np.float32),
        np.ascontiguousarray(returns, dtype=np.float32),
    )


def run_ppo_update(
    model: ActorCriticMlp,
    optimizer: torch.optim.Adam,
    batch: RolloutBatch,
    cfg: PpoConfig,
    shuffle_gen: torch.Generator,
    *,
    single_tensor_ops: bool = False,
    step_observer: Callable[[LearnerStepObservation], None] | None = None,
    on_advantages_ready: Callable[
        [NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]], None
    ]
    | None = None,
    update_idx: int = 0,
    step_counter_start: int = 0,
    should_stop: Callable[[], bool] | None = None,
) -> PpoUpdateStats:
    """Execute deterministic PPO-Clip update epochs over a flattened rollout batch."""
    adv_np, ret_np = compute_gae(
        rewards=batch.rewards,
        values=batch.values,
        terminated=batch.terminated,
        truncated=batch.truncated,
        trunc_bootstrap_values=batch.trunc_bootstrap_values,
        next_value=batch.next_value,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )
    device = next(model.parameters()).device
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("Model parameters are split across multiple devices")
    b_obs = torch.from_numpy(np.ascontiguousarray(batch.obs.reshape(-1, cfg.obs_dim))).to(device)
    b_act = torch.from_numpy(np.ascontiguousarray(batch.raw_actions.reshape(-1, cfg.act_dim))).to(
        device
    )
    b_lp = torch.from_numpy(np.ascontiguousarray(batch.log_probs.reshape(-1))).to(device)
    b_adv = torch.from_numpy(np.ascontiguousarray(adv_np.reshape(-1))).to(device)
    b_ret = torch.from_numpy(np.ascontiguousarray(ret_np.reshape(-1))).to(device)
    if cfg.normalize_advantages:
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
    if on_advantages_ready is not None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        eff_adv_np = np.ascontiguousarray(
            b_adv.detach().cpu().numpy().reshape(adv_np.shape), dtype=np.float32
        )
        on_advantages_ready(adv_np, ret_np, eff_adv_np)

    total_samples = int(b_obs.shape[0])
    if total_samples % cfg.minibatch_size != 0:
        raise ValueError(
            f"Rollout samples {total_samples} not divisible by minibatch_size {cfg.minibatch_size}"
        )

    pg_losses: list[float] = []
    v_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    clipfracs: list[float] = []
    grad_norms: list[float] = []
    last_grads: dict[str, NDArray[np.float32]] = {}
    global_step = step_counter_start

    for epoch_idx in range(cfg.ppo_epochs):
        perm = torch.randperm(total_samples, generator=shuffle_gen, device=device)
        for mb_idx, start in enumerate(range(0, total_samples, cfg.minibatch_size)):
            if should_stop is not None and should_stop():
                raise RuntimeError(
                    f"sigterm_received_before_ppo_step_u{update_idx}_step_{global_step + 1}"
                )
            idx = perm[start : start + cfg.minibatch_size]
            mb_obs = b_obs[idx]
            mb_act = b_act[idx]
            mb_old_lp = b_lp[idx]
            mb_adv = b_adv[idx]
            mb_ret = b_ret[idx]
            if any(t.device != device for t in (idx, mb_obs, mb_act, mb_old_lp, mb_adv, mb_ret)):
                raise RuntimeError(f"Minibatch tensor left selected device {device}")

            new_lp, entropy, new_val = model.evaluate_actions(mb_obs, mb_act)
            log_ratio = new_lp - mb_old_lp
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * clipped_ratio).mean()
            v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

            optimizer.zero_grad(set_to_none=False)
            torch.autograd.backward(loss)
            if single_tensor_ops:
                grad_norm = float(
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, foreach=False)
                )
            else:
                grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm))
            last_grads = {
                name: np.ascontiguousarray(param.grad.detach().cpu().numpy(), dtype=np.float32)
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            optimizer.step()
            global_step += 1
            if step_observer is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                step_observer(
                    LearnerStepObservation(
                        update_idx=update_idx,
                        epoch_idx=epoch_idx,
                        minibatch_idx=mb_idx,
                        global_step=global_step,
                        total_loss=loss.detach(),
                        pg_loss=pg_loss.detach(),
                        value_loss=v_loss.detach(),
                        entropy=entropy.detach(),
                        minibatch_indices=idx.detach(),
                        new_log_probs=new_lp.detach(),
                        new_values=new_val.detach(),
                        grad_norm=grad_norm,
                    )
                )

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
                clip_frac = float(
                    ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().detach().item()
                )
            pg_losses.append(float(pg_loss.detach().item()))
            v_losses.append(float(v_loss.detach().item()))
            entropies.append(float(entropy.detach().item()))
            kls.append(approx_kl)
            clipfracs.append(clip_frac)
            grad_norms.append(grad_norm)

    return PpoUpdateStats(
        policy_loss=float(np.mean(pg_losses)),
        value_loss=float(np.mean(v_losses)),
        entropy=float(np.mean(entropies)),
        approx_kl=float(np.mean(kls)),
        clip_fraction=float(np.mean(clipfracs)),
        grad_norm_mean=float(np.mean(grad_norms)),
        last_grads=last_grads,
    )


def export_checkpoint_arrays(
    model: ActorCriticMlp,
    optimizer: torch.optim.Adam,
    rng_gen: torch.Generator,
    env_state: ResumableCheckpointEnvState,
    last_grads: dict[str, NDArray[np.float32]] | None = None,
    extra_arrays: Mapping[str, CheckpointArray] | None = None,
) -> dict[str, CheckpointArray]:
    """Export canonical resumable raw arrays: params, Adam state, RNG, RL counters, native sim state, grads."""
    out: dict[str, CheckpointArray] = {}
    for name, param in model.named_parameters():
        out[f"param.{name}"] = np.ascontiguousarray(
            param.detach().cpu().numpy(), dtype=np.float32
        )
        state = optimizer.state.get(param)
        if state:
            step_val = state["step"]
            step_int = (
                int(step_val.item()) if isinstance(step_val, torch.Tensor) else int(step_val)
            )
            out[f"opt.{name}.step"] = np.asarray([step_int], dtype=np.int64)
            out[f"opt.{name}.exp_avg"] = np.ascontiguousarray(
                state["exp_avg"].detach().cpu().numpy(), dtype=np.float32
            )
            out[f"opt.{name}.exp_avg_sq"] = np.ascontiguousarray(
                state["exp_avg_sq"].detach().cpu().numpy(), dtype=np.float32
            )
    out["rng.torch_generator_state"] = np.ascontiguousarray(
        rng_gen.get_state().cpu().numpy(), dtype=np.uint8
    )
    out["env.episode_indices"] = np.ascontiguousarray(env_state.episode_indices, dtype=np.int64)
    out["env.episode_lengths"] = np.ascontiguousarray(env_state.episode_lengths, dtype=np.int32)
    out["env.episode_returns"] = np.ascontiguousarray(env_state.episode_returns, dtype=np.float64)
    out["env.total_resets"] = np.asarray([env_state.total_resets], dtype=np.int64)
    out["sim.qpos"] = np.ascontiguousarray(env_state.sim_qpos, dtype=np.float32)
    out["sim.qvel"] = np.ascontiguousarray(env_state.sim_qvel, dtype=np.float32)
    out["sim.qacc_warmstart"] = np.ascontiguousarray(
        env_state.sim_qacc_warmstart, dtype=np.float32
    )
    out["sim.time"] = np.ascontiguousarray(env_state.sim_time, dtype=np.float32)
    if last_grads:
        for name, arr in sorted(last_grads.items()):
            out[f"grad.{name}"] = np.ascontiguousarray(arr, dtype=np.float32)
    if extra_arrays:
        for k, v in sorted(extra_arrays.items()):
            if k in out:
                raise ValueError(f"Duplicate checkpoint key in extra_arrays: {k!r}")
            out[k] = v
    return out


def load_policy_weights_from_npz(
    model: ActorCriticMlp,
    npz_path: str,
) -> None:
    """Load exact float32 parameter arrays from a canonical checkpoint NPZ into model."""
    with np.load(npz_path, allow_pickle=False) as zf, torch.no_grad():
        for name, param in model.named_parameters():
            key = f"param.{name}"
            if key not in zf.files:
                raise KeyError(f"Missing parameter {key} in checkpoint {npz_path}")
            arr = np.ascontiguousarray(zf[key], dtype=np.float32)
            if tuple(arr.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for {key}: got {arr.shape}, expected {tuple(param.shape)}"
                )
            param.copy_(torch.from_numpy(arr))


def restore_training_checkpoint_from_npz(
    *,
    model: ActorCriticMlp,
    optimizer: torch.optim.Adam,
    rng_gen: torch.Generator,
    npz_path: str,
) -> ResumableCheckpointEnvState:
    """Restore model weights, Adam state, CPU RNG state, RL counters, and native simulator integration state."""
    load_policy_weights_from_npz(model, npz_path)
    with np.load(npz_path, allow_pickle=False) as zf:
        optimizer.state.clear()
        for name, param in model.named_parameters():
            step_k = f"opt.{name}.step"
            if step_k in zf.files:
                step_int = int(np.asarray(zf[step_k], dtype=np.int64).reshape(-1)[0])
                exp_avg = torch.from_numpy(
                    np.ascontiguousarray(zf[f"opt.{name}.exp_avg"], dtype=np.float32).copy()
                )
                exp_avg_sq = torch.from_numpy(
                    np.ascontiguousarray(zf[f"opt.{name}.exp_avg_sq"], dtype=np.float32).copy()
                )
                optimizer.state[param] = {
                    "step": torch.tensor(float(step_int), dtype=torch.float32),
                    "exp_avg": exp_avg,
                    "exp_avg_sq": exp_avg_sq,
                }
        rng_bytes = np.ascontiguousarray(zf["rng.torch_generator_state"], dtype=np.uint8).copy()
        rng_gen.set_state(torch.from_numpy(rng_bytes))
        return ResumableCheckpointEnvState(
            episode_indices=np.ascontiguousarray(zf["env.episode_indices"], dtype=np.int64).copy(),
            episode_lengths=np.ascontiguousarray(zf["env.episode_lengths"], dtype=np.int32).copy(),
            episode_returns=np.ascontiguousarray(
                zf["env.episode_returns"], dtype=np.float64
            ).copy(),
            total_resets=int(np.asarray(zf["env.total_resets"], dtype=np.int64).reshape(-1)[0]),
            sim_qpos=np.ascontiguousarray(zf["sim.qpos"], dtype=np.float32).copy(),
            sim_qvel=np.ascontiguousarray(zf["sim.qvel"], dtype=np.float32).copy(),
            sim_qacc_warmstart=np.ascontiguousarray(
                zf["sim.qacc_warmstart"], dtype=np.float32
            ).copy(),
            sim_time=np.ascontiguousarray(zf["sim.time"], dtype=np.float32).copy(),
        )
