"""Deterministic single-threaded CPU PyTorch PPO-Clip + GAE learner (ZERO GPU)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn

from navprobe_stage5.schema import PpoConfig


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
        h = torch.tanh(nn.functional.linear(obs, self.actor_l0.weight, self.actor_l0.bias))
        h = torch.tanh(nn.functional.linear(h, self.actor_l1.weight, self.actor_l1.bias))
        return nn.functional.linear(h, self.actor_head.weight, self.actor_head.bias)

    def critic_value(self, obs: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(nn.functional.linear(obs, self.critic_l0.weight, self.critic_l0.bias))
        h = torch.tanh(nn.functional.linear(h, self.critic_l1.weight, self.critic_l1.bias))
        return nn.functional.linear(h, self.critic_head.weight, self.critic_head.bias).squeeze(-1)

    def sample_action(
        self, obs: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        eps = torch.randn(mean.shape, generator=gen, dtype=torch.float32)
        raw_action = mean + std * eps
        log_prob = _gaussian_log_prob(raw_action, mean, self.log_std)
        value = self.critic_value(obs)
        return raw_action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, raw_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs)
        log_prob = _gaussian_log_prob(raw_action, mean, self.log_std)
        half_log_2pi = 0.5 * (1.0 + math.log(2.0 * math.pi))
        entropy = (half_log_2pi + self.log_std).sum()
        value = self.critic_value(obs)
        return log_prob, entropy, value


def _gaussian_log_prob(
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
    dones: NDArray[np.float32]  # (T, N) 1.0 when terminated or truncated
    values: NDArray[np.float32]  # (T, N)
    next_value: NDArray[np.float32]  # (N,)


@dataclass(frozen=True)
class PpoUpdateStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    grad_norm_mean: float
    last_grads: dict[str, NDArray[np.float32]]


def compute_gae(
    rewards: NDArray[np.float32],
    values: NDArray[np.float32],
    dones: NDArray[np.float32],
    next_value: NDArray[np.float32],
    gamma: float,
    gae_lambda: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute float32 Generalized Advantage Estimation and returns."""
    t_steps, nworld = rewards.shape
    advantages = np.zeros((t_steps, nworld), dtype=np.float32)
    last_gae = np.zeros(nworld, dtype=np.float32)
    g = np.float32(gamma)
    lam = np.float32(gae_lambda)
    one = np.float32(1.0)
    for t in range(t_steps - 1, -1, -1):
        nonterm = one - dones[t]
        next_v = next_value if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + g * next_v * nonterm - values[t]
        last_gae = delta + g * lam * nonterm * last_gae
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
) -> PpoUpdateStats:
    """Execute deterministic PPO-Clip update epochs over a flattened rollout batch."""
    adv_np, ret_np = compute_gae(
        rewards=batch.rewards,
        values=batch.values,
        dones=batch.dones,
        next_value=batch.next_value,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )
    b_obs = torch.from_numpy(np.ascontiguousarray(batch.obs.reshape(-1, cfg.obs_dim)))
    b_act = torch.from_numpy(np.ascontiguousarray(batch.raw_actions.reshape(-1, cfg.act_dim)))
    b_lp = torch.from_numpy(np.ascontiguousarray(batch.log_probs.reshape(-1)))
    b_adv = torch.from_numpy(np.ascontiguousarray(adv_np.reshape(-1)))
    b_ret = torch.from_numpy(np.ascontiguousarray(ret_np.reshape(-1)))
    if cfg.normalize_advantages:
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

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

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(total_samples, generator=shuffle_gen)
        for start in range(0, total_samples, cfg.minibatch_size):
            idx = perm[start : start + cfg.minibatch_size]
            mb_obs = b_obs[idx]
            mb_act = b_act[idx]
            mb_old_lp = b_lp[idx]
            mb_adv = b_adv[idx]
            mb_ret = b_ret[idx]

            new_lp, entropy, new_val = model.evaluate_actions(mb_obs, mb_act)
            log_ratio = new_lp - mb_old_lp
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * clipped_ratio).mean()
            v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

            optimizer.zero_grad(set_to_none=False)
            torch.autograd.backward(loss)
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm))
            last_grads = {
                name: np.ascontiguousarray(
                    param.grad.detach().cpu().numpy(), dtype=np.float32
                )
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().detach().item())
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


CheckpointArray = NDArray[np.float32] | NDArray[np.int64] | NDArray[np.uint8]


def export_checkpoint_arrays(
    model: ActorCriticMlp,
    optimizer: torch.optim.Adam,
    rng_gen: torch.Generator,
    episode_indices: NDArray[np.int64],
    last_grads: dict[str, NDArray[np.float32]] | None = None,
) -> dict[str, CheckpointArray]:
    """Export canonical contiguous raw arrays for params, Adam state, RNG, env counters, and grads."""
    out: dict[str, CheckpointArray] = {}
    named_params = list(model.named_parameters())
    for name, param in named_params:
        out[f"param.{name}"] = np.ascontiguousarray(
            param.detach().cpu().numpy(), dtype=np.float32
        )
        state = optimizer.state.get(param)
        if state:
            step_val = state["step"]
            step_int = int(step_val.item()) if isinstance(step_val, torch.Tensor) else int(step_val)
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
    out["env.episode_indices"] = np.ascontiguousarray(episode_indices, dtype=np.int64)
    if last_grads:
        for name, arr in sorted(last_grads.items()):
            out[f"grad.{name}"] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def load_policy_weights_from_npz(
    model: ActorCriticMlp,
    npz_path: str,
) -> None:
    """Load exact float32 parameter arrays from a canonical checkpoint NPZ into model."""
    with np.load(npz_path, allow_pickle=False) as zf:
        with torch.no_grad():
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
