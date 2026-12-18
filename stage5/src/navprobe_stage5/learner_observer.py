"""Per-step and per-update raw learner state retention with fail-before-raise persistence."""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from navprobe_stage5.cuda_extension_schema import LearnerDeviceMode
from navprobe_stage5.io_utils import NpzArray, save_deterministic_npz, sha256_file
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    LearnerStepObservation,
    ResumableCheckpointEnvState,
    export_checkpoint_arrays,
)
from navprobe_stage5.runtime_pins import collect_loaded_runtime_library_hashes


@dataclass(frozen=True)
class LearnerObservationSummary:
    """Hashes and relative paths of every raw learner state retained by DiskLearnerStateObserver."""

    initial_npz_rel: str
    initial_npz_sha256: str
    loaded_library_sha256_pre: dict[str, str]
    update_rels: dict[str, str]
    update_sha256s: dict[str, str]
    optimizer_step_rels: tuple[str, ...]
    optimizer_step_sha256s: dict[str, str]


def _utf8_arr(text: str) -> NDArray[np.uint8]:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()


def _array_sha256(arr: NDArray[np.generic]) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c.dtype.str}:{c.shape}\n".encode())
    h.update(c.tobytes())
    return h.hexdigest()


class DiskLearnerStateObserver:
    """Retains initial, per-update, and per-minibatch raw learner states; persists failing state before raising."""

    def __init__(
        self,
        *,
        out_dir: pathlib.Path,
        run_dir: pathlib.Path,
        device_mode: LearnerDeviceMode,
        expected_device: torch.device,
    ) -> None:
        self._out_dir = out_dir
        self._state_dir = run_dir / "learner_states"
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._device_mode = device_mode
        self._expected_device = expected_device
        self._initial_rel: str = ""
        self._initial_sha: str = ""
        self._loaded_libs_pre: dict[str, str] = {}
        self._update_rels: dict[str, str] = {}
        self._update_shas: dict[str, str] = {}
        self._step_rels: list[str] = []
        self._step_shas: dict[str, str] = {}
        self._last_step_seen: int = 0
        self._pending_raw_adv: NDArray[np.float32] | None = None
        self._pending_raw_ret: NDArray[np.float32] | None = None
        self._pending_eff_adv: NDArray[np.float32] | None = None

    def record_initial(
        self,
        *,
        model: ActorCriticMlp,
        optimizer: torch.optim.Adam,
        rng_gen: torch.Generator,
        env_state: ResumableCheckpointEnvState,
    ) -> None:
        if self._device_mode == "cuda":
            torch.cuda.synchronize()
        self._loaded_libs_pre = collect_loaded_runtime_library_hashes()
        exported = export_checkpoint_arrays(model, optimizer, rng_gen, env_state, None)
        payload: dict[str, NpzArray] = {k: v for k, v in exported.items()}
        payload["rng.cpu_global"] = np.ascontiguousarray(
            torch.get_rng_state().cpu().numpy(), dtype=np.uint8
        )
        rng_kind = (
            "cuda_explicit_generator"
            if self._device_mode == "cuda"
            else "cpu_explicit_generator"
        )
        payload["rng.generator_kind_utf8"] = _utf8_arr(rng_kind)
        if self._device_mode == "cuda":
            payload["rng.cuda_global"] = np.ascontiguousarray(
                torch.cuda.get_rng_state().cpu().numpy(), dtype=np.uint8
            )
        p = self._state_dir / "initial.npz"
        save_deterministic_npz(p, payload)
        self._initial_rel = p.relative_to(self._out_dir).as_posix()
        self._initial_sha = sha256_file(p)
        if any(
            p_arr.dtype.kind == "f" and not bool(np.all(np.isfinite(p_arr)))
            for p_arr in payload.values()
        ):
            raise RuntimeError(f"Non-finite initial learner state retained at {p}")

    def record_update_advantages(
        self,
        raw_adv: NDArray[np.float32],
        raw_ret: NDArray[np.float32],
        eff_adv: NDArray[np.float32],
    ) -> None:
        self._pending_raw_adv = np.ascontiguousarray(raw_adv, dtype=np.float32).copy()
        self._pending_raw_ret = np.ascontiguousarray(raw_ret, dtype=np.float32).copy()
        self._pending_eff_adv = np.ascontiguousarray(eff_adv, dtype=np.float32).copy()

    def record_optimizer_step(
        self,
        *,
        obs: LearnerStepObservation,
        model: ActorCriticMlp,
        optimizer: torch.optim.Adam,
        rng_gen: torch.Generator,
        env_state: ResumableCheckpointEnvState,
    ) -> None:
        del env_state
        payload: dict[str, NpzArray] = {
            "rng.torch_generator_state": np.ascontiguousarray(
                rng_gen.get_state().cpu().numpy(), dtype=np.uint8
            ),
            "rng.cpu_global": np.ascontiguousarray(
                torch.get_rng_state().cpu().numpy(), dtype=np.uint8
            ),
            "rng.generator_kind_utf8": _utf8_arr(
                "cuda_explicit_generator"
                if self._device_mode == "cuda"
                else "cpu_explicit_generator"
            ),
            "loss": np.asarray([float(obs.total_loss.cpu().item())], dtype=np.float32),
            "pg_loss": np.asarray([float(obs.pg_loss.cpu().item())], dtype=np.float32),
            "value_loss": np.asarray([float(obs.value_loss.cpu().item())], dtype=np.float32),
            "entropy": np.asarray([float(obs.entropy.cpu().item())], dtype=np.float32),
            "grad_norm": np.asarray([obs.grad_norm], dtype=np.float32),
            "minibatch_indices": np.ascontiguousarray(
                obs.minibatch_indices.cpu().numpy(), dtype=np.int64
            ),
            "new_log_probs": np.ascontiguousarray(
                obs.new_log_probs.cpu().numpy(), dtype=np.float32
            ),
            "new_values": np.ascontiguousarray(obs.new_values.cpu().numpy(), dtype=np.float32),
            "update_idx": np.asarray([obs.update_idx], dtype=np.int64),
            "epoch_idx": np.asarray([obs.epoch_idx], dtype=np.int64),
            "minibatch_idx": np.asarray([obs.minibatch_idx], dtype=np.int64),
        }
        if self._device_mode == "cuda":
            payload["rng.cuda_global"] = np.ascontiguousarray(
                torch.cuda.get_rng_state().cpu().numpy(), dtype=np.uint8
            )

        errors: list[str] = []
        if obs.global_step != self._last_step_seen + 1:
            errors.append(
                f"non-monotonic optimizer step {obs.global_step} after {self._last_step_seen}"
            )
        for name, param in model.named_parameters():
            payload[f"param.{name}"] = np.ascontiguousarray(
                param.detach().cpu().numpy(), dtype=np.float32
            )
            if param.grad is not None:
                payload[f"grad.{name}"] = np.ascontiguousarray(
                    param.grad.detach().cpu().numpy(), dtype=np.float32
                )
            if param.device != self._expected_device:
                errors.append(f"param.{name} on {param.device} != {self._expected_device}")
            if param.grad is None or param.grad.device != self._expected_device:
                errors.append(f"grad.{name} missing or left {self._expected_device}")
            state = optimizer.state.get(param)
            if not state:
                errors.append(f"missing Adam state for {name}")
                continue
            for moment_key in ("exp_avg", "exp_avg_sq"):
                if moment_key not in state:
                    errors.append(f"missing opt.{name}.{moment_key}")
                    continue
                moment_t = state[moment_key]
                payload[f"opt.{name}.{moment_key}"] = np.ascontiguousarray(
                    moment_t.detach().cpu().numpy(), dtype=np.float32
                )
                if moment_t.device != self._expected_device:
                    errors.append(
                        f"opt.{name}.{moment_key} on {moment_t.device} != {self._expected_device}"
                    )
                if moment_t.dtype != torch.float32:
                    errors.append(
                        f"opt.{name}.{moment_key} dtype {moment_t.dtype} != torch.float32"
                    )
            if "step" not in state:
                errors.append(f"missing opt.{name}.step")
                continue
            step_t = state["step"]
            if isinstance(step_t, torch.Tensor):
                raw_step_f64 = float(step_t.detach().cpu().item())
                step_dev = str(step_t.device)
                payload[f"opt.{name}.step_native"] = np.asarray([raw_step_f64], dtype=np.float32)
                payload[f"opt.{name}.step_device_utf8"] = _utf8_arr(step_dev)
                payload[f"opt.{name}.step_dtype_utf8"] = _utf8_arr(str(step_t.dtype))
                if step_t.device.type != "cpu":
                    errors.append(
                        f"opt.{name}.step on {step_dev} != cpu "
                        "(noncapturable/nonfused Adam requires CPU step)"
                    )
                if step_t.dtype != torch.float32:
                    errors.append(f"opt.{name}.step dtype {step_t.dtype} != torch.float32")
            else:
                raw_step_f64 = float(step_t)
                payload[f"opt.{name}.step_native"] = np.asarray([raw_step_f64], dtype=np.float32)
                payload[f"opt.{name}.step_device_utf8"] = _utf8_arr("cpu")
                payload[f"opt.{name}.step_dtype_utf8"] = _utf8_arr(type(step_t).__name__)
                errors.append(
                    f"opt.{name}.step expected CPU float32 Tensor, got {type(step_t).__name__}"
                )
            if not math.isfinite(raw_step_f64):
                errors.append(f"opt.{name}.step_native is non-finite ({raw_step_f64})")
            elif raw_step_f64 != math.trunc(raw_step_f64):
                errors.append(f"opt.{name}.step_native is non-integer ({raw_step_f64})")
            else:
                step_int = int(raw_step_f64)
                payload[f"opt.{name}.step"] = np.asarray([step_int], dtype=np.int64)
                if step_int != obs.global_step:
                    errors.append(f"opt.{name}.step={step_int} != global_step={obs.global_step}")

        for k, arr in payload.items():
            if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
                errors.append(f"non-finite array {k}")

        # Persist raw native step state to disk BEFORE raising on any invariant error.
        p = self._state_dir / f"optimizer_{obs.global_step:04d}.npz"
        save_deterministic_npz(p, payload)
        rel = p.relative_to(self._out_dir).as_posix()
        self._step_rels.append(rel)
        self._step_shas[rel] = sha256_file(p)
        if errors:
            raise RuntimeError(
                f"Learner step {obs.global_step} invariant failure (state retained at {rel}): "
                + "; ".join(errors)
            )
        self._last_step_seen = obs.global_step

    def record_update_summary(
        self,
        *,
        update_num: int,
        optimizer_step_start: int,
        optimizer_step_end: int,
        next_values: NDArray[np.float32],
        rollout_obs: NDArray[np.float32],
        rollout_ctrl: NDArray[np.float32],
        rollout_raw_actions: NDArray[np.float32],
        policy_pre_rollout_sha256: str,
        policy_pre_ppo_sha256: str,
        policy_post_ppo_sha256: str,
    ) -> None:
        if (
            self._pending_raw_adv is None
            or self._pending_raw_ret is None
            or self._pending_eff_adv is None
        ):
            raise RuntimeError(f"Update {update_num} advantages were not captured before sealing")
        payload: dict[str, NpzArray] = {
            "update_idx": np.asarray([update_num], dtype=np.int64),
            "optimizer_step_start": np.asarray([optimizer_step_start], dtype=np.int64),
            "optimizer_step_end": np.asarray([optimizer_step_end], dtype=np.int64),
            "gae_advantages_raw": self._pending_raw_adv,
            "gae_returns_raw": self._pending_raw_ret,
            "effective_advantages": self._pending_eff_adv,
            "next_values": np.ascontiguousarray(next_values, dtype=np.float32),
            "policy_pre_rollout_sha256_utf8": _utf8_arr(policy_pre_rollout_sha256),
            "policy_pre_ppo_sha256_utf8": _utf8_arr(policy_pre_ppo_sha256),
            "policy_post_ppo_sha256_utf8": _utf8_arr(policy_post_ppo_sha256),
            "rollout_obs_sha256_utf8": _utf8_arr(_array_sha256(rollout_obs)),
            "rollout_ctrl_sha256_utf8": _utf8_arr(_array_sha256(rollout_ctrl)),
            "rollout_raw_actions_sha256_utf8": _utf8_arr(_array_sha256(rollout_raw_actions)),
        }
        tag = f"u{update_num:02d}"
        p = self._state_dir / f"update_{update_num:02d}.npz"
        save_deterministic_npz(p, payload)
        rel = p.relative_to(self._out_dir).as_posix()
        self._update_rels[tag] = rel
        self._update_shas[tag] = sha256_file(p)
        self._pending_raw_adv = None
        self._pending_raw_ret = None
        self._pending_eff_adv = None

    def summary(self) -> LearnerObservationSummary:
        return LearnerObservationSummary(
            initial_npz_rel=self._initial_rel,
            initial_npz_sha256=self._initial_sha,
            loaded_library_sha256_pre=dict(self._loaded_libs_pre),
            update_rels=dict(self._update_rels),
            update_sha256s=dict(self._update_shas),
            optimizer_step_rels=tuple(self._step_rels),
            optimizer_step_sha256s=dict(self._step_shas),
        )
