"""Explicit CPU/CUDA PyTorch learner configuration, u00 restore, and per-step disk observer."""

from __future__ import annotations

import hashlib
import os
import pathlib
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from navprobe_stage5.cuda_extension_schema import (
    LearnerDeviceMode,
    OptimizerFlagsRecord,
)
from navprobe_stage5.io_utils import NpzArray, save_deterministic_npz, sha256_file
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    CheckpointArray,
    LearnerStepObservation,
    ResumableCheckpointEnvState,
    configure_deterministic_cpu_torch,
    export_checkpoint_arrays,
    restore_training_checkpoint_from_npz,
)
from navprobe_stage5.runtime_pins import collect_loaded_runtime_library_hashes
from navprobe_stage5.schema import PpoConfig


@dataclass(frozen=True)
class LearnerRuntimeConfig:
    """Explicit learner placement, determinism flags, and version pins."""

    device_mode: LearnerDeviceMode
    seed: int
    torch_version: str
    torch_cuda_version: str | None = None
    cublas_workspace_config: str | None = None
    cuda_memory_fraction: float | None = None

    @property
    def device_str(self) -> str:
        return "cuda:0" if self.device_mode == "cuda" else "cpu"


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


def optimizer_flags_record(ppo_cfg: PpoConfig) -> OptimizerFlagsRecord:
    """Canonical single-tensor noncapturable/nonfused Adam + clipping flags."""
    return OptimizerFlagsRecord(
        lr=ppo_cfg.learning_rate,
        eps=ppo_cfg.adam_eps,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
        fused=False,
        capturable=False,
        grad_clip_foreach=False,
        max_grad_norm=ppo_cfg.max_grad_norm,
    )


def build_explicit_adam_optimizer(model: ActorCriticMlp, ppo_cfg: PpoConfig) -> torch.optim.Adam:
    """Construct Adam with explicit single-tensor, nonfused, noncapturable flags."""
    return torch.optim.Adam(
        model.parameters(),
        lr=ppo_cfg.learning_rate,
        eps=ppo_cfg.adam_eps,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
        fused=False,
        capturable=False,
    )


def configure_deterministic_learner_torch(
    ppo_cfg: PpoConfig, runtime_cfg: LearnerRuntimeConfig
) -> torch.device:
    """Configure deterministic PyTorch execution for explicit CPU or CUDA learner placement."""
    if runtime_cfg.device_mode == "cpu":
        configure_deterministic_cpu_torch(ppo_cfg)
        if str(torch.__version__) != runtime_cfg.torch_version:
            raise RuntimeError(
                f"CPU learner torch.__version__={torch.__version__!r} "
                f"!= pinned {runtime_cfg.torch_version!r}"
            )
        torch.manual_seed(runtime_cfg.seed)
        return torch.device("cpu")

    if (
        runtime_cfg.cublas_workspace_config is None
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != runtime_cfg.cublas_workspace_config
    ):
        raise RuntimeError(
            f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r} "
            f"must be set to {runtime_cfg.cublas_workspace_config!r} before CUDA initialization"
        )
    if str(torch.__version__) != runtime_cfg.torch_version:
        raise RuntimeError(
            f"CUDA learner torch.__version__={torch.__version__!r} "
            f"!= pinned {runtime_cfg.torch_version!r}"
        )
    actual_cuda_ver = None if torch.version.cuda is None else str(torch.version.cuda)
    if actual_cuda_ver != runtime_cfg.torch_cuda_version:
        raise RuntimeError(
            f"CUDA learner torch.version.cuda={actual_cuda_ver!r} "
            f"!= pinned {runtime_cfg.torch_cuda_version!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Explicit CUDA learner mode requires torch.cuda.is_available() == True"
        )

    os.environ["OMP_NUM_THREADS"] = str(ppo_cfg.torch_num_threads)
    os.environ["MKL_NUM_THREADS"] = str(ppo_cfg.torch_num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(ppo_cfg.torch_num_threads)
    torch.set_num_threads(ppo_cfg.torch_num_threads)
    if torch.get_num_interop_threads() != ppo_cfg.torch_num_interop_threads:
        torch.set_num_interop_threads(ppo_cfg.torch_num_interop_threads)
    torch.use_deterministic_algorithms(ppo_cfg.torch_deterministic_algorithms, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(runtime_cfg.seed)
    torch.cuda.manual_seed_all(runtime_cfg.seed)
    if runtime_cfg.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(runtime_cfg.cuda_memory_fraction)

    if torch.get_num_threads() != ppo_cfg.torch_num_threads:
        raise RuntimeError(
            f"Expected torch num_threads={ppo_cfg.torch_num_threads}, got {torch.get_num_threads()}"
        )
    if torch.get_num_interop_threads() != ppo_cfg.torch_num_interop_threads:
        raise RuntimeError(
            f"Expected torch num_interop_threads={ppo_cfg.torch_num_interop_threads}, "
            f"got {torch.get_num_interop_threads()}"
        )
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("torch.are_deterministic_algorithms_enabled() returned False")
    if not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark:
        raise RuntimeError("cuDNN deterministic=True / benchmark=False invariant failed")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("CUDA matmul/cuDNN allow_tf32=False invariant failed")
    return torch.device(runtime_cfg.device_str)


def restore_u00_checkpoint_without_adam(
    *,
    ppo_cfg: PpoConfig,
    runtime_cfg: LearnerRuntimeConfig,
    device: torch.device,
    u00_path: pathlib.Path,
) -> tuple[ActorCriticMlp, torch.optim.Adam, torch.Generator, ResumableCheckpointEnvState]:
    """Restore u00 weights + env/sim state on CPU, reject Adam history, then move model to device."""
    cpu_restore_gen = torch.Generator(device="cpu").manual_seed(0)
    model = ActorCriticMlp(ppo_cfg, init_gen=cpu_restore_gen)
    expected_param_keys = {f"param.{name}" for name, _ in model.named_parameters()}
    with np.load(u00_path, allow_pickle=False) as zf:
        opt_keys = sorted(k for k in zf.files if k.startswith("opt."))
        if opt_keys:
            raise ValueError(
                f"Initial u00 checkpoint {u00_path} must not contain Adam history: {opt_keys[:4]}"
            )
        actual_param_keys = {k for k in zf.files if k.startswith("param.")}
        if actual_param_keys != expected_param_keys:
            raise ValueError(
                f"Initial u00 checkpoint {u00_path} parameter keys mismatch: "
                f"extra={sorted(actual_param_keys - expected_param_keys)}, "
                f"missing={sorted(expected_param_keys - actual_param_keys)}"
            )
        if "meta.update_idx" in zf.files:
            u_idx = int(np.asarray(zf["meta.update_idx"], dtype=np.int64).reshape(-1)[0])
            if u_idx != 0:
                raise ValueError(
                    f"Initial u00 checkpoint {u00_path} has meta.update_idx={u_idx} != 0"
                )
        if "meta.rng_kind_utf8" in zf.files:
            rng_kind = bytes(np.asarray(zf["meta.rng_kind_utf8"], dtype=np.uint8).tolist()).decode(
                "utf-8"
            )
            if rng_kind == "cuda_explicit_generator":
                raise ValueError(
                    f"Initial u00 checkpoint {u00_path} carries unsupported CUDA RNG state"
                )
    cpu_restore_opt = build_explicit_adam_optimizer(model, ppo_cfg)
    env_state = restore_training_checkpoint_from_npz(
        model=model,
        optimizer=cpu_restore_opt,
        rng_gen=cpu_restore_gen,
        npz_path=str(u00_path),
    )
    model.to(device)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError(f"Policy parameters failed to move onto {device}")
    optimizer = build_explicit_adam_optimizer(model, ppo_cfg)
    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(runtime_cfg.seed)
    return model, optimizer, rng_gen, env_state


def compute_policy_params_sha256(model: ActorCriticMlp) -> str:
    """Deterministic SHA-256 over the 13 sorted float32 parameter arrays."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        arr = np.ascontiguousarray(param.detach().cpu().numpy(), dtype=np.float32)
        h.update(f"{name}:{arr.dtype.str}:{arr.shape}\n".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _utf8_arr(text: str) -> NDArray[np.uint8]:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()


def _array_sha256(arr: NDArray[np.generic]) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c.dtype.str}:{c.shape}\n".encode())
    h.update(c.tobytes())
    return h.hexdigest()


def checkpoint_metadata_arrays(
    *,
    update_idx: int,
    device_mode: LearnerDeviceMode,
) -> dict[str, CheckpointArray]:
    """Explicit update/RNG provenance arrays added to extension checkpoints."""
    rng_kind = "cuda_explicit_generator" if device_mode == "cuda" else "cpu_explicit_generator"
    extra: dict[str, CheckpointArray] = {
        "meta.update_idx": np.asarray([update_idx], dtype=np.int64),
        "meta.rng_kind_utf8": _utf8_arr(rng_kind),
        "rng.cpu_global": np.ascontiguousarray(torch.get_rng_state().cpu().numpy(), dtype=np.uint8),
    }
    if device_mode == "cuda":
        extra["rng.cuda_global"] = np.ascontiguousarray(
            torch.cuda.get_rng_state().cpu().numpy(), dtype=np.uint8
        )
    return extra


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
        if any(p_arr.dtype.kind == "f" and not bool(np.all(np.isfinite(p_arr))) for p_arr in payload.values()):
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
        grads = {
            name: np.ascontiguousarray(param.grad.detach().cpu().numpy(), dtype=np.float32)
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        exported = export_checkpoint_arrays(model, optimizer, rng_gen, env_state, grads)
        payload: dict[str, NpzArray] = {
            k: v for k, v in exported.items() if k.startswith(("param.", "opt.", "grad.", "rng."))
        }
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
        payload["loss"] = np.asarray([float(obs.total_loss.cpu().item())], dtype=np.float32)
        payload["pg_loss"] = np.asarray([float(obs.pg_loss.cpu().item())], dtype=np.float32)
        payload["value_loss"] = np.asarray([float(obs.value_loss.cpu().item())], dtype=np.float32)
        payload["entropy"] = np.asarray([float(obs.entropy.cpu().item())], dtype=np.float32)
        payload["grad_norm"] = np.asarray([obs.grad_norm], dtype=np.float32)
        payload["minibatch_indices"] = np.ascontiguousarray(
            obs.minibatch_indices.cpu().numpy(), dtype=np.int64
        )
        payload["new_log_probs"] = np.ascontiguousarray(
            obs.new_log_probs.cpu().numpy(), dtype=np.float32
        )
        payload["new_values"] = np.ascontiguousarray(
            obs.new_values.cpu().numpy(), dtype=np.float32
        )
        payload["update_idx"] = np.asarray([obs.update_idx], dtype=np.int64)
        payload["epoch_idx"] = np.asarray([obs.epoch_idx], dtype=np.int64)
        payload["minibatch_idx"] = np.asarray([obs.minibatch_idx], dtype=np.int64)

        errors: list[str] = []
        if obs.global_step != self._last_step_seen + 1:
            errors.append(
                f"non-monotonic optimizer step {obs.global_step} after {self._last_step_seen}"
            )
        for name, param in model.named_parameters():
            if param.device != self._expected_device:
                errors.append(f"param.{name} on {param.device} != {self._expected_device}")
            if param.grad is None or param.grad.device != self._expected_device:
                errors.append(f"grad.{name} missing or left {self._expected_device}")
            state = optimizer.state.get(param)
            if not state:
                errors.append(f"missing Adam state for {name}")
                continue
            step_t = state["step"]
            if isinstance(step_t, torch.Tensor):
                payload[f"opt.{name}.step_native"] = np.asarray(
                    [float(step_t.detach().cpu().item())], dtype=np.float32
                )
                payload[f"opt.{name}.step_device_utf8"] = _utf8_arr(str(step_t.device))
                step_int = int(step_t.detach().cpu().item())
            else:
                payload[f"opt.{name}.step_native"] = np.asarray([float(step_t)], dtype=np.float32)
                payload[f"opt.{name}.step_device_utf8"] = _utf8_arr("cpu")
                step_int = int(step_t)
            if step_int != obs.global_step:
                errors.append(f"opt.{name}.step={step_int} != global_step={obs.global_step}")
            for moment_key in ("exp_avg", "exp_avg_sq"):
                if state[moment_key].device != self._expected_device:
                    errors.append(
                        f"opt.{name}.{moment_key} on {state[moment_key].device} != {self._expected_device}"
                    )

        for k, arr in payload.items():
            if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
                errors.append(f"non-finite array {k}")

        # Persist raw step state to disk BEFORE raising on any invariant error.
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
