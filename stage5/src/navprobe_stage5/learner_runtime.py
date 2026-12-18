"""Explicit CPU/CUDA PyTorch learner configuration, u00 restore, and checkpoint provenance helpers."""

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
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    CheckpointArray,
    ResumableCheckpointEnvState,
    configure_deterministic_cpu_torch,
    restore_training_checkpoint_from_npz,
)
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


def verify_explicit_cuda_runtime_available(runtime_cfg: LearnerRuntimeConfig) -> None:
    """Fail-closed check of CUBLAS_WORKSPACE_CONFIG, CUDA availability, and torch pins before GPU init."""
    if runtime_cfg.device_mode != "cuda":
        return
    if (
        runtime_cfg.cublas_workspace_config is None
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != runtime_cfg.cublas_workspace_config
    ):
        raise RuntimeError(
            f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r} "
            f"must be set to {runtime_cfg.cublas_workspace_config!r} before CUDA initialization"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Explicit CUDA learner mode requires torch.cuda.is_available() == True"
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

    verify_explicit_cuda_runtime_available(runtime_cfg)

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
