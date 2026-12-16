"""Strict checkpoint schema verification and raw-field telemetry/VRAM verdict recomputation."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.guards import evaluate_dual_vram_guard
from navprobe_stage5.schema import (
    GpuTelemetrySnapshot,
    HostLimits,
    PpoConfig,
    VramGuardVerdict,
)


def expected_param_shapes(ppo_cfg: PpoConfig) -> dict[str, tuple[int, ...]]:
    """Canonical parameter name -> exact float32 shape map for ActorCriticMlp."""
    o, h, a = ppo_cfg.obs_dim, ppo_cfg.hidden_dim, ppo_cfg.act_dim
    return {
        "actor_l0.weight": (h, o),
        "actor_l0.bias": (h,),
        "actor_l1.weight": (h, h),
        "actor_l1.bias": (h,),
        "actor_head.weight": (a, h),
        "actor_head.bias": (a,),
        "critic_l0.weight": (h, o),
        "critic_l0.bias": (h,),
        "critic_l1.weight": (h, h),
        "critic_l1.bias": (h,),
        "critic_head.weight": (1, h),
        "critic_head.bias": (1,),
        "log_std": (a,),
    }


def verify_checkpoint_strict_schema(
    *,
    arrays: Mapping[str, NDArray[np.generic]],
    update_idx: int,
    ppo_cfg: PpoConfig,
    nworld: int,
    label: str,
) -> None:
    """Enforce exact required/forbidden keys, shapes, dtypes, and finiteness for u00 vs updated checkpoints."""
    pshapes = expected_param_shapes(ppo_cfg)
    expected: dict[str, tuple[tuple[int, ...] | None, np.dtype[np.generic]]] = {
        "rng.torch_generator_state": (None, np.dtype("|u1")),
        "env.episode_indices": ((nworld,), np.dtype("<i8")),
        "env.episode_lengths": ((nworld,), np.dtype("<i4")),
        "env.episode_returns": ((nworld,), np.dtype("<f8")),
        "env.total_resets": ((1,), np.dtype("<i8")),
        "sim.qpos": ((nworld, 28), np.dtype("<f4")),
        "sim.qvel": ((nworld, 27), np.dtype("<f4")),
        "sim.qacc_warmstart": ((nworld, 27), np.dtype("<f4")),
        "sim.time": ((nworld,), np.dtype("<f4")),
    }
    for pname, shp in pshapes.items():
        expected[f"param.{pname}"] = (shp, np.dtype("<f4"))
        if update_idx > 0:
            expected[f"opt.{pname}.step"] = ((1,), np.dtype("<i8"))
            expected[f"opt.{pname}.exp_avg"] = (shp, np.dtype("<f4"))
            expected[f"opt.{pname}.exp_avg_sq"] = (shp, np.dtype("<f4"))
            expected[f"grad.{pname}"] = (shp, np.dtype("<f4"))

    got_keys = set(arrays.keys())
    exp_keys = set(expected.keys())
    if got_keys != exp_keys:
        missing = sorted(exp_keys - got_keys)
        extra = sorted(got_keys - exp_keys)
        raise ValueError(
            f"{label}: checkpoint u{update_idx:02d} key mismatch missing={missing}, extra={extra}"
        )

    for k, (exp_shape, exp_dtype) in expected.items():
        arr = np.ascontiguousarray(arrays[k])
        if arr.dtype != exp_dtype:
            raise ValueError(f"{label}.{k}: expected dtype {exp_dtype}, got {arr.dtype}")
        if exp_shape is not None and arr.shape != exp_shape:
            raise ValueError(f"{label}.{k}: expected shape {exp_shape}, got {arr.shape}")
        if arr.ndim == 0 or arr.size == 0:
            raise ValueError(f"{label}.{k}: empty array")
        if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{label}.{k}: non-finite float values in checkpoint")
        if update_idx > 0 and k.startswith("opt.") and k.endswith(".step"):
            step_v = int(np.asarray(arr, dtype=np.int64).reshape(-1)[0])
            if step_v <= 0:
                raise ValueError(f"{label}.{k}: expected positive optimizer step, got {step_v}")


def verify_telemetry_and_vram_recomputed(
    *,
    label: str,
    limits: HostLimits,
    telemetry_pre: GpuTelemetrySnapshot,
    telemetry_post: GpuTelemetrySnapshot,
    vram_guard_post: VramGuardVerdict,
    wp_pool_highwater_mib: float,
    check_gpu_uuid: bool,
) -> None:
    """Recompute telemetry accounting and dual VRAM verdicts directly from raw numbers (never trust booleans)."""
    for phase_name, snap in (("pre", telemetry_pre), ("post", telemetry_post)):
        if check_gpu_uuid and snap.gpu_uuid != limits.gpu_uuid:
            raise ValueError(f"{label}.{phase_name}: gpu_uuid {snap.gpu_uuid!r} != {limits.gpu_uuid!r}")
        if (
            snap.mem_used_mib is None
            or snap.mem_free_mib is None
            or snap.mem_reserved_mib is None
            or snap.mem_total_mib is None
        ):
            raise ValueError(f"{label}.{phase_name}: missing numeric VRAM fields")
        if not all(
            math.isfinite(x)
            for x in (snap.mem_used_mib, snap.mem_free_mib, snap.mem_reserved_mib, snap.mem_total_mib)
        ):
            raise ValueError(f"{label}.{phase_name}: non-finite VRAM field")
        if snap.mem_total_mib <= 0.0 or snap.mem_used_mib < 0.0 or snap.mem_free_mib < 0.0 or snap.mem_reserved_mib < 0.0:
            raise ValueError(f"{label}.{phase_name}: negative/nonpositive VRAM field")
        if (
            snap.mem_used_mib > snap.mem_total_mib
            or snap.mem_free_mib > snap.mem_total_mib
            or snap.mem_reserved_mib > snap.mem_total_mib
        ):
            raise ValueError(f"{label}.{phase_name}: VRAM field exceeds mem_total_mib")
        residual = abs((snap.mem_used_mib + snap.mem_free_mib + snap.mem_reserved_mib) - snap.mem_total_mib)
        if residual > limits.mem_accounting_tolerance_mib:
            raise ValueError(
                f"{label}.{phase_name}: recomputed VRAM residual {residual:.2f} > {limits.mem_accounting_tolerance_mib}"
            )
        if not snap.telemetry_ok:
            raise ValueError(f"{label}.{phase_name}: telemetry_ok is False ({snap.error})")

    re_pre = evaluate_dual_vram_guard(
        limits=limits,
        phase="prelaunch",
        telemetry=telemetry_pre,
        wp_pool_highwater_mib=0.0,
        wp_pool_highwater_source="recomputed_pre",
    )
    if not re_pre.passed:
        raise ValueError(f"{label}: recomputed prelaunch VRAM guard failed: {re_pre.reasons}")

    re_post = evaluate_dual_vram_guard(
        limits=limits,
        phase="post_run",
        telemetry=telemetry_post,
        wp_pool_highwater_mib=wp_pool_highwater_mib,
        wp_pool_highwater_source=vram_guard_post.wp_pool_highwater_source,
    )
    if not re_post.passed:
        raise ValueError(f"{label}: recomputed post_run VRAM guard failed: {re_post.reasons}")
    if not vram_guard_post.passed:
        raise ValueError(f"{label}: recorded vram_guard_post.passed is False: {vram_guard_post.reasons}")
