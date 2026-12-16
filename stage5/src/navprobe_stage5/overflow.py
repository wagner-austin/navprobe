"""Canonical fail-closed MuJoCo-Warp 4.1.0 OverflowType classification and raw-array summarization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.schema import MjOverflowSummary

# Exact pinned mujoco_warp 4.1.0 OverflowType enum mapping (types.py lines 175-224).
PINNED_MJ_OVERFLOW_ENUM: dict[str, int] = {
    "NONE": 0,
    "NEFC": 1 << 0,
    "NJMAX_NNZ": 1 << 1,
    "BROADPHASE": 1 << 2,
    "NARROWPHASE": 1 << 3,
    "CCD": 1 << 4,
    "HFIELD": 1 << 5,
    "CONTACT_MATCH": 1 << 6,
    "NVMAX": 1 << 7,
    "EPA_HORIZON": 1 << 8,
    "ITERATIONS": 1 << 9,
    "LS_ITERATIONS": 1 << 10,
    "TACTILE": 1 << 11,
    "BADQACC": 1 << 12,
    "ALL": (1 << 13) - 1,
}

KNOWN_MJ_OVERFLOW_MASK: int = (1 << 13) - 1  # 0x1FFF
DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK: int = (1 << 9) | (1 << 10)  # 0x0600 = ITERATIONS | LS_ITERATIONS
FATAL_KNOWN_MJ_OVERFLOW_MASK: int = KNOWN_MJ_OVERFLOW_MASK & ~DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK  # 0x19FF
PINNED_WARN_OVERFLOW_MASK: int = FATAL_KNOWN_MJ_OVERFLOW_MASK  # 0x19FF: suppress only ITERATIONS|LS_ITERATIONS printf


def validate_pinned_mujoco_warp_overflow_enum() -> None:
    """Fail-closed verification that installed mujoco_warp.OverflowType matches the pinned v4.1.0 bit table."""
    import mujoco_warp as mjw

    actual: dict[str, int] = {member.name: int(member) for member in mjw.OverflowType}
    # Enum iteration omits composite aliases like NONE/ALL on some Python IntFlag versions; read them explicitly too.
    for alias in ("NONE", "ALL"):
        if hasattr(mjw.OverflowType, alias):
            actual[alias] = int(getattr(mjw.OverflowType, alias))
    if actual != PINNED_MJ_OVERFLOW_ENUM:
        raise RuntimeError(
            f"Installed mujoco_warp.OverflowType diverges from pinned v4.1.0 enum: "
            f"actual={actual} != pinned={PINNED_MJ_OVERFLOW_ENUM}"
        )


def is_fatal_or_invalid_mj_overflow_mask(mask: int) -> bool:
    """Fail-closed single-mask predicate: non-fatal ONLY when mask >= 0 and every set bit is in 0x0600."""
    return mask < 0 or (mask & ~DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK) != 0


def step_arrays_have_fatal_or_invalid_mj_overflow(
    per_world_mj_overflow: NDArray[np.int32],
    substep_mj_overflow_or: NDArray[np.int32],
    step_mask: int,
) -> bool:
    """Fail-closed per-step predicate inspecting every raw int32 element and scalar mask."""
    if is_fatal_or_invalid_mj_overflow_mask(step_mask):
        return True
    for arr in (per_world_mj_overflow, substep_mj_overflow_or):
        flat = arr.reshape(-1).astype(np.int64, copy=False)
        if bool(np.any((flat < 0) | ((flat & ~DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK) != 0))):
            return True
    return False


def summarize_mj_overflow_arrays(
    per_world_mj_overflow: NDArray[np.int32],
    substep_mj_overflow_or: NDArray[np.int32],
) -> MjOverflowSummary:
    """Derive exact raw union, fatal/unknown/negative classification, and marginal hit counts from raw arrays.

    Note: per_world_mj_overflow ORs across frame_skip substeps per world transition; substep_mj_overflow_or
    ORs across nworld worlds per vector physics substep. These are exact marginal incidence counts over their
    declared denominators, not joint world-physics-substep counts.
    """
    pw = per_world_mj_overflow.reshape(-1).astype(np.int64, copy=False)
    sub = substep_mj_overflow_or.reshape(-1).astype(np.int64, copy=False)

    pw_neg = pw < 0
    sub_neg = sub < 0
    neg_count = int(np.count_nonzero(pw_neg)) + int(np.count_nonzero(sub_neg))
    has_neg = neg_count > 0

    pw_nonneg = pw[~pw_neg]
    sub_nonneg = sub[~sub_neg]
    raw_u = 0
    if pw_nonneg.size > 0:
        raw_u |= int(np.bitwise_or.reduce(pw_nonneg))
    if sub_nonneg.size > 0:
        raw_u |= int(np.bitwise_or.reduce(sub_nonneg))

    fatal_known_u = raw_u & FATAL_KNOWN_MJ_OVERFLOW_MASK
    unknown_u = raw_u & ~KNOWN_MJ_OVERFLOW_MASK
    diag_u = raw_u & DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK

    iter_bit = PINNED_MJ_OVERFLOW_ENUM["ITERATIONS"]
    ls_bit = PINNED_MJ_OVERFLOW_ENUM["LS_ITERATIONS"]

    pw_iter_hits = int(np.count_nonzero((~pw_neg) & ((pw & iter_bit) != 0)))
    sub_iter_hits = int(np.count_nonzero((~sub_neg) & ((sub & iter_bit) != 0)))
    pw_ls_hits = int(np.count_nonzero((~pw_neg) & ((pw & ls_bit) != 0)))
    sub_ls_hits = int(np.count_nonzero((~sub_neg) & ((sub & ls_bit) != 0)))
    pw_bad_hits = int(np.count_nonzero(pw_neg | ((pw & ~DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK) != 0)))
    sub_bad_hits = int(np.count_nonzero(sub_neg | ((sub & ~DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK) != 0)))

    return MjOverflowSummary(
        raw_union=raw_u,
        fatal_known_union=fatal_known_u,
        unknown_bits_union=unknown_u,
        diagnostic_convergence_union=diag_u,
        has_negative_mask=has_neg,
        negative_entry_count=neg_count,
        has_fatal_or_unknown_or_negative=(has_neg or fatal_known_u != 0 or unknown_u != 0),
        world_transition_denominator=int(pw.size),
        vector_substep_denominator=int(sub.size),
        iterations_world_transition_hits=pw_iter_hits,
        iterations_vector_substep_hits=sub_iter_hits,
        ls_iterations_world_transition_hits=pw_ls_hits,
        ls_iterations_vector_substep_hits=sub_ls_hits,
        fatal_or_unknown_world_transition_hits=pw_bad_hits,
        fatal_or_unknown_vector_substep_hits=sub_bad_hits,
    )


def overflow_errors_from_summary(summary: MjOverflowSummary) -> list[str]:
    """Return fail-closed witness error tags whenever any fatal, unknown, or negative flag is observed."""
    errs: list[str] = []
    if summary.has_negative_mask:
        errs.append(f"negative_mj_overflow_mask:count={summary.negative_entry_count}")
    if summary.unknown_bits_union != 0:
        errs.append(f"unknown_mj_overflow_bits=0x{summary.unknown_bits_union:x}")
    if summary.fatal_known_union != 0:
        errs.append(f"fatal_mj_overflow_union=0x{summary.fatal_known_union:x}")
    return errs
