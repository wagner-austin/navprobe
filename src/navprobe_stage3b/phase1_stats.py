"""Strict scientific full-trace parity (R1) and per-cell manifest completeness for Phase 1.

The frozen-schedule timing statistics (V3-2) live in phase1_timing_stats.
"""

from __future__ import annotations

from collections import Counter
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase1_schema import (
    Phase1RolloutCellSpec,
)
from navprobe_stage3b.phase1_types import (
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    SceneId,
    StrictPhase1Model,
)

Float32Array: TypeAlias = NDArray[np.float32]
Int32Array: TypeAlias = NDArray[np.int32]


class CellCompletenessVerdict(StrictPhase1Model):
    complete: bool
    planned_count: int
    observed_count: int
    missing_cell_ids: tuple[str, ...]
    duplicate_cell_ids: tuple[str, ...]
    unexpected_cell_ids: tuple[str, ...]


class RawTraceComparisonVerdict(StrictPhase1Model):
    raw_bit_equal: bool
    valid_match: bool
    compared_float32_words: int
    unequal_float32_words: int
    both_finite: bool
    both_masks_zero: bool
    both_witnesses_passed: bool
    contacts_matched: bool
    rejection_reasons: tuple[str, ...]


def verify_cell_manifest_completeness(
    planned_cells: tuple[Phase1RolloutCellSpec, ...],
    observed_cell_ids: tuple[str, ...],
) -> CellCompletenessVerdict:
    """Reject missing, duplicate, or unexpected cell IDs against the frozen manifest."""
    planned_ids = tuple(c.cell_id for c in planned_cells)
    planned_counts = Counter(planned_ids)
    if any(cnt > 1 for cnt in planned_counts.values()):
        dups_plan = sorted(cid for cid, cnt in planned_counts.items() if cnt > 1)
        raise ValueError(f"Frozen planned manifest contains duplicate cell_ids: {dups_plan}")

    planned_set = set(planned_ids)
    obs_counts = Counter(observed_cell_ids)
    missing = tuple(sorted(cid for cid in planned_ids if obs_counts[cid] == 0))
    duplicates = tuple(sorted(cid for cid, cnt in obs_counts.items() if cnt > 1))
    unexpected = tuple(sorted(cid for cid in obs_counts if cid not in planned_set))
    complete = len(missing) == 0 and len(duplicates) == 0 and len(unexpected) == 0
    return CellCompletenessVerdict(
        complete=complete,
        planned_count=len(planned_ids),
        observed_count=len(observed_cell_ids),
        missing_cell_ids=missing,
        duplicate_cell_ids=duplicates,
        unexpected_cell_ids=unexpected,
    )


def compare_raw_float32_arrays_strict(
    arrays_a: dict[str, Float32Array],
    arrays_b: dict[str, Float32Array],
    *,
    mj_overflow_a: int,
    warp_error_a: int,
    witness_passed_a: bool,
    mj_overflow_b: int,
    warp_error_b: int,
    witness_passed_b: bool,
    contacts_matched: bool,
) -> RawTraceComparisonVerdict:
    """Generic raw IEEE-754 float32 comparator (contacts_matched REQUIRED, no unmeasured True default)."""
    reasons: list[str] = []
    if set(arrays_a.keys()) != set(arrays_b.keys()) or len(arrays_a) == 0:
        raise ValueError(f"Field key mismatch: {sorted(arrays_a.keys())} vs {sorted(arrays_b.keys())}")

    total_words = 0
    unequal_words = 0
    all_finite = True

    for key in sorted(arrays_a.keys()):
        aa = np.ascontiguousarray(arrays_a[key])
        bb = np.ascontiguousarray(arrays_b[key])
        if aa.dtype != np.dtype("<f4") or bb.dtype != np.dtype("<f4"):
            raise ValueError(f"Field {key}: expected native little-endian float32 (<f4), got {aa.dtype} vs {bb.dtype}")
        if aa.shape != bb.shape:
            raise ValueError(f"Field {key}: shape mismatch {aa.shape} vs {bb.shape}")
        if aa.size == 0:
            raise ValueError(f"Field {key}: empty zero-element array forbidden (shape={aa.shape})")
        if not bool(np.all(np.isfinite(aa))) or not bool(np.all(np.isfinite(bb))):
            all_finite = False
        ua = aa.view(np.uint32)
        ub = bb.view(np.uint32)
        total_words += int(ua.size)
        unequal_words += int(np.count_nonzero(ua != ub))

    raw_bit_equal = unequal_words == 0 and total_words > 0
    both_masks_zero = mj_overflow_a == 0 and warp_error_a == 0 and mj_overflow_b == 0 and warp_error_b == 0
    both_witnesses_passed = witness_passed_a and witness_passed_b

    if not raw_bit_equal:
        reasons.append(f"unequal_float32_words:{unequal_words}")
    if not all_finite:
        reasons.append("non_finite_values_present")
    if not both_masks_zero:
        reasons.append(
            f"nonzero_error_masks:a=({mj_overflow_a},{warp_error_a}),b=({mj_overflow_b},{warp_error_b})"
        )
    if not both_witnesses_passed:
        reasons.append(f"physical_witness_failed:a={witness_passed_a},b={witness_passed_b}")
    if not contacts_matched:
        reasons.append("contact_multiset_mismatch")

    valid_match = raw_bit_equal and all_finite and both_masks_zero and both_witnesses_passed and contacts_matched
    return RawTraceComparisonVerdict(
        raw_bit_equal=raw_bit_equal,
        valid_match=valid_match,
        compared_float32_words=total_words,
        unequal_float32_words=unequal_words,
        both_finite=all_finite,
        both_masks_zero=both_masks_zero,
        both_witnesses_passed=both_witnesses_passed,
        contacts_matched=contacts_matched,
        rejection_reasons=tuple(reasons),
    )


def _validate_scientific_trace_bundle(
    trace: dict[str, Float32Array],
    *,
    label: str,
    scene: SceneId,
    expected_nworld: int,
    expected_steps: int,
    mj_overflow_per_step: Int32Array,
    warp_error_per_step: Int32Array,
) -> tuple[int, int]:
    """Validate exact 7 fields, per-scene (nq,nv,nsensordata) dims, native <f4, and per-step int32 masks."""
    expected_keys = set(TRACKED_SEVEN_FIELDS)
    got_keys = set(trace.keys())
    if got_keys != expected_keys:
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        raise ValueError(f"{label}: trace fields mismatch (missing={missing}, extra={extra})")

    expected_frames = expected_steps + 1
    dims = SCENE_FIELD_DIMS[scene]
    for field in TRACKED_SEVEN_FIELDS:
        arr = trace[field]
        expected_shape = (expected_frames, expected_nworld, dims[field])
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"{label}.{field}: expected native little-endian float32 (<f4), got {arr.dtype}")
        if arr.shape != expected_shape:
            raise ValueError(f"{label}.{field}: expected shape {expected_shape}, got {arr.shape}")

    for mname, marr in (("mj_overflow_per_step", mj_overflow_per_step), ("warp_error_per_step", warp_error_per_step)):
        if marr.dtype != np.dtype("<i4") or marr.shape != (expected_steps,):
            raise ValueError(
                f"{label}.{mname}: expected shape ({expected_steps},) int32 (<i4), got {marr.shape} {marr.dtype}"
            )
    mj_or = int(np.bitwise_or.reduce(mj_overflow_per_step)) if expected_steps > 0 else 0
    wp_or = int(np.bitwise_or.reduce(warp_error_per_step)) if expected_steps > 0 else 0
    return mj_or, wp_or


def verify_scientific_full_trace_parity(
    trace_a: dict[str, Float32Array],
    trace_b: dict[str, Float32Array],
    *,
    scene: SceneId,
    expected_nworld: int,
    expected_steps: int,
    mj_overflow_per_step_a: Int32Array,
    warp_error_per_step_a: Int32Array,
    witness_recomputed_a: bool,
    mj_overflow_per_step_b: Int32Array,
    warp_error_per_step_b: Int32Array,
    witness_recomputed_b: bool,
    contacts_matched: bool,
) -> RawTraceComparisonVerdict:
    """Strict scientific full-trace parity boundary (contacts_matched & witnesses REQUIRED, no default True)."""
    mj_a, wp_a = _validate_scientific_trace_bundle(
        trace_a,
        label="trace_a",
        scene=scene,
        expected_nworld=expected_nworld,
        expected_steps=expected_steps,
        mj_overflow_per_step=mj_overflow_per_step_a,
        warp_error_per_step=warp_error_per_step_a,
    )
    mj_b, wp_b = _validate_scientific_trace_bundle(
        trace_b,
        label="trace_b",
        scene=scene,
        expected_nworld=expected_nworld,
        expected_steps=expected_steps,
        mj_overflow_per_step=mj_overflow_per_step_b,
        warp_error_per_step=warp_error_per_step_b,
    )
    return compare_raw_float32_arrays_strict(
        trace_a,
        trace_b,
        mj_overflow_a=mj_a,
        warp_error_a=wp_a,
        witness_passed_a=witness_recomputed_a,
        mj_overflow_b=mj_b,
        warp_error_b=wp_b,
        witness_passed_b=witness_recomputed_b,
        contacts_matched=contacts_matched,
    )


