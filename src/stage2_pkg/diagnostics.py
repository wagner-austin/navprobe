"""Exact 2^-149 integer binary32 diagnostics, active-key histograms, and primitive geometry witnesses."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from stage2_pkg.protocols import NDArrayF32, NDArrayF64, NDArrayI32, NDArrayI64
from stage2_pkg.schema import (
    SIGNED_FLOOR_THRESHOLD_M,
    ActiveKeyHistogramSummary,
    ExactBinary32DestRecord,
    ExactBinary32Summary,
    PrimitiveFloorWitness,
)

GEOM_PLANE = 0
GEOM_HFIELD = 1
GEOM_SPHERE = 2
GEOM_CAPSULE = 3
GEOM_ELLIPSOID = 4
GEOM_CYLINDER = 5
GEOM_BOX = 6
GEOM_MESH = 7

GEOM_TYPE_NAMES: dict[int, str] = {
    0: "plane",
    1: "hfield",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
}


def nearest_rank_quantile(sorted_counts: NDArrayI64, q: float) -> int:
    """1-indexed nearest-rank quantile on a non-empty sorted positive integer array."""
    n = int(sorted_counts.shape[0])
    if n == 0:
        return 0
    idx = max(1, min(n, math.ceil(q * n))) - 1
    return int(sorted_counts[idx])


def analyze_active_keys_and_histogram(
    keys_i64: NDArrayI64,
    e_counter: int,
    capacity: int,
    dest_span: int,
) -> tuple[ActiveKeyHistogramSummary, NDArrayI32, NDArrayI64]:
    """Strictly separate active keys in [0, min(E, C)) from sentinel padding [-1] in [E, C)."""
    e_clamped = max(0, min(e_counter, capacity))
    active_keys = keys_i64[:e_clamped]
    if e_clamped > 0:
        dests_u64 = active_keys.view(np.uint64) >> np.uint64(32)
        dests_i32 = dests_u64.astype(np.int32)
        valid_mask = (active_keys != -1) & (dests_i32 >= 0) & (dests_i32 < dest_span)
        valid_slots = np.nonzero(valid_mask)[0].astype(np.int64)
        valid_dests = dests_i32[valid_mask]
        e_valid = int(valid_dests.shape[0])
        e_invalid = e_clamped - e_valid
    else:
        valid_slots = np.empty((0,), dtype=np.int64)
        valid_dests = np.empty((0,), dtype=np.int32)
        e_valid = 0
        e_invalid = 0

    if e_valid > 0:
        _uniq, counts_raw = np.unique(valid_dests, return_counts=True)
        counts = np.sort(counts_raw.astype(np.int64))
        active_dest_count = int(counts.shape[0])
        sum_counts = int(np.sum(counts))
        p50 = nearest_rank_quantile(counts, 0.50)
        p90 = nearest_rank_quantile(counts, 0.90)
        p99 = nearest_rank_quantile(counts, 0.99)
        max_g = int(counts[-1])
        mean_g = float(sum_counts) / float(active_dest_count)
        max_over_mean = float(max_g) / mean_g
        top1_k = max(1, math.ceil(0.01 * active_dest_count))
        top1_share = float(np.sum(counts[-top1_k:])) / float(sum_counts)
        gt32 = int(np.sum(counts > 32))
        gt128 = int(np.sum(counts > 128))
        gt1024 = int(np.sum(counts > 1024))
    else:
        active_dest_count = 0
        sum_counts = 0
        p50 = p90 = p99 = max_g = 0
        mean_g = max_over_mean = top1_share = 0.0
        top1_k = 0
        gt32 = gt128 = gt1024 = 0

    summary = ActiveKeyHistogramSummary(
        capacity=capacity,
        dest_span=dest_span,
        e_total_counter=e_counter,
        e_valid=e_valid,
        e_invalid_active=e_invalid,
        padding_count=max(0, capacity - e_clamped),
        utilization_pct=round(100.0 * e_clamped / capacity, 6) if capacity > 0 else 0.0,
        active_dest_count=active_dest_count,
        zero_dest_count=max(0, dest_span - active_dest_count),
        sum_active_counts_equals_e_valid=(sum_counts == e_valid),
        p50=p50,
        p90=p90,
        p99=p99,
        max_group=max_g,
        mean_group=round(mean_g, 6),
        max_over_mean=round(max_over_mean, 6),
        top1pct_dest_count=top1_k,
        top1pct_share=round(top1_share, 6),
        groups_gt_32=gt32,
        groups_gt_128=gt128,
        groups_gt_1024=gt1024,
    )
    return summary, valid_dests, valid_slots


def float32_to_exact_scaled_int(bits_u32: int) -> tuple[bool, int, int | None]:
    """Convert raw IEEE-754 binary32 uint32 bits into exact integer multiple of 2^-149."""
    sign = (bits_u32 >> 31) & 1
    exp_bits = (bits_u32 >> 23) & 0xFF
    frac = bits_u32 & 0x7FFFFF
    if exp_bits == 0xFF:
        return False, 0, None
    if exp_bits == 0:
        if frac == 0:
            return True, 0, None
        val = frac
        unbiased_exp = -126 - (23 - (frac.bit_length() - 1))
    else:
        mant = (1 << 23) | frac
        shift = exp_bits - 1
        val = mant << shift
        unbiased_exp = exp_bits - 127
    return True, (-val if sign else val), unbiased_exp


def analyze_exact_binary32_by_dest(
    valid_dests: NDArrayI32,
    values_f32: NDArrayF32,
) -> tuple[ExactBinary32Summary, list[ExactBinary32DestRecord]]:
    """Exact 2^-149 integer per-destination reduction & exponent-span/cancellation diagnostics."""
    n = int(valid_dests.shape[0])
    if n == 0:
        return (
            ExactBinary32Summary(
                dest_groups_analyzed=0,
                finite_nonzero_sum_groups=0,
                exact_zero_sum_groups=0,
                nonfinite_groups=0,
                subnormal_count=0,
                pos_zero_count=0,
                neg_zero_count=0,
                cancellation_status="empty",
            ),
            [],
        )

    vals_1d = np.ascontiguousarray(values_f32, dtype=np.float32).reshape(-1)
    bits_arr = vals_1d.view(np.uint32)

    order = np.argsort(valid_dests, kind="mergesort")
    d_sorted = valid_dests[order]
    b_sorted = bits_arr[order]
    split_pts = np.nonzero(np.diff(d_sorted))[0] + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [n]))

    subnormal_count = 0
    pos_zero_count = 0
    neg_zero_count = 0
    finite_nonzero_groups = 0
    exact_zero_groups = 0
    nonfinite_groups = 0

    global_min_exp: int | None = None
    global_max_exp: int | None = None
    max_exp_span: int | None = None
    max_abs_f: float | None = None
    max_cancel_approx: float | None = None
    max_cancel_num: int | None = None
    max_cancel_den: int | None = None
    max_cancel_dest: int | None = None
    dest_records: list[ExactBinary32DestRecord] = []

    for s_i, e_i in zip(starts.tolist(), ends.tolist(), strict=True):
        dest_id = int(d_sorted[s_i])
        g_sum = 0
        g_abs_sum = 0
        g_nonfinite = False
        g_min_exp: int | None = None
        g_max_exp: int | None = None

        for b_int in b_sorted[s_i:e_i].tolist():
            exp_bits = (b_int >> 23) & 0xFF
            frac = b_int & 0x7FFFFF
            if exp_bits == 0:
                if frac == 0:
                    if b_int == 0x80000000:
                        neg_zero_count += 1
                    else:
                        pos_zero_count += 1
                else:
                    subnormal_count += 1
            fin, scaled_int, uexp = float32_to_exact_scaled_int(b_int)
            if not fin:
                g_nonfinite = True
            else:
                g_sum += scaled_int
                g_abs_sum += abs(scaled_int)
                if uexp is not None:
                    g_min_exp = uexp if g_min_exp is None else min(g_min_exp, uexp)
                    g_max_exp = uexp if g_max_exp is None else max(g_max_exp, uexp)
                    global_min_exp = uexp if global_min_exp is None else min(global_min_exp, uexp)
                    global_max_exp = uexp if global_max_exp is None else max(global_max_exp, uexp)
                fv = abs(float(np.uint32(b_int).view(np.float32)))
                if max_abs_f is None or fv > max_abs_f:
                    max_abs_f = fv

        span: int | None = None
        if g_min_exp is not None and g_max_exp is not None:
            span = g_max_exp - g_min_exp
            if max_exp_span is None or span > max_exp_span:
                max_exp_span = span

        dest_records.append(
            ExactBinary32DestRecord(
                dest_idx=dest_id,
                count=int(e_i - s_i),
                all_finite=not g_nonfinite,
                sum_scaled_int_str=str(g_sum),
                sum_abs_scaled_int_str=str(g_abs_sum),
                min_exp_unbiased=g_min_exp,
                max_exp_unbiased=g_max_exp,
                exp_span=span,
            )
        )

        if g_nonfinite:
            nonfinite_groups += 1
        elif g_sum == 0:
            exact_zero_groups += 1
        else:
            finite_nonzero_groups += 1
            abs_sum_int = abs(g_sum)
            # Exact rational comparison: g_abs_sum / abs_sum_int > max_cancel_num / max_cancel_den
            if max_cancel_num is None or max_cancel_den is None or (g_abs_sum * max_cancel_den > max_cancel_num * abs_sum_int):
                max_cancel_num = g_abs_sum
                max_cancel_den = abs_sum_int
                max_cancel_dest = dest_id
                max_cancel_approx = round(float(g_abs_sum) / float(abs_sum_int), 6)

    if nonfinite_groups > 0:
        status_lit: str = "nonfinite_present"
    elif finite_nonzero_groups > 0:
        status_lit = "finite_nonzero"
    else:
        status_lit = "exact_zero_only"

    summary = ExactBinary32Summary(
        dest_groups_analyzed=int(starts.shape[0]),
        finite_nonzero_sum_groups=finite_nonzero_groups,
        exact_zero_sum_groups=exact_zero_groups,
        nonfinite_groups=nonfinite_groups,
        subnormal_count=subnormal_count,
        pos_zero_count=pos_zero_count,
        neg_zero_count=neg_zero_count,
        min_finite_nonzero_exp=global_min_exp,
        max_finite_nonzero_exp=global_max_exp,
        max_exp_span_within_group=max_exp_span,
        max_abs_val=max_abs_f,
        max_cancellation_ratio_approx=max_cancel_approx,
        max_cancellation_exact_num_str=str(max_cancel_num) if max_cancel_num is not None else None,
        max_cancellation_exact_den_str=str(max_cancel_den) if max_cancel_den is not None else None,
        max_cancellation_dest_idx=max_cancel_dest,
        cancellation_status="nonfinite_present"
        if status_lit == "nonfinite_present"
        else ("finite_nonzero" if status_lit == "finite_nonzero" else "exact_zero_only"),
    )
    return summary, dest_records


def quat_wxyz_to_xmat(quat_wxyz: npt.NDArray[np.floating]) -> NDArrayF64:
    """Convert MuJoCo (w, x, y, z) quaternions [..., 4] to 3x3 rotation matrices [..., 3, 3]."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    out = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def compute_primitive_floor_witness(
    geom_type: NDArrayI32,
    geom_size: NDArrayF64,
    geom_xpos: npt.NDArray[np.floating],
    geom_xmat: npt.NDArray[np.floating],
    body_com_z: npt.NDArray[np.floating],
    threshold_m: float = SIGNED_FLOOR_THRESHOLD_M,
) -> PrimitiveFloorWitness:
    """Exact lowest-point z witness for sphere, capsule, box, cylinder, ellipsoid vs z=0 floor."""
    gx = np.asarray(geom_xpos, dtype=np.float64)
    gm = np.asarray(geom_xmat, dtype=np.float64)
    bz = np.asarray(body_com_z, dtype=np.float64)
    all_geom_finite = bool(np.all(np.isfinite(gx)) and np.all(np.isfinite(gm)) and np.all(np.isfinite(bz)))
    if not all_geom_finite:
        return PrimitiveFloorWitness(
            threshold_m=threshold_m,
            supported_geom_count=0,
            unsupported_geom_types=[],
            all_geom_finite=False,
            min_supported_bottom_z_m=None,
            passed_supported_threshold=False,
            coarse_min_body_com_z_m=float("nan") if False else -999999.0,
            coarse_com_nonnegative=False,
        )

    ngeom = int(geom_type.shape[0])
    supported_count = 0
    unsupported: set[str] = set()
    min_z: float | None = None

    for g in range(ngeom):
        gt = int(geom_type[g])
        if gt == GEOM_PLANE:
            continue
        cz = gx[..., g, 2]
        r20 = gm[..., g, 2, 0]
        r21 = gm[..., g, 2, 1]
        r22 = gm[..., g, 2, 2]
        s0, s1, s2 = float(geom_size[g, 0]), float(geom_size[g, 1]), float(geom_size[g, 2])

        if gt == GEOM_SPHERE:
            ext = np.full_like(cz, s0)
        elif gt == GEOM_CAPSULE:
            ext = s1 * np.abs(r22) + s0
        elif gt == GEOM_BOX:
            ext = s0 * np.abs(r20) + s1 * np.abs(r21) + s2 * np.abs(r22)
        elif gt == GEOM_CYLINDER:
            sin_t = np.sqrt(np.maximum(0.0, 1.0 - r22 * r22))
            ext = s1 * np.abs(r22) + s0 * sin_t
        elif gt == GEOM_ELLIPSOID:
            ext = np.sqrt((s0 * r20) ** 2 + (s1 * r21) ** 2 + (s2 * r22) ** 2)
        else:
            unsupported.add(GEOM_TYPE_NAMES.get(gt, f"unknown_{gt}"))
            continue

        supported_count += 1
        g_min = float(np.min(cz - ext))
        if min_z is None or g_min < min_z:
            min_z = g_min

    coarse_min = float(np.min(bz)) if bz.size > 0 else 0.0
    unsup_list = sorted(unsupported)
    passed = (len(unsup_list) == 0) and (min_z is not None) and (min_z >= threshold_m)
    return PrimitiveFloorWitness(
        threshold_m=threshold_m,
        supported_geom_count=supported_count,
        unsupported_geom_types=unsup_list,
        all_geom_finite=True,
        min_supported_bottom_z_m=round(min_z, 6) if min_z is not None else None,
        passed_supported_threshold=passed,
        coarse_min_body_com_z_m=round(coarse_min, 6),
        coarse_com_nonnegative=(coarse_min >= 0.0),
    )


def count_contacts_by_world(
    contact_worldid: NDArrayI32,
    contact_geom: NDArrayI32,
    nacon: int,
    nworld: int,
    floor_geom_id: int = 0,
) -> tuple[NDArrayI64, NDArrayI64]:
    """Return (total_contacts_per_world, non_floor_pair_contacts_per_world) for S2 box-box verification."""
    tot = np.zeros((nworld,), dtype=np.int64)
    non_floor = np.zeros((nworld,), dtype=np.int64)
    lim = max(0, min(nacon, int(contact_worldid.shape[0])))
    for i in range(lim):
        wid = int(contact_worldid[i])
        if 0 <= wid < nworld:
            tot[wid] += 1
            g0 = int(contact_geom[i, 0])
            g1 = int(contact_geom[i, 1])
            if g0 != floor_geom_id and g1 != floor_geom_id:
                non_floor[wid] += 1
    return tot, non_floor
