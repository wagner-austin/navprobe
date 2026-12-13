"""Raw bit-exact IEEE-754 array-set comparator and Agarwal et al. (2021) rliable seed-level estimators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.schema import (
    ArraySetComparison,
    BootstrapInterval,
    FirstArrayDivergence,
    PairedSeedContrast,
    VariantId,
)

_POS_ZERO_U32: np.uint32 = np.uint32(0x00000000)
_NEG_ZERO_U32: np.uint32 = np.uint32(0x80000000)


def _float32_to_ordered_int64(u32: NDArray[np.uint32]) -> NDArray[np.int64]:
    """Map finite IEEE-754 float32 uint32 bits to monotonic int64 with +0.0 and -0.0 merged at 0."""
    sign_mask = (u32 & np.uint32(0x80000000)) != 0
    mag = (u32 & np.uint32(0x7FFFFFFF)).astype(np.int64)
    return np.where(sign_mask, -mag, mag)


def compare_array_sets(
    arrays_a: Mapping[str, NDArray[np.generic]],
    arrays_b: Mapping[str, NDArray[np.generic]],
    *,
    key_order: Sequence[str] | None = None,
) -> ArraySetComparison:
    """Compare two mappings of contiguous raw arrays bit-for-bit across float32/int/uint/bool dtypes."""
    keys_a = set(arrays_a.keys())
    keys_b = set(arrays_b.keys())
    if keys_a != keys_b:
        missing_b = sorted(keys_a - keys_b)
        missing_a = sorted(keys_b - keys_a)
        raise ValueError(f"Array key mismatch: missing_in_b={missing_b}, missing_in_a={missing_a}")
    ordered_keys = list(key_order) if key_order is not None else sorted(keys_a)
    if set(ordered_keys) != keys_a:
        raise ValueError("key_order does not match array key set")

    total_words = 0
    unequal_words = 0
    signed_zero_diffs = 0
    max_abs_f64 = 0.0
    sum_sq_diff_f64 = 0.0
    max_ulp = 0
    first_div: FirstArrayDivergence | None = None

    for key in ordered_keys:
        a = np.ascontiguousarray(arrays_a[key])
        b = np.ascontiguousarray(arrays_b[key])
        if a.dtype != b.dtype:
            raise ValueError(f"Dtype mismatch for {key}: {a.dtype} != {b.dtype}")
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch for {key}: {a.shape} != {b.shape}")

        total_words += int(a.size)
        if a.dtype == np.dtype("<f4"):
            ua = a.view(np.uint32)
            ub = b.view(np.uint32)
            diff_mask = ua != ub
            n_neq = int(np.count_nonzero(diff_mask))
            unequal_words += n_neq

            sz_mask = ((ua == _POS_ZERO_U32) & (ub == _NEG_ZERO_U32)) | (
                (ua == _NEG_ZERO_U32) & (ub == _POS_ZERO_U32)
            )
            signed_zero_diffs += int(np.count_nonzero(sz_mask))

            a_f64 = a.astype(np.float64)
            b_f64 = b.astype(np.float64)
            both_fin = np.isfinite(a_f64) & np.isfinite(b_f64)
            if bool(np.any(both_fin)):
                d_f64 = a_f64[both_fin] - b_f64[both_fin]
                abs_d = np.abs(d_f64)
                m_abs = float(np.max(abs_d))
                if m_abs > max_abs_f64:
                    max_abs_f64 = m_abs
                sum_sq_diff_f64 += float(np.sum(d_f64 * d_f64))
                oa = _float32_to_ordered_int64(ua[both_fin])
                ob = _float32_to_ordered_int64(ub[both_fin])
                m_ulp = int(np.max(np.abs(oa - ob)))
                if m_ulp > max_ulp:
                    max_ulp = m_ulp
            if n_neq > 0 and first_div is None:
                flat_idx = int(np.flatnonzero(diff_mask.reshape(-1))[0])
                coord = tuple(int(c) for c in np.unravel_index(flat_idx, a.shape))
                first_div = FirstArrayDivergence(
                    array_key=key,
                    flat_index=flat_idx,
                    coord=coord,
                    dtype=str(a.dtype),
                    u32_hex_a=f"0x{int(ua.reshape(-1)[flat_idx]):08x}",
                    u32_hex_b=f"0x{int(ub.reshape(-1)[flat_idx]):08x}",
                    val_a=float(a.reshape(-1)[flat_idx]),
                    val_b=float(b.reshape(-1)[flat_idx]),
                )
        else:
            diff_mask = a != b
            n_neq = int(np.count_nonzero(diff_mask))
            unequal_words += n_neq
            if n_neq > 0:
                d_f64 = a.astype(np.float64) - b.astype(np.float64)
                m_abs = float(np.max(np.abs(d_f64)))
                if m_abs > max_abs_f64:
                    max_abs_f64 = m_abs
                sum_sq_diff_f64 += float(np.sum(d_f64 * d_f64))
                if first_div is None:
                    flat_idx = int(np.flatnonzero(diff_mask.reshape(-1))[0])
                    coord = tuple(int(c) for c in np.unravel_index(flat_idx, a.shape))
                    first_div = FirstArrayDivergence(
                        array_key=key,
                        flat_index=flat_idx,
                        coord=coord,
                        dtype=str(a.dtype),
                        u32_hex_a=None,
                        u32_hex_b=None,
                        val_a=float(a.reshape(-1)[flat_idx]),
                        val_b=float(b.reshape(-1)[flat_idx]),
                    )

    return ArraySetComparison(
        exact_match=(unequal_words == 0),
        compared_arrays=len(ordered_keys),
        compared_words=total_words,
        unequal_words=unequal_words,
        signed_zero_diff_count=signed_zero_diffs,
        max_abs_diff_f64=max_abs_f64,
        l2_diff_f64=math.sqrt(sum_sq_diff_f64),
        max_ulp_distance=max_ulp,
        first_divergence=first_div,
    )


def load_npz_arrays(path: str) -> dict[str, NDArray[np.generic]]:
    """Load an NPZ archive with allow_pickle=False into contiguous arrays."""
    with np.load(path, allow_pickle=False) as zf:
        return {k: np.ascontiguousarray(zf[k]) for k in zf.files}


def compute_iqm(values: Sequence[float]) -> float:
    """Compute exact 25%-trimmed interquartile mean (Agarwal et al., 2021 / scipy trim_mean(0.25))."""
    if not values:
        raise ValueError("Cannot compute IQM of empty sequence")
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = int(arr.shape[0])
    # Exact fractional 25% trimming matching rliable / weighted middle 50%:
    # For each order statistic i in 0..n-1 spanning [i/n, (i+1)/n], weight is overlap with [0.25, 0.75].
    total_w = 0.0
    total_v = 0.0
    for i in range(n):
        lo = i / n
        hi = (i + 1) / n
        ov = max(0.0, min(hi, 0.75) - max(lo, 0.25))
        if ov > 0.0:
            total_w += ov
            total_v += ov * float(arr[i])
    return total_v / total_w


def compute_sample_sd(values: Sequence[float]) -> float:
    """Compute unbiased sample standard deviation (ddof=1 if len >= 2 else 0.0)."""
    if not values:
        raise ValueError("Cannot compute sample SD of empty sequence")
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.std(arr, ddof=1))


def compute_iqr(values: Sequence[float]) -> float:
    """Compute interquartile range Q3 - Q1 (linear interpolation)."""
    if not values:
        raise ValueError("Cannot compute IQR of empty sequence")
    arr = np.asarray(values, dtype=np.float64)
    q1 = float(np.percentile(arr, 25.0))
    q3 = float(np.percentile(arr, 75.0))
    return q3 - q1


def bootstrap_stat_95ci(
    values: Sequence[float],
    stat_name: str,
    *,
    num_resamples: int,
    bootstrap_seed: int,
) -> BootstrapInterval:
    """Deterministic percentile bootstrap 95% CI over independent seed scores (r0 only)."""
    if not values:
        raise ValueError("Cannot bootstrap empty values")
    if num_resamples <= 0:
        raise ValueError(f"num_resamples must be > 0, got {num_resamples}")
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])

    def _eval_one(sample: NDArray[np.float64]) -> float:
        if stat_name == "mean":
            return float(np.mean(sample))
        if stat_name == "median":
            return float(np.median(sample))
        if stat_name == "iqm":
            return compute_iqm([float(x) for x in sample.tolist()])
        raise ValueError(f"Unsupported bootstrap stat_name: {stat_name!r}")

    point = _eval_one(arr)
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed))
    idx = rng.integers(0, n, size=(num_resamples, n))
    samples = arr[idx]

    if stat_name == "mean":
        boot = np.mean(samples, axis=1)
    elif stat_name == "median":
        boot = np.median(samples, axis=1)
    elif stat_name == "iqm":
        sorted_s = np.sort(samples, axis=1)
        weights = np.zeros(n, dtype=np.float64)
        for i in range(n):
            weights[i] = max(0.0, min((i + 1) / n, 0.75) - max(i / n, 0.25))
        weights /= np.sum(weights)
        boot = sorted_s @ weights
    else:
        raise ValueError(f"Unsupported bootstrap stat_name: {stat_name!r}")

    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    return BootstrapInterval(estimate=point, ci_low_95=ci_lo, ci_high_95=ci_hi)


def compute_paired_seed_contrast(
    *,
    contrast_id: str,
    variant_a: VariantId,
    variant_b: VariantId,
    returns_a_r0: Sequence[float],
    returns_b_r0: Sequence[float],
    num_resamples: int,
    bootstrap_seed: int,
) -> PairedSeedContrast:
    """Compute paired per-seed contrast (variant_a - variant_b) on r0 independent seeds."""
    if len(returns_a_r0) != len(returns_b_r0) or not returns_a_r0:
        raise ValueError("Paired contrast requires equal non-empty per-seed return sequences")
    diffs = tuple(float(a - b) for a, b in zip(returns_a_r0, returns_b_r0, strict=True))
    mean_ci = bootstrap_stat_95ci(
        diffs, "mean", num_resamples=num_resamples, bootstrap_seed=bootstrap_seed
    )
    med_ci = bootstrap_stat_95ci(
        diffs, "median", num_resamples=num_resamples, bootstrap_seed=bootstrap_seed + 1
    )
    return PairedSeedContrast(
        contrast_id=contrast_id,
        variant_a=variant_a,
        variant_b=variant_b,
        per_seed_diffs_r0=diffs,
        mean_diff=mean_ci,
        median_diff=med_ci,
    )
