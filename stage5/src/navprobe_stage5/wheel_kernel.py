"""Module-scoped Warp helper kernel for pure-wheel W per-step error-mask accumulation (lazy-imported)."""

from __future__ import annotations

import warp as wp


def accumulate_error_impl(ov_buf: wp.array[wp.int32], step_err: wp.array[wp.int32]) -> None:
    v = ov_buf[0]
    if v != 0:
        step_err[0] = step_err[0] | v


accumulate_error_wp_kernel: object = wp.kernel(accumulate_error_impl)
