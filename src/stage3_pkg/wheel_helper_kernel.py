"""Non-deterministic dim=1 pure-Warp helper kernels for unmodified wheel W per-step error-mask witnesses."""

from __future__ import annotations

import warp as wp


@wp.kernel
def accumulate_error_wp_kernel(
    ov_buf: wp.array[wp.int32],
    step_error_buf: wp.array[wp.int32],
) -> None:
    v = ov_buf[0]
    if v != 0:
        step_error_buf[0] = step_error_buf[0] | v


@wp.kernel
def record_wheel_step_witness_wp_kernel(
    mj_overflow: wp.array[wp.int32],
    nworld: int,
    wp_step_err: wp.array[wp.int32],
    mj_hist: wp.array[wp.int32],
    wp_hist: wp.array[wp.int32],
    step_cursor: wp.array[wp.int32],
    max_steps: int,
) -> None:
    s = step_cursor[0]
    mj_or = wp.int32(0)
    for w in range(nworld):
        v = mj_overflow[w]
        if v != 0:
            mj_or = mj_or | v
            mj_overflow[w] = 0
    wp_v = wp_step_err[0]
    if wp_v != 0:
        wp_step_err[0] = 0
    if s >= 0 and s < max_steps:
        mj_hist[s] = mj_or
        wp_hist[s] = wp_v
    step_cursor[0] = s + 1
