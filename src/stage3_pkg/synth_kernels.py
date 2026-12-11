"""Warp @wp.kernel GPU DSL definitions for Stage 3A composite test and pure-wheel overflow accumulation."""

from __future__ import annotations

import warp as wp

wp.set_module_options({"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 1})


@wp.kernel
def synth_spatial_vec_scatter_kernel(
    n_emit: wp.array[wp.int32],
    in_dests: wp.array[wp.int32],
    in_vals: wp.array[wp.spatial_vectorf],
    out_dest: wp.array[wp.spatial_vectorf],
) -> None:
    tid = wp.tid()
    if tid < n_emit[0]:
        wp.atomic_add(out_dest, in_dests[tid], in_vals[tid])


@wp.kernel
def accumulate_error_wp_kernel(
    ov_buf: wp.array[wp.int32],
    step_error_buf: wp.array[wp.int32],
) -> None:
    v = ov_buf[0]
    if v != 0:
        step_error_buf[0] = step_error_buf[0] | v
