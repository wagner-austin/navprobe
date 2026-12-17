"""Warp @wp.kernel GPU DSL definitions for synthetic counterexamples and G2/G3/G7 contract regressions."""

from __future__ import annotations

import warp as wp

wp.set_module_options({"deterministic": wp.DeterministicMode.RUN_TO_RUN, "deterministic_max_records": 1})


@wp.kernel
def synth_scatter_kernel(
    n_emit: wp.array[wp.int32],
    in_dests: wp.array[wp.int32],
    in_vals: wp.array[wp.float32],
    out_dest: wp.array[wp.float32],
) -> None:
    tid = wp.tid()
    if tid < n_emit[0]:
        wp.atomic_add(out_dest, in_dests[tid], in_vals[tid])


@wp.kernel
def synth_two_target_kernel(
    n_emit: wp.array[wp.int32],
    d0: wp.array[wp.int32],
    v0: wp.array[wp.float32],
    d1: wp.array[wp.int32],
    v1: wp.array[wp.float32],
    out0: wp.array[wp.float32],
    out1: wp.array[wp.float32],
) -> None:
    tid = wp.tid()
    if tid < n_emit[0]:
        wp.atomic_add(out0, d0[tid], v0[tid])
        wp.atomic_add(out1, d1[tid], v1[tid])


@wp.kernel
def synth_overflow_kernel(reps: int, out_dest: wp.array[wp.float32]) -> None:
    tid = wp.tid()
    for _i in range(reps):
        wp.atomic_add(out_dest, tid % 8, 1.0)


@wp.kernel
def reg_counter_only_kernel(reps: int, counter_arr: wp.array[wp.int32], out_slots: wp.array[wp.int32]) -> None:
    tid = wp.tid()
    s = wp.int32(0)  # a dynamic kernel variable; a bare 0 would be a constant
    for _i in range(reps):
        s += wp.atomic_add(counter_arr, 0, 1)
    out_slots[tid] = s


@wp.kernel
def reg_while_dec_kernel(cond: wp.array[wp.int32]) -> None:
    c = cond[0]
    if c > 0:
        cond[0] = c - 1


@wp.kernel
def reg_set_mj_ov_step_kernel(step_cnt: wp.array[wp.int32], target_step: int, mj_ov: wp.array[wp.int32]) -> None:
    if step_cnt[0] == target_step:
        mj_ov[0] = 4
    else:
        mj_ov[0] = 0
