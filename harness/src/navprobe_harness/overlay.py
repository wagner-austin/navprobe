"""The Stage 2A PR deterministic overlay session: hooks Warp's sort-reduce onto the ABI v2 overlay.

Warp is imported only when the session is installed, so importing this module needs no GPU.
"""

from __future__ import annotations

import ctypes
import pathlib
import weakref
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_harness.overlay_abi import (
    OverlayCDLL,
    compute_pr_bucket_ladder,
    round_workspace_slot_bytes,
)
from navprobe_harness.warp_hooks import (
    LaunchDeterministicFn,
    RunSortReduceFn,
    ScatterBufferTuple,
    WarpArrayLike,
    WarpRuntimeLike,
    WarpScatterTargetLike,
    WarpStreamLike,
    deterministic_module,
    zeros_module,
)


class _SkipFullFillProxy:
    """Proxy skipping full-C pre-reset fill_(-1)/zero_() during PR graph capture."""

    def __init__(self, inner: WarpArrayLike) -> None:
        self._inner = inner

    @property
    def ptr(self) -> int:
        return self._inner.ptr

    @property
    def capacity(self) -> int:
        return self._inner.capacity

    @property
    def size(self) -> int:
        return self._inner.size

    def numpy(self) -> NDArray[np.int32]:
        return self._inner.numpy()

    def assign(self, src: WarpArrayLike) -> None:
        self._inner.assign(src)

    def fill_(self, _val: float) -> None:
        return None

    def zero_(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


@dataclass
class OverlayPRSession:
    """Installs the Stage 2A PR deterministic overlay via ABI v2 and captures per-step error witnesses."""

    so_path: pathlib.Path
    expected_so_sha256: str
    d_step_error: WarpArrayLike
    _overlay: OverlayCDLL | None = None
    _orig_run_sort_reduce: RunSortReduceFn | None = None
    _orig_launch_det: LaunchDeterministicFn | None = None
    _installed: bool = False

    @property
    def overlay(self) -> OverlayCDLL:
        assert self._overlay is not None
        return self._overlay

    def install(self) -> None:
        if self._installed:
            return
        import warp as wp
        from warp._src import context as wp_ctx

        wdet = deterministic_module()
        wp_zeros = zeros_module()
        ov = OverlayCDLL(self.so_path, expected_sha256=self.expected_so_sha256)
        ov.lib.wp_overlay_clear_last_error()
        ov.check_ok("ensure_helper_stream", int(ov.lib.wp_overlay_ensure_helper_stream()))
        self._overlay = ov

        self._orig_run_sort_reduce = wdet.run_sort_reduce
        orig_launch = wdet.launch_deterministic
        self._orig_launch_det = orig_launch

        ctx_capture_graph: list[object | None] = [None]
        ctx_overflow_buf: list[WarpArrayLike | None] = [None]
        ctx_has_counter: list[bool] = [False]
        step_err_buf = self.d_step_error
        # Workspace slots reused across replays of one captured graph, per stream; an entry
        # lives exactly as long as its graph, without adding an attribute to Warp's object.
        ws_pools_by_graph: weakref.WeakKeyDictionary[object, dict[int, list[WarpArrayLike]]] = (
            weakref.WeakKeyDictionary()
        )

        def wrapped_run_sort_reduce(
            _runtime: WarpRuntimeLike,
            scatter_targets: Sequence[WarpScatterTargetLike],
            scatter_buffers: Sequence[ScatterBufferTuple],
            dest_arrays: Sequence[WarpArrayLike | None],
            device: object,
            determinism_mode: int,
            record_counts: Sequence[int] | None = None,
            stream_is_capturing: bool = False,
        ) -> list[WarpArrayLike]:
            stream: WarpStreamLike = wp.get_stream(device)
            stream_ptr = int(stream.cuda_stream)
            capture_graph = ctx_capture_graph[0]
            overflow_buf = ctx_overflow_buf[0]
            has_counter = ctx_has_counter[0]

            ov.lib.wp_overlay_set_stream(stream_ptr)
            workspaces: list[WarpArrayLike] = []
            det_mode_id = int(determinism_mode)
            use_reuse = stream_is_capturing and capture_graph is not None and not has_counter
            use_captured_cond = stream_is_capturing

            in_use_slot_ids: set[int] = set()
            ws_pool: list[WarpArrayLike] | None = None
            if use_reuse and capture_graph is not None:
                ws_pool = ws_pools_by_graph.setdefault(capture_graph, {}).setdefault(stream_ptr, [])

            for idx, target in enumerate(scatter_targets):
                keys, values, counter, capacity = scatter_buffers[idx]
                record_count = capacity if record_counts is None else record_counts[idx]
                dest_arr = dest_arrays[idx]
                if dest_arr is None or record_count <= 0:
                    continue

                scalar_type_id = int(wdet.warp_scalar_type_to_id(target.scalar_dtype))
                components = int(getattr(target.value_dtype, "_length_", 1))
                buckets = compute_pr_bucket_ladder(int(capacity)) if use_captured_cond else [int(record_count)]

                ws_size = 0
                for b_sz in buckets:
                    ws_b = int(
                        ov.lib.wp_deterministic_sort_reduce_workspace_size(
                            int(b_sz), int(target.reduce_op), scalar_type_id, components, det_mode_id
                        )
                    )
                    ov.check_ok("workspace_size")
                    ws_size = max(ws_size, ws_b)

                workspace: WarpArrayLike
                if ws_pool is not None:
                    best_slot: WarpArrayLike | None = None
                    best_cap = -1
                    for slot in ws_pool:
                        if id(slot) in in_use_slot_ids:
                            continue
                        scap = int(slot.capacity)
                        if scap >= ws_size and (best_slot is None or scap < best_cap):
                            best_slot = slot
                            best_cap = scap
                    if best_slot is not None:
                        workspace = best_slot
                        in_use_slot_ids.add(id(workspace))
                    else:
                        alloc_bytes = round_workspace_slot_bytes(ws_size)
                        with wdet.det_buffer_allocation_scope(device, stream_is_capturing):
                            workspace = wp.empty(shape=(alloc_bytes,), dtype=wp.uint8, device=device)
                        ws_pool.append(workspace)
                        in_use_slot_ids.add(id(workspace))
                        workspaces.append(workspace)
                else:
                    with wdet.det_buffer_allocation_scope(device, stream_is_capturing):
                        workspace = wp.empty(shape=(ws_size,), dtype=wp.uint8, device=device)
                    workspaces.append(workspace)

                dest_span = int(wdet._det_dest_size_elements(dest_arr))
                d_step_err_ptr = int(step_err_buf.ptr) if stream_is_capturing else 0

                if use_captured_cond:
                    c_buckets = (ctypes.c_int * len(buckets))(*buckets)
                    rc_cap = int(
                        ov.lib.wp_deterministic_sort_reduce_captured_device(
                            int(keys.ptr), int(values.ptr), int(capacity), int(counter.ptr),
                            int(overflow_buf.ptr) if overflow_buf is not None else 0,
                            d_step_err_ptr, int(dest_arr.ptr), dest_span,
                            int(target.reduce_op), scalar_type_id, components, det_mode_id,
                            int(workspace.ptr), int(workspace.capacity), c_buckets, len(buckets), 1, 0,
                        )
                    )
                    ov.check_ok("sort_reduce_captured", rc_cap)
                else:
                    rc_dev = int(
                        ov.lib.wp_overlay_sort_reduce_device_checked(
                            int(keys.ptr), int(values.ptr), int(record_count), int(dest_arr.ptr),
                            dest_span, int(target.reduce_op), scalar_type_id, components, det_mode_id,
                            int(workspace.ptr), int(workspace.capacity),
                        )
                    )
                    ov.check_ok("sort_reduce_device", rc_dev)
            return workspaces

        def wrapped_launch_det(
            kernel: object,
            hooks: object,
            user_params: object,
            bounds: object,
            device: object,
            stream: WarpStreamLike,
            max_blocks: object,
            block_dim: object,
            det_meta: object,
            fwd_args: object,
            *,
            adj_args: object = None,
            adjoint: bool = False,
            module_exec: object = None,
        ) -> object:
            rt: WarpRuntimeLike = wp_ctx.runtime
            stream_is_capturing = bool(
                len(rt.captures) > 0 and rt.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
            )
            cap_graph: object | None = None
            if stream_is_capturing:
                cap_id = rt.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                cap_graph = rt.captures.get(cap_id)

            prev = (ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0])
            ctx_capture_graph[0] = cap_graph
            ctx_has_counter[0] = bool(getattr(det_meta, "counter_targets", ()))
            ctx_overflow_buf[0] = None

            orig_alloc_scatter = wdet.allocate_scatter_buffers
            orig_wp_zeros = wp_zeros.zeros

            def hooked_wp_zeros(*z_args: object, **z_kwargs: object) -> WarpArrayLike:
                arr = orig_wp_zeros(*z_args, **z_kwargs)
                if z_kwargs.get("shape") == (1,) and z_kwargs.get("dtype") == wp.int32:
                    ctx_overflow_buf[0] = arr
                return arr

            def hooked_alloc_scatter(*a_args: object, **a_kwargs: object) -> list[ScatterBufferTuple]:
                bufs = orig_alloc_scatter(*a_args, **a_kwargs)
                if stream_is_capturing:
                    return [(_SkipFullFillProxy(k), _SkipFullFillProxy(v), c, cap) for k, v, c, cap in bufs]
                return bufs

            wdet.allocate_scatter_buffers = hooked_alloc_scatter
            wp_zeros.zeros = hooked_wp_zeros
            try:
                res = orig_launch(
                    kernel, hooks, user_params, bounds, device, stream, max_blocks, block_dim,
                    det_meta, fwd_args, adj_args=adj_args, adjoint=adjoint, module_exec=module_exec,
                )
                if stream_is_capturing and ctx_overflow_buf[0] is not None:
                    ov.lib.wp_overlay_set_stream(int(stream.cuda_stream))
                    rc_acc = int(ov.lib.wp_overlay_accumulate_error(int(ctx_overflow_buf[0].ptr), int(step_err_buf.ptr)))
                    ov.check_ok("accumulate_error", rc_acc)
                return res
            finally:
                wdet.allocate_scatter_buffers = orig_alloc_scatter
                wp_zeros.zeros = orig_wp_zeros
                ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0] = prev

        wdet.run_sort_reduce = wrapped_run_sort_reduce
        wdet.launch_deterministic = wrapped_launch_det
        self._installed = True

    def record_step_witness(
        self,
        *,
        stream_ptr: int,
        d_mj_overflow_ptr: int,
        nworld: int,
        d_mj_hist_ptr: int,
        d_wp_hist_ptr: int,
        d_step_cursor_ptr: int,
        max_steps: int,
    ) -> None:
        ov = self.overlay
        ov.lib.wp_overlay_set_stream(stream_ptr)
        rc = int(
            ov.lib.wp_overlay_record_step_witness(
                d_mj_overflow_ptr, nworld, int(self.d_step_error.ptr),
                d_mj_hist_ptr, d_wp_hist_ptr, d_step_cursor_ptr, max_steps,
            )
        )
        ov.check_ok("record_step_witness", rc)

    def read_warp_error_union(self) -> int:
        return int(self.d_step_error.numpy()[0])

    def uninstall(self) -> None:
        if not self._installed:
            return
        wdet = deterministic_module()
        if self._orig_run_sort_reduce is not None:
            wdet.run_sort_reduce = self._orig_run_sort_reduce
        if self._orig_launch_det is not None:
            wdet.launch_deterministic = self._orig_launch_det
        self._installed = False
