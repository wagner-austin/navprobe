"""Stage 2A OverlaySession runtime hooks (W untouched sort-reduce; U/E/P/R/PR via ABI v2 overlay)."""

from __future__ import annotations

import ctypes
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from stage2_pkg.overlay_abi import (
    DEFAULT_PREFIX_LADDER,
    CaptureBranchStat,
    EagerCaptureRecord,
    GraphObserverState,
    OverlayCDLL,
    SiteMeta,
    compute_bucket_ladder,
    inspect_retained_graph_buffers,
    round_workspace_slot_bytes,
    summarize_observe_history,
)
from stage2_pkg.protocols import (
    RunSortReduceFn,
    ScatterBufferTuple,
    WarpArrayProto,
    WarpDetMetaProto,
    WarpGraphProto,
    WarpKernelProto,
    WarpRuntimeProto,
    WarpScatterTargetProto,
    WarpStreamProto,
)
from stage2_pkg.schema import VariantId
import numpy.typing as npt
import warp as wp

__all__ = [
    "DEFAULT_PREFIX_LADDER",
    "CaptureBranchStat",
    "EagerCaptureRecord",
    "GraphObserverState",
    "OverlayCDLL",
    "OverlaySession",
    "SiteMeta",
    "compute_bucket_ladder",
    "inspect_retained_graph_buffers",
    "round_workspace_slot_bytes",
    "summarize_observe_history",
]


class _SkipFullFillProxy:
    """Wraps keys/values Warp arrays during P/PR capture pre-reset ONLY to skip full-C fill_(-1)/zero_()."""

    def __init__(self, inner: WarpArrayProto) -> None:
        self._inner = inner

    @property
    def ptr(self) -> int:
        return self._inner.ptr

    @property
    def capacity(self) -> int:
        return self._inner.capacity

    def numpy(self) -> npt.NDArray[np.generic]:
        return self._inner.numpy()

    def assign(self, src: WarpArrayProto) -> None:
        self._inner.assign(src)

    def fill_(self, _val: int | float) -> None:
        return None

    def zero_(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


@dataclass
class OverlaySession:
    """Installs and manages the active Stage 2 variant (W untouched sort-reduce; U/E/P/R/PR via ABI v2)."""

    variant: VariantId
    so_path: pathlib.Path
    observer: GraphObserverState | None = None
    eager_captures: list[EagerCaptureRecord] | None = None
    current_step_idx: int = 0
    capture_branch_stats: list[CaptureBranchStat] = field(default_factory=list)
    workspace_reuse_hits: int = 0
    workspace_reuse_misses: int = 0
    _overlay: OverlayCDLL | None = None
    _orig_run_sort_reduce: object = None
    _orig_launch_det: object = None
    _installed: bool = False
    _eager_inv_counter: int = 0

    @property
    def overlay(self) -> OverlayCDLL:
        assert self._overlay is not None
        return self._overlay

    def install(self) -> None:
        if self._installed:
            return
        import warp as wp
        import warp._src.deterministic as wdet

        self._overlay = OverlayCDLL(self.so_path)
        self._overlay.lib.wp_overlay_clear_last_error()
        rc = int(self._overlay.lib.wp_overlay_ensure_helper_stream())
        self._overlay.check_ok("ensure_helper_stream", rc)

        self._orig_run_sort_reduce = wdet.run_sort_reduce
        self._orig_launch_det = wdet.launch_deterministic

        session = self
        orig_run: RunSortReduceFn = wdet.run_sort_reduce
        orig_launch = wdet.launch_deterministic

        ctx_kernel_key: list[str] = ["unknown"]
        ctx_capture_graph: list[WarpGraphProto | None] = [None]
        ctx_overflow_buf: list[WarpArrayProto | None] = [None]
        ctx_has_counter: list[bool] = [False]

        def wrapped_run_sort_reduce(
            runtime: WarpRuntimeProto,
            scatter_targets: Sequence[WarpScatterTargetProto],
            scatter_buffers: Sequence[ScatterBufferTuple],
            dest_arrays: Sequence[WarpArrayProto | None],
            device: wp.Device | str | None,
            determinism_mode: int,
            record_counts: Sequence[int] | None = None,
            stream_is_capturing: bool = False,
        ) -> list[WarpArrayProto]:
            stream: WarpStreamProto = wp.get_stream(device)
            stream_ptr = int(stream.cuda_stream)
            capture_graph = ctx_capture_graph[0]
            overflow_buf = ctx_overflow_buf[0]
            kernel_key = ctx_kernel_key[0]
            has_counter_targets = ctx_has_counter[0]

            if session.eager_captures is not None and not stream_is_capturing:
                ov_word = int(overflow_buf.numpy()[0]) if overflow_buf is not None else 0
                for idx, target in enumerate(scatter_targets):
                    keys, values, counter, capacity = scatter_buffers[idx]
                    dest_arr = dest_arrays[idx]
                    if dest_arr is None:
                        continue
                    e_val = int(counter.numpy()[0])
                    dest_span = int(wdet._det_dest_size_elements(dest_arr))
                    components = int(getattr(target.value_dtype, "_length_", 1))
                    k_copy = np.asarray(keys.numpy()[: min(max(e_val, 0), capacity)], dtype=np.int64).copy()
                    v_copy = np.asarray(values.numpy()[: min(max(e_val, 0), capacity)]).copy()
                    session._eager_inv_counter += 1
                    session.eager_captures.append(
                        EagerCaptureRecord(
                            step_idx=session.current_step_idx,
                            invocation_idx=session._eager_inv_counter,
                            kernel_key=kernel_key,
                            target_label=str(target.target_label),
                            capacity=int(capacity),
                            dest_span=dest_span,
                            e_counter=e_val,
                            overflow_word=ov_word,
                            components=components,
                            scalar_dtype=str(target.scalar_dtype),
                            keys_i64=k_copy,
                            values_raw=v_copy,
                        )
                    )

            if session.variant == "W":
                ws_list: list[WarpArrayProto] = list(
                    orig_run(
                        runtime,
                        scatter_targets,
                        scatter_buffers,
                        dest_arrays,
                        device,
                        determinism_mode,
                        record_counts=record_counts,
                        stream_is_capturing=stream_is_capturing,
                    )
                )
                return ws_list

            ov_cdll = session.overlay
            ov_lib = ov_cdll.lib
            ov_lib.wp_overlay_set_stream(stream_ptr)

            workspaces: list[WarpArrayProto] = []
            determinism_mode_id = int(determinism_mode)
            use_reuse = (
                session.variant in ("R", "PR")
                and stream_is_capturing
                and capture_graph is not None
                and not has_counter_targets
            )
            use_captured_cond = session.variant in ("E", "P", "PR") and stream_is_capturing
            do_tail_fill = 1 if session.variant in ("P", "PR") else 0

            in_use_slot_ids: set[int] = set()
            ws_pool: list[WarpArrayProto] | None = None
            if use_reuse and capture_graph is not None:
                pool_map_obj: object = getattr(capture_graph, "_stage2_ws_pools", None)
                if not isinstance(pool_map_obj, dict):
                    pool_map: dict[int, list[WarpArrayProto]] = {}
                    setattr(capture_graph, "_stage2_ws_pools", pool_map)
                else:
                    pool_map = pool_map_obj
                ws_pool = pool_map.setdefault(stream_ptr, [])

            for idx, target in enumerate(scatter_targets):
                keys, values, counter, capacity = scatter_buffers[idx]
                record_count = capacity if record_counts is None else record_counts[idx]
                dest_arr = dest_arrays[idx]
                if dest_arr is None or record_count <= 0:
                    continue

                scalar_type_id = int(wdet.warp_scalar_type_to_id(target.scalar_dtype))
                components = int(getattr(target.value_dtype, "_length_", 1))
                buckets: list[int] = (
                    compute_bucket_ladder(int(capacity), session.variant) if use_captured_cond else [int(record_count)]
                )

                workspace_size = 0
                for b_sz in buckets:
                    ws_b = int(
                        ov_lib.wp_deterministic_sort_reduce_workspace_size(
                            int(b_sz),
                            int(target.reduce_op),
                            scalar_type_id,
                            components,
                            determinism_mode_id,
                        )
                    )
                    ov_cdll.check_ok("workspace_size")
                    if ws_b > workspace_size:
                        workspace_size = ws_b

                workspace: WarpArrayProto
                reused_slot = False
                if ws_pool is not None:
                    best_slot: WarpArrayProto | None = None
                    best_cap = -1
                    for slot in ws_pool:
                        if id(slot) in in_use_slot_ids:
                            continue
                        scap = int(slot.capacity)
                        if scap >= workspace_size and (best_slot is None or scap < best_cap):
                            best_slot = slot
                            best_cap = scap
                    if best_slot is not None:
                        workspace = best_slot
                        in_use_slot_ids.add(id(workspace))
                        session.workspace_reuse_hits += 1
                        reused_slot = True
                    else:
                        alloc_bytes = round_workspace_slot_bytes(workspace_size)
                        with wdet.det_buffer_allocation_scope(device, stream_is_capturing):
                            workspace = wp.empty(shape=(alloc_bytes,), dtype=wp.uint8, device=device)
                        ws_pool.append(workspace)
                        in_use_slot_ids.add(id(workspace))
                        workspaces.append(workspace)
                        session.workspace_reuse_misses += 1
                else:
                    with wdet.det_buffer_allocation_scope(device, stream_is_capturing):
                        workspace = wp.empty(shape=(workspace_size,), dtype=wp.uint8, device=device)
                    workspaces.append(workspace)

                dest_size_elements = int(wdet._det_dest_size_elements(dest_arr))
                d_sel_ptr = 0
                site_id = -1
                if stream_is_capturing and session.observer is not None:
                    site_id = len(session.observer.sites_meta)
                    session.observer.sites_meta.append(
                        SiteMeta(
                            site_id=site_id,
                            kernel_key=kernel_key,
                            target_label=str(target.target_label),
                            capacity=int(capacity),
                            dest_span=dest_size_elements,
                            buckets=tuple(buckets),
                        )
                    )
                    if session.observer.d_hist_e is not None and capture_graph is not None and use_captured_cond:
                        with wdet.det_buffer_allocation_scope(device, stream_is_capturing):
                            d_sel: WarpArrayProto = wp.empty(shape=(1,), dtype=wp.int32, device=device)
                            d_sel.zero_()
                        session.observer.d_selected_buckets.append(d_sel)
                        capture_graph._deterministic_buffer_refs.append(d_sel)
                        d_sel_ptr = int(d_sel.ptr)

                d_step_err_ptr = (
                    int(session.observer.d_step_error.ptr) if (session.observer is not None and stream_is_capturing) else 0
                )

                if use_captured_cond:
                    c_buckets = (ctypes.c_int * len(buckets))(*buckets)
                    rc_cap = int(
                        ov_lib.wp_deterministic_sort_reduce_captured_device(
                            int(keys.ptr),
                            int(values.ptr),
                            int(capacity),
                            int(counter.ptr),
                            int(overflow_buf.ptr) if overflow_buf is not None else 0,
                            d_step_err_ptr,
                            int(dest_arr.ptr),
                            dest_size_elements,
                            int(target.reduce_op),
                            scalar_type_id,
                            components,
                            determinism_mode_id,
                            int(workspace.ptr),
                            int(workspace.capacity),
                            c_buckets,
                            len(buckets),
                            do_tail_fill,
                            d_sel_ptr,
                        )
                    )
                    ov_cdll.check_ok("sort_reduce_captured", rc_cap)
                else:
                    rc_dev = int(
                        ov_lib.wp_overlay_sort_reduce_device_checked(
                            int(keys.ptr),
                            int(values.ptr),
                            int(record_count),
                            int(dest_arr.ptr),
                            dest_size_elements,
                            int(target.reduce_op),
                            scalar_type_id,
                            components,
                            determinism_mode_id,
                            int(workspace.ptr),
                            int(workspace.capacity),
                        )
                    )
                    ov_cdll.check_ok("sort_reduce_device", rc_dev)

                if (
                    stream_is_capturing
                    and session.observer is not None
                    and session.observer.d_hist_e is not None
                    and session.observer.d_hist_site is not None
                    and session.observer.d_hist_step is not None
                    and session.observer.d_hist_cap is not None
                    and session.observer.d_hist_ov is not None
                    and session.observer.d_hist_sel_b is not None
                    and session.observer.d_cursor is not None
                ):
                    rc_obs = int(
                        ov_lib.wp_overlay_observe_record(
                            site_id,
                            int(capacity),
                            int(counter.ptr),
                            int(overflow_buf.ptr) if overflow_buf is not None else 0,
                            int(session.observer.d_step_cursor.ptr) if session.observer.d_step_cursor is not None else 0,
                            d_sel_ptr,
                            int(session.observer.d_hist_site.ptr),
                            int(session.observer.d_hist_step.ptr),
                            int(session.observer.d_hist_e.ptr),
                            int(session.observer.d_hist_cap.ptr),
                            int(session.observer.d_hist_ov.ptr),
                            int(session.observer.d_hist_sel_b.ptr),
                            int(session.observer.d_cursor.ptr),
                            int(session.observer.max_entries),
                        )
                    )
                    ov_cdll.check_ok("observe_record", rc_obs)

                if stream_is_capturing:
                    session.capture_branch_stats.append(
                        CaptureBranchStat(
                            site_id=site_id,
                            kernel_key=kernel_key,
                            target_label=str(target.target_label),
                            capacity=int(capacity),
                            buckets=tuple(buckets),
                            num_branches=len(buckets) if use_captured_cond else 0,
                            workspace_size_bytes=workspace_size,
                            allocated_slot_bytes=int(workspace.capacity),
                            workspace_ptr=int(workspace.ptr),
                            stream_ptr=stream_ptr,
                            reused_slot=reused_slot,
                        )
                    )

            return workspaces

        def wrapped_launch_det(
            kernel: WarpKernelProto,
            hooks: object,
            user_params: object,
            bounds: object,
            device: wp.Device | str | None,
            stream: WarpStreamProto,
            max_blocks: object,
            block_dim: object,
            det_meta: WarpDetMetaProto,
            fwd_args: object,
            *,
            adj_args: object = None,
            adjoint: bool = False,
            module_exec: object = None,
        ) -> object:
            from warp._src import context as warp_context

            rt_obj = warp_context.runtime
            assert rt_obj is not None
            runtime: WarpRuntimeProto = rt_obj
            stream_is_capturing = bool(
                len(runtime.captures) > 0 and runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
            )
            capture_graph: WarpGraphProto | None = None
            if stream_is_capturing:
                cap_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                capture_graph = runtime.captures.get(cap_id)

            prev = (ctx_kernel_key[0], ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0])
            ctx_kernel_key[0] = str(getattr(kernel, "key", "unknown"))
            ctx_capture_graph[0] = capture_graph
            ctx_has_counter[0] = bool(getattr(det_meta, "counter_targets", ()))
            ctx_overflow_buf[0] = None

            orig_alloc_scatter = wdet.allocate_scatter_buffers
            orig_wp_zeros_fn = getattr(wp, "zeros")

            def hooked_wp_zeros(*z_args: object, **z_kwargs: object) -> WarpArrayProto:
                arr: WarpArrayProto = orig_wp_zeros_fn(*z_args, **z_kwargs)
                if z_kwargs.get("shape") == (1,) and z_kwargs.get("dtype") == wp.int32:
                    ctx_overflow_buf[0] = arr
                return arr

            def hooked_alloc_scatter(*a_args: object, **a_kwargs: object) -> list[ScatterBufferTuple]:
                bufs: list[ScatterBufferTuple] = orig_alloc_scatter(*a_args, **a_kwargs)
                if session.variant in ("P", "PR") and stream_is_capturing:
                    wrapped_bufs: list[ScatterBufferTuple] = []
                    for k, v, c, cap in bufs:
                        wrapped_bufs.append((_SkipFullFillProxy(k), _SkipFullFillProxy(v), c, cap))
                    return wrapped_bufs
                return bufs

            setattr(wdet, "allocate_scatter_buffers", hooked_alloc_scatter)
            setattr(wp, "zeros", hooked_wp_zeros)
            try:
                res = orig_launch(
                    kernel,
                    hooks,
                    user_params,
                    bounds,
                    device,
                    stream,
                    max_blocks,
                    block_dim,
                    det_meta,
                    fwd_args,
                    adj_args=adj_args,
                    adjoint=adjoint,
                    module_exec=module_exec,
                )
                if stream_is_capturing and session.observer is not None and ctx_overflow_buf[0] is not None:
                    ov_cdll = session.overlay
                    ov_cdll.lib.wp_overlay_set_stream(int(stream.cuda_stream))
                    rc_acc = int(
                        ov_cdll.lib.wp_overlay_accumulate_error(
                            int(ctx_overflow_buf[0].ptr),
                            int(session.observer.d_step_error.ptr),
                        )
                    )
                    ov_cdll.check_ok("accumulate_error_post_launch", rc_acc)
                return res
            finally:
                setattr(wdet, "allocate_scatter_buffers", orig_alloc_scatter)
                setattr(wp, "zeros", orig_wp_zeros_fn)
                ctx_kernel_key[0], ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0] = prev

        setattr(wdet, "run_sort_reduce", wrapped_run_sort_reduce)
        setattr(wdet, "launch_deterministic", wrapped_launch_det)
        self._installed = True

    def record_step_witness(
        self,
        stream_ptr: int,
        d_mj_overflow_ptr: int,
        nworld: int,
        d_mj_hist_ptr: int,
        d_wp_hist_ptr: int,
        d_step_cursor_ptr: int,
        max_steps: int,
    ) -> None:
        assert self.observer is not None
        ov = self.overlay
        ov.lib.wp_overlay_set_stream(stream_ptr)
        rc = int(
            ov.lib.wp_overlay_record_step_witness(
                d_mj_overflow_ptr,
                nworld,
                int(self.observer.d_step_error.ptr),
                d_mj_hist_ptr,
                d_wp_hist_ptr,
                d_step_cursor_ptr,
                max_steps,
            )
        )
        ov.check_ok("record_step_witness", rc)

    def uninstall(self) -> None:
        if not self._installed:
            return
        import warp._src.deterministic as wdet

        if self._orig_run_sort_reduce is not None:
            setattr(wdet, "run_sort_reduce", self._orig_run_sort_reduce)
        if self._orig_launch_det is not None:
            setattr(wdet, "launch_deterministic", self._orig_launch_det)
        self._installed = False
