"""ABI v2 deterministic overlay loader (ALL_PR) and pure-wheel W observer (lazy Warp import)."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

DEFAULT_PREFIX_LADDER: tuple[int, ...] = (
    1024, 4096, 16384, 65536, 262144, 524288, 1048576, 4194304, 16777216,
)


def compute_pr_bucket_ladder(capacity: int) -> list[int]:
    """Return strictly increasing PR prefix bucket sizes ending at exact capacity C."""
    if capacity <= 0:
        raise ValueError(f"capacity must be > 0, got {capacity}")
    out = [b for b in DEFAULT_PREFIX_LADDER if b < capacity]
    out.append(capacity)
    return out


def round_workspace_slot_bytes(workspace_size: int) -> int:
    """Align an immutable workspace slot to 4 KiB pages."""
    if workspace_size <= 0:
        return 0
    return ((workspace_size + 4095) // 4096) * 4096


class WarpArrayLike(Protocol):
    @property
    def ptr(self) -> int: ...

    @property
    def capacity(self) -> int: ...

    @property
    def size(self) -> int: ...

    def numpy(self) -> NDArray[np.int32]: ...

    def assign(self, src: WarpArrayLike) -> None: ...

    def zero_(self) -> None: ...


class _LaunchDetFn(Protocol):
    def __call__(
        self,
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
    ) -> object: ...


class _AllocScatterFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> list[ScatterBufferTuple]: ...


class _AllocCounterFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _WpZerosFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> WarpArrayLike: ...


class WarpStreamLike(Protocol):
    @property
    def cuda_stream(self) -> int: ...


class WarpScatterTargetLike(Protocol):
    @property
    def target_label(self) -> str: ...

    @property
    def value_dtype(self) -> object: ...

    @property
    def scalar_dtype(self) -> object: ...

    @property
    def reduce_op(self) -> int: ...


class WarpCoreLike(Protocol):
    def wp_cuda_stream_is_capturing(self, stream: int) -> int: ...

    def wp_cuda_stream_get_capture_id(self, stream: int) -> int: ...


class WarpRuntimeLike(Protocol):
    @property
    def core(self) -> WarpCoreLike: ...

    @property
    def captures(self) -> dict[int, object]: ...


ScatterBufferTuple = tuple[WarpArrayLike, WarpArrayLike, WarpArrayLike, int]


class OverlayCDLL:
    """Fail-closed ABI v2 ctypes wrapper around libwarp_det_overlay.so."""

    def __init__(self, so_path: pathlib.Path, expected_sha256: str | None = None) -> None:
        if not so_path.is_file():
            raise FileNotFoundError(f"Overlay library missing: {so_path}")
        self.so_path = so_path
        self.so_sha256 = hashlib.sha256(so_path.read_bytes()).hexdigest()
        if expected_sha256 is not None and self.so_sha256 != expected_sha256:
            raise ValueError(f"Overlay SHA-256 mismatch: {self.so_sha256} != {expected_sha256}")
        lib = ctypes.CDLL(str(so_path))
        self.lib = lib

        lib.wp_overlay_abi_version.argtypes = []
        lib.wp_overlay_abi_version.restype = ctypes.c_int
        self.abi_version = int(lib.wp_overlay_abi_version())
        if self.abi_version != 2:
            raise RuntimeError(
                f"Expected overlay ABI version 2, got {self.abi_version} from {so_path}"
            )

        lib.wp_overlay_set_stream.argtypes = [ctypes.c_uint64]
        lib.wp_overlay_set_stream.restype = None
        lib.wp_overlay_get_last_error.argtypes = []
        lib.wp_overlay_get_last_error.restype = ctypes.c_int
        lib.wp_overlay_clear_last_error.argtypes = []
        lib.wp_overlay_clear_last_error.restype = None
        lib.wp_overlay_ensure_helper_stream.argtypes = []
        lib.wp_overlay_ensure_helper_stream.restype = ctypes.c_int
        lib.wp_overlay_accumulate_error.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.wp_overlay_accumulate_error.restype = ctypes.c_int
        lib.wp_deterministic_sort_reduce_workspace_size.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.wp_deterministic_sort_reduce_workspace_size.restype = ctypes.c_size_t
        lib.wp_overlay_sort_reduce_device_checked.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t,
        ]
        lib.wp_overlay_sort_reduce_device_checked.restype = ctypes.c_int
        lib.wp_deterministic_sort_reduce_captured_device.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.wp_deterministic_sort_reduce_captured_device.restype = ctypes.c_int

    def check_ok(self, label: str, rc: int = 0) -> None:
        err = int(self.lib.wp_overlay_get_last_error())
        if rc != 0 or err != 0:
            self.lib.wp_overlay_clear_last_error()
            raise RuntimeError(f"Overlay error during {label}: rc={rc} last_err={err}")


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

    def fill_(self, _val: int | float) -> None:
        return None

    def zero_(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


@dataclass
class OverlayPRSession:
    """Installs Stage 2A PR deterministic overlay via ABI v2 and captures warp error union."""

    so_path: pathlib.Path
    expected_so_sha256: str
    d_step_error: WarpArrayLike
    _overlay: OverlayCDLL | None = None
    _orig_run_sort_reduce: object = None
    _orig_launch_det: object = None
    _installed: bool = False

    @property
    def overlay(self) -> OverlayCDLL:
        assert self._overlay is not None
        return self._overlay

    def install(self) -> None:
        if self._installed:
            return
        import warp as wp
        import warp._src.deterministic as wdet
        from warp._src import context as wp_ctx

        ov = OverlayCDLL(self.so_path, expected_sha256=self.expected_so_sha256)
        ov.lib.wp_overlay_clear_last_error()
        ov.check_ok("ensure_helper_stream", int(ov.lib.wp_overlay_ensure_helper_stream()))
        self._overlay = ov

        self._orig_run_sort_reduce = wdet.run_sort_reduce
        self._orig_launch_det = wdet.launch_deterministic
        orig_launch: _LaunchDetFn = wdet.launch_deterministic

        ctx_capture_graph: list[object | None] = [None]
        ctx_overflow_buf: list[WarpArrayLike | None] = [None]
        ctx_has_counter: list[bool] = [False]
        step_err_buf = self.d_step_error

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
                pm_obj = getattr(capture_graph, "_stage5_ws_pools", None)
                if not isinstance(pm_obj, dict):
                    pm: dict[int, list[WarpArrayLike]] = {}
                    setattr(capture_graph, "_stage5_ws_pools", pm)
                else:
                    pm = pm_obj
                ws_pool = pm.setdefault(stream_ptr, [])

            for idx, target in enumerate(scatter_targets):
                keys, values, counter, capacity = scatter_buffers[idx]
                record_count = capacity if record_counts is None else record_counts[idx]
                dest_arr = dest_arrays[idx]
                if dest_arr is None or record_count <= 0:
                    continue

                scalar_type_id = int(wdet.warp_scalar_type_to_id(target.scalar_dtype))
                components = int(getattr(target.value_dtype, "_length_", 1))
                buckets = (
                    compute_pr_bucket_ladder(int(capacity))
                    if use_captured_cond
                    else [int(record_count)]
                )

                ws_size = 0
                for b_sz in buckets:
                    ws_b = int(
                        ov.lib.wp_deterministic_sort_reduce_workspace_size(
                            int(b_sz),
                            int(target.reduce_op),
                            scalar_type_id,
                            components,
                            det_mode_id,
                        )
                    )
                    ov.check_ok("workspace_size")
                    if ws_b > ws_size:
                        ws_size = ws_b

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
                            workspace = wp.empty(
                                shape=(alloc_bytes,), dtype=wp.uint8, device=device
                            )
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
                len(rt.captures) > 0
                and rt.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
            )
            cap_graph: object | None = None
            if stream_is_capturing:
                cap_id = rt.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
                cap_graph = rt.captures.get(cap_id)

            prev = (ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0])
            ctx_capture_graph[0] = cap_graph
            ctx_has_counter[0] = bool(getattr(det_meta, "counter_targets", ()))
            ctx_overflow_buf[0] = None

            orig_alloc_scatter: _AllocScatterFn = wdet.allocate_scatter_buffers
            orig_wp_zeros: _WpZerosFn = getattr(wp, "zeros")

            def hooked_wp_zeros(*z_args: object, **z_kwargs: object) -> WarpArrayLike:
                arr: WarpArrayLike = orig_wp_zeros(*z_args, **z_kwargs)
                if z_kwargs.get("shape") == (1,) and z_kwargs.get("dtype") == wp.int32:
                    ctx_overflow_buf[0] = arr
                return arr

            def hooked_alloc_scatter(
                *a_args: object, **a_kwargs: object
            ) -> list[ScatterBufferTuple]:
                bufs = orig_alloc_scatter(*a_args, **a_kwargs)
                if stream_is_capturing:
                    return [
                        (_SkipFullFillProxy(k), _SkipFullFillProxy(v), c, cap)
                        for k, v, c, cap in bufs
                    ]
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
                if stream_is_capturing and ctx_overflow_buf[0] is not None:
                    ov.lib.wp_overlay_set_stream(int(stream.cuda_stream))
                    rc_acc = int(
                        ov.lib.wp_overlay_accumulate_error(
                            int(ctx_overflow_buf[0].ptr), int(step_err_buf.ptr)
                        )
                    )
                    ov.check_ok("accumulate_error", rc_acc)
                return res
            finally:
                setattr(wdet, "allocate_scatter_buffers", orig_alloc_scatter)
                setattr(wp, "zeros", orig_wp_zeros)
                ctx_capture_graph[0], ctx_overflow_buf[0], ctx_has_counter[0] = prev

        setattr(wdet, "run_sort_reduce", wrapped_run_sort_reduce)
        setattr(wdet, "launch_deterministic", wrapped_launch_det)
        self._installed = True

    def read_warp_error_union(self) -> int:
        return int(self.d_step_error.numpy()[0])

    def uninstall(self) -> None:
        if not self._installed:
            return
        import warp._src.deterministic as wdet

        if self._orig_run_sort_reduce is not None:
            setattr(wdet, "run_sort_reduce", self._orig_run_sort_reduce)
        if self._orig_launch_det is not None:
            setattr(wdet, "launch_deterministic", self._orig_launch_det)
        self._installed = False


class PureWheelObserver:
    """Read-only pure-Warp observer for unmodified wheel W (zero .so; binds ONLY genuine overflow_buf)."""

    def __init__(self) -> None:
        import warp as wp

        self.step_error_buf: WarpArrayLike = wp.zeros((1,), dtype=wp.int32)
        self._orig_launch: object = None
        self._installed: bool = False
        self._acc_kernel: object = None

    def install(self) -> None:
        if self._installed:
            return
        import warp as wp
        import warp._src.deterministic as wdet
        from warp._src import context as wp_ctx

        from navprobe_stage5.wheel_kernel import accumulate_error_wp_kernel

        _acc_err: object = accumulate_error_wp_kernel
        self._acc_kernel = _acc_err
        self._orig_launch = wdet.launch_deterministic
        orig_launch: _LaunchDetFn = wdet.launch_deterministic
        obs = self

        def hooked_launch(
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
            orig_zeros: _WpZerosFn = getattr(wp, "zeros")
            orig_alloc_scatter: _AllocCounterFn = wdet.allocate_scatter_buffers
            orig_alloc_counter: _AllocCounterFn = wdet.allocate_counter_buffers
            in_alloc = [0]
            launch_ov: list[WarpArrayLike | None] = [None]

            def h_scatter(*a: object, **kw: object) -> object:
                in_alloc[0] += 1
                try:
                    return orig_alloc_scatter(*a, **kw)
                finally:
                    in_alloc[0] -= 1

            def h_counter(*a: object, **kw: object) -> object:
                in_alloc[0] += 1
                try:
                    return orig_alloc_counter(*a, **kw)
                finally:
                    in_alloc[0] -= 1

            def h_zeros(*a: object, **kw: object) -> WarpArrayLike:
                arr: WarpArrayLike = orig_zeros(*a, **kw)
                if kw.get("shape") == (1,) and kw.get("dtype") == wp.int32 and in_alloc[0] == 0:
                    launch_ov[0] = arr
                return arr

            setattr(wdet, "allocate_scatter_buffers", h_scatter)
            setattr(wdet, "allocate_counter_buffers", h_counter)
            setattr(wp, "zeros", h_zeros)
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
                ov_arr = launch_ov[0]
                if ov_arr is not None:
                    rt = wp_ctx.runtime
                    if (
                        rt is not None
                        and len(rt.captures) > 0
                        and rt.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
                    ):
                        wp.launch(
                            _acc_err,
                            dim=1,
                            inputs=[ov_arr, obs.step_error_buf],
                            device=device,
                            stream=stream,
                        )
                return res
            finally:
                setattr(wdet, "allocate_scatter_buffers", orig_alloc_scatter)
                setattr(wdet, "allocate_counter_buffers", orig_alloc_counter)
                setattr(wp, "zeros", orig_zeros)

        setattr(wdet, "launch_deterministic", hooked_launch)
        self._installed = True

    def read_warp_error_union(self) -> int:
        return int(self.step_error_buf.numpy()[0])

    def uninstall(self) -> None:
        if not self._installed:
            return
        import warp._src.deterministic as wdet

        if self._orig_launch is not None:
            setattr(wdet, "launch_deterministic", self._orig_launch)
        self._installed = False
