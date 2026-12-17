"""Read-only pure-Warp observer for the unmodified wheel W (no overlay library; binds only Warp's own overflow buffer)."""

from __future__ import annotations

from navprobe_harness.warp_hooks import (
    LaunchDeterministicFn,
    ScatterBufferTuple,
    WarpArrayLike,
    WarpStreamLike,
    deterministic_module,
    zeros_module,
)


class PureWheelObserver:
    """Accumulates the overflow word of every captured deterministic launch into one step error buffer."""

    def __init__(self) -> None:
        import warp as wp

        self.step_error_buf: WarpArrayLike = wp.zeros((1,), dtype=wp.int32)
        self._orig_launch: LaunchDeterministicFn | None = None
        self._installed: bool = False
        self._acc_kernel: object = None

    def install(self) -> None:
        if self._installed:
            return
        import warp as wp
        from warp._src import context as wp_ctx

        from navprobe_harness.wheel_kernel import accumulate_error_wp_kernel

        wdet = deterministic_module()
        wp_zeros = zeros_module()
        _acc_err: object = accumulate_error_wp_kernel
        self._acc_kernel = _acc_err
        orig_launch = wdet.launch_deterministic
        self._orig_launch = orig_launch
        obs = self

        def hooked_launch(
            kernel: object, hooks: object, user_params: object, bounds: object, device: object,
            stream: WarpStreamLike, max_blocks: object, block_dim: object, det_meta: object,
            fwd_args: object, *, adj_args: object = None, adjoint: bool = False, module_exec: object = None,
        ) -> object:
            orig_zeros = wp_zeros.zeros
            orig_alloc_scatter = wdet.allocate_scatter_buffers
            orig_alloc_counter = wdet.allocate_counter_buffers
            in_alloc = [0]
            launch_ov: list[WarpArrayLike | None] = [None]

            def h_scatter(*a: object, **kw: object) -> list[ScatterBufferTuple]:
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
                arr = orig_zeros(*a, **kw)
                if kw.get("shape") == (1,) and kw.get("dtype") == wp.int32 and in_alloc[0] == 0:
                    launch_ov[0] = arr
                return arr

            wdet.allocate_scatter_buffers = h_scatter
            wdet.allocate_counter_buffers = h_counter
            wp_zeros.zeros = h_zeros
            try:
                res = orig_launch(
                    kernel, hooks, user_params, bounds, device, stream, max_blocks, block_dim,
                    det_meta, fwd_args, adj_args=adj_args, adjoint=adjoint, module_exec=module_exec,
                )
                ov_arr = launch_ov[0]
                if ov_arr is not None:
                    rt = wp_ctx.runtime
                    if rt is not None and len(rt.captures) > 0 and rt.core.wp_cuda_stream_is_capturing(stream.cuda_stream):
                        wp.launch(_acc_err, dim=1, inputs=[ov_arr, obs.step_error_buf], device=device, stream=stream)
                return res
            finally:
                wdet.allocate_scatter_buffers = orig_alloc_scatter
                wdet.allocate_counter_buffers = orig_alloc_counter
                wp_zeros.zeros = orig_zeros

        wdet.launch_deterministic = hooked_launch
        self._installed = True

    def reset_step_error(self) -> None:
        self.step_error_buf.zero_()

    def read_warp_error_union(self) -> int:
        return int(self.step_error_buf.numpy()[0])

    def uninstall(self) -> None:
        if not self._installed:
            return
        wdet = deterministic_module()
        if self._orig_launch is not None:
            wdet.launch_deterministic = self._orig_launch
        self._installed = False
