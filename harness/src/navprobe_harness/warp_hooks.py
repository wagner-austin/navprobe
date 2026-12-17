"""Typed views of the Warp internals the overlay and the pure-wheel observer replace.

Warp ships no type information, so its modules arrive untyped. Each hook site binds the
module to one of these protocols first, which makes every replacement function checked
against the signature of the Warp function it stands in for, and every assignment an
ordinary typed attribute write.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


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


class LaunchDeterministicFn(Protocol):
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


class RunSortReduceFn(Protocol):
    def __call__(
        self,
        _runtime: WarpRuntimeLike,
        scatter_targets: Sequence[WarpScatterTargetLike],
        scatter_buffers: Sequence[ScatterBufferTuple],
        dest_arrays: Sequence[WarpArrayLike | None],
        device: object,
        determinism_mode: int,
        record_counts: Sequence[int] | None = None,
        stream_is_capturing: bool = False,
    ) -> list[WarpArrayLike]: ...


class AllocateScatterFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> list[ScatterBufferTuple]: ...


class AllocateCounterFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> object: ...


class WarpZerosFn(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> WarpArrayLike: ...


class WarpDeterministicModule(Protocol):
    """warp._src.deterministic: the four functions the hooks replace, and the helpers they call."""

    run_sort_reduce: RunSortReduceFn
    launch_deterministic: LaunchDeterministicFn
    allocate_scatter_buffers: AllocateScatterFn
    allocate_counter_buffers: AllocateCounterFn

    def warp_scalar_type_to_id(self, dtype: object) -> int: ...

    def det_buffer_allocation_scope(self, device: object, stream_is_capturing: bool) -> AbstractContextManager[object]: ...

    def _det_dest_size_elements(self, arr: WarpArrayLike) -> int: ...


class WarpZerosModule(Protocol):
    """The warp module, as far as the hooks replace its zeros allocator."""

    zeros: WarpZerosFn


def deterministic_module() -> WarpDeterministicModule:
    """warp._src.deterministic, imported only when a hook is installed or removed."""
    import warp._src.deterministic as wdet

    module: WarpDeterministicModule = wdet
    return module


def zeros_module() -> WarpZerosModule:
    """The warp module, imported only when a hook is installed."""
    import warp as wp

    module: WarpZerosModule = wp
    return module
