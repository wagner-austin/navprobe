"""Strict structural typing protocols for Warp, MuJoCo-Warp, CUPTI, and overlay ctypes boundaries."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

NDArrayF32 = npt.NDArray[np.float32]
NDArrayF64 = npt.NDArray[np.float64]
NDArrayI32 = npt.NDArray[np.int32]
NDArrayI64 = npt.NDArray[np.int64]
NDArrayU32 = npt.NDArray[np.uint32]


@runtime_checkable
class WarpArrayProto(Protocol):
    @property
    def ptr(self) -> int: ...

    @property
    def capacity(self) -> int: ...

    def numpy(self) -> npt.NDArray[np.generic]: ...

    def assign(self, src: WarpArrayProto) -> None: ...

    def zero_(self) -> None: ...

    def fill_(self, value: int | float) -> None: ...


class WarpStreamProto(Protocol):
    @property
    def cuda_stream(self) -> int: ...


class WarpGraphProto(Protocol):
    _deterministic_buffer_refs: list[object]


class WarpValueDtypeProto(Protocol):
    _length_: int


class WarpScatterTargetProto(Protocol):
    target_label: str
    reduce_op: int
    scalar_dtype: object
    value_dtype: object


class WarpDetMetaProto(Protocol):
    counter_targets: Sequence[object]


class WarpCoreProto(Protocol):
    def wp_cuda_stream_is_capturing(self, stream_ptr: int) -> int: ...

    def wp_cuda_stream_get_capture_id(self, stream_ptr: int) -> int: ...


@runtime_checkable
class WarpRuntimeProto(Protocol):
    captures: dict[int, WarpGraphProto]
    core: WarpCoreProto


def current_warp_runtime() -> WarpRuntimeProto:
    """Return Warp's initialized runtime, checked against the attributes this package reads.

    ``warp._src.context`` declares ``runtime = None`` at module scope and assigns the
    runtime inside ``wp.init()``, so mypy infers the global as ``None`` and treats any
    use of it as unreachable. Reading it as ``object`` and checking it gives callers
    a typed runtime instead.
    """
    from warp._src import context as warp_context

    runtime: object = warp_context.runtime
    if runtime is None:
        raise RuntimeError("Warp runtime is not initialized; wp.init() must run before a launch is observed")
    if not isinstance(runtime, WarpRuntimeProto):
        raise TypeError(f"warp runtime {type(runtime).__name__} lacks the captures and core this package reads")
    return runtime


class WarpKernelProto(Protocol):
    key: str


class MjContactProto(Protocol):
    worldid: WarpArrayProto
    geom: WarpArrayProto


class MjDataProto(Protocol):
    qpos: WarpArrayProto
    qvel: WarpArrayProto
    qacc: WarpArrayProto
    qfrc_smooth: WarpArrayProto
    qfrc_constraint: WarpArrayProto
    qacc_warmstart: WarpArrayProto
    geom_xpos: WarpArrayProto
    geom_xquat: WarpArrayProto
    xipos: WarpArrayProto
    ctrl: WarpArrayProto
    nacon: WarpArrayProto
    nefc: WarpArrayProto
    solver_niter: WarpArrayProto
    overflow: WarpArrayProto
    contact: MjContactProto


class MjOptProto(Protocol):
    deterministic: object


class MjModelWarpProto(Protocol):
    opt: MjOptProto


class CuptiActivityProto(Protocol):
    kind: int
    start: int
    end: int


class CuptiKernelActivityProto(CuptiActivityProto, Protocol):
    name: str
    context_id: int
    stream_id: int


class CuptiMemsetActivityProto(CuptiActivityProto, Protocol):
    value: int
    context_id: int
    stream_id: int


class CuptiMemcpyActivityProto(CuptiActivityProto, Protocol):
    copy_kind: int
    context_id: int
    stream_id: int


class CFuncProto(Protocol):
    argtypes: list[object]
    restype: object

    def __call__(self, *args: object) -> object: ...


ScatterBufferTuple = tuple[WarpArrayProto, WarpArrayProto, WarpArrayProto, int]

class RunSortReduceFn(Protocol):
    def __call__(
        self,
        runtime: WarpRuntimeProto,
        scatter_targets: Sequence[WarpScatterTargetProto],
        scatter_buffers: Sequence[ScatterBufferTuple],
        dest_arrays: Sequence[WarpArrayProto | None],
        device: object,
        determinism_mode: object,
        record_counts: Sequence[int] | None = None,
        stream_is_capturing: bool = False,
    ) -> list[WarpArrayProto]: ...
