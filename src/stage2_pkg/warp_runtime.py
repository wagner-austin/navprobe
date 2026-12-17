"""Typed access to Warp's process runtime and to a stream's capture state."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

from stage2_pkg.protocols import WarpGraphProto, WarpRuntimeProto, WarpStreamProto


@contextlib.contextmanager
def attribute_replaced(owner: object, name: str, value: object) -> Iterator[None]:
    """``owner.<name>`` is ``value`` inside the block and its previous value again after it, however the block ends.

    The launch observers swap Warp's allocators (``wp.zeros`` among them, whose typed overloads no
    wrapper can match) for exactly one ``launch_deterministic`` call, so the swap is untyped by
    nature; this is the one place it happens.
    """
    previous: object = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, previous)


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


@dataclass(frozen=True)
class StreamCaptureState:
    """Whether a stream is being captured, and the Warp graph receiving that capture."""

    is_capturing: bool
    graph: WarpGraphProto | None


def stream_capture_state(stream: WarpStreamProto) -> StreamCaptureState:
    """Read whether ``stream`` is capturing and, if so, which registered Warp graph it feeds.

    A stream counts as capturing only while Warp holds at least one capture and CUDA
    reports the stream capturing, the test both launch observers make before acting.
    """
    runtime = current_warp_runtime()
    if not (len(runtime.captures) > 0 and runtime.core.wp_cuda_stream_is_capturing(stream.cuda_stream)):
        return StreamCaptureState(is_capturing=False, graph=None)
    capture_id = runtime.core.wp_cuda_stream_get_capture_id(stream.cuda_stream)
    return StreamCaptureState(is_capturing=True, graph=runtime.captures.get(capture_id))
