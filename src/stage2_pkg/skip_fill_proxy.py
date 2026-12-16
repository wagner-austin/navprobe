"""Scatter-buffer proxy that skips the full-capacity reset fills during P/PR graph capture."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from stage2_pkg.protocols import WarpArrayProto


class SkipFullFillProxy:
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

    def fill_(self, _val: float) -> None:
        return None

    def zero_(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)
