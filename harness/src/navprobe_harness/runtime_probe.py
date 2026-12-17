"""What a measuring process recorded about its loaded CUDA runtime: the mapped CUDA libraries and Warp's versions."""

from __future__ import annotations

import pathlib

PROC_SELF_MAPS = pathlib.Path("/proc/self/maps")
_CUDA_LIBRARY_TOKENS = ("libcuda", "libnvrtc", "libcudart", "warp.so", "libwarp_det_overlay")


def loaded_cuda_library_maps(maps_path: pathlib.Path = PROC_SELF_MAPS) -> tuple[str, ...]:
    """Sorted unique paths of the CUDA, NVRTC, Warp and overlay libraries mapped into this process; () off Linux."""
    if not maps_path.is_file():
        return ()
    found: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        p = parts[-1]
        low = p.lower()
        if any(tok in low for tok in _CUDA_LIBRARY_TOKENS):
            found.add(p)
    return tuple(sorted(found))


def format_version(ver: object) -> str:
    """A version Warp reports as a tuple (12, 9) or a string, as "12.9"; anything else as ""."""
    if isinstance(ver, tuple) and len(ver) >= 2:
        return ".".join(str(x) for x in ver)
    if isinstance(ver, str):
        return ver
    return ""
