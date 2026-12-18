"""What a measuring process recorded about its loaded CUDA runtime: mapped CUDA libraries, hashes, and Warp's versions."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

PROC_SELF_MAPS = pathlib.Path("/proc/self/maps")
_CUDA_LIBRARY_TOKENS = (
    "libcuda",
    "libnvidia-ptxjitcompiler",
    "libnvrtc",
    "libcudart",
    "libnvjitlink",
    "warp.so",
    "libwarp_det_overlay",
)


class LoadedLibraryHash(BaseModel):
    """One mapped CUDA/NVRTC/Warp shared library path and its verified on-disk SHA-256."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)


def loaded_cuda_library_maps(maps_path: pathlib.Path = PROC_SELF_MAPS) -> tuple[str, ...]:
    """Sorted unique paths of the CUDA, PTX-JIT, NVRTC, nvJitLink, Warp and overlay libraries mapped into this process; () off Linux."""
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


def hash_loaded_cuda_libraries(maps_path: pathlib.Path = PROC_SELF_MAPS) -> tuple[LoadedLibraryHash, ...]:
    """Hash every mapped CUDA/PTX-JIT/NVRTC/Warp library file on disk; never invents statically linked libraries."""
    hashed: list[LoadedLibraryHash] = []
    for raw_path in loaded_cuda_library_maps(maps_path):
        lib_path = pathlib.Path(raw_path)
        if not lib_path.is_file():
            raise FileNotFoundError(f"Mapped CUDA runtime library missing on disk: {raw_path}")
        payload = lib_path.read_bytes()
        hashed.append(
            LoadedLibraryHash(
                path=raw_path,
                sha256=hashlib.sha256(payload).hexdigest(),
                bytes=len(payload),
            )
        )
    return tuple(hashed)


def verify_loaded_library_hashes(
    observed: Sequence[LoadedLibraryHash],
    expected_by_basename: Mapping[str, str],
) -> None:
    """Fail closed if any expected library basename is absent or has a mismatched SHA-256."""
    by_base: dict[str, set[str]] = {}
    for entry in observed:
        name = pathlib.Path(entry.path).name
        by_base.setdefault(name, set()).add(entry.sha256)
    for basename, expected_sha in sorted(expected_by_basename.items()):
        got = by_base.get(basename)
        if not got:
            raise ValueError(f"Expected loaded CUDA runtime library {basename!r} not observed in /proc/self/maps")
        if got != {expected_sha}:
            raise ValueError(
                f"Loaded CUDA runtime library SHA-256 mismatch for {basename!r}: observed={sorted(got)} != {expected_sha!r}"
            )


def format_version(ver: object) -> str:
    """A version Warp reports as a tuple (12, 9) or a string, as "12.9"; anything else as ""."""
    if isinstance(ver, tuple) and len(ver) >= 2:
        return ".".join(str(x) for x in ver)
    if isinstance(ver, str):
        return ver
    return ""
