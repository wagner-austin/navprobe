"""ABI v2 ctypes binding of libwarp_det_overlay.so, and the PR prefix bucket ladder it sorts in."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib

DEFAULT_PREFIX_LADDER: tuple[int, ...] = (
    1024,
    4096,
    16384,
    65536,
    262144,
    524288,
    1048576,
    4194304,
    16777216,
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


class OverlayCDLL:
    """Fail-closed ABI v2 ctypes wrapper around libwarp_det_overlay.so.

    Every function both stages call is declared here, so the Stage 4 and Stage 5 overlay
    builds must both export wp_overlay_record_step_witness; loading a build without it fails.
    """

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
            raise RuntimeError(f"Expected overlay ABI version 2, got {self.abi_version} from {so_path}")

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
        lib.wp_overlay_record_step_witness.argtypes = [
            ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.wp_overlay_record_step_witness.restype = ctypes.c_int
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
