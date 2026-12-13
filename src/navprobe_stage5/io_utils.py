"""Shared deterministic NPZ writer, SHA-256 helper, manifest verifier, and HealthAbortError."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import io
import pathlib
import zipfile

import numpy as np
from numpy.lib.format import write_array
from numpy.typing import NDArray

NpzArray = (
    NDArray[np.float32]
    | NDArray[np.float64]
    | NDArray[np.int32]
    | NDArray[np.int64]
    | NDArray[np.uint8]
    | NDArray[np.bool_]
)


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_deterministic_npz(
    path: pathlib.Path, arrays: Mapping[str, NDArray[np.generic]]
) -> None:
    """Write an uncompressed .npz with sorted keys and fixed ZIP timestamp for bit-identical archival."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays.keys()):
            buf = io.BytesIO()
            write_array(buf, np.ascontiguousarray(arrays[k]), allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(info, buf.getvalue())


def verify_harness_source_manifest(
    harness_root: pathlib.Path,
    manifest_path: pathlib.Path,
    expected_manifest_sha256: str,
) -> str:
    """Verify staged harness manifest SHA-256 and every listed source file under harness_root."""
    actual_msha = sha256_file(manifest_path)
    if actual_msha != expected_manifest_sha256:
        raise ValueError(
            f"Harness manifest SHA-256 mismatch: {actual_msha} != {expected_manifest_sha256}"
        )
    root = harness_root.resolve()
    for ln in manifest_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {ln!r}")
        expected_digest, rel = parts[0], parts[1].lstrip("./")
        fp = (root / rel).resolve()
        if not fp.is_relative_to(root) or not fp.is_file():
            raise FileNotFoundError(f"Missing staged harness file {rel} under {root}")
        got = sha256_file(fp)
        if got != expected_digest:
            raise ValueError(
                f"Harness file digest mismatch for {rel}: {got} != {expected_digest}"
            )
    return actual_msha


class HealthAbortError(RuntimeError):
    """Raised immediately on overflow, warp error, non-finite state, or SIGTERM after persisting complete prefix."""

    def __init__(
        self,
        message: str,
        partial_prefix_rel: str,
        updates_completed: int,
        steps_completed: int,
    ) -> None:
        super().__init__(message)
        self.partial_prefix_rel = partial_prefix_rel
        self.updates_completed = updates_completed
        self.steps_completed = steps_completed
