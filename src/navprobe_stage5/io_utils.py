"""Shared deterministic NPZ writer, SHA-256 helper, manifest verifier, and HealthAbortError."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import datetime
import hashlib
import io
import pathlib
import zipfile

import numpy as np
from numpy.lib.format import write_array
from numpy.typing import NDArray

from navprobe_stage5.schema import FailureReceipt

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


def slice_verified_contact_csr(
    *,
    label: str,
    steps_done: int,
    offsets: Sequence[int],
    worldids: Sequence[NDArray[np.int32]],
    geoms: Sequence[NDArray[np.int32]],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Slice per-step contact CSR arrays to exact completed step boundary and assert structural invariants."""
    off_slice = list(offsets[: steps_done + 1])
    wids_slice = list(worldids[:steps_done])
    geoms_slice = list(geoms[:steps_done])
    cw_cat = np.concatenate(wids_slice, axis=0) if wids_slice else np.zeros((0,), dtype=np.int32)
    cg_cat = np.concatenate(geoms_slice, axis=0) if geoms_slice else np.zeros((0, 2), dtype=np.int32)
    if len(off_slice) != steps_done + 1 or off_slice[-1] != cw_cat.shape[0] or off_slice[-1] != cg_cat.shape[0]:
        raise RuntimeError(
            f"{label} prefix CSR invariant broken: steps={steps_done}, len_off={len(off_slice)}, "
            f"off_end={off_slice[-1] if off_slice else -1}, n_wids={cw_cat.shape[0]}, n_geoms={cg_cat.shape[0]}"
        )
    return np.asarray(off_slice, dtype=np.int32), cw_cat, cg_cat


def write_failure_receipt(
    *,
    dest_dir: pathlib.Path,
    segment: str,
    item_id: str,
    failed_phase: str,
    reason: str,
    partial_prefix_rel: str,
    partial_updates_completed: int,
    partial_steps_completed: int,
    update_phase: str,
    next_values_available: bool | None = None,
    ppo_update_completed: bool | None = None,
) -> None:
    """Persist a strict typed FailureReceipt JSON file with update-phase and bootstrap availability metadata."""
    rec = FailureReceipt(
        utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        segment=segment,
        item_id=item_id,
        failed_phase=failed_phase,
        reason=reason,
        partial_prefix_rel=partial_prefix_rel,
        partial_updates_completed=partial_updates_completed,
        partial_steps_completed=partial_steps_completed,
        update_phase=update_phase,
        next_values_available=next_values_available,
        ppo_update_completed=ppo_update_completed,
    )
    (dest_dir / "failure_receipt.json").write_text(
        rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
