"""Verify and load the frozen input bundle a Stage 4 cell reads before it runs.

The scene files the cell loads are verified separately, against the pinned scene closure, by
navprobe_harness.scene_closure.
"""

from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass

import numpy as np

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.schema import SCENE_DIMS, SceneId


@dataclass(frozen=True)
class LoadedFrozenInputs:
    bundle_sha256: str
    qpos0: Float32Array
    qvel0: Float32Array
    ctrl_seq: Float32Array
    logical_env_ids: tuple[int, ...]


def verify_and_load_frozen_input_bundle(
    bundle_path: pathlib.Path,
    expected_sha256: str,
    *,
    scene: SceneId,
    nworld: int,
    steps: int,
) -> LoadedFrozenInputs:
    """Strictly verify SHA-256, keys, shapes, dtypes, and finiteness of one frozen input bundle."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Frozen input bundle missing: {bundle_path}")
    actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"Frozen input SHA-256 mismatch: {actual_sha} != {expected_sha256}")

    dims = SCENE_DIMS[scene]
    with np.load(str(bundle_path), allow_pickle=False) as z:
        required = {"qpos0", "qvel0", "ctrl_seq", "logical_env_ids"}
        if set(z.files) != required:
            raise ValueError(f"Input bundle keys mismatch: got {sorted(z.files)}, expected {sorted(required)}")
        qpos0: Float32Array = np.ascontiguousarray(z["qpos0"])
        qvel0: Float32Array = np.ascontiguousarray(z["qvel0"])
        ctrl_seq: Float32Array = np.ascontiguousarray(z["ctrl_seq"])
        lids: Int32Array = np.ascontiguousarray(z["logical_env_ids"])

    if qpos0.dtype != np.dtype("<f4") or qpos0.shape != (nworld, dims["nq"]):
        raise ValueError(f"qpos0 invalid: {qpos0.shape} {qpos0.dtype}")
    if qvel0.dtype != np.dtype("<f4") or qvel0.shape != (nworld, dims["nv"]):
        raise ValueError(f"qvel0 invalid: {qvel0.shape} {qvel0.dtype}")
    if ctrl_seq.dtype != np.dtype("<f4") or ctrl_seq.shape != (steps, nworld, dims["nu"]):
        raise ValueError(f"ctrl_seq invalid: {ctrl_seq.shape} {ctrl_seq.dtype}")
    if lids.dtype != np.dtype("<i4") or lids.shape != (nworld,):
        raise ValueError(f"logical_env_ids invalid: {lids.shape} {lids.dtype}")
    if not (bool(np.all(np.isfinite(qpos0))) and bool(np.all(np.isfinite(qvel0))) and bool(np.all(np.isfinite(ctrl_seq)))):
        raise ValueError("Non-finite values in frozen input bundle")
    lids_t = tuple(int(x) for x in lids.tolist())
    if len(set(lids_t)) != nworld or any(x < 0 for x in lids_t):
        raise ValueError(f"Invalid logical_env_ids: {lids_t}")
    return LoadedFrozenInputs(
        bundle_sha256=actual_sha,
        qpos0=qpos0,
        qvel0=qvel0,
        ctrl_seq=ctrl_seq,
        logical_env_ids=lids_t,
    )
