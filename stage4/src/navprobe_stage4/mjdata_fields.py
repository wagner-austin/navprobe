"""Copy MuJoCo-Warp data fields to host arrays and back, for a cell's restore check and per-frame trace.

The eleven continuation fields are the state a restored step must reproduce exactly; the seven
tracked fields are what the trace records each frame. Every field must be little-endian float32.
"""

from __future__ import annotations

import numpy as np
from navprobe_harness.mujoco_model import MjwDataLike

from navprobe_stage4.compare import Float32Array
from navprobe_stage4.schema import CONTINUATION_ELEVEN_FIELDS, TRACKED_SEVEN_FIELDS


def capture_eleven_fields(d: object) -> dict[str, Float32Array]:
    out: dict[str, Float32Array] = {}
    for fname in CONTINUATION_ELEVEN_FIELDS:
        arr = np.ascontiguousarray(getattr(d, fname).numpy())
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"MjData.{fname}: expected <f4, got {arr.dtype}")
        out[fname] = arr.copy()
    return out


def restore_eleven_fields(d: MjwDataLike, state: dict[str, Float32Array]) -> None:
    import warp as wp

    for fname in CONTINUATION_ELEVEN_FIELDS:
        dst = getattr(d, fname)
        dst.assign(wp.array(state[fname], dtype=getattr(dst, "dtype", wp.float32)))
    d.overflow.zero_()


def snapshot_seven_fields(d: object) -> dict[str, Float32Array]:
    out: dict[str, Float32Array] = {}
    for fname in TRACKED_SEVEN_FIELDS:
        arr = np.ascontiguousarray(getattr(d, fname).numpy())
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"MjData.{fname}: expected <f4, got {arr.dtype}")
        out[fname] = arr.copy()
    return out
