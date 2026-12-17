"""All-zero native trace and eleven-field state arrays that Stage 4 CPU tests mutate one bit at a time."""

from __future__ import annotations

import numpy as np
from navprobe_stage4.compare import Float32Array
from navprobe_stage4.schema import SCENE_FIELD_DIMS, TRACKED_SEVEN_FIELDS
from navprobe_stage4.witness import expected_eleven_field_shapes


def zero_trace(n_frames: int = 5, nworld: int = 2) -> dict[str, Float32Array]:
    dims = SCENE_FIELD_DIMS["unitree_g1_with_hands"]
    return {
        f: np.zeros((n_frames, nworld, dims[f]), dtype=np.dtype("<f4"))
        for f in TRACKED_SEVEN_FIELDS
    }


def zero_eleven_state(nworld: int = 1) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("unitree_g1_with_hands", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}
