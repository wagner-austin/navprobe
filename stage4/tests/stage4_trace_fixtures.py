"""All-zero native trace and eleven-field state arrays that Stage 4 CPU tests mutate one bit at a time."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from navprobe_stage4.compare import (
    Float32Array,
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
    compute_float32_ulp_distance,
)
from navprobe_stage4.guards import (
    evaluate_dual_vram_guard,
    exclusive_gpu_lock,
    limits_for_host,
    parse_nvidia_smi_csv,
    validate_schedule_and_edges,
    verify_isolated_cell_caches,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    TRACKED_SEVEN_FIELDS,
    Stage4CellSpec,
    Stage4EdgeSpec,
)
from navprobe_stage4.witness import (
    KinematicWitnessArrays,
    compute_eleven_field_state_sha256,
    evaluate_physical_witness,
    expected_eleven_field_shapes,
    verify_eleven_field_restore_exact,
)
from pydantic import ValidationError


def zero_trace(n_frames: int = 5, nworld: int = 2) -> dict[str, Float32Array]:
    dims = SCENE_FIELD_DIMS["unitree_g1_with_hands"]
    return {
        f: np.zeros((n_frames, nworld, dims[f]), dtype=np.dtype("<f4"))
        for f in TRACKED_SEVEN_FIELDS
    }


def zero_eleven_state(nworld: int = 1) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("unitree_g1_with_hands", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}
