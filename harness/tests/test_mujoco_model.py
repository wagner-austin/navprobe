"""The shared model fingerprint fields, read from a stand-in model with the fields MjModel has.

MjModel (mujoco 4.1.0) gives its sizes and options as Python ints and floats and its gravity as
a numpy array, so the stand-in holds the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from navprobe_harness.mujoco_model import model_option_fields
from numpy.typing import NDArray


@dataclass(frozen=True)
class FakeOption:
    timestep: float = 0.002
    gravity: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0, -0.5, -9.81]))
    iterations: int = 100
    ls_iterations: int = 50
    tolerance: float = 1e-8
    ls_tolerance: float = 0.01
    cone: int = 0
    solver: int = 2
    integrator: int = 1
    jacobian: int = 1


@dataclass(frozen=True)
class FakeModel:
    opt: FakeOption = field(default_factory=FakeOption)
    nq: int = 36
    nv: int = 35
    nu: int = 29
    nbody: int = 31
    ngeom: int = 92
    nsensordata: int = 7


def test_the_fields_are_plain_json_scalars_with_gravity_split_by_axis() -> None:
    fields = model_option_fields(FakeModel())

    assert fields == {
        "timestep": 0.002, "gravity_x": 0.0, "gravity_y": -0.5, "gravity_z": -9.81,
        "iterations": 100, "ls_iterations": 50, "tolerance": 1e-8, "ls_tolerance": 0.01,
        "cone": 0, "solver": 2, "integrator": 1, "jacobian": 1,
        "nq": 36, "nv": 35, "nu": 29, "nbody": 31, "ngeom": 92,
    }
    assert {type(v) for v in fields.values()} == {float, int}
