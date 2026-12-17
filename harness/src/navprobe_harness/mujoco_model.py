"""The MuJoCo and MuJoCo-Warp fields the stage workers read, and the shared model fingerprint.

mujoco and mujoco_warp are imported only inside GPU workers and ship no type information, so
their objects are typed here by the fields read from them. Each stage adds its own keys (constraint capacities,
determinism mode and so on) to the mapping this returns before hashing it.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from navprobe_harness.warp_hooks import WarpArrayLike


class MjOptionLike(Protocol):
    """mujoco.MjOption, as far as the fingerprint reads it."""

    @property
    def timestep(self) -> float: ...

    @property
    def gravity(self) -> ArrayLike: ...

    @property
    def iterations(self) -> int: ...

    @property
    def ls_iterations(self) -> int: ...

    @property
    def tolerance(self) -> float: ...

    @property
    def ls_tolerance(self) -> float: ...

    @property
    def cone(self) -> int: ...

    @property
    def solver(self) -> int: ...

    @property
    def integrator(self) -> int: ...

    @property
    def jacobian(self) -> int: ...


class MjModelLike(Protocol):
    """mujoco.MjModel, as far as the fingerprint reads it."""

    @property
    def opt(self) -> MjOptionLike: ...

    @property
    def nq(self) -> int: ...

    @property
    def nv(self) -> int: ...

    @property
    def nu(self) -> int: ...

    @property
    def nbody(self) -> int: ...

    @property
    def ngeom(self) -> int: ...

    @property
    def nsensordata(self) -> int: ...


class MjwDataLike(Protocol):
    """mujoco_warp.Data, as far as a worker resets it between replays."""

    @property
    def overflow(self) -> WarpArrayLike: ...


def model_option_fields(mjm: MjModelLike) -> dict[str, str | int | float | bool]:
    """The solver options and model sizes both stages fingerprint, as plain JSON scalars."""
    opt = mjm.opt
    grav = [float(x) for x in np.asarray(opt.gravity, dtype=np.float64).tolist()]
    return {
        "timestep": float(opt.timestep),
        "gravity_x": grav[0],
        "gravity_y": grav[1],
        "gravity_z": grav[2],
        "iterations": int(opt.iterations),
        "ls_iterations": int(opt.ls_iterations),
        "tolerance": float(opt.tolerance),
        "ls_tolerance": float(opt.ls_tolerance),
        "cone": int(opt.cone),
        "solver": int(opt.solver),
        "integrator": int(opt.integrator),
        "jacobian": int(opt.jacobian),
        "nq": int(mjm.nq),
        "nv": int(mjm.nv),
        "nu": int(mjm.nu),
        "nbody": int(mjm.nbody),
        "ngeom": int(mjm.ngeom),
    }
