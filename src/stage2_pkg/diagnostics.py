"""Exact 2^-149 integer binary32 diagnostics, active-key histograms, and primitive geometry witnesses."""

from __future__ import annotations


GEOM_PLANE = 0
GEOM_SPHERE = 2
GEOM_CAPSULE = 3
GEOM_ELLIPSOID = 4
GEOM_CYLINDER = 5
GEOM_BOX = 6
GEOM_MESH = 7

GEOM_TYPE_NAMES: dict[int, str] = {
    0: "plane",
    1: "hfield",
    2: "sphere",
    3: "capsule",
    4: "ellipsoid",
    5: "cylinder",
    6: "box",
    7: "mesh",
}
