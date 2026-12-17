"""Model-bounded CSR contacts, endpoint pins and raw rollout NPZ loading (V5-3); the witness recompute (V5-6) is in phase1_physical_witness."""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from navprobe_stage3b.phase1_stats import Float32Array, Int32Array
from navprobe_stage3b.phase1_types import (
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    SceneId,
    StrictPhase1Model,
)
from stage3_pkg.schema import (
    SCENE_EXPECTED_SCHEMAS,
)


class BaseHardwarePins(StrictPhase1Model):
    """Per-model approved image, overlay .so, and driver pins before per-cell manifest resolution (V6-2)."""

    approved_image_sha256: str = Field(min_length=64, max_length=64)
    approved_overlay_so_sha256: str = Field(min_length=64, max_length=64)
    approved_driver_version: str = Field(min_length=1)


class EndpointProvenancePins(StrictPhase1Model):
    """Per-endpoint approved provenance pins requiring an explicit approved input bundle SHA-256 (V5-6, V6-2)."""

    approved_image_sha256: str = Field(min_length=64, max_length=64)
    approved_overlay_so_sha256: str = Field(min_length=64, max_length=64)
    approved_driver_version: str = Field(min_length=1)
    approved_input_bundle_sha256: str = Field(min_length=64, max_length=64)
    approved_checkpoint_sha256: str | None = None


class ContactCsrAuditVerdict(StrictPhase1Model):
    matched: bool
    scene: SceneId
    ngeom_bound: int
    compared_world_steps: int
    differing_world_steps: int
    total_contacts_a: int
    total_contacts_b: int
    min_world_cum_contacts_a: int
    min_world_cum_contacts_b: int
    first_diff_step: int | None
    first_diff_world: int | None
    error: str = ""


def compute_final_seven_field_sha256(fields: dict[str, Float32Array]) -> str:
    """Canonical SHA-256 over the final frame [-1] of TRACKED_SEVEN_FIELDS in sorted key order."""
    h = hashlib.sha256()
    for key in sorted(TRACKED_SEVEN_FIELDS):
        arr = np.ascontiguousarray(fields[key][-1])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def validate_stage3_contact_csr(
    *,
    label: str,
    scene: SceneId,
    offsets: NDArray[np.int32],
    worldid_flat: NDArray[np.int32],
    geom_flat: NDArray[np.int32],
    steps: int,
    nworld: int,
) -> int:
    """Validate Stage 3A/3B per-step contact CSR arrays including pinned scene ngeom bounds (V4-3)."""
    ngeom = SCENE_EXPECTED_SCHEMAS[scene].ngeom
    if offsets.dtype != np.dtype("<i4") or offsets.shape != (steps + 1,):
        raise ValueError(f"{label}.contact_offsets expected ({steps + 1},) <i4, got {offsets.shape} {offsets.dtype}")
    if int(offsets[0]) != 0:
        raise ValueError(f"{label}.contact_offsets must start at 0, got {int(offsets[0])}")
    if bool(np.any(np.diff(offsets) < 0)):
        raise ValueError(f"{label}.contact_offsets must be non-decreasing")
    total = int(offsets[-1])
    if worldid_flat.dtype != np.dtype("<i4") or worldid_flat.shape != (total,):
        raise ValueError(f"{label}.contact_worldid_flat shape/dtype mismatch: {worldid_flat.shape} {worldid_flat.dtype}")
    if geom_flat.dtype != np.dtype("<i4") or geom_flat.shape != (total, 2):
        raise ValueError(f"{label}.contact_geom_flat shape/dtype mismatch: {geom_flat.shape} {geom_flat.dtype}")
    if total > 0:
        if bool(np.any(worldid_flat < 0)) or bool(np.any(worldid_flat >= nworld)):
            raise ValueError(f"{label}.contact_worldid_flat out of range [0, {nworld})")
        if bool(np.any(geom_flat < 0)) or bool(np.any(geom_flat >= ngeom)):
            raise ValueError(f"{label}.contact_geom_flat out of scene model range [0, {ngeom}) for {scene}")
    return total


def _step_world_multisets(
    worldid_flat: NDArray[np.int32],
    geom_flat: NDArray[np.int32],
    start: int,
    end: int,
    nworld: int,
) -> list[list[tuple[int, int]]]:
    per_world: list[list[tuple[int, int]]] = [[] for _ in range(nworld)]
    for i in range(start, end):
        w = int(worldid_flat[i])
        g0, g1 = int(geom_flat[i, 0]), int(geom_flat[i, 1])
        per_world[w].append((g0, g1) if g0 <= g1 else (g1, g0))
    for rows in per_world:
        rows.sort()
    return per_world


def compare_raw_contact_multisets_csr(
    *,
    scene: SceneId,
    offsets_a: NDArray[np.int32],
    worldid_flat_a: NDArray[np.int32],
    geom_flat_a: NDArray[np.int32],
    offsets_b: NDArray[np.int32],
    worldid_flat_b: NDArray[np.int32],
    geom_flat_b: NDArray[np.int32],
    steps_a: int,
    nworld_a: int,
    steps_b: int | None = None,
    nworld_b: int | None = None,
    step_start_a: int = 0,
    step_start_b: int = 0,
    compared_steps: int | None = None,
    logical_env_ids_a: tuple[int, ...] | None = None,
    logical_env_ids_b: tuple[int, ...] | None = None,
    shared_logical_env_ids: tuple[int, ...] | None = None,
) -> ContactCsrAuditVerdict:
    """Compare aligned per-(step, logical_env_id) raw contact multisets with pinned model ngeom bounds."""
    sb_total = steps_a if steps_b is None else steps_b
    nwb = nworld_a if nworld_b is None else nworld_b
    n_cmp = steps_a if compared_steps is None else compared_steps
    ids_a = tuple(range(nworld_a)) if logical_env_ids_a is None else logical_env_ids_a
    ids_b = tuple(range(nwb)) if logical_env_ids_b is None else logical_env_ids_b
    shared = ids_a if shared_logical_env_ids is None else shared_logical_env_ids

    if len(ids_a) != nworld_a or len(ids_b) != nwb:
        raise ValueError("logical_env_ids length mismatch against nworld")
    if step_start_a < 0 or step_start_b < 0 or n_cmp <= 0 or step_start_a + n_cmp > steps_a or step_start_b + n_cmp > sb_total:
        raise ValueError("Invalid CSR contact step slice bounds")

    total_a = validate_stage3_contact_csr(
        label="trace_a", scene=scene, offsets=offsets_a, worldid_flat=worldid_flat_a,
        geom_flat=geom_flat_a, steps=steps_a, nworld=nworld_a,
    )
    total_b = validate_stage3_contact_csr(
        label="trace_b", scene=scene, offsets=offsets_b, worldid_flat=worldid_flat_b,
        geom_flat=geom_flat_b, steps=sb_total, nworld=nwb,
    )
    slot_a = {eid: idx for idx, eid in enumerate(ids_a)}
    slot_b = {eid: idx for idx, eid in enumerate(ids_b)}
    for eid in shared:
        if eid not in slot_a or eid not in slot_b:
            raise ValueError(f"shared logical_env_id {eid} missing from contact CSR logical_env_ids")

    cum_a = [0 for _ in shared]
    cum_b = [0 for _ in shared]
    diff_ws = 0
    first_step: int | None = None
    first_world: int | None = None
    for dt in range(n_cmp):
        sa, sb = step_start_a + dt, step_start_b + dt
        ma = _step_world_multisets(worldid_flat_a, geom_flat_a, int(offsets_a[sa]), int(offsets_a[sa + 1]), nworld_a)
        mb = _step_world_multisets(worldid_flat_b, geom_flat_b, int(offsets_b[sb]), int(offsets_b[sb + 1]), nwb)
        for pos, eid in enumerate(shared):
            ca, cb = ma[slot_a[eid]], mb[slot_b[eid]]
            cum_a[pos] += len(ca)
            cum_b[pos] += len(cb)
            if ca != cb:
                diff_ws += 1
                if first_step is None:
                    first_step, first_world = dt, eid

    return ContactCsrAuditVerdict(
        matched=(diff_ws == 0), scene=scene, ngeom_bound=SCENE_EXPECTED_SCHEMAS[scene].ngeom,
        compared_world_steps=n_cmp * len(shared), differing_world_steps=diff_ws,
        total_contacts_a=total_a, total_contacts_b=total_b,
        min_world_cum_contacts_a=min(cum_a) if cum_a else 0,
        min_world_cum_contacts_b=min(cum_b) if cum_b else 0,
        first_diff_step=first_step, first_diff_world=first_world,
    )


def load_rollout_npz_raw(
    npz_path: pathlib.Path,
    *,
    scene: SceneId,
    expected_steps: int,
    expected_nworld: int,
    expected_logical_env_ids: tuple[int, ...],
) -> tuple[
    dict[str, Float32Array], Int32Array, Int32Array,
    NDArray[np.int32], NDArray[np.int32], NDArray[np.int32],
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None,
    Float32Array,
]:
    """Load and validate all raw trace, applied controls, mask, CSR contact, logical_env_ids, and witness arrays."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Rollout trace missing on disk: {npz_path}")
    required = set(TRACKED_SEVEN_FIELDS) | {
        "logical_env_ids", "applied_ctrl_seq", "mj_overflow_per_step", "warp_error_per_step",
        "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
        "body_com_z_kin", "min_moving_coll_geom_z_tw",
    }
    if scene == "sharpa_wave":
        required.add("mug_bottom_z_kin")
    with np.load(str(npz_path), allow_pickle=False) as z:
        missing = sorted(required - set(z.files))
        if missing:
            raise ValueError(f"{npz_path.name}: missing required raw audit arrays: {missing}")
        lids = np.ascontiguousarray(z["logical_env_ids"])
        if lids.dtype != np.dtype("<i4") or lids.shape != (expected_nworld,) or tuple(int(x) for x in lids.tolist()) != expected_logical_env_ids:
            raise ValueError(f"{npz_path.name}: logical_env_ids mismatch")
        nu = SCENE_EXPECTED_SCHEMAS[scene].nu
        applied_ctrl: Float32Array = np.ascontiguousarray(z["applied_ctrl_seq"])
        if applied_ctrl.dtype != np.dtype("<f4") or applied_ctrl.shape != (expected_steps, expected_nworld, nu):
            raise ValueError(f"{npz_path.name}.applied_ctrl_seq: shape/dtype mismatch {applied_ctrl.shape} {applied_ctrl.dtype}")
        dims = SCENE_FIELD_DIMS[scene]
        fields: dict[str, Float32Array] = {}
        for f in TRACKED_SEVEN_FIELDS:
            arr = np.ascontiguousarray(z[f])
            if arr.dtype != np.dtype("<f4") or arr.shape != (expected_steps + 1, expected_nworld, dims[f]):
                raise ValueError(f"{npz_path.name}.{f}: shape/dtype mismatch {arr.shape} {arr.dtype}")
            fields[f] = arr
        mj_m: Int32Array = np.ascontiguousarray(z["mj_overflow_per_step"])
        wp_m: Int32Array = np.ascontiguousarray(z["warp_error_per_step"])
        for mk, ma in (("mj_overflow_per_step", mj_m), ("warp_error_per_step", wp_m)):
            if ma.dtype != np.dtype("<i4") or ma.shape != (expected_steps,):
                raise ValueError(f"{npz_path.name}.{mk}: shape/dtype mismatch {ma.shape} {ma.dtype}")
        offs: NDArray[np.int32] = np.ascontiguousarray(z["contact_offsets"])
        wflat: NDArray[np.int32] = np.ascontiguousarray(z["contact_worldid_flat"])
        gflat: NDArray[np.int32] = np.ascontiguousarray(z["contact_geom_flat"])
        validate_stage3_contact_csr(
            label=npz_path.name, scene=scene, offsets=offs, worldid_flat=wflat,
            geom_flat=gflat, steps=expected_steps, nworld=expected_nworld,
        )
        nbody_m1 = SCENE_EXPECTED_SCHEMAS[scene].nbody - 1
        bcom: NDArray[np.float64] = np.ascontiguousarray(z["body_com_z_kin"])
        mgeom: NDArray[np.float64] = np.ascontiguousarray(z["min_moving_coll_geom_z_tw"])
        if bcom.dtype != np.dtype("<f8") or bcom.shape != (expected_steps + 1, expected_nworld, nbody_m1):
            raise ValueError(f"{npz_path.name}.body_com_z_kin mismatch: {bcom.shape} {bcom.dtype}")
        if mgeom.dtype != np.dtype("<f8") or mgeom.shape != (expected_steps + 1, expected_nworld):
            raise ValueError(f"{npz_path.name}.min_moving_coll_geom_z_tw mismatch: {mgeom.shape} {mgeom.dtype}")
        mug_z: NDArray[np.float64] | None = None
        if scene == "sharpa_wave":
            mug_z = np.ascontiguousarray(z["mug_bottom_z_kin"])
            if mug_z.dtype != np.dtype("<f8") or mug_z.shape != (expected_steps + 1, expected_nworld):
                raise ValueError(f"{npz_path.name}.mug_bottom_z_kin mismatch: {mug_z.shape} {mug_z.dtype}")
    return fields, mj_m, wp_m, offs, wflat, gflat, bcom, mgeom, mug_z, applied_ctrl


