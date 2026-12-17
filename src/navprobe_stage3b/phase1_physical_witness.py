"""Physical witnesses recomputed from a rollout's saved state: minimum moving-geom height and Sharpa tactile metadata."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_compare import verify_scene_closure_manifest
from navprobe_stage3b.phase0_constants import (
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
)
from navprobe_stage3b.phase1_schema import Phase1RolloutCellSpec
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_types import (
    SceneId,
)
from stage3_pkg.schema import (
    SCENE_EXPECTED_SCHEMAS,
    SHARPA_DISTINCT_ACTIVE_TAXELS_MIN,
    SHARPA_MUG_DELTA_LIFT_MIN_M,
    SHARPA_MUG_FLOOR_THRESHOLD_M,
    SIGNED_FLOOR_THRESHOLD_M,
)
from stage3_pkg.tactile import evaluate_tactile_witness

SHARPA_EXPECTED_TACTILE_SENSOR_COUNT: int = 5
SHARPA_EXPECTED_TACTILE_TAXEL_COUNT: int = 3562
SHARPA_EXPECTED_TACTILE_SENSOR_DIMS: tuple[int, ...] = (2130, 2139, 2139, 2139, 2139)


class KinematicWitnessArrays:
    """Independently recomputed per-frame kinematic witness arrays and pinned sensor layout metadata."""

    def __init__(
        self,
        *,
        body_com_z_kin: NDArray[np.float64],
        min_moving_coll_geom_z_tw: NDArray[np.float64],
        mug_bottom_z_kin: NDArray[np.float64] | None,
        sensor_adr: NDArray[np.int32] | None = None,
        sensor_dim: NDArray[np.int32] | None = None,
        sensor_cutoff: NDArray[np.float64] | None = None,
    ) -> None:
        self.body_com_z_kin = body_com_z_kin
        self.min_moving_coll_geom_z_tw = min_moving_coll_geom_z_tw
        self.mug_bottom_z_kin = mug_bottom_z_kin
        self.sensor_adr = sensor_adr
        self.sensor_dim = sensor_dim
        self.sensor_cutoff = sensor_cutoff


def validate_sharpa_tactile_sensor_metadata(
    *,
    sensor_adr: NDArray[np.int32] | None,
    sensor_dim: NDArray[np.int32] | None,
    sensor_cutoff: NDArray[np.float64] | None,
    nsensordata: int,
) -> list[str]:
    """Validate pinned sharpa_wave per-sensor tactile metadata: non-overlapping, in-bounds, full coverage."""
    if sensor_adr is None or sensor_dim is None or sensor_cutoff is None:
        return ["missing_sharpa_tactile_sensor_metadata"]
    if sensor_adr.ndim != 1 or sensor_dim.ndim != 1 or sensor_cutoff.ndim != 1:
        return ["non_1d_sharpa_tactile_sensor_metadata"]
    nsensor = int(sensor_adr.shape[0])
    if nsensor == 0 or int(sensor_dim.shape[0]) != nsensor or int(sensor_cutoff.shape[0]) != nsensor:
        return [f"misaligned_or_empty_sharpa_tactile_sensor_metadata:{sensor_adr.shape}:{sensor_dim.shape}:{sensor_cutoff.shape}"]
    if not np.issubdtype(sensor_adr.dtype, np.integer) or not np.issubdtype(sensor_dim.dtype, np.integer):
        return ["non_integer_sharpa_tactile_sensor_adr_or_dim"]
    if not bool(np.all(np.isfinite(sensor_cutoff))) or bool(np.any(sensor_cutoff < 0.0)):
        return ["invalid_or_negative_sharpa_tactile_sensor_cutoff"]

    errs: list[str] = []
    if nsensor != SHARPA_EXPECTED_TACTILE_SENSOR_COUNT:
        errs.append(f"unexpected_sharpa_tactile_sensor_count:{nsensor}!={SHARPA_EXPECTED_TACTILE_SENSOR_COUNT}")
    if nsensordata != SCENE_EXPECTED_SCHEMAS["sharpa_wave"].nsensordata:
        errs.append(f"unexpected_sharpa_nsensordata:{nsensordata}!={SCENE_EXPECTED_SCHEMAS['sharpa_wave'].nsensordata}")

    intervals: list[tuple[int, int]] = []
    dims_list: list[int] = []
    total_taxels = 0
    for sid in range(nsensor):
        adr = int(sensor_adr[sid])
        dim = int(sensor_dim[sid])
        dims_list.append(dim)
        if adr < 0 or dim <= 0 or (dim % 3) != 0 or (adr + dim) > nsensordata:
            errs.append(f"invalid_sharpa_tactile_sensor_segment:sid={sid},adr={adr},dim={dim},nsensordata={nsensordata}")
        else:
            intervals.append((adr, adr + dim))
            total_taxels += dim // 3

    intervals.sort()
    covered = 0
    prev_end = 0
    for start, end in intervals:
        if start < prev_end:
            errs.append(f"overlapping_sharpa_tactile_sensor_segments:{start}<{prev_end}")
        else:
            covered += end - start
            prev_end = end

    if len(intervals) == nsensor:
        if covered != nsensordata or total_taxels != SHARPA_EXPECTED_TACTILE_TAXEL_COUNT:
            errs.append(
                f"incomplete_sharpa_tactile_sensor_coverage:covered={covered}/{nsensordata},taxels={total_taxels}/{SHARPA_EXPECTED_TACTILE_TAXEL_COUNT}"
            )
        if tuple(dims_list) != SHARPA_EXPECTED_TACTILE_SENSOR_DIMS:
            errs.append(f"sharpa_tactile_sensor_dims_mismatch:{tuple(dims_list)}!={SHARPA_EXPECTED_TACTILE_SENSOR_DIMS}")
    return errs


KinematicRecomputeFn = Callable[[SceneId, Float32Array, tuple[int, ...]], KinematicWitnessArrays]


def compute_per_frame_min_moving_geom_z_tw(
    *,
    geom_bodyid: NDArray[np.int32],
    geom_contype: NDArray[np.int32],
    geom_conaffinity: NDArray[np.int32],
    geom_type: NDArray[np.int32],
    geom_size: NDArray[np.float64],
    geom_dataid: NDArray[np.int32],
    mesh_vert: NDArray[np.float64],
    mesh_vertadr: NDArray[np.int32],
    mesh_vertnum: NDArray[np.int32],
    geom_xpos: NDArray[np.float64],
    geom_xmat: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute true per-frame (T, W) min z across all moving collision geoms (V5-3: no global-min broadcast)."""
    from stage2_pkg.diagnostics import (
        GEOM_BOX,
        GEOM_CAPSULE,
        GEOM_CYLINDER,
        GEOM_ELLIPSOID,
        GEOM_MESH,
        GEOM_PLANE,
        GEOM_SPHERE,
    )

    t_len, nworld, ngeom, _ = geom_xpos.shape
    min_z = np.full((t_len, nworld), np.inf, dtype=np.dtype("<f8"))
    found_any = False
    for g in range(ngeom):
        if int(geom_bodyid[g]) == 0:
            continue
        if int(geom_contype[g]) == 0 and int(geom_conaffinity[g]) == 0:
            continue
        gtype = int(geom_type[g])
        if gtype == GEOM_PLANE:
            continue
        cz = geom_xpos[:, :, g, 2]
        r2 = geom_xmat[:, :, g, 2, :]
        r20, r21, r22 = r2[..., 0], r2[..., 1], r2[..., 2]
        s0, s1, s2 = float(geom_size[g, 0]), float(geom_size[g, 1]), float(geom_size[g, 2])
        if gtype == GEOM_SPHERE:
            bz = cz - s0
        elif gtype == GEOM_CAPSULE:
            bz = cz - (s1 * np.abs(r22) + s0)
        elif gtype == GEOM_BOX:
            bz = cz - (s0 * np.abs(r20) + s1 * np.abs(r21) + s2 * np.abs(r22))
        elif gtype == GEOM_CYLINDER:
            sin_t = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r22 * r22)))
            bz = cz - (s1 * np.abs(r22) + s0 * sin_t)
        elif gtype == GEOM_ELLIPSOID:
            bz = cz - np.sqrt((s0 * r20) ** 2 + (s1 * r21) ** 2 + (s2 * r22) ** 2)
        elif gtype == GEOM_MESH:
            did = int(geom_dataid[g])
            v0, vn = int(mesh_vertadr[did]), int(mesh_vertnum[did])
            verts = mesh_vert[v0 : v0 + vn]
            bz = cz + np.min(np.einsum("twk,vk->twv", r2, verts), axis=-1)
        else:
            raise ValueError(f"Unsupported collision geom type {gtype} on geom {g}")
        min_z = np.minimum(min_z, np.asarray(bz, dtype=np.dtype("<f8")))
        found_any = True
    if not found_any:
        raise ValueError("No moving collision geoms evaluated")
    return min_z


def build_scene_xml_kinematic_recomputer(
    scene_root_dir: pathlib.Path,
    scene_manifest_path: pathlib.Path,
) -> KinematicRecomputeFn:
    """Create a pinned-scene CPU kinematic recomputer verified against the 194-file scene closure (V5-3)."""
    c_sha, c_cnt = verify_scene_closure_manifest(scene_root_dir, scene_manifest_path)
    if c_sha != PINNED_STAGE3A_SCENE_CLOSURE_SHA256 or c_cnt != PINNED_STAGE3A_SCENE_CLOSURE_FILES:
        raise RuntimeError(f"Scene closure mismatch in kinematic auditor: ({c_sha}, {c_cnt})")

    def _recompute(scene: SceneId, qpos: Float32Array, _logical_ids: tuple[int, ...]) -> KinematicWitnessArrays:
        from stage3_pkg.provenance import replay_isolated_cpu_kinematics
        from stage3_pkg.scenes import load_scene_mjmodel
        from stage3_pkg.witnesses import (
            compute_body_bottom_z_series,
            resolve_named_contact_groups,
        )

        mjm, _xml, _spec = load_scene_mjmodel(scene_root_dir, scene)
        g_xpos, g_xmat, b_com_z, _b_xpos_z = replay_isolated_cpu_kinematics(mjm, qpos)
        min_gz = compute_per_frame_min_moving_geom_z_tw(
            geom_bodyid=np.asarray(mjm.geom_bodyid, dtype=np.int32),
            geom_contype=np.asarray(mjm.geom_contype, dtype=np.int32),
            geom_conaffinity=np.asarray(mjm.geom_conaffinity, dtype=np.int32),
            geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
            geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
            geom_dataid=np.asarray(mjm.geom_dataid, dtype=np.int32),
            mesh_vert=np.asarray(mjm.mesh_vert, dtype=np.float64),
            mesh_vertadr=np.asarray(mjm.mesh_vertadr, dtype=np.int32),
            mesh_vertnum=np.asarray(mjm.mesh_vertnum, dtype=np.int32),
            geom_xpos=np.asarray(g_xpos, dtype=np.float64),
            geom_xmat=np.asarray(g_xmat, dtype=np.float64),
        )
        mug_z: NDArray[np.float64] | None = None
        sensor_adr: NDArray[np.int32] | None = None
        sensor_dim: NDArray[np.int32] | None = None
        sensor_cutoff: NDArray[np.float64] | None = None
        if scene == "sharpa_wave":
            _ga, _gb, mug_bid = resolve_named_contact_groups(mjm, "sharpa_wave")
            if mug_bid is None:
                raise RuntimeError("Could not resolve mug body ID for sharpa_wave")
            mug_z = np.ascontiguousarray(compute_body_bottom_z_series(mjm, g_xpos, g_xmat, mug_bid), dtype=np.dtype("<f8"))
            sensor_adr = np.ascontiguousarray(mjm.sensor_adr, dtype=np.int32)
            sensor_dim = np.ascontiguousarray(mjm.sensor_dim, dtype=np.int32)
            sensor_cutoff = np.ascontiguousarray(mjm.sensor_cutoff, dtype=np.float64)
        return KinematicWitnessArrays(
            body_com_z_kin=np.ascontiguousarray(b_com_z, dtype=np.dtype("<f8")),
            min_moving_coll_geom_z_tw=min_gz,
            mug_bottom_z_kin=mug_z,
            sensor_adr=sensor_adr,
            sensor_dim=sensor_dim,
            sensor_cutoff=sensor_cutoff,
        )

    return _recompute


def evaluate_recomputed_physical_witnesses(
    *,
    cell: Phase1RolloutCellSpec,
    fields: dict[str, Float32Array],
    saved_bcom: NDArray[np.float64],
    saved_mgeom: NDArray[np.float64],
    saved_mug_z: NDArray[np.float64] | None,
    recomputed: KinematicWitnessArrays,
    min_world_contacts: int,
) -> tuple[bool, float, float, list[str]]:
    """Verify saved derived arrays against independently recomputed qpos kinematics & enforce physical thresholds (V5-3)."""
    errs: list[str] = []
    if not bool(np.all(np.isfinite(recomputed.body_com_z_kin))) or not bool(np.all(np.isfinite(recomputed.min_moving_coll_geom_z_tw))):
        return False, float("nan"), float("nan"), ["nonfinite_recomputed_kinematics"]
    if not bool(np.all(np.isfinite(saved_bcom))) or not bool(np.all(np.isfinite(saved_mgeom))):
        return False, float("nan"), float("nan"), ["nonfinite_saved_kinematics"]

    # Reject fabricated/stale saved height arrays that disagree with independent qpos kinematic recomputation!
    if saved_bcom.shape != recomputed.body_com_z_kin.shape or not bool(np.allclose(saved_bcom, recomputed.body_com_z_kin, rtol=1e-5, atol=1e-5)):
        errs.append("saved_body_com_z_kin_mismatch_vs_recomputed_qpos")
    if saved_mgeom.shape != recomputed.min_moving_coll_geom_z_tw.shape or not bool(np.allclose(saved_mgeom, recomputed.min_moving_coll_geom_z_tw, rtol=1e-5, atol=1e-5)):
        errs.append("saved_min_moving_coll_geom_z_tw_mismatch_vs_recomputed_qpos")
    if cell.scene == "sharpa_wave" and (
        saved_mug_z is None
        or recomputed.mug_bottom_z_kin is None
        or not bool(np.allclose(saved_mug_z, recomputed.mug_bottom_z_kin, rtol=1e-5, atol=1e-5))
    ):
        errs.append("saved_mug_bottom_z_kin_mismatch_vs_recomputed_qpos")

    # Enforce thresholds strictly on the INDEPENDENTLY RECOMPUTED arrays!
    min_com = float(np.min(recomputed.body_com_z_kin))
    min_gz = float(np.min(recomputed.min_moving_coll_geom_z_tw))
    if min_com < 0.0:
        errs.append(f"recomputed_body_com_z_below_zero:{min_com:.6f}")
    if min_gz < SIGNED_FLOOR_THRESHOLD_M:
        errs.append(f"recomputed_moving_geom_z_below_floor_threshold:{min_gz:.6f}<{SIGNED_FLOOR_THRESHOLD_M}")
    if min_world_contacts <= 0:
        errs.append(f"zero_contacts_in_world:min={min_world_contacts}")

    if cell.scene == "sharpa_wave":
        sens = fields["sensordata"]
        meta_errs = validate_sharpa_tactile_sensor_metadata(
            sensor_adr=recomputed.sensor_adr,
            sensor_dim=recomputed.sensor_dim,
            sensor_cutoff=recomputed.sensor_cutoff,
            nsensordata=int(sens.shape[2]),
        )
        tactile = None
        if (
            meta_errs
            or recomputed.sensor_adr is None
            or recomputed.sensor_dim is None
            or recomputed.sensor_cutoff is None
        ):
            errs.extend(meta_errs or ["missing_sharpa_tactile_sensor_metadata"])
        else:
            tactile = evaluate_tactile_witness(
                sensor_adr=recomputed.sensor_adr,
                sensor_dim=recomputed.sensor_dim,
                sensor_cutoff=recomputed.sensor_cutoff,
                sensordata=sens,
            )
            if not tactile.all_finite or not tactile.all_nonnegative:
                errs.append("invalid_or_negative_sharpa_tactile_sensordata")
            if not tactile.within_cutoff:
                errs.append("sharpa_tactile_sensordata_exceeds_cutoff")
        if cell.witness_scope == "full_grasp_lift_and_taxels":
            if recomputed.mug_bottom_z_kin is None or not bool(np.all(np.isfinite(recomputed.mug_bottom_z_kin))):
                errs.append("missing_or_nonfinite_recomputed_mug_bottom_z")
            else:
                env0_slot = cell.logical_env_ids.index(0)
                env0_mug = recomputed.mug_bottom_z_kin[:, env0_slot]
                if float(np.min(env0_mug)) < SHARPA_MUG_FLOOR_THRESHOLD_M:
                    errs.append(f"mug_bottom_z_below_threshold:{float(np.min(env0_mug)):.6f}")
                lift_delta = float(np.max(env0_mug) - env0_mug[0])
                if lift_delta < SHARPA_MUG_DELTA_LIFT_MIN_M:
                    errs.append(f"mug_lift_delta_below_min:{lift_delta:.6f}<{SHARPA_MUG_DELTA_LIFT_MIN_M}")
                if tactile is not None and tactile.passed:
                    env0_distinct = int(tactile.max_distinct_active_taxels_by_env[env0_slot])
                    if env0_distinct < SHARPA_DISTINCT_ACTIVE_TAXELS_MIN:
                        errs.append(f"active_taxels_below_min:{env0_distinct}<{SHARPA_DISTINCT_ACTIVE_TAXELS_MIN}")
    return len(errs) == 0, min_com, min_gz, errs
