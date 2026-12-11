"""Stage 3A physical witnesses (primitives + compiled meshes, strict contact parser, tactile, relative lift) & strict comparator."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Literal

import mujoco
import numpy as np
import numpy.typing as npt

from stage2_pkg.diagnostics import (
    GEOM_BOX,
    GEOM_CAPSULE,
    GEOM_CYLINDER,
    GEOM_ELLIPSOID,
    GEOM_MESH,
    GEOM_PLANE,
    GEOM_SPHERE,
    GEOM_TYPE_NAMES,
)
from stage2_pkg.protocols import NDArrayF32, NDArrayF64, NDArrayI32, NDArrayI64
from stage3_pkg.comparator import compare_traces_bitwise
from stage3_pkg.schema import (
    SHARPA_DISTINCT_ACTIVE_TAXELS_MIN,
    SHARPA_MUG_DELTA_LIFT_MIN_M,
    SHARPA_MUG_FLOOR_THRESHOLD_M,
    SIGNED_FLOOR_THRESHOLD_M,
    EnvFloorWitness,
    FloorWitnessBundle,
    G1SceneWitness,
    SceneId,
    SharpaSceneWitness,
    TactileWitness,
)

__all__ = [
    "compare_traces_bitwise",
    "compute_body_bottom_z_series",
    "compute_moving_coll_floor_witness",
    "count_named_pair_contacts",
    "evaluate_g1_witness",
    "evaluate_sharpa_witness",
    "evaluate_tactile_witness",
    "hash_contact_pair_multiset",
    "resolve_named_contact_groups",
]


def _geom_bottom_z_matrix(
    geom_type: int,
    geom_size: NDArrayF64,
    geom_dataid: int,
    mesh_vert: NDArrayF64,
    mesh_vertadr: NDArrayI32,
    mesh_vertnum: NDArrayI32,
    cz: NDArrayF64,
    r2: NDArrayF64,
) -> NDArrayF64 | None:
    """Compute exact world-frame minimum z of one geom across shape (T, W). Returns None if unsupported type."""
    r20 = r2[..., 0]
    r21 = r2[..., 1]
    r22 = r2[..., 2]
    s0, s1, s2 = float(geom_size[0]), float(geom_size[1]), float(geom_size[2])

    if geom_type == GEOM_SPHERE:
        return np.asarray(cz - s0, dtype=np.float64)
    if geom_type == GEOM_CAPSULE:
        return np.asarray(cz - (s1 * np.abs(r22) + s0), dtype=np.float64)
    if geom_type == GEOM_BOX:
        return np.asarray(cz - (s0 * np.abs(r20) + s1 * np.abs(r21) + s2 * np.abs(r22)), dtype=np.float64)
    if geom_type == GEOM_CYLINDER:
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r22 * r22)))
        return np.asarray(cz - (s1 * np.abs(r22) + s0 * sin_t), dtype=np.float64)
    if geom_type == GEOM_ELLIPSOID:
        return np.asarray(cz - np.sqrt((s0 * r20) ** 2 + (s1 * r21) ** 2 + (s2 * r22) ** 2), dtype=np.float64)
    if geom_type == GEOM_MESH:
        if geom_dataid < 0 or geom_dataid >= int(mesh_vertadr.shape[0]):
            return None
        v0 = int(mesh_vertadr[geom_dataid])
        vn = int(mesh_vertnum[geom_dataid])
        if vn <= 0:
            return None
        verts = mesh_vert[v0 : v0 + vn]
        proj = np.einsum("twk,vk->twv", r2, verts)
        return np.asarray(cz + np.min(proj, axis=-1), dtype=np.float64)
    return None


def compute_moving_coll_floor_witness(
    geom_bodyid: NDArrayI32,
    geom_contype: NDArrayI32,
    geom_conaffinity: NDArrayI32,
    geom_type: NDArrayI32,
    geom_size: NDArrayF64,
    geom_dataid: NDArrayI32,
    geom_names: tuple[str, ...],
    mesh_vert: NDArrayF64,
    mesh_vertadr: NDArrayI32,
    mesh_vertnum: NDArrayI32,
    geom_xpos: npt.NDArray[np.floating],
    geom_xmat: npt.NDArray[np.floating],
    body_com_z: npt.NDArray[np.floating],
    logical_env_ids: NDArrayI32,
    floor_geom_id: int = 0,
    floor_z_m: float = 0.0,
    threshold_m: float = SIGNED_FLOOR_THRESHOLD_M,
) -> FloorWitnessBundle:
    """Exact ground-clearance witness for ALL moving collision geoms (primitives + compiled meshes) per env."""
    gx = np.asarray(geom_xpos, dtype=np.float64)
    gm = np.asarray(geom_xmat, dtype=np.float64)
    bz = np.asarray(body_com_z, dtype=np.float64)
    _nsteps, nworld, ngeom, _ = gx.shape

    eval_ids: list[int] = []
    exempt_ids: list[int] = []
    unsupported_ids: list[int] = []
    for g in range(ngeom):
        is_static = int(geom_bodyid[g]) == 0
        is_visual = int(geom_contype[g]) == 0 and int(geom_conaffinity[g]) == 0
        if is_static or is_visual or int(geom_type[g]) == GEOM_PLANE:
            exempt_ids.append(g)
        else:
            eval_ids.append(g)

    per_env_min_z = np.full((nworld,), np.inf, dtype=np.float64)
    per_env_worst_g = np.full((nworld,), -1, dtype=np.int32)
    per_env_worst_step = np.full((nworld,), -1, dtype=np.int32)
    per_env_finite = np.ones((nworld,), dtype=np.bool_)

    for w in range(nworld):
        if not (np.all(np.isfinite(gx[:, w])) and np.all(np.isfinite(gm[:, w])) and np.all(np.isfinite(bz[:, w]))):
            per_env_finite[w] = False

    for g in eval_ids:
        cz = gx[:, :, g, 2]
        r2 = gm[:, :, g, 2, :]
        z_mat = _geom_bottom_z_matrix(
            geom_type=int(geom_type[g]),
            geom_size=geom_size[g],
            geom_dataid=int(geom_dataid[g]),
            mesh_vert=mesh_vert,
            mesh_vertadr=mesh_vertadr,
            mesh_vertnum=mesh_vertnum,
            cz=cz,
            r2=r2,
        )
        if z_mat is None:
            unsupported_ids.append(g)
            continue
        clearance = z_mat - floor_z_m
        for w in range(nworld):
            if not per_env_finite[w]:
                continue
            col = clearance[:, w]
            if not np.all(np.isfinite(col)):
                per_env_finite[w] = False
                continue
            step_idx = int(np.argmin(col))
            val = float(col[step_idx])
            if val < per_env_min_z[w]:
                per_env_min_z[w] = val
                per_env_worst_g[w] = g
                per_env_worst_step[w] = step_idx

    env_records: list[EnvFloorWitness] = []
    all_passed = len(unsupported_ids) == 0 and len(eval_ids) > 0
    for w in range(nworld):
        fin = bool(per_env_finite[w])
        min_z = float(per_env_min_z[w]) if fin and math.isfinite(float(per_env_min_z[w])) else -999999.0
        min_com = float(np.min(bz[:, w]) - floor_z_m) if (fin and bz.shape[2] > 0) else -999999.0
        wg = int(per_env_worst_g[w])
        wname = geom_names[wg] if 0 <= wg < len(geom_names) else "none"
        wtype = GEOM_TYPE_NAMES.get(int(geom_type[wg]), "unknown") if 0 <= wg < ngeom else "none"
        p_floor = fin and (len(unsupported_ids) == 0) and (min_z >= threshold_m)
        p_com = fin and (min_com >= 0.0)
        if not (p_floor and p_com):
            all_passed = False
        env_records.append(
            EnvFloorWitness(
                env_id=int(logical_env_ids[w]),
                min_moving_coll_geom_z_m=round(min_z, 6),
                worst_geom_id=wg,
                worst_geom_name=wname,
                worst_geom_type=wtype,
                worst_step=int(per_env_worst_step[w]),
                min_body_com_z_m=round(min_com, 6),
                all_geom_finite=fin,
                passed_floor_threshold=p_floor,
                passed_com_nonnegative=p_com,
            )
        )

    return FloorWitnessBundle(
        floor_plane_geom_id=floor_geom_id,
        floor_plane_z_m=floor_z_m,
        threshold_m=threshold_m,
        evaluated_moving_coll_geom_ids=tuple(eval_ids),
        exempt_static_or_visual_geom_ids=tuple(exempt_ids),
        unsupported_geom_ids=tuple(unsupported_ids),
        per_env=tuple(env_records),
        all_envs_passed=all_passed,
    )


def compute_body_bottom_z_series(
    mjm: mujoco.MjModel,
    geom_xpos: npt.NDArray[np.floating],
    geom_xmat: npt.NDArray[np.floating],
    body_id: int,
) -> NDArrayF64:
    """Exact minimum world z across all collision geoms attached to `body_id`, returning shape (T, W)."""
    gx = np.asarray(geom_xpos, dtype=np.float64)
    gm = np.asarray(geom_xmat, dtype=np.float64)
    t_len, nworld, ngeom, _ = gx.shape
    mesh_vert = np.asarray(mjm.mesh_vert, dtype=np.float64)
    mesh_vertadr = np.asarray(mjm.mesh_vertadr, dtype=np.int32)
    mesh_vertnum = np.asarray(mjm.mesh_vertnum, dtype=np.int32)
    geom_size = np.asarray(mjm.geom_size, dtype=np.float64)

    out = np.full((t_len, nworld), np.inf, dtype=np.float64)
    found = False
    for g in range(ngeom):
        if int(mjm.geom_bodyid[g]) != body_id:
            continue
        if int(mjm.geom_contype[g]) == 0 and int(mjm.geom_conaffinity[g]) == 0:
            continue
        z_mat = _geom_bottom_z_matrix(
            geom_type=int(mjm.geom_type[g]),
            geom_size=geom_size[g],
            geom_dataid=int(mjm.geom_dataid[g]),
            mesh_vert=mesh_vert,
            mesh_vertadr=mesh_vertadr,
            mesh_vertnum=mesh_vertnum,
            cz=gx[:, :, g, 2],
            r2=gm[:, :, g, 2, :],
        )
        if z_mat is None:
            raise ValueError(f"Unsupported geom_type {int(mjm.geom_type[g])} on body_id={body_id}, geom_id={g}")
        out = np.minimum(out, z_mat)
        found = True
    if not found:
        raise ValueError(f"No collision geoms found on body_id={body_id}")
    return out


def count_named_pair_contacts(
    contact_worldid: NDArrayI32,
    contact_geom: NDArrayI32,
    nacon: int,
    nworld: int,
    group_a: frozenset[int],
    group_b: frozenset[int],
    ngeom: int,
) -> tuple[NDArrayI64, NDArrayI64, list[list[tuple[int, int]]]]:
    """Fail-closed contact parser: rejects negative/truncated nacon, invalid world/geom IDs, or empty named groups."""
    if nworld <= 0 or ngeom <= 0:
        raise ValueError(f"Invalid nworld={nworld} or ngeom={ngeom}")
    if not group_a or not group_b:
        raise ValueError("Named contact groups must be non-empty")
    if nacon < 0:
        raise ValueError(f"Negative contact count nacon={nacon}")
    if contact_worldid.ndim != 1 or contact_geom.ndim != 2 or contact_geom.shape[1] != 2:
        raise ValueError(f"Malformed contact array shapes: worldid={contact_worldid.shape}, geom={contact_geom.shape}")
    if nacon > int(contact_worldid.shape[0]) or nacon > int(contact_geom.shape[0]):
        raise ValueError(
            f"Truncated contact buffer: nacon={nacon} exceeds worldid={contact_worldid.shape[0]} or geom={contact_geom.shape[0]}"
        )

    tot = np.zeros((nworld,), dtype=np.int64)
    pair_cnt = np.zeros((nworld,), dtype=np.int64)
    pairs_by_world: list[list[tuple[int, int]]] = [[] for _ in range(nworld)]
    for i in range(nacon):
        wid = int(contact_worldid[i])
        g0 = int(contact_geom[i, 0])
        g1 = int(contact_geom[i, 1])
        if wid < 0 or wid >= nworld:
            raise ValueError(f"Invalid contact worldid={wid} at contact[{i}] (nworld={nworld})")
        if g0 < 0 or g0 >= ngeom or g1 < 0 or g1 >= ngeom:
            raise ValueError(f"Invalid contact geom pair ({g0}, {g1}) at contact[{i}] (ngeom={ngeom})")
        tot[wid] += 1
        pairs_by_world[wid].append((g0, g1) if g0 <= g1 else (g1, g0))
        if (g0 in group_a and g1 in group_b) or (g1 in group_a and g0 in group_b):
            pair_cnt[wid] += 1
    return tot, pair_cnt, pairs_by_world


def evaluate_tactile_witness(
    sensor_adr: NDArrayI32,
    sensor_dim: NDArrayI32,
    sensor_cutoff: NDArrayF64,
    sensordata: NDArrayF32,
) -> TactileWitness:
    """Validate channel-major tactile sensordata (T, W, D): finite, >=0, <=cutoff, ch0 & any-channel distinct taxels."""
    sd = np.asarray(sensordata, dtype=np.float32)
    t_len, nworld, _ = sd.shape
    all_fin = bool(np.all(np.isfinite(sd)))
    if not all_fin:
        return TactileWitness(
            all_finite=False,
            all_nonnegative=False,
            within_cutoff=False,
            min_val=-999999.0,
            max_val=999999.0,
            max_distinct_active_taxels_by_env=tuple(0 for _ in range(nworld)),
            max_active_taxels_ch0_by_env=tuple(0 for _ in range(nworld)),
            max_nonzero_entries_by_env=tuple(0 for _ in range(nworld)),
            passed=False,
        )
    min_v = float(np.min(sd))
    max_v = float(np.max(sd))
    all_nonneg = min_v >= 0.0
    within_cut = True
    distinct_active_per_step = np.zeros((t_len, nworld), dtype=np.int64)
    ch0_active_per_step = np.zeros((t_len, nworld), dtype=np.int64)
    for sid in range(int(sensor_adr.shape[0])):
        adr = int(sensor_adr[sid])
        dim = int(sensor_dim[sid])
        cut = float(sensor_cutoff[sid])
        seg = sd[:, :, adr : adr + dim]
        if cut > 0.0 and float(np.max(seg)) > cut + 1e-6:
            within_cut = False
        ncon = dim // 3
        if ncon > 0 and dim == 3 * ncon:
            # Installed mujoco_warp._src.sensor._sensor_tactile (lines 2315-2321): adr + c * ncon + vertid
            seg_ch = seg.reshape(t_len, nworld, 3, ncon)
            ch0_active_per_step += np.sum(seg_ch[:, :, 0, :] > 0.0, axis=-1)
            distinct_active_per_step += np.sum(np.any(seg_ch > 0.0, axis=2), axis=-1)
        elif dim > 0:
            ch0_active_per_step += np.sum(seg > 0.0, axis=-1)
            distinct_active_per_step += np.sum(seg > 0.0, axis=-1)
    nz_per_step = np.sum(sd > 0.0, axis=-1)
    max_distinct = tuple(int(np.max(distinct_active_per_step[:, w])) for w in range(nworld))
    max_ch0 = tuple(int(np.max(ch0_active_per_step[:, w])) for w in range(nworld))
    max_nz = tuple(int(np.max(nz_per_step[:, w])) for w in range(nworld))
    passed = all_fin and all_nonneg and within_cut
    return TactileWitness(
        all_finite=all_fin,
        all_nonnegative=all_nonneg,
        within_cutoff=within_cut,
        min_val=min_v,
        max_val=max_v,
        max_distinct_active_taxels_by_env=max_distinct,
        max_active_taxels_ch0_by_env=max_ch0,
        max_nonzero_entries_by_env=max_nz,
        passed=passed,
    )


def evaluate_sharpa_witness(
    window_kind: str,
    logical_env_ids: NDArrayI32,
    total_contacts_tw: NDArrayI64,
    hand_mug_contacts_tw: NDArrayI64,
    mug_bottom_z_tw: NDArrayF64,
    mug_xpos_z_tw: NDArrayF64,
    tactile: TactileWitness,
    floor_ok: bool,
    mj_overflow_union: int,
) -> SharpaSceneWitness:
    """Evaluate strict original +0.040m lift & >=200 distinct taxel canonical env0 vs perturbed env>=1 witnesses."""
    nworld = int(logical_env_ids.shape[0])
    cum_tot = tuple(int(np.sum(total_contacts_tw[:, w])) for w in range(nworld))
    cum_hm = tuple(int(np.sum(hand_mug_contacts_tw[:, w])) for w in range(nworld))
    min_step_hm = tuple(int(np.min(hand_mug_contacts_tw[:, w])) for w in range(nworld))
    delta_bottom = tuple(float(np.max(mug_bottom_z_tw[:, w]) - mug_bottom_z_tw[0, w]) for w in range(nworld))

    env0_slots = [w for w, eid in enumerate(logical_env_ids.tolist()) if eid == 0]
    w0 = env0_slots[0] if env0_slots else 0

    e0_max_tot = int(np.max(total_contacts_tw[:, w0]))
    e0_max_hm = int(np.max(hand_mug_contacts_tw[:, w0]))
    e0_cum_hm = int(np.sum(hand_mug_contacts_tw[:, w0]))
    e0_min_hm = int(np.min(hand_mug_contacts_tw[:, w0]))
    e0_distinct = int(tactile.max_distinct_active_taxels_by_env[w0])
    e0_ch0 = int(tactile.max_active_taxels_ch0_by_env[w0])
    e0_nz = int(tactile.max_nonzero_entries_by_env[w0])
    e0_init_b = float(mug_bottom_z_tw[0, w0])
    e0_min_b = float(np.min(mug_bottom_z_tw[:, w0]))
    e0_max_db = float(np.max(mug_bottom_z_tw[:, w0]) - e0_init_b)
    e0_init_x = float(mug_xpos_z_tw[0, w0])
    e0_max_dx = float(np.max(mug_xpos_z_tw[:, w0]) - e0_init_x)

    if window_kind == "timing_t350_400":
        passed_env0 = floor_ok and tactile.passed and (mj_overflow_union == 0) and (e0_min_hm >= 1)
        passed_pert = all(
            floor_ok and tactile.passed and (mj_overflow_union == 0) and (min_step_hm[w] >= 1) for w in range(nworld)
        )
        wk: Literal["canonical_s600", "timing_t350_400"] = "timing_t350_400"
    else:
        passed_env0 = (
            floor_ok
            and tactile.passed
            and (mj_overflow_union == 0)
            and (e0_max_tot >= 10)
            and (e0_max_hm >= 4)
            and (e0_cum_hm >= 500)
            and (e0_distinct >= SHARPA_DISTINCT_ACTIVE_TAXELS_MIN)
            and (e0_min_b >= SHARPA_MUG_FLOOR_THRESHOLD_M)
            and (e0_max_db >= SHARPA_MUG_DELTA_LIFT_MIN_M)
        )
        pert_slots = [w for w, eid in enumerate(logical_env_ids.tolist()) if eid != 0]
        passed_pert = all((cum_tot[w] > 0) and (cum_hm[w] > 0) for w in pert_slots)
        wk = "canonical_s600"

    return SharpaSceneWitness(
        window_kind=wk,
        env0_max_total_contacts=e0_max_tot,
        env0_max_hand_mug_contacts=e0_max_hm,
        env0_cum_hand_mug_contacts=e0_cum_hm,
        env0_min_step_hand_mug_contacts=e0_min_hm,
        env0_max_distinct_active_taxels=e0_distinct,
        env0_max_active_taxels_ch0=e0_ch0,
        env0_max_nonzero_tactile=e0_nz,
        env0_init_mug_bottom_z_m=round(e0_init_b, 6),
        env0_min_mug_bottom_z_m=round(e0_min_b, 6),
        env0_max_mug_bottom_delta_z_m=round(e0_max_db, 6),
        env0_init_mug_xpos_z_m=round(e0_init_x, 6),
        env0_max_mug_xpos_delta_z_m=round(e0_max_dx, 6),
        per_env_cum_total_contacts=cum_tot,
        per_env_cum_hand_mug_contacts=cum_hm,
        per_env_min_step_hand_mug_contacts=min_step_hm,
        per_env_max_mug_bottom_delta_z_m=tuple(round(v, 6) for v in delta_bottom),
        passed_canonical_env0=passed_env0,
        passed_perturbed_envs=passed_pert,
        passed=passed_env0 and passed_pert,
    )


def evaluate_g1_witness(
    total_contacts_tw: NDArrayI64,
    foot_floor_contacts_tw: NDArrayI64,
    floor_ok: bool,
    mj_overflow_union: int,
) -> G1SceneWitness:
    nworld = int(total_contacts_tw.shape[1])
    cum_tot = tuple(int(np.sum(total_contacts_tw[:, w])) for w in range(nworld))
    cum_ff = tuple(int(np.sum(foot_floor_contacts_tw[:, w])) for w in range(nworld))
    zero_ov = mj_overflow_union == 0
    passed = floor_ok and zero_ov and all(c > 0 for c in cum_tot) and all(c > 0 for c in cum_ff)
    return G1SceneWitness(
        per_env_cum_total_contacts=cum_tot,
        per_env_cum_foot_floor_contacts=cum_ff,
        passed_zero_overflow=zero_ov,
        passed=passed,
    )


def resolve_named_contact_groups(
    mjm: mujoco.MjModel,
    scene: SceneId,
) -> tuple[frozenset[int], frozenset[int], int]:
    """Single source of truth for named contact geom groups and mug body_id (or -1 for G1)."""
    if scene == "sharpa_wave":
        mug_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mug")
        if mug_bid <= 0:
            raise ValueError("Named body 'mug' not found in sharpa_wave model")
        group_a = frozenset(g for g in range(int(mjm.ngeom)) if int(mjm.geom_bodyid[g]) not in (0, mug_bid))
        group_b = frozenset(g for g in range(int(mjm.ngeom)) if int(mjm.geom_bodyid[g]) == mug_bid)
        return group_a, group_b, mug_bid
    lfoot = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    if lfoot <= 0 or rfoot <= 0:
        raise ValueError("Named foot bodies not found in unitree_g1_with_hands model")
    group_a = frozenset(g for g in range(int(mjm.ngeom)) if int(mjm.geom_bodyid[g]) in (lfoot, rfoot))
    return group_a, frozenset({0}), -1


def hash_contact_pair_multiset(pairs: list[tuple[int, int]]) -> int:
    """Order-invariant 64-bit hash of a world's sorted contact (geom_a, geom_b) multiset at one step."""
    canon = sorted(Counter(pairs).items())
    digest = hashlib.blake2b(repr(canon).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)
