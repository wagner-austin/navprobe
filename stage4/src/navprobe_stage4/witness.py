"""Continuation-state verification, frozen asset/scene verification, and CPU MuJoCo 4.1.0 physical witnesses."""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    PINNED_SCENE_CLOSURE_FILES,
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    SHARPA_DISTINCT_ACTIVE_TAXELS_MIN,
    SHARPA_EXPECTED_TACTILE_SENSOR_COUNT,
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    SHARPA_EXPECTED_TACTILE_TAXEL_COUNT,
    SHARPA_MUG_DELTA_LIFT_MIN_M,
    SHARPA_MUG_FLOOR_THRESHOLD_M,
    SIGNED_FLOOR_THRESHOLD_M,
    TRACKED_SEVEN_FIELDS,
    PhysicalWitnessVerdict,
    SceneId,
    WitnessScopeId,
)

Float64Array = NDArray[np.float64]
StateArrayMap = dict[str, NDArray[np.float32]]

# MuJoCo mjtGeom integer enum values (verified against mujoco 4.1.0)
GEOM_PLANE: int = 0
GEOM_SPHERE: int = 2
GEOM_CAPSULE: int = 3
GEOM_ELLIPSOID: int = 4
GEOM_CYLINDER: int = 5
GEOM_BOX: int = 6
GEOM_MESH: int = 7

SCENE_XML_REL: dict[SceneId, str] = {
    "sharpa_wave": "scenes/mjw_v4_1_0/benchmarks/sharpa_wave/scene.xml",
    "unitree_g1_with_hands": "scenes/menagerie_526cc497/unitree_g1/scene_with_hands.xml",
}


def expected_eleven_field_shapes(scene: SceneId, nworld: int) -> dict[str, tuple[int, ...]]:
    """Return exact expected (dtype='<f4') shapes for all 11 continuation fields for (scene, nworld)."""
    d = SCENE_DIMS[scene]
    return {
        "qpos": (nworld, d["nq"]),
        "qvel": (nworld, d["nv"]),
        "qacc": (nworld, d["nv"]),
        "qfrc_smooth": (nworld, d["nv"]),
        "qfrc_constraint": (nworld, d["nv"]),
        "qacc_warmstart": (nworld, d["nv"]),
        "ctrl": (nworld, d["nu"]),
        "time": (nworld,),
        "qfrc_applied": (nworld, d["nv"]),
        "xfrc_applied": (nworld, d["nbody"], 6),
        "sensordata": (nworld, d["nsensordata"]),
    }


def compute_eleven_field_state_sha256(
    state: Mapping[str, Float32Array],
    *,
    scene: SceneId,
    nworld: int,
) -> str:
    """Strictly validate all 11 continuation fields (names, shapes, <f4 dtype) and return canonical SHA-256."""
    expected = expected_eleven_field_shapes(scene, nworld)
    got_keys = set(state.keys())
    exp_keys = set(CONTINUATION_ELEVEN_FIELDS)
    if got_keys != exp_keys:
        missing = sorted(exp_keys - got_keys)
        extra = sorted(got_keys - exp_keys)
        raise ValueError(f"11-field continuation key mismatch: missing={missing}, extra={extra}")

    h = hashlib.sha256()
    for key in sorted(CONTINUATION_ELEVEN_FIELDS):
        arr = np.ascontiguousarray(state[key])
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"Continuation field {key}: expected <f4, got {arr.dtype}")
        if arr.shape != expected[key]:
            raise ValueError(f"Continuation field {key}: expected shape {expected[key]}, got {arr.shape}")
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_eleven_field_restore_exact(
    pre_state: Mapping[str, Float32Array],
    post_state: Mapping[str, Float32Array],
    *,
    scene: SceneId,
    nworld: int,
) -> tuple[bool, str, str, list[str]]:
    """Verify every one of the 11 continuation fields matches bit-for-bit after capture restore."""
    pre_sha = compute_eleven_field_state_sha256(pre_state, scene=scene, nworld=nworld)
    post_sha = compute_eleven_field_state_sha256(post_state, scene=scene, nworld=nworld)
    differing: list[str] = []
    for key in CONTINUATION_ELEVEN_FIELDS:
        ua = np.ascontiguousarray(pre_state[key], dtype=np.dtype("<f4")).view(np.uint32)
        ub = np.ascontiguousarray(post_state[key], dtype=np.dtype("<f4")).view(np.uint32)
        if not bool(np.array_equal(ua, ub)):
            differing.append(key)
    matched = (pre_sha == post_sha) and (len(differing) == 0)
    return matched, pre_sha, post_sha, differing


def compute_final_seven_field_sha256(fields: Mapping[str, Float32Array]) -> str:
    """Canonical SHA-256 over frame [-1] of TRACKED_SEVEN_FIELDS in sorted key order."""
    h = hashlib.sha256()
    for key in sorted(TRACKED_SEVEN_FIELDS):
        arr = np.ascontiguousarray(fields[key][-1], dtype=np.dtype("<f4"))
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_scene_closure_manifest(
    scene_root_dir: pathlib.Path,
    manifest_path: pathlib.Path,
) -> tuple[str, int]:
    """Verify every file listed in canonical scene_closure_manifest.json ('files_sha256' under scene_root_dir/scenes)."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Scene closure manifest missing: {manifest_path}")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    raw_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("files_sha256"), dict):
        raise ValueError(f"Malformed scene closure manifest (expected 'files_sha256'): {manifest_path}")
    files_map: dict[str, str] = {}
    for k, v in raw_obj["files_sha256"].items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("Non-string entry in scene closure manifest")
        files_map[k] = v

    for rel in sorted(files_map):
        target = scene_root_dir / "scenes" / rel
        if not target.is_file():
            raise FileNotFoundError(f"Scene closure file missing: {target}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != files_map[rel]:
            raise ValueError(f"Scene closure SHA-256 mismatch on {rel}: {actual} != {files_map[rel]}")

    count = len(files_map)
    declared = int(raw_obj.get("file_count", -1))
    if declared != count:
        raise ValueError(f"Scene closure declared file_count={declared} != verified={count}")
    if manifest_sha != PINNED_SCENE_CLOSURE_SHA256 or count != PINNED_SCENE_CLOSURE_FILES:
        raise ValueError(
            f"Scene closure mismatch: got ({manifest_sha}, {count}), expected ({PINNED_SCENE_CLOSURE_SHA256}, {PINNED_SCENE_CLOSURE_FILES})"
        )
    return manifest_sha, count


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


@dataclass(frozen=True)
class KinematicWitnessArrays:
    body_com_z_kin: Float64Array
    min_moving_coll_geom_z_tw: Float64Array
    mug_bottom_z_kin: Float64Array | None
    sensor_adr: Int32Array | None = None
    sensor_dim: Int32Array | None = None
    sensor_cutoff: Float64Array | None = None


def _geom_bottom_z(
    *,
    gtype: int,
    size: Float64Array,
    dataid: int,
    mesh_vert: Float64Array,
    mesh_vertadr: Int32Array,
    mesh_vertnum: Int32Array,
    cz: Float64Array,
    r2: Float64Array,
) -> Float64Array:
    r20, r21, r22 = r2[..., 0], r2[..., 1], r2[..., 2]
    s0, s1, s2 = float(size[0]), float(size[1]), float(size[2])
    if gtype == GEOM_SPHERE:
        return np.asarray(cz - s0, dtype=np.dtype("<f8"))
    if gtype == GEOM_CAPSULE:
        return np.asarray(cz - (s1 * np.abs(r22) + s0), dtype=np.dtype("<f8"))
    if gtype == GEOM_BOX:
        return np.asarray(cz - (s0 * np.abs(r20) + s1 * np.abs(r21) + s2 * np.abs(r22)), dtype=np.dtype("<f8"))
    if gtype == GEOM_CYLINDER:
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r22 * r22)))
        return np.asarray(cz - (s1 * np.abs(r22) + s0 * sin_t), dtype=np.dtype("<f8"))
    if gtype == GEOM_ELLIPSOID:
        return np.asarray(cz - np.sqrt((s0 * r20) ** 2 + (s1 * r21) ** 2 + (s2 * r22) ** 2), dtype=np.dtype("<f8"))
    if gtype == GEOM_MESH:
        v0, vn = int(mesh_vertadr[dataid]), int(mesh_vertnum[dataid])
        verts = mesh_vert[v0 : v0 + vn]
        return np.asarray(cz + np.min(np.einsum("twk,vk->twv", r2, verts), axis=-1), dtype=np.dtype("<f8"))
    raise ValueError(f"Unsupported collision geom type: {gtype}")


def compute_cpu_kinematic_witnesses(
    scene_root_dir: pathlib.Path,
    scene: SceneId,
    qpos_seq: Float32Array,
) -> KinematicWitnessArrays:
    """Replay qpos through isolated CPU MuJoCo 4.1.0 mj_kinematics to produce exact physical witness arrays."""
    import mujoco

    xml_path = scene_root_dir / SCENE_XML_REL[scene]
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd = mujoco.MjData(mjm)
    t_len, nworld, nq = qpos_seq.shape
    if nq != int(mjm.nq):
        raise ValueError(f"qpos dim {nq} != model nq {int(mjm.nq)}")

    ngeom = int(mjm.ngeom)
    nbody = int(mjm.nbody)
    geom_xpos = np.zeros((t_len, nworld, ngeom, 3), dtype=np.dtype("<f8"))
    geom_xmat = np.zeros((t_len, nworld, ngeom, 3, 3), dtype=np.dtype("<f8"))
    body_com_z = np.zeros((t_len, nworld, nbody - 1), dtype=np.dtype("<f8"))

    for t in range(t_len):
        for w in range(nworld):
            mjd.qpos[:] = qpos_seq[t, w].astype(np.float64)
            mujoco.mj_kinematics(mjm, mjd)
            mujoco.mj_comPos(mjm, mjd)
            geom_xpos[t, w] = mjd.geom_xpos
            geom_xmat[t, w] = mjd.geom_xmat.reshape(ngeom, 3, 3)
            body_com_z[t, w] = mjd.xipos[1:, 2]

    geom_bodyid = np.asarray(mjm.geom_bodyid, dtype=np.int32)
    geom_contype = np.asarray(mjm.geom_contype, dtype=np.int32)
    geom_conaffinity = np.asarray(mjm.geom_conaffinity, dtype=np.int32)
    geom_type = np.asarray(mjm.geom_type, dtype=np.int32)
    geom_size = np.asarray(mjm.geom_size, dtype=np.float64)
    geom_dataid = np.asarray(mjm.geom_dataid, dtype=np.int32)
    mesh_vert = np.asarray(mjm.mesh_vert, dtype=np.float64)
    mesh_vertadr = np.asarray(mjm.mesh_vertadr, dtype=np.int32)
    mesh_vertnum = np.asarray(mjm.mesh_vertnum, dtype=np.int32)

    min_z = np.full((t_len, nworld), np.inf, dtype=np.dtype("<f8"))
    found_any = False
    for g in range(ngeom):
        if int(geom_bodyid[g]) == 0:
            continue
        if int(geom_contype[g]) == 0 and int(geom_conaffinity[g]) == 0:
            continue
        if int(geom_type[g]) == GEOM_PLANE:
            continue
        bz = _geom_bottom_z(
            gtype=int(geom_type[g]),
            size=geom_size[g],
            dataid=int(geom_dataid[g]),
            mesh_vert=mesh_vert,
            mesh_vertadr=mesh_vertadr,
            mesh_vertnum=mesh_vertnum,
            cz=geom_xpos[:, :, g, 2],
            r2=geom_xmat[:, :, g, 2, :],
        )
        min_z = np.minimum(min_z, bz)
        found_any = True
    if not found_any:
        raise RuntimeError(f"No moving collision geoms found in {scene}")

    mug_z: Float64Array | None = None
    s_adr: Int32Array | None = None
    s_dim: Int32Array | None = None
    s_cut: Float64Array | None = None
    if scene == "sharpa_wave":
        mug_bid = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mug"))
        if mug_bid <= 0:
            raise RuntimeError("Could not resolve mug body ID in sharpa_wave")
        mug_min = np.full((t_len, nworld), np.inf, dtype=np.dtype("<f8"))
        mug_found = False
        for g in range(ngeom):
            if int(geom_bodyid[g]) != mug_bid:
                continue
            if int(geom_contype[g]) == 0 and int(geom_conaffinity[g]) == 0:
                continue
            bz = _geom_bottom_z(
                gtype=int(geom_type[g]),
                size=geom_size[g],
                dataid=int(geom_dataid[g]),
                mesh_vert=mesh_vert,
                mesh_vertadr=mesh_vertadr,
                mesh_vertnum=mesh_vertnum,
                cz=geom_xpos[:, :, g, 2],
                r2=geom_xmat[:, :, g, 2, :],
            )
            mug_min = np.minimum(mug_min, bz)
            mug_found = True
        if not mug_found:
            raise RuntimeError("No collision geoms found on mug body")
        mug_z = np.ascontiguousarray(mug_min, dtype=np.dtype("<f8"))
        s_adr = np.ascontiguousarray(mjm.sensor_adr, dtype=np.dtype("<i4"))
        s_dim = np.ascontiguousarray(mjm.sensor_dim, dtype=np.dtype("<i4"))
        s_cut = np.ascontiguousarray(mjm.sensor_cutoff, dtype=np.dtype("<f8"))

    return KinematicWitnessArrays(
        body_com_z_kin=np.ascontiguousarray(body_com_z, dtype=np.dtype("<f8")),
        min_moving_coll_geom_z_tw=np.ascontiguousarray(min_z, dtype=np.dtype("<f8")),
        mug_bottom_z_kin=mug_z,
        sensor_adr=s_adr,
        sensor_dim=s_dim,
        sensor_cutoff=s_cut,
    )


def evaluate_tactile_distinct_taxels(
    *,
    sensor_adr: Int32Array,
    sensor_dim: Int32Array,
    sensor_cutoff: Float64Array,
    sensordata: Float32Array,
) -> tuple[bool, tuple[int, ...], list[str]]:
    """Validate sharpa_wave tactile metadata and channel-major distinct active taxels per env."""
    errs: list[str] = []
    nsensordata = int(sensordata.shape[2])
    nsensor = int(sensor_adr.shape[0])
    if nsensor != SHARPA_EXPECTED_TACTILE_SENSOR_COUNT:
        errs.append(f"tactile_sensor_count:{nsensor}!={SHARPA_EXPECTED_TACTILE_SENSOR_COUNT}")
    if nsensordata != SCENE_FIELD_DIMS["sharpa_wave"]["sensordata"]:
        errs.append(f"tactile_nsensordata:{nsensordata}")
    dims_tuple = tuple(int(sensor_dim[i]) for i in range(nsensor))
    if dims_tuple != SHARPA_EXPECTED_TACTILE_SENSOR_DIMS:
        errs.append(f"tactile_sensor_dims:{dims_tuple}!={SHARPA_EXPECTED_TACTILE_SENSOR_DIMS}")
    if sum(d // 3 for d in dims_tuple) != SHARPA_EXPECTED_TACTILE_TAXEL_COUNT:
        errs.append("tactile_taxel_count_mismatch")

    t_len, nworld, _ = sensordata.shape
    if not bool(np.all(np.isfinite(sensordata))):
        errs.append("nonfinite_tactile_sensordata")
        return False, tuple(0 for _ in range(nworld)), errs
    if float(np.min(sensordata)) < 0.0:
        errs.append(f"negative_tactile_sensordata:{float(np.min(sensordata))}")

    distinct_per_step = np.zeros((t_len, nworld), dtype=np.int64)
    for sid in range(nsensor):
        adr = int(sensor_adr[sid])
        dim = int(sensor_dim[sid])
        cut = float(sensor_cutoff[sid])
        seg = sensordata[:, :, adr : adr + dim]
        if cut > 0.0 and float(np.max(seg)) > cut + 1e-6:
            errs.append(f"tactile_exceeds_cutoff:sid={sid},max={float(np.max(seg)):.6f}>cut={cut:.6f}")
        ncon = dim // 3
        seg_ch = seg.reshape(t_len, nworld, 3, ncon)
        distinct_per_step += np.sum(np.any(seg_ch > 0.0, axis=2), axis=-1)

    max_distinct = tuple(int(np.max(distinct_per_step[:, w])) for w in range(nworld))
    return len(errs) == 0, max_distinct, errs


def evaluate_physical_witness(
    *,
    scene: SceneId,
    witness_scope: WitnessScopeId,
    logical_env_ids: tuple[int, ...],
    fields: Mapping[str, Float32Array],
    saved_bcom: Float64Array,
    saved_mgeom: Float64Array,
    saved_mug_z: Float64Array | None,
    recomputed: KinematicWitnessArrays,
    min_world_cum_contacts: int,
) -> PhysicalWitnessVerdict:
    """Verify saved derived arrays against independently recomputed CPU kinematics and enforce thresholds."""
    errs: list[str] = []
    all_fin = all(bool(np.all(np.isfinite(fields[f]))) for f in TRACKED_SEVEN_FIELDS)
    if not all_fin:
        errs.append("nonfinite_tracked_fields")
    if not bool(np.all(np.isfinite(recomputed.body_com_z_kin))) or not bool(np.all(np.isfinite(recomputed.min_moving_coll_geom_z_tw))):
        return PhysicalWitnessVerdict(
            passed=False,
            scene=scene,
            witness_scope=witness_scope,
            all_finite=False,
            min_body_com_z_m=-999999.0,
            min_moving_coll_geom_z_m=-999999.0,
            min_world_cum_contacts=max(0, min_world_cum_contacts),
            errors=tuple([*errs, "nonfinite_recomputed_kinematics"]),
        )

    if saved_bcom.shape != recomputed.body_com_z_kin.shape or not bool(np.allclose(saved_bcom, recomputed.body_com_z_kin, rtol=1e-5, atol=1e-5)):
        errs.append("saved_body_com_z_kin_mismatch_vs_recomputed")
    if saved_mgeom.shape != recomputed.min_moving_coll_geom_z_tw.shape or not bool(np.allclose(saved_mgeom, recomputed.min_moving_coll_geom_z_tw, rtol=1e-5, atol=1e-5)):
        errs.append("saved_min_moving_coll_geom_z_tw_mismatch_vs_recomputed")

    min_com = float(np.min(recomputed.body_com_z_kin))
    min_gz = float(np.min(recomputed.min_moving_coll_geom_z_tw))
    if min_com < 0.0:
        errs.append(f"recomputed_body_com_z_below_zero:{min_com:.6f}")
    if min_gz < SIGNED_FLOOR_THRESHOLD_M:
        errs.append(f"recomputed_moving_geom_z_below_floor:{min_gz:.6f}<{SIGNED_FLOOR_THRESHOLD_M}")
    if min_world_cum_contacts <= 0:
        errs.append(f"zero_contacts_in_world:min={min_world_cum_contacts}")

    env0_mug_min: float | None = None
    env0_mug_lift: float | None = None
    env0_taxels: int | None = None

    if scene == "sharpa_wave":
        if saved_mug_z is None or recomputed.mug_bottom_z_kin is None or not bool(np.allclose(saved_mug_z, recomputed.mug_bottom_z_kin, rtol=1e-5, atol=1e-5)):
            errs.append("saved_mug_bottom_z_kin_mismatch_vs_recomputed")
        if recomputed.sensor_adr is None or recomputed.sensor_dim is None or recomputed.sensor_cutoff is None:
            errs.append("missing_sharpa_sensor_metadata")
            max_distinct: tuple[int, ...] = ()
        else:
            _tok, max_distinct, t_errs = evaluate_tactile_distinct_taxels(
                sensor_adr=recomputed.sensor_adr,
                sensor_dim=recomputed.sensor_dim,
                sensor_cutoff=recomputed.sensor_cutoff,
                sensordata=fields["sensordata"],
            )
            errs.extend(t_errs)
        if witness_scope == "full_grasp_lift_and_taxels":
            if 0 not in logical_env_ids:
                errs.append("missing_logical_env_0_for_full_grasp_witness")
            else:
                env0_slot = logical_env_ids.index(0)
                if recomputed.mug_bottom_z_kin is not None:
                    env0_mug = recomputed.mug_bottom_z_kin[:, env0_slot]
                    env0_mug_min = float(np.min(env0_mug))
                    env0_mug_lift = float(np.max(env0_mug) - env0_mug[0])
                    if env0_mug_min < SHARPA_MUG_FLOOR_THRESHOLD_M:
                        errs.append(f"mug_bottom_z_below_threshold:{env0_mug_min:.6f}<{SHARPA_MUG_FLOOR_THRESHOLD_M}")
                    if env0_mug_lift < SHARPA_MUG_DELTA_LIFT_MIN_M:
                        errs.append(f"mug_lift_delta_below_min:{env0_mug_lift:.6f}<{SHARPA_MUG_DELTA_LIFT_MIN_M}")
                if max_distinct:
                    env0_taxels = int(max_distinct[env0_slot])
                    if env0_taxels < SHARPA_DISTINCT_ACTIVE_TAXELS_MIN:
                        errs.append(f"active_taxels_below_min:{env0_taxels}<{SHARPA_DISTINCT_ACTIVE_TAXELS_MIN}")

    return PhysicalWitnessVerdict(
        passed=(len(errs) == 0),
        scene=scene,
        witness_scope=witness_scope,
        all_finite=all_fin,
        min_body_com_z_m=min_com,
        min_moving_coll_geom_z_m=min_gz,
        min_world_cum_contacts=max(0, min_world_cum_contacts),
        env0_mug_min_z_m=env0_mug_min,
        env0_mug_lift_delta_m=env0_mug_lift,
        env0_max_distinct_active_taxels=env0_taxels,
        errors=tuple(errs),
    )
