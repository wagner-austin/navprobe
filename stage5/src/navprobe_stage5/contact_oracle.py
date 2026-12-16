"""Time-aligned CPU MuJoCo kinematic and per-world contact-consistency witness oracle."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.schema import EnvConfig


@dataclass(frozen=True)
class ContactOracleResult:
    csr_ok: bool
    min_moving_geom_z_m: float
    max_recorded_contact_dist_m: float
    missing_deep_contact_count: int
    errors: tuple[str, ...]


def verify_contact_csr_and_cpu_kinematic_oracle(
    *,
    xml_path: pathlib.Path,
    qpos_coll_flat: NDArray[np.float32],  # (S, W, 28)
    contact_offsets: NDArray[np.int32],  # (S + 1,)
    contact_worldid_flat: NDArray[np.int32],  # (C,)
    contact_geom_flat: NDArray[np.int32],  # (C, 2)
    per_world_ncon_flat: NDArray[np.int32],  # (S, W)
    nacon_flat: NDArray[np.int32],  # (S,)
    env_cfg: EnvConfig,
    cadence_steps: int,
    active_mask_flat: NDArray[np.bool_] | None = None,  # (S, W) optional for eval
) -> ContactOracleResult:
    """Validate CSR contact bounds across all S steps and time-aligned CPU kinematic/contact geometry at qpos_coll."""
    import mujoco

    n_steps, nworld, nq = qpos_coll_flat.shape
    errors: list[str] = []
    if nq != 28:
        errors.append(f"qpos_coll_nq_mismatch:{nq}!=28")
    if contact_offsets.shape != (n_steps + 1,):
        errors.append(f"contact_offsets_shape:{contact_offsets.shape}!=({n_steps + 1},)")
    if per_world_ncon_flat.shape != (n_steps, nworld):
        errors.append(f"per_world_ncon_shape:{per_world_ncon_flat.shape}!=({n_steps},{nworld})")
    if nacon_flat.shape != (n_steps,):
        errors.append(f"nacon_shape:{nacon_flat.shape}!=({n_steps},)")
    if errors:
        return ContactOracleResult(False, float("nan"), float("nan"), 0, tuple(errors))

    if int(contact_offsets[0]) != 0:
        errors.append(f"contact_offsets_nonzero_start:{int(contact_offsets[0])}")
    step_counts = np.diff(contact_offsets)
    if bool(np.any(step_counts < 0)):
        errors.append("contact_offsets_not_monotone")
    if not np.array_equal(step_counts, nacon_flat):
        errors.append("contact_offsets_diff_disagrees_with_nacon")
    total_c = int(contact_offsets[-1])
    if contact_worldid_flat.shape != (total_c,):
        errors.append(f"contact_worldid_shape:{contact_worldid_flat.shape}!=({total_c},)")
    if contact_geom_flat.shape != (total_c, 2):
        errors.append(f"contact_geom_shape:{contact_geom_flat.shape}!=({total_c},2)")
    if errors:
        return ContactOracleResult(False, float("nan"), float("nan"), 0, tuple(errors))

    ngeom = env_cfg.scene_ngeom
    if total_c > 0:
        if bool(np.any(contact_worldid_flat < 0)) or bool(np.any(contact_worldid_flat >= nworld)):
            errors.append("contact_worldid_out_of_bounds")
        if bool(np.any(contact_geom_flat < 0)) or bool(np.any(contact_geom_flat >= ngeom)):
            errors.append("contact_geom_out_of_bounds")
        if bool(np.any(contact_geom_flat[:, 0] == contact_geom_flat[:, 1])):
            errors.append("contact_self_geom_pair")

    # Verify per-step per-world contact counts match contact_worldid_flat on EVERY step
    if not errors:
        for s in range(n_steps):
            c0, c1 = int(contact_offsets[s]), int(contact_offsets[s + 1])
            if c1 > c0:
                cnts = np.bincount(contact_worldid_flat[c0:c1], minlength=nworld).astype(np.int32)
            else:
                cnts = np.zeros((nworld,), dtype=np.int32)
            if not np.array_equal(cnts, per_world_ncon_flat[s]):
                errors.append(f"per_world_ncon_mismatch_step_{s}")
                break

    if errors:
        return ContactOracleResult(False, float("nan"), float("nan"), 0, tuple(errors))

    # Time-aligned CPU MuJoCo kinematic & contact-geometry consistency oracle at qpos_coll
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    if int(mjm.ngeom) != ngeom:
        errors.append(f"scene_xml_ngeom_{int(mjm.ngeom)}!=contract_{ngeom}")
        return ContactOracleResult(False, float("nan"), float("nan"), 0, tuple(errors))
    mjd = mujoco.MjData(mjm)
    cad = max(1, int(cadence_steps))

    min_geom_z = float("inf")
    max_rec_dist = float("-inf")
    missing_deep = 0
    dist_tol = env_cfg.contact_distance_tol_m
    deep_tol = env_cfg.deep_penetration_tol_m
    z_tol = env_cfg.min_moving_geom_z_tol_m

    for s in range(0, n_steps, cad):
        c0, c1 = int(contact_offsets[s]), int(contact_offsets[s + 1])
        step_wids = contact_worldid_flat[c0:c1]
        step_geoms = contact_geom_flat[c0:c1]
        by_world: list[set[tuple[int, int]]] = [set() for _ in range(nworld)]
        for i in range(c1 - c0):
            w = int(step_wids[i])
            g0, g1 = int(step_geoms[i, 0]), int(step_geoms[i, 1])
            by_world[w].add((g0, g1) if g0 <= g1 else (g1, g0))

        for w in range(nworld):
            if active_mask_flat is not None and not bool(active_mask_flat[s, w]):
                continue
            qp = qpos_coll_flat[s, w]
            if not bool(np.all(np.isfinite(qp))):
                errors.append(f"nonfinite_qpos_coll_s{s}_w{w}")
                break
            mujoco.mj_resetData(mjm, mjd)
            mjd.qpos[:] = qp.astype(np.float64)
            mujoco.mj_forward(mjm, mjd)

            if not bool(np.all(np.isfinite(mjd.xpos))):
                errors.append(f"nonfinite_cpu_xpos_s{s}_w{w}")
                break
            # Geom 0 is static floor plane; check moving humanoid geom centers against floor tunneling bound
            moving_z = mjd.geom_xpos[1:, 2]
            wz_min = float(np.min(moving_z))
            if wz_min < min_geom_z:
                min_geom_z = wz_min
            if wz_min < z_tol:
                errors.append(f"moving_geom_floor_penetration_s{s}_w{w}:{wz_min:.4f}<{z_tol}")
                break

            rec_pairs = by_world[w]
            for g0, g1 in rec_pairs:
                gd = float(mujoco.mj_geomDistance(mjm, mjd, g0, g1, 1.0, None))
                if gd > max_rec_dist:
                    max_rec_dist = gd
                if gd > dist_tol:
                    errors.append(
                        f"contact_geometry_inconsistent_s{s}_w{w}_pair({g0},{g1}):dist={gd:.5f}>{dist_tol}"
                    )
                    break
            if errors:
                break

            for ci in range(int(mjd.ncon)):
                cdist = float(mjd.contact[ci].dist)
                if cdist < -deep_tol:
                    cg0 = int(mjd.contact[ci].geom1)
                    cg1 = int(mjd.contact[ci].geom2)
                    canon = (cg0, cg1) if cg0 <= cg1 else (cg1, cg0)
                    if canon not in rec_pairs:
                        missing_deep += 1
                        errors.append(
                            f"missing_deep_cpu_contact_s{s}_w{w}_pair{canon}:dist={cdist:.5f}"
                        )
                        break
            if errors:
                break
        if errors:
            break

    return ContactOracleResult(
        csr_ok=(len(errors) == 0),
        min_moving_geom_z_m=min_geom_z if np.isfinite(min_geom_z) else -999.0,
        max_recorded_contact_dist_m=max_rec_dist if np.isfinite(max_rec_dist) else 0.0,
        missing_deep_contact_count=missing_deep,
        errors=tuple(errors),
    )
