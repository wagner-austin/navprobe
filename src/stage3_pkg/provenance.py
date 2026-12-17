"""Strict GPU UUID telemetry matching, approved package/closure verification, software pins, and CPU kinematics."""

from __future__ import annotations

import hashlib
import logging
import math
import pathlib
import subprocess

import mujoco
import numpy as np

from stage2_pkg.protocols import NDArrayF32, NDArrayF64
from stage3_pkg.schema import (
    VramTelemetrySample,
)

logger = logging.getLogger(__name__)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_vram_telemetry_strict(expected_gpu_uuid: str) -> VramTelemetrySample:
    """Match active Warp/CUDA device UUID against ALL nvidia-smi rows; fail closed on mismatch/missing/nonfinite."""
    if not expected_gpu_uuid or not expected_gpu_uuid.startswith("GPU-"):
        return VramTelemetrySample(
            telemetry_ok=False,
            source="invalid_expected_gpu_uuid",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        ).strip()
        matched: list[str] | None = None
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 6 and parts[0] == expected_gpu_uuid:
                matched = parts
                break
        if matched is None:
            return VramTelemetrySample(
                telemetry_ok=False,
                source="nvidia-smi:uuid_not_found",
                expected_gpu_uuid=expected_gpu_uuid,
                gpu_uuid="",
                gpu_name="",
                driver_version="",
                total_mib=0.0,
                used_mib=0.0,
                free_mib=0.0,
            )
        tot = float(matched[3])
        used = float(matched[4])
        free = float(matched[5])
        if not (math.isfinite(tot) and math.isfinite(used) and math.isfinite(free) and tot > 0.0 and matched[2]):
            return VramTelemetrySample(
                telemetry_ok=False,
                source="nvidia-smi:nonfinite_or_empty",
                expected_gpu_uuid=expected_gpu_uuid,
                gpu_uuid=matched[0],
                gpu_name=matched[1],
                driver_version=matched[2],
                total_mib=0.0,
                used_mib=0.0,
                free_mib=0.0,
            )
        return VramTelemetrySample(
            telemetry_ok=True,
            source="nvidia-smi:uuid_matched",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid=matched[0],
            gpu_name=matched[1],
            driver_version=matched[2],
            total_mib=tot,
            used_mib=used,
            free_mib=free,
        )
    except Exception as exc:
        logger.exception("query_vram_telemetry_strict: recording the exception as a failed result")
        return VramTelemetrySample(
            telemetry_ok=False,
            source=f"nvidia-smi:error:{type(exc).__name__}",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )


def replay_isolated_cpu_kinematics(
    mjm: mujoco.MjModel,
    qpos_tw: NDArrayF32,
) -> tuple[NDArrayF64, NDArrayF64, NDArrayF64, NDArrayF64]:
    """Evaluate exact (geom_xpos, geom_xmat, body_com_z, body_xpos_z) for EVERY retained qpos[t, w] state 0..T-1."""
    t_len, nworld, nq = qpos_tw.shape
    if nq != int(mjm.nq):
        raise ValueError(f"qpos_tw nq={nq} != mjm.nq={int(mjm.nq)}")
    ngeom = int(mjm.ngeom)
    nbody = int(mjm.nbody)

    geom_xpos = np.empty((t_len, nworld, ngeom, 3), dtype=np.float64)
    geom_xmat = np.empty((t_len, nworld, ngeom, 3, 3), dtype=np.float64)
    body_com_z = np.empty((t_len, nworld, max(0, nbody - 1)), dtype=np.float64)
    body_xpos_z = np.empty((t_len, nworld, nbody), dtype=np.float64)

    mjd_kin = mujoco.MjData(mjm)
    for t in range(t_len):
        for w in range(nworld):
            q_row = qpos_tw[t, w]
            if not bool(np.all(np.isfinite(q_row))):
                geom_xpos[t, w] = np.nan
                geom_xmat[t, w] = np.nan
                body_com_z[t, w] = np.nan
                body_xpos_z[t, w] = np.nan
                continue
            mjd_kin.qpos[:] = q_row.astype(np.float64)
            mujoco.mj_kinematics(mjm, mjd_kin)
            mujoco.mj_comPos(mjm, mjd_kin)
            geom_xpos[t, w] = mjd_kin.geom_xpos
            geom_xmat[t, w] = mjd_kin.geom_xmat.reshape(ngeom, 3, 3)
            if nbody > 1:
                body_com_z[t, w] = mjd_kin.xipos[1:, 2]
            body_xpos_z[t, w] = mjd_kin.xpos[:, 2]
    return geom_xpos, geom_xmat, body_com_z, body_xpos_z
