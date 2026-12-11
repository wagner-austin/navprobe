"""Shared MuJoCo-Warp fixture loading, frozen CPU float32 control generation, and exact t0 state snapshotting."""

from __future__ import annotations

import hashlib
import pathlib

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, NDArrayF32

SIX_FIELDS: tuple[str, ...] = ("qpos", "qvel", "qacc", "qfrc_smooth", "qfrc_constraint", "qacc_warmstart")
OVERFLOW_LS_ITERATIONS: int = 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_frozen_ctrl(steps: int, nworld: int, nu: int, amp: float, out_path: pathlib.Path) -> tuple[NDArrayF32, str]:
    """Generate deterministic CPU float32 ctrl[step, env_id, act] once and archive raw .npy + SHA256."""
    s = np.arange(steps, dtype=np.float64)[:, None, None]
    e = np.arange(nworld, dtype=np.float64)[None, :, None]
    a = np.arange(nu, dtype=np.float64)[None, None, :]
    ctrl_f32: NDArrayF32 = (
        (amp * np.sin(0.15 * s + 0.7 * a + 0.13 * e)).astype(np.float32)
        if amp > 0.0
        else np.zeros((steps, nworld, nu), dtype=np.float32)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, ctrl_f32)
    return ctrl_f32, sha256_bytes(out_path.read_bytes())


def load_fixture_xml(fixture: str) -> tuple[pathlib.Path, int, int]:
    test_data = pathlib.Path(mjw.__file__).resolve().parent / "test_data" / "humanoid"
    if fixture == "humanoid":
        return test_data / "humanoid.xml", 64, 256
    if fixture == "n_humanoid":
        return test_data / "n_humanoid.xml", 192, 768
    raise ValueError(f"Unknown Step 2.0 fixture: {fixture!r}")


def snapshot_six_fields(d: MjDataProto) -> dict[str, NDArrayF32]:
    return {f: np.ascontiguousarray(getattr(d, f).numpy(), dtype=np.float32).copy() for f in SIX_FIELDS}


def capture_t0(d: MjDataProto) -> dict[str, NDArrayF32]:
    fields = (
        "qpos",
        "qvel",
        "qacc",
        "qfrc_smooth",
        "qfrc_constraint",
        "qacc_warmstart",
        "geom_xpos",
        "geom_xquat",
        "xipos",
        "ctrl",
    )
    return {f: np.ascontiguousarray(getattr(d, f).numpy(), dtype=np.float32).copy() for f in fields}


def t0_state_sha256(t0: dict[str, NDArrayF32]) -> str:
    h = hashlib.sha256()
    for k in sorted(t0.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(t0[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def restore_t0(d: MjDataProto, t0: dict[str, NDArrayF32]) -> None:
    for k, arr in t0.items():
        dst = getattr(d, k)
        dst_dtype = getattr(dst, "dtype", wp.float32)
        dst.assign(wp.array(arr, dtype=dst_dtype))
    d.overflow.zero_()


def build_model_and_data(
    xml_path: pathlib.Path, nworld: int, nconmax: int, njmax: int
) -> tuple[mujoco.MjModel, mujoco.MjData, MjModelWarpProto, MjDataProto]:
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)
    qpos0 = np.asarray(d.qpos.numpy(), dtype=np.float32).copy()
    for wid in range(nworld):
        qpos0[wid, 0] += np.float32(0.01 * wid)
    d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()
    return mjm, mjd, m, d
