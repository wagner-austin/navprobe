"""Vectorized MuJoCo simulation backends: CPU Mujoco (tests, zero GPU) and GPU MuJoCo-Warp (Stage 5 v2)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import pathlib
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.overflow import (
    PINNED_WARN_OVERFLOW_MASK,
    validate_pinned_mujoco_warp_overflow_enum,
)
from navprobe_stage5.overlay import OverlayPRSession, PureWheelObserver, WarpArrayLike
from navprobe_stage5.schema import (
    EnvConfig,
    PpoConfig,
    RuntimePins,
    RuntimeProvenanceRecord,
    VariantId,
)


@dataclass(frozen=True)
class ResumableSimState:
    qpos: NDArray[np.float32]
    qvel: NDArray[np.float32]
    qacc_warmstart: NDArray[np.float32]
    time: NDArray[np.float32]


@dataclass(frozen=True)
class StepResult:
    qpos: NDArray[np.float32]
    qvel: NDArray[np.float32]
    qacc: NDArray[np.float32]
    qpos_coll: NDArray[np.float32]
    nefc: NDArray[np.int32]
    nacon: int
    contact_worldid: NDArray[np.int32]
    contact_geom: NDArray[np.int32]
    per_world_ncon: NDArray[np.int32]
    per_world_mj_overflow: NDArray[np.int32]
    substep_mj_overflow_or: NDArray[np.int32]
    substep_warp_error_or: NDArray[np.int32]
    mj_overflow_mask: int
    warp_error_mask: int


class VectorSimBackend(Protocol):
    @property
    def qpos0(self) -> NDArray[np.float64]: ...

    @property
    def nq(self) -> int: ...

    @property
    def nv(self) -> int: ...

    @property
    def nu(self) -> int: ...

    @property
    def nworld(self) -> int: ...

    @property
    def compile_and_capture_wall_s(self) -> float: ...

    @property
    def effective_model_options_sha256(self) -> str: ...

    def reset_all(
        self, qpos: NDArray[np.float32], qvel: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...

    def reset_worlds(
        self,
        mask: NDArray[np.bool_],
        qpos_reset: NDArray[np.float32],
        qvel_reset: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...

    def snapshot_resumable_state(self) -> ResumableSimState: ...

    def restore_resumable_state(self, state: ResumableSimState) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult: ...

    def wp_pool_highwater_mib(self) -> tuple[float, str]: ...

    def runtime_provenance(self, ppo_cfg: PpoConfig) -> RuntimeProvenanceRecord: ...

    def close(self) -> None: ...


def _read_loaded_cuda_nvrtc_maps() -> tuple[str, ...]:
    maps_path = pathlib.Path("/proc/self/maps")
    if not maps_path.is_file():
        return ()
    found: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        p = parts[-1]
        low = p.lower()
        if any(
            tok in low
            for tok in ("libcuda", "libnvrtc", "libcudart", "warp.so", "libwarp_det_overlay")
        ):
            found.add(p)
    return tuple(sorted(found))


def _fmt_ver_tuple(ver: object) -> str:
    if isinstance(ver, tuple) and len(ver) >= 2:
        return ".".join(str(x) for x in ver)
    if isinstance(ver, str):
        return ver
    return ""


def effective_model_options_sha(
    mjm: object,
    det_mode_str: str,
    nconmax: int,
    njmax: int,
    warn_overflow_mask: int = PINNED_WARN_OVERFLOW_MASK,
) -> str:
    opt = getattr(mjm, "opt")
    grav = [float(x) for x in np.asarray(getattr(opt, "gravity"), dtype=np.float64).tolist()]
    info: dict[str, str | int | float | bool] = {
        "timestep": float(getattr(opt, "timestep")),
        "gravity_x": grav[0],
        "gravity_y": grav[1],
        "gravity_z": grav[2],
        "iterations": int(getattr(opt, "iterations")),
        "ls_iterations": int(getattr(opt, "ls_iterations")),
        "tolerance": float(getattr(opt, "tolerance")),
        "ls_tolerance": float(getattr(opt, "ls_tolerance")),
        "cone": int(getattr(opt, "cone")),
        "solver": int(getattr(opt, "solver")),
        "integrator": int(getattr(opt, "integrator")),
        "jacobian": int(getattr(opt, "jacobian")),
        "nq": int(getattr(mjm, "nq")),
        "nv": int(getattr(mjm, "nv")),
        "nu": int(getattr(mjm, "nu")),
        "nbody": int(getattr(mjm, "nbody")),
        "ngeom": int(getattr(mjm, "ngeom")),
        "nconmax": int(nconmax),
        "njmax": int(njmax),
        "deterministic_mode": det_mode_str,
        "warn_overflow_mask": int(warn_overflow_mask),
    }
    raw = json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_wheel_scene_xml(env_cfg: EnvConfig) -> pathlib.Path:
    """Resolve humanoid.xml inside installed mujoco_warp wheel and verify its exact SHA-256."""
    import mujoco_warp

    pkg_dir = pathlib.Path(mujoco_warp.__file__).resolve().parent
    prefix = "mujoco_warp/"
    rel = (
        env_cfg.scene_xml_rel_in_wheel[len(prefix) :]
        if env_cfg.scene_xml_rel_in_wheel.startswith(prefix)
        else env_cfg.scene_xml_rel_in_wheel
    )
    xml_path = (pkg_dir / rel).resolve()
    if not xml_path.is_file():
        raise FileNotFoundError(f"Scene XML not found in mujoco_warp wheel: {xml_path}")
    actual_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    if env_cfg.scene_xml_sha256 and actual_sha != env_cfg.scene_xml_sha256:
        raise ValueError(
            f"Scene XML SHA-256 mismatch for {xml_path}: {actual_sha} != {env_cfg.scene_xml_sha256}"
        )
    return xml_path


def verify_live_gpu_runtime_pins(
    *,
    pins: RuntimePins,
    variant: VariantId,
    expected_driver_version: str,
    live_driver: str,
    live_tk: int,
    live_nvrtc: str,
    loaded_maps: tuple[str, ...],
    venv_root: pathlib.Path,
) -> None:
    """Fail-closed live assertion of Python, package, CUDA toolkit, NVRTC, and loaded shared-library pins."""
    py_ver = sys.version.splitlines()[0]
    if not py_ver.startswith(pins.python_version_prefix):
        raise RuntimeError(f"Python version {py_ver!r} != expected prefix {pins.python_version_prefix!r}")
    if live_driver != expected_driver_version:
        raise RuntimeError(f"Live driver {live_driver!r} != expected {expected_driver_version!r}")
    for pkg, exp_v in (
        ("mujoco", pins.mujoco_version),
        ("mujoco-warp", pins.mujoco_warp_version),
        ("warp-lang", pins.warp_version),
        ("numpy", pins.numpy_version),
    ):
        got_v = importlib.metadata.version(pkg)
        if got_v != exp_v:
            raise RuntimeError(f"Installed {pkg}=={got_v} != pinned {exp_v}")
    import torch

    if str(torch.__version__) != pins.torch_version:
        raise RuntimeError(f"torch.__version__={torch.__version__!r} != pinned {pins.torch_version!r}")
    if torch.cuda.is_available():
        raise RuntimeError("Live GPU worker requires CPU-only PyTorch (torch.cuda.is_available() must be False)")
    if live_tk != pins.warp_cuda_toolkit_version:
        raise RuntimeError(
            f"Live Warp CUDA toolkit {live_tk} != pinned {pins.warp_cuda_toolkit_version}"
        )
    if not live_nvrtc or live_nvrtc != pins.warp_nvrtc_version:
        raise RuntimeError(f"Live NVRTC {live_nvrtc!r} != pinned {pins.warp_nvrtc_version!r}")
    if not loaded_maps:
        raise RuntimeError("Empty loaded_cuda_nvrtc_maps in live GPU worker")
    if not any(f"libcuda.so.{expected_driver_version}" in m for m in loaded_maps):
        raise RuntimeError(
            f"Expected libcuda.so.{expected_driver_version} not found in loaded maps: {loaded_maps}"
        )
    if not any(m.startswith(str(venv_root)) and m.endswith("warp.so") for m in loaded_maps):
        raise RuntimeError(f"Expected venv warp.so under {venv_root} not found in loaded maps: {loaded_maps}")
    has_overlay = any("libwarp_det_overlay" in m for m in loaded_maps)
    if variant == "ALL_PR" and not has_overlay:
        raise RuntimeError("ALL_PR missing libwarp_det_overlay in loaded maps")
    if variant != "ALL_PR" and has_overlay:
        raise RuntimeError(f"Non-PR variant {variant} unexpectedly loaded libwarp_det_overlay")


class GpuMujocoWarpBackend:
    """CUDA-graph MuJoCo-Warp v4.1.0 backend supporting NONE_W, ALL_W, and ALL_PR."""

    def __init__(
        self,
        *,
        env_cfg: EnvConfig,
        runtime_pins: RuntimePins,
        variant: VariantId,
        nworld: int,
        expected_gpu_uuid: str,
        expected_gpu_arch: str,
        expected_driver_version: str,
        overlay_so_path: pathlib.Path | None,
        overlay_so_sha256: str | None,
    ) -> None:
        import mujoco
        import mujoco_warp as mjw
        import torch
        import warp as wp
        from warp._src import context as wp_ctx

        self._wp = wp
        self._mjw = mjw
        self._variant = variant
        self._nworld = nworld
        venv_root = pathlib.Path(sys.prefix).resolve()
        for mod_name, mod_obj in (
            ("warp", wp),
            ("mujoco_warp", mjw),
            ("mujoco", mujoco),
            ("torch", torch),
            ("numpy", np),
        ):
            mod_file = getattr(mod_obj, "__file__", None)
            if not isinstance(mod_file, str) or not pathlib.Path(mod_file).resolve().is_relative_to(venv_root):
                raise RuntimeError(f"Module {mod_name} imported outside venv {venv_root}: {mod_file}")

        wp.config.mode = "release"
        wp.config.enable_backward = False
        wp.config.verify_cuda = False
        wp.init()
        dev = wp.get_device("cuda:0")
        self._dev = dev
        self._live_uuid = str(getattr(dev, "uuid", ""))
        self._gpu_arch = f"sm_{int(getattr(dev, 'arch', 0))}"
        self._gpu_name = str(getattr(dev, "name", ""))
        if self._live_uuid != expected_gpu_uuid or self._gpu_arch != expected_gpu_arch:
            raise RuntimeError(
                f"Live GPU ({self._live_uuid}, {self._gpu_arch}) != expected ({expected_gpu_uuid}, {expected_gpu_arch})"
            )

        drv_res = subprocess.run(
            ["nvidia-smi", f"--id={expected_gpu_uuid}", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        self._live_driver = drv_res.stdout.strip().splitlines()[0].strip()
        if wp_ctx.runtime is None:
            raise RuntimeError("Warp runtime is None after wp.init()")
        self._tk_ver = int(wp_ctx.runtime.core.wp_cuda_toolkit_version())
        self._nvrtc_ver = _fmt_ver_tuple(wp_ctx.get_nvrtc_version()) if hasattr(wp_ctx, "get_nvrtc_version") else ""

        xml_path = resolve_wheel_scene_xml(env_cfg)
        mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        self._qpos0 = np.asarray(mjm.qpos0, dtype=np.float64).copy()
        self._nq, self._nv, self._nu = int(mjm.nq), int(mjm.nv), int(mjm.nu)
        validate_pinned_mujoco_warp_overflow_enum()
        det_mode_str = "NONE" if variant == "NONE_W" else "ALL"
        self._warn_overflow_mask = int(env_cfg.mj_warn_overflow_mask)
        self._eff_sha = effective_model_options_sha(
            mjm, det_mode_str, env_cfg.nconmax, env_cfg.njmax, warn_overflow_mask=self._warn_overflow_mask
        )

        t_cap0 = time.monotonic()
        self._m = mjw.put_model(mjm)
        self._m.opt.deterministic = (
            mjw.DeterminismType.ALL if det_mode_str == "ALL" else mjw.DeterminismType.NONE
        )
        self._m.opt.warn_overflow = self._warn_overflow_mask
        if int(self._m.opt.warn_overflow) != self._warn_overflow_mask:
            raise RuntimeError(
                f"Failed to pin m.opt.warn_overflow={self._warn_overflow_mask}: got {self._m.opt.warn_overflow}"
            )
        self._d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=env_cfg.nconmax, njmax=env_cfg.njmax)
        self._d_reset_mask = wp.zeros((nworld,), dtype=wp.bool)

        self._sess: OverlayPRSession | None = None
        self._pure_obs: PureWheelObserver | None = None
        self._overlay_sha: str | None = None
        self._overlay_abi: int | None = None
        if variant == "ALL_PR":
            if overlay_so_path is None or overlay_so_sha256 is None:
                raise ValueError("ALL_PR requires pinned overlay_so_path and overlay_so_sha256")
            d_err: WarpArrayLike = wp.zeros((1,), dtype=wp.int32)
            self._sess = OverlayPRSession(
                so_path=overlay_so_path, expected_so_sha256=overlay_so_sha256, d_step_error=d_err
            )
            self._sess.install()
            self._overlay_sha = self._sess.overlay.so_sha256
            self._overlay_abi = self._sess.overlay.abi_version
        else:
            self._pure_obs = PureWheelObserver()
            self._pure_obs.install()

        # Verify authoritative runtime pins & loaded maps IMMEDIATELY after overlay/init BEFORE any simulation!
        verify_live_gpu_runtime_pins(
            pins=runtime_pins,
            variant=variant,
            expected_driver_version=expected_driver_version,
            live_driver=self._live_driver,
            live_tk=self._tk_ver,
            live_nvrtc=self._nvrtc_ver,
            loaded_maps=_read_loaded_cuda_nvrtc_maps(),
            venv_root=venv_root,
        )

        self._d_reset_mask.assign(wp.array(np.ones((nworld,), dtype=np.bool_), dtype=wp.bool))
        mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        mjw.step(self._m, self._d)
        wp.synchronize()
        mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        wp.synchronize()

        with wp.ScopedCapture() as cap:
            mjw.step(self._m, self._d)
        self._graph = cap.graph
        wp.synchronize()

        mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        self._d.overflow.zero_()
        if self._sess is not None:
            self._sess.d_step_error.zero_()
        if self._pure_obs is not None:
            self._pure_obs.step_error_buf.zero_()
        wp.synchronize()
        self._compile_wall_s = time.monotonic() - t_cap0

    @property
    def qpos0(self) -> NDArray[np.float64]:
        return self._qpos0

    @property
    def nq(self) -> int:
        return self._nq

    @property
    def nv(self) -> int:
        return self._nv

    @property
    def nu(self) -> int:
        return self._nu

    @property
    def nworld(self) -> int:
        return self._nworld

    @property
    def compile_and_capture_wall_s(self) -> float:
        return self._compile_wall_s

    @property
    def effective_model_options_sha256(self) -> str:
        return self._eff_sha

    def _read_state(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        qp = np.ascontiguousarray(self._d.qpos.numpy(), dtype=np.float32).copy()
        qv = np.ascontiguousarray(self._d.qvel.numpy(), dtype=np.float32).copy()
        return qp, qv

    def reset_all(
        self, qpos: NDArray[np.float32], qvel: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        self._d_reset_mask.assign(
            self._wp.array(np.ones((self._nworld,), dtype=np.bool_), dtype=self._wp.bool)
        )
        self._mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        self._d.qpos.assign(self._wp.array(np.ascontiguousarray(qpos, dtype=np.float32), dtype=self._wp.float32))
        self._d.qvel.assign(self._wp.array(np.ascontiguousarray(qvel, dtype=np.float32), dtype=self._wp.float32))
        self._d.overflow.zero_()
        self._wp.synchronize()
        return self._read_state()

    def reset_worlds(
        self,
        mask: NDArray[np.bool_],
        qpos_reset: NDArray[np.float32],
        qvel_reset: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if not bool(np.any(mask)):
            return self._read_state()
        qp_cur, qv_cur = self._read_state()
        self._d_reset_mask.assign(
            self._wp.array(np.ascontiguousarray(mask, dtype=np.bool_), dtype=self._wp.bool)
        )
        self._mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        qp_cur[mask] = qpos_reset[mask]
        qv_cur[mask] = qvel_reset[mask]
        self._d.qpos.assign(self._wp.array(np.ascontiguousarray(qp_cur, dtype=np.float32), dtype=self._wp.float32))
        self._d.qvel.assign(self._wp.array(np.ascontiguousarray(qv_cur, dtype=np.float32), dtype=self._wp.float32))
        self._wp.synchronize()
        return self._read_state()

    def snapshot_resumable_state(self) -> ResumableSimState:
        qp, qv = self._read_state()
        qw = np.ascontiguousarray(self._d.qacc_warmstart.numpy(), dtype=np.float32).copy()
        tm = np.ascontiguousarray(self._d.time.numpy(), dtype=np.float32).copy()
        return ResumableSimState(qpos=qp, qvel=qv, qacc_warmstart=qw, time=tm)

    def restore_resumable_state(
        self, state: ResumableSimState
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        self._d_reset_mask.assign(
            self._wp.array(np.ones((self._nworld,), dtype=np.bool_), dtype=self._wp.bool)
        )
        self._mjw.reset_data(self._m, self._d, reset=self._d_reset_mask)
        self._d.qpos.assign(self._wp.array(np.ascontiguousarray(state.qpos, dtype=np.float32), dtype=self._wp.float32))
        self._d.qvel.assign(self._wp.array(np.ascontiguousarray(state.qvel, dtype=np.float32), dtype=self._wp.float32))
        self._d.qacc_warmstart.assign(
            self._wp.array(np.ascontiguousarray(state.qacc_warmstart, dtype=np.float32), dtype=self._wp.float32)
        )
        self._d.time.assign(self._wp.array(np.ascontiguousarray(state.time, dtype=np.float32), dtype=self._wp.float32))
        self._d.overflow.zero_()
        self._wp.synchronize()
        return self._read_state()

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult:
        self._d.ctrl.assign(
            self._wp.array(np.ascontiguousarray(ctrl, dtype=np.float32), dtype=self._wp.float32)
        )
        per_world_ov = np.zeros((self._nworld,), dtype=np.int32)
        sub_mj_ov = np.zeros((frame_skip,), dtype=np.int32)
        sub_wp_err = np.zeros((frame_skip,), dtype=np.int32)
        qpos_coll = np.zeros((self._nworld, self._nq), dtype=np.float32)
        for sub in range(frame_skip):
            if sub == frame_skip - 1:
                qpos_coll = np.ascontiguousarray(self._d.qpos.numpy(), dtype=np.float32).copy()
            self._d.overflow.zero_()
            if self._sess is not None:
                self._sess.d_step_error.zero_()
            elif self._pure_obs is not None:
                self._pure_obs.step_error_buf.zero_()
            self._wp.capture_launch(self._graph)
            self._wp.synchronize()
            ov_w = np.asarray(self._d.overflow.numpy(), dtype=np.int32)
            per_world_ov |= ov_w
            sub_mj_ov[sub] = int(np.bitwise_or.reduce(ov_w))
            if self._sess is not None:
                sub_wp_err[sub] = self._sess.read_warp_error_union()
            elif self._pure_obs is not None:
                sub_wp_err[sub] = self._pure_obs.read_warp_error_union()

        qp, qv = self._read_state()
        qacc = np.ascontiguousarray(self._d.qacc.numpy(), dtype=np.float32).copy()
        nefc = np.ascontiguousarray(self._d.nefc.numpy(), dtype=np.int32).copy()
        nacon = int(self._d.nacon.numpy()[0])
        c_wid = np.ascontiguousarray(
            np.asarray(self._d.contact.worldid.numpy(), dtype=np.int32)[:nacon].copy()
        )
        c_geom = np.ascontiguousarray(
            np.asarray(self._d.contact.geom.numpy(), dtype=np.int32)[:nacon].copy()
        )
        if c_geom.ndim == 1 and nacon == 0:
            c_geom = np.zeros((0, 2), dtype=np.int32)
        pw_ncon = np.bincount(c_wid, minlength=self._nworld).astype(np.int32) if nacon > 0 else np.zeros((self._nworld,), dtype=np.int32)
        return StepResult(
            qpos=qp,
            qvel=qv,
            qacc=qacc,
            qpos_coll=qpos_coll,
            nefc=nefc,
            nacon=nacon,
            contact_worldid=c_wid,
            contact_geom=c_geom,
            per_world_ncon=pw_ncon,
            per_world_mj_overflow=per_world_ov,
            substep_mj_overflow_or=sub_mj_ov,
            substep_warp_error_or=sub_wp_err,
            mj_overflow_mask=int(np.bitwise_or.reduce(sub_mj_ov)),
            warp_error_mask=int(np.bitwise_or.reduce(sub_wp_err)),
        )

    def wp_pool_highwater_mib(self) -> tuple[float, str]:
        if hasattr(self._wp, "get_mempool_used_mem_high"):
            val = float(int(self._wp.get_mempool_used_mem_high(self._dev))) / (1024.0 * 1024.0)
            return val, "wp.get_mempool_used_mem_high"
        return 0.0, "unavailable"

    def runtime_provenance(self, ppo_cfg: PpoConfig) -> RuntimeProvenanceRecord:
        import torch

        return RuntimeProvenanceRecord(
            python_executable=sys.executable,
            python_version=sys.version.splitlines()[0],
            hostname=platform.node(),
            gpu_uuid=self._live_uuid,
            gpu_name=self._gpu_name,
            gpu_arch=self._gpu_arch,
            driver_version=self._live_driver,
            warp_version=importlib.metadata.version("warp-lang"),
            warp_cuda_toolkit_version=self._tk_ver,
            warp_nvrtc_version=self._nvrtc_ver,
            mujoco_version=importlib.metadata.version("mujoco"),
            mujoco_warp_version=importlib.metadata.version("mujoco-warp"),
            torch_version=str(torch.__version__),
            torch_cuda_available=bool(torch.cuda.is_available()),
            torch_num_threads=int(torch.get_num_threads()),
            torch_num_interop_threads=int(torch.get_num_interop_threads()),
            torch_deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
            numpy_version=importlib.metadata.version("numpy"),
            loaded_cuda_nvrtc_maps=_read_loaded_cuda_nvrtc_maps(),
            overlay_so_sha256=self._overlay_sha,
            overlay_abi_version=self._overlay_abi,
            mj_warn_overflow_mask=self._warn_overflow_mask,
            effective_model_options_sha256=self._eff_sha,
        )

    def close(self) -> None:
        if self._sess is not None:
            self._sess.uninstall()
        if self._pure_obs is not None:
            self._pure_obs.uninstall()
