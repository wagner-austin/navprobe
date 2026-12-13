"""Vectorized MuJoCo simulation backends: CPU Mujoco (tests, zero GPU) and GPU MuJoCo-Warp (Stage 5)."""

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

from navprobe_stage5.overlay import OverlayPRSession, PureWheelObserver, WarpArrayLike
from navprobe_stage5.schema import EnvConfig, PpoConfig, RuntimeProvenanceRecord, VariantId


@dataclass(frozen=True)
class StepResult:
    qpos: NDArray[np.float32]
    qvel: NDArray[np.float32]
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


def _effective_model_options_sha(
    mjm: object, det_mode_str: str, nconmax: int, njmax: int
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


class CpuMujocoBackend:
    """Pure CPU MuJoCo vectorized backend (ZERO Warp/GPU imports; for CPU behavioral tests)."""

    def __init__(self, xml_path: pathlib.Path, nworld: int) -> None:
        import mujoco

        self._mujoco = mujoco
        self._mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self._mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        self._nworld = nworld
        self._datas = [mujoco.MjData(self._mjm) for _ in range(nworld)]
        self._qpos0 = np.asarray(self._mjm.qpos0, dtype=np.float64).copy()
        self._eff_sha = _effective_model_options_sha(self._mjm, "CPU_TEST", 0, 0)

    @property
    def qpos0(self) -> NDArray[np.float64]:
        return self._qpos0

    @property
    def nq(self) -> int:
        return int(self._mjm.nq)

    @property
    def nv(self) -> int:
        return int(self._mjm.nv)

    @property
    def nu(self) -> int:
        return int(self._mjm.nu)

    @property
    def nworld(self) -> int:
        return self._nworld

    @property
    def compile_and_capture_wall_s(self) -> float:
        return 0.0

    @property
    def effective_model_options_sha256(self) -> str:
        return self._eff_sha

    def _read_state(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        qpos = np.stack([d.qpos.astype(np.float32) for d in self._datas], axis=0)
        qvel = np.stack([d.qvel.astype(np.float32) for d in self._datas], axis=0)
        return np.ascontiguousarray(qpos, dtype=np.float32), np.ascontiguousarray(
            qvel, dtype=np.float32
        )

    def reset_all(
        self, qpos: NDArray[np.float32], qvel: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        for w in range(self._nworld):
            self._mujoco.mj_resetData(self._mjm, self._datas[w])
            self._datas[w].qpos[:] = qpos[w].astype(np.float64)
            self._datas[w].qvel[:] = qvel[w].astype(np.float64)
            self._mujoco.mj_forward(self._mjm, self._datas[w])
        return self._read_state()

    def reset_worlds(
        self,
        mask: NDArray[np.bool_],
        qpos_reset: NDArray[np.float32],
        qvel_reset: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        for w in range(self._nworld):
            if bool(mask[w]):
                self._mujoco.mj_resetData(self._mjm, self._datas[w])
                self._datas[w].qpos[:] = qpos_reset[w].astype(np.float64)
                self._datas[w].qvel[:] = qvel_reset[w].astype(np.float64)
                self._mujoco.mj_forward(self._mjm, self._datas[w])
        return self._read_state()

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult:
        for w in range(self._nworld):
            self._datas[w].ctrl[:] = ctrl[w].astype(np.float64)
            for _ in range(frame_skip):
                self._mujoco.mj_step(self._mjm, self._datas[w])
        qp, qv = self._read_state()
        return StepResult(qpos=qp, qvel=qv, mj_overflow_mask=0, warp_error_mask=0)

    def wp_pool_highwater_mib(self) -> tuple[float, str]:
        return 0.0, "cpu_test_backend"

    def runtime_provenance(self, ppo_cfg: PpoConfig) -> RuntimeProvenanceRecord:
        import torch

        return RuntimeProvenanceRecord(
            python_executable=sys.executable,
            python_version=sys.version.splitlines()[0],
            hostname=platform.node(),
            gpu_uuid="CPU-TEST",
            gpu_name="CPU-TEST",
            gpu_arch="cpu",
            driver_version="none",
            warp_version="unimported_cpu_test",
            warp_cuda_toolkit_version=0,
            warp_nvrtc_version="none",
            mujoco_version=importlib.metadata.version("mujoco"),
            mujoco_warp_version="unimported_cpu_test",
            torch_version=str(torch.__version__),
            torch_cuda_available=bool(torch.cuda.is_available()),
            torch_num_threads=int(torch.get_num_threads()),
            torch_num_interop_threads=int(torch.get_num_interop_threads()),
            torch_deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
            numpy_version=importlib.metadata.version("numpy"),
            loaded_cuda_nvrtc_maps=(),
            overlay_so_sha256=None,
            overlay_abi_version=None,
            effective_model_options_sha256=self._eff_sha,
        )

    def close(self) -> None:
        return None


class GpuMujocoWarpBackend:
    """CUDA-graph MuJoCo-Warp v4.1.0 backend supporting NONE_W, ALL_W, and ALL_PR."""

    def __init__(
        self,
        *,
        env_cfg: EnvConfig,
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
            if not isinstance(mod_file, str):
                raise RuntimeError(f"Module {mod_name} missing __file__")
            if not pathlib.Path(mod_file).resolve().is_relative_to(venv_root):
                raise RuntimeError(
                    f"Module {mod_name} imported outside venv {venv_root}: {mod_file}"
                )

        wp.config.mode = "release"
        wp.config.enable_backward = False
        wp.config.verify_cuda = False
        wp.init()
        dev = wp.get_device("cuda:0")
        self._dev = dev
        self._live_uuid = str(getattr(dev, "uuid", ""))
        self._gpu_arch = f"sm_{int(getattr(dev, 'arch', 0))}"
        self._gpu_name = str(getattr(dev, "name", ""))
        if self._live_uuid != expected_gpu_uuid:
            raise RuntimeError(
                f"Live GPU UUID {self._live_uuid!r} != expected {expected_gpu_uuid!r}"
            )
        if self._gpu_arch != expected_gpu_arch:
            raise RuntimeError(
                f"Live GPU arch {self._gpu_arch!r} != expected {expected_gpu_arch!r}"
            )

        drv_res = subprocess.run(
            [
                "nvidia-smi",
                f"--id={expected_gpu_uuid}",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self._live_driver = drv_res.stdout.strip().splitlines()[0].strip()
        if self._live_driver != expected_driver_version:
            raise RuntimeError(
                f"Live driver {self._live_driver!r} != expected {expected_driver_version!r}"
            )
        if wp_ctx.runtime is None:
            raise RuntimeError("Warp runtime is None after wp.init()")
        self._tk_ver = int(wp_ctx.runtime.core.wp_cuda_toolkit_version())
        self._nvrtc_ver = (
            _fmt_ver_tuple(wp_ctx.get_nvrtc_version())
            if hasattr(wp_ctx, "get_nvrtc_version")
            else ""
        )

        xml_path = resolve_wheel_scene_xml(env_cfg)
        mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        self._qpos0 = np.asarray(mjm.qpos0, dtype=np.float64).copy()
        self._nq = int(mjm.nq)
        self._nv = int(mjm.nv)
        self._nu = int(mjm.nu)

        det_mode_str = "NONE" if variant == "NONE_W" else "ALL"
        self._eff_sha = _effective_model_options_sha(
            mjm, det_mode_str, env_cfg.nconmax, env_cfg.njmax
        )

        t_cap0 = time.monotonic()
        self._m = mjw.put_model(mjm)
        self._m.opt.deterministic = (
            mjw.DeterminismType.ALL if det_mode_str == "ALL" else mjw.DeterminismType.NONE
        )
        self._d = mjw.put_data(
            mjm, mjd, nworld=nworld, nconmax=env_cfg.nconmax, njmax=env_cfg.njmax
        )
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
                so_path=overlay_so_path,
                expected_so_sha256=overlay_so_sha256,
                d_step_error=d_err,
            )
            self._sess.install()
            self._overlay_sha = self._sess.overlay.so_sha256
            self._overlay_abi = self._sess.overlay.abi_version
        else:
            self._pure_obs = PureWheelObserver()
            self._pure_obs.install()

        # Warm-compile both reset_data(reset=mask) and step(m, d), then capture step CUDA graph.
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

        # Clean post-capture reset of buffers and error accumulators.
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

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult:
        self._d.ctrl.assign(
            self._wp.array(np.ascontiguousarray(ctrl, dtype=np.float32), dtype=self._wp.float32)
        )
        self._d.overflow.zero_()
        for _ in range(frame_skip):
            self._wp.capture_launch(self._graph)
        self._wp.synchronize()
        mj_ov = int(np.bitwise_or.reduce(np.asarray(self._d.overflow.numpy(), dtype=np.int32)))
        wp_err = 0
        if self._sess is not None:
            wp_err = self._sess.read_warp_error_union()
        elif self._pure_obs is not None:
            wp_err = self._pure_obs.read_warp_error_union()
        qp, qv = self._read_state()
        return StepResult(qpos=qp, qvel=qv, mj_overflow_mask=mj_ov, warp_error_mask=wp_err)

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
            effective_model_options_sha256=self._eff_sha,
        )

    def close(self) -> None:
        if self._sess is not None:
            self._sess.uninstall()
        if self._pure_obs is not None:
            self._pure_obs.uninstall()
