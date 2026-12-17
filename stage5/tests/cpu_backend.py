"""Pure CPU MuJoCo vectorized backend for the CPU behavioral tests (no Warp or GPU imports).

It implements the same stepping interface as navprobe_stage5.sim_backend, so the train and eval
loops, prefixes and gates can be exercised without a GPU. No Stage 5 entrypoint uses it.
"""

from __future__ import annotations

import importlib.metadata
import pathlib
import platform
import sys

import numpy as np
from numpy.typing import NDArray

from navprobe_stage5.overflow import PINNED_WARN_OVERFLOW_MASK
from navprobe_stage5.schema import PpoConfig, RuntimeProvenanceRecord
from navprobe_stage5.sim_backend import (
    ResumableSimState,
    StepResult,
    effective_model_options_sha,
)


class CpuMujocoBackend:
    """Pure CPU MuJoCo vectorized backend with exact float32 integration boundary synchronization."""

    def __init__(self, xml_path: pathlib.Path, nworld: int) -> None:
        import mujoco

        self._mujoco = mujoco
        self._mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self._mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        self._nworld = nworld
        self._datas = [mujoco.MjData(self._mjm) for _ in range(nworld)]
        self._qpos0 = np.asarray(self._mjm.qpos0, dtype=np.float64).copy()
        self._eff_sha = effective_model_options_sha(self._mjm, "CPU_TEST", 0, 0)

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
            self._datas[w].qacc_warmstart[:] = 0.0
            self._datas[w].time = 0.0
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
                self._datas[w].qacc_warmstart[:] = 0.0
                self._datas[w].time = 0.0
        return self._read_state()

    def snapshot_resumable_state(self) -> ResumableSimState:
        qp, qv = self._read_state()
        qw = np.stack([d.qacc_warmstart.astype(np.float32) for d in self._datas], axis=0)
        tm = np.asarray([float(d.time) for d in self._datas], dtype=np.float32)
        return ResumableSimState(
            qpos=qp,
            qvel=qv,
            qacc_warmstart=np.ascontiguousarray(qw, dtype=np.float32),
            time=np.ascontiguousarray(tm, dtype=np.float32),
        )

    def restore_resumable_state(
        self, state: ResumableSimState
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        for w in range(self._nworld):
            self._mujoco.mj_resetData(self._mjm, self._datas[w])
            self._datas[w].qpos[:] = state.qpos[w].astype(np.float64)
            self._datas[w].qvel[:] = state.qvel[w].astype(np.float64)
            self._datas[w].qacc_warmstart[:] = state.qacc_warmstart[w].astype(np.float64)
            self._datas[w].time = float(state.time[w])
        return self._read_state()

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult:
        qpos_coll = np.zeros((self._nworld, self.nq), dtype=np.float32)
        for w in range(self._nworld):
            self._datas[w].ctrl[:] = ctrl[w].astype(np.float64)
            for sub in range(frame_skip):
                if sub == frame_skip - 1:
                    qpos_coll[w] = self._datas[w].qpos.astype(np.float32)
                self._mujoco.mj_step(self._mjm, self._datas[w])
            # Synchronize integration state to float32 so snapshot/restore at any update boundary is 0-bit identical.
            self._datas[w].qpos[:] = self._datas[w].qpos.astype(np.float32).astype(np.float64)
            self._datas[w].qvel[:] = self._datas[w].qvel.astype(np.float32).astype(np.float64)
            self._datas[w].qacc_warmstart[:] = (
                self._datas[w].qacc_warmstart.astype(np.float32).astype(np.float64)
            )
            self._datas[w].time = float(np.float32(self._datas[w].time))
        qp, qv = self._read_state()
        qacc = np.stack([d.qacc.astype(np.float32) for d in self._datas], axis=0)
        nefc = np.asarray([int(d.nefc) for d in self._datas], dtype=np.int32)
        pw_ncon = np.asarray([int(d.ncon) for d in self._datas], dtype=np.int32)
        nacon = int(np.sum(pw_ncon))
        c_wids: list[int] = []
        c_geoms: list[tuple[int, int]] = []
        for w, d in enumerate(self._datas):
            for ci in range(int(d.ncon)):
                c_wids.append(w)
                c_geoms.append((int(d.contact[ci].geom1), int(d.contact[ci].geom2)))
        c_wid_arr = np.asarray(c_wids, dtype=np.int32) if c_wids else np.zeros((0,), dtype=np.int32)
        c_geom_arr = (
            np.asarray(c_geoms, dtype=np.int32).reshape(-1, 2)
            if c_geoms
            else np.zeros((0, 2), dtype=np.int32)
        )
        return StepResult(
            qpos=qp,
            qvel=qv,
            qacc=np.ascontiguousarray(qacc, dtype=np.float32),
            qpos_coll=np.ascontiguousarray(qpos_coll, dtype=np.float32),
            nefc=nefc,
            nacon=nacon,
            contact_worldid=c_wid_arr,
            contact_geom=c_geom_arr,
            per_world_ncon=pw_ncon,
            per_world_mj_overflow=np.zeros((self._nworld,), dtype=np.int32),
            substep_mj_overflow_or=np.zeros((frame_skip,), dtype=np.int32),
            substep_warp_error_or=np.zeros((frame_skip,), dtype=np.int32),
            mj_overflow_mask=0,
            warp_error_mask=0,
        )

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
            mj_warn_overflow_mask=PINNED_WARN_OVERFLOW_MASK,
            effective_model_options_sha256=self._eff_sha,
        )

    def close(self) -> None:
        return None
