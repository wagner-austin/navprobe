"""Stage 3A scene loaders, frozen CPU float32 input generators, full continuation state, and pure-wheel observer."""

from __future__ import annotations

import hashlib
import importlib.metadata
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from stage2_pkg.protocols import (
    MjDataProto,
    MjModelWarpProto,
    NDArrayF32,
    NDArrayI32,
    RunSortReduceFn,
    WarpArrayProto,
    WarpDetMetaProto,
    WarpKernelProto,
    WarpRuntimeProto,
    WarpScatterTargetProto,
    WarpStreamProto,
)
from stage3_pkg.provenance import sha256_file
from stage3_pkg.schema import DispatchTargetAudit, SceneId
from stage3_pkg.wheel_helper_kernel import accumulate_error_wp_kernel

CORE_SIX_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
)
TRACKED_SEVEN_FIELDS: tuple[str, ...] = (*CORE_SIX_FIELDS, "sensordata")
CONTINUATION_ARRAY_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
    "ctrl",
    "time",
    "qfrc_applied",
    "xfrc_applied",
    "sensordata",
)


@dataclass(frozen=True)
class SceneSpec:
    scene_id: SceneId
    xml_rel: str
    replay_rel: str | None
    nconmax: int
    njmax: int
    default_horizon: int


SCENE_SPECS: dict[SceneId, SceneSpec] = {
    "sharpa_wave": SceneSpec(
        scene_id="sharpa_wave",
        xml_rel="scenes/mjw_v4_1_0/benchmarks/sharpa_wave/scene.xml",
        replay_rel="scenes/mjw_v4_1_0/benchmarks/sharpa_wave/grasp_mug.npz",
        nconmax=64,
        njmax=256,
        default_horizon=600,
    ),
    "unitree_g1_with_hands": SceneSpec(
        scene_id="unitree_g1_with_hands",
        xml_rel="scenes/menagerie_526cc497/unitree_g1/scene_with_hands.xml",
        replay_rel=None,
        nconmax=128,
        njmax=512,
        default_horizon=100,
    ),
}


def sha256_state_dict(state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]]) -> str:
    h = hashlib.sha256()
    for key in sorted(state.keys()):
        arr = np.ascontiguousarray(state[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def get_installed_packages() -> dict[str, str]:
    pkgs: dict[str, str] = {}
    for name in ("mujoco", "mujoco-warp", "warp-lang", "numpy", "pydantic", "cupti-python"):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = "not-installed"
    return pkgs


def load_scene_mjmodel(root_dir: pathlib.Path, scene: SceneId) -> tuple[mujoco.MjModel, pathlib.Path, SceneSpec]:
    spec = SCENE_SPECS[scene]
    xml_path = root_dir / spec.xml_rel
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    return mjm, xml_path, spec


def _clip_ctrl_to_model(mjm: mujoco.MjModel, ctrl_f32: NDArrayF32) -> NDArrayF32:
    out = ctrl_f32.copy()
    for a in range(int(mjm.nu)):
        if int(mjm.actuator_ctrllimited[a]) != 0:
            lo = np.float32(mjm.actuator_ctrlrange[a, 0])
            hi = np.float32(mjm.actuator_ctrlrange[a, 1])
            out[..., a] = np.clip(out[..., a], lo, hi)
    return out


def build_frozen_inputs(
    root_dir: pathlib.Path,
    mjm: mujoco.MjModel,
    scene: SceneId,
    nworld: int,
    steps: int,
    amp: float | None,
    perm: Sequence[int] | None,
    start_ctrl_idx: int = 0,
) -> tuple[NDArrayF32, NDArrayF32, NDArrayF32, NDArrayI32]:
    """Build deterministic CPU float32 (qpos0, qvel0, ctrl_seq, logical_env_ids) honoring permutation."""
    logical_ids: NDArrayI32 = (
        np.asarray(list(perm), dtype=np.int32) if perm is not None else np.arange(nworld, dtype=np.int32)
    )
    if logical_ids.shape != (nworld,) or len(set(logical_ids.tolist())) != nworld or bool(np.any(logical_ids < 0)):
        raise ValueError(f"Invalid logical_env_ids: {logical_ids.tolist()}")

    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    base_qpos = np.asarray(mjd.qpos, dtype=np.float32).copy()
    qpos0 = np.repeat(base_qpos[None, :], nworld, axis=0)
    qvel0 = np.zeros((nworld, int(mjm.nv)), dtype=np.float32)

    if scene == "sharpa_wave":
        spec = SCENE_SPECS[scene]
        assert spec.replay_rel is not None
        npz_path = root_dir / spec.replay_rel
        raw_ctrl = np.asarray(np.load(str(npz_path))["ctrl"], dtype=np.float32)
        if start_ctrl_idx + steps > int(raw_ctrl.shape[0]):
            raise ValueError(f"grasp_mug.npz has {raw_ctrl.shape[0]} rows, need {start_ctrl_idx + steps}")
        base_ctrl = raw_ctrl[start_ctrl_idx : start_ctrl_idx + steps]

        mug_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mug")
        mug_jnt_id = int(mjm.body_jntadr[mug_bid])
        mug_qpos_adr = int(mjm.jnt_qposadr[mug_jnt_id])

        ctrl_seq = np.zeros((steps, nworld, int(mjm.nu)), dtype=np.float32)
        s_vec = np.arange(start_ctrl_idx, start_ctrl_idx + steps, dtype=np.float64)[:, None]
        a_vec = np.arange(int(mjm.nu), dtype=np.float64)[None, :]
        for w_slot, env_id in enumerate(logical_ids.tolist()):
            if env_id == 0:
                ctrl_seq[:, w_slot, :] = base_ctrl
            else:
                qpos0[w_slot, mug_qpos_adr + 0] = np.float32(
                    float(base_qpos[mug_qpos_adr + 0]) + 0.002 * np.cos(0.37 * env_id)
                )
                qpos0[w_slot, mug_qpos_adr + 1] = np.float32(
                    float(base_qpos[mug_qpos_adr + 1]) + 0.002 * np.sin(0.53 * env_id)
                )
                delta = (0.015 * np.sin(0.05 * s_vec + 0.7 * a_vec + 0.13 * float(env_id))).astype(np.float32)
                ctrl_seq[:, w_slot, :] = (base_ctrl + delta).astype(np.float32)
        ctrl_seq = _clip_ctrl_to_model(mjm, ctrl_seq)
        return qpos0, qvel0, ctrl_seq, logical_ids

    eff_amp = 0.3 if amp is None else float(amp)
    hinge_jnts = [j for j in range(int(mjm.njnt)) if int(mjm.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)]
    for w_slot, env_id in enumerate(logical_ids.tolist()):
        if env_id >= 1:
            for j in hinge_jnts:
                qadr = int(mjm.jnt_qposadr[j])
                val = float(base_qpos[qadr]) + 0.01 * float(np.sin(0.31 * env_id + 0.19 * j))
                if int(mjm.jnt_limited[j]) != 0:
                    val = max(float(mjm.jnt_range[j, 0]), min(float(mjm.jnt_range[j, 1]), val))
                qpos0[w_slot, qadr] = np.float32(val)

    ctrl_seq = np.zeros((steps, nworld, int(mjm.nu)), dtype=np.float32)
    if eff_amp > 0.0:
        s_vec = np.arange(start_ctrl_idx, start_ctrl_idx + steps, dtype=np.float64)[:, None]
        a_vec = np.arange(int(mjm.nu), dtype=np.float64)[None, :]
        for w_slot, env_id in enumerate(logical_ids.tolist()):
            raw = (eff_amp * np.sin(0.15 * s_vec + 0.7 * a_vec + 0.13 * float(env_id))).astype(np.float32)
            ctrl_seq[:, w_slot, :] = raw
        ctrl_seq = _clip_ctrl_to_model(mjm, ctrl_seq)
    return qpos0, qvel0, ctrl_seq, logical_ids


def capture_continuation_state(d: MjDataProto) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]]:
    """Capture ALL 11 required integration & solver continuation arrays."""
    state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
    for fname in CONTINUATION_ARRAY_FIELDS:
        if not hasattr(d, fname):
            raise AttributeError(f"MjData missing required continuation field: {fname}")
        arr = getattr(d, fname)
        if arr is None or int(arr.size) <= 0:
            raise ValueError(f"MjData continuation field empty: {fname}")
        state[fname] = np.ascontiguousarray(arr.numpy()).copy()
    return state


def restore_continuation_state(
    d: MjDataProto,
    state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    broadcast_nworld: int | None = None,
) -> None:
    """Restore full continuation state into graph-bound buffers (optional 1->nworld broadcast)."""
    for fname, arr in state.items():
        dst = getattr(d, fname)
        src_arr = arr
        if broadcast_nworld is not None and src_arr.ndim >= 1 and src_arr.shape[0] == 1 and broadcast_nworld > 1:
            src_arr = np.ascontiguousarray(np.repeat(src_arr, broadcast_nworld, axis=0))
        dst_dtype = getattr(dst, "dtype", wp.float32)
        dst.assign(wp.array(src_arr, dtype=dst_dtype))
    d.overflow.zero_()


def snapshot_tracked_fields(d: MjDataProto) -> dict[str, NDArrayF32]:
    return {f: np.ascontiguousarray(getattr(d, f).numpy(), dtype=np.float32).copy() for f in TRACKED_SEVEN_FIELDS}


class PureWheelDetObserver:
    """Read-only pure-Warp observer for unmodified wheel W (zero .so; binds ONLY genuine overflow_buf, never counters)."""

    def __init__(self) -> None:
        self.overflow_bufs: list[WarpArrayProto] = []
        self.excluded_counter_buf_count: int = 0
        self.step_error_buf: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        self.dispatch_records: list[DispatchTargetAudit] = []
        self._orig_launch: object = None
        self._orig_run: object = None
        self._installed: bool = False
        self._current_kernel_key: str = "unknown"
        self._seen_site_keys: set[tuple[bool, str, str]] = set()

    def install(self) -> None:
        if self._installed:
            return
        import warp._src.deterministic as wdet

        self._orig_launch = wdet.launch_deterministic
        self._orig_run = wdet.run_sort_reduce
        orig_launch: Callable[..., object] = wdet.launch_deterministic
        orig_run: RunSortReduceFn = wdet.run_sort_reduce
        obs = self

        def hooked_run(
            runtime: WarpRuntimeProto,
            scatter_targets: Sequence[WarpScatterTargetProto],
            scatter_buffers: Sequence[tuple[WarpArrayProto, WarpArrayProto, WarpArrayProto, int]],
            dest_arrays: Sequence[WarpArrayProto | None],
            device: wp.Device | str | None,
            determinism_mode: int,
            record_counts: Sequence[int] | None = None,
            stream_is_capturing: bool = False,
        ) -> object:
            for idx, target in enumerate(scatter_targets):
                keys_arr, vals_arr, _c, cap = scatter_buffers[idx]
                dest_arr = dest_arrays[idx]
                rec_cnt = int(cap) if record_counts is None else int(record_counts[idx])
                tlabel = str(target.target_label)
                is_skipped = (dest_arr is None) or (rec_cnt <= 0)
                sym = "skipped_not_invoked" if is_skipped else "warp._src.deterministic.run_sort_reduce"
                key_t = (bool(stream_is_capturing), obs._current_kernel_key, tlabel)
                if key_t not in obs._seen_site_keys:
                    obs._seen_site_keys.add(key_t)
                    comps = int(getattr(target.value_dtype, "_length_", 1))
                    obs.dispatch_records.append(
                        DispatchTargetAudit(
                            site_id=len(obs.dispatch_records),
                            stream_is_capturing=bool(stream_is_capturing),
                            kernel_key=obs._current_kernel_key,
                            target_label=tlabel,
                            components=comps,
                            scalar_dtype=str(target.scalar_dtype),
                            reduce_op=int(target.reduce_op),
                            capacity=int(cap),
                            dest_span=0 if dest_arr is None else int(wdet._det_dest_size_elements(dest_arr)),
                            buckets=(int(cap),),
                            dispatch_path="skipped_inactive_target" if is_skipped else "wheel_upstream_sort_reduce",
                            actual_native_symbol=sym,
                            keys_ptr=int(keys_arr.ptr),
                            values_ptr=int(vals_arr.ptr),
                            dest_ptr=0 if dest_arr is None else int(dest_arr.ptr),
                        )
                    )
            return orig_run(
                runtime,
                scatter_targets,
                scatter_buffers,
                dest_arrays,
                device,
                determinism_mode,
                record_counts=record_counts,
                stream_is_capturing=stream_is_capturing,
            )

        def hooked_launch(
            kernel: WarpKernelProto,
            hooks: object,
            user_params: object,
            bounds: object,
            device: wp.Device | str | None,
            stream: WarpStreamProto,
            max_blocks: object,
            block_dim: object,
            det_meta: WarpDetMetaProto,
            fwd_args: object,
            *,
            adj_args: object = None,
            adjoint: bool = False,
            module_exec: object = None,
        ) -> object:
            from warp._src import context as wp_ctx

            prev_key = obs._current_kernel_key
            obs._current_kernel_key = str(getattr(kernel, "key", "unknown"))
            orig_zeros: Callable[..., WarpArrayProto] = getattr(wp, "zeros")
            orig_alloc_scatter: Callable[..., object] = wdet.allocate_scatter_buffers
            orig_alloc_counter: Callable[..., object] = wdet.allocate_counter_buffers

            in_alloc = [0]
            launch_ov_buf: list[WarpArrayProto | None] = [None]

            def hooked_alloc_scatter(*a_args: object, **a_kwargs: object) -> object:
                in_alloc[0] += 1
                try:
                    return orig_alloc_scatter(*a_args, **a_kwargs)
                finally:
                    in_alloc[0] -= 1

            def hooked_alloc_counter(*a_args: object, **a_kwargs: object) -> object:
                in_alloc[0] += 1
                try:
                    return orig_alloc_counter(*a_args, **a_kwargs)
                finally:
                    in_alloc[0] -= 1

            def hooked_zeros(*z_args: object, **z_kwargs: object) -> WarpArrayProto:
                arr: WarpArrayProto = orig_zeros(*z_args, **z_kwargs)
                if z_kwargs.get("shape") == (1,) and z_kwargs.get("dtype") == wp.int32:
                    if in_alloc[0] == 0:
                        launch_ov_buf[0] = arr
                    else:
                        obs.excluded_counter_buf_count += 1
                return arr

            setattr(wdet, "allocate_scatter_buffers", hooked_alloc_scatter)
            setattr(wdet, "allocate_counter_buffers", hooked_alloc_counter)
            setattr(wp, "zeros", hooked_zeros)
            try:
                res = orig_launch(
                    kernel,
                    hooks,
                    user_params,
                    bounds,
                    device,
                    stream,
                    max_blocks,
                    block_dim,
                    det_meta,
                    fwd_args,
                    adj_args=adj_args,
                    adjoint=adjoint,
                    module_exec=module_exec,
                )
                ov_arr = launch_ov_buf[0]
                if ov_arr is not None:
                    rt_obj = wp_ctx.runtime
                    is_cap = bool(
                        rt_obj is not None
                        and len(rt_obj.captures) > 0
                        and rt_obj.core.wp_cuda_stream_is_capturing(stream.cuda_stream)
                    )
                    if is_cap:
                        obs.overflow_bufs.append(ov_arr)
                        wp.launch(
                            accumulate_error_wp_kernel,
                            dim=1,
                            inputs=[ov_arr, obs.step_error_buf],
                            device=device,
                            stream=stream,
                        )
                return res
            finally:
                setattr(wdet, "allocate_scatter_buffers", orig_alloc_scatter)
                setattr(wdet, "allocate_counter_buffers", orig_alloc_counter)
                setattr(wp, "zeros", orig_zeros)
                obs._current_kernel_key = prev_key

        setattr(wdet, "run_sort_reduce", hooked_run)
        setattr(wdet, "launch_deterministic", hooked_launch)
        self._installed = True

    def reset_capture_tracking(self) -> None:
        self.overflow_bufs.clear()
        self.excluded_counter_buf_count = 0
        self.step_error_buf.zero_()

    def reset_step_error(self) -> None:
        """Zero ONLY observer's own step_error_buf (never mutates Warp's internal overflow buffers)."""
        self.step_error_buf.zero_()

    def read_warp_error_union(self) -> int:
        return int(self.step_error_buf.numpy()[0])

    def uninstall(self) -> None:
        if not self._installed:
            return
        import warp._src.deterministic as wdet

        if self._orig_run is not None:
            setattr(wdet, "run_sort_reduce", self._orig_run)
        if self._orig_launch is not None:
            setattr(wdet, "launch_deterministic", self._orig_launch)
        self._installed = False


__all__ = [
    "CONTINUATION_ARRAY_FIELDS",
    "CORE_SIX_FIELDS",
    "SCENE_SPECS",
    "TRACKED_SEVEN_FIELDS",
    "PureWheelDetObserver",
    "SceneSpec",
    "build_frozen_inputs",
    "capture_continuation_state",
    "get_installed_packages",
    "load_scene_mjmodel",
    "restore_continuation_state",
    "sha256_file",
    "sha256_state_dict",
    "snapshot_tracked_fields",
]
