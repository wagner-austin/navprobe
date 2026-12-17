"""Live GPU execution seam for the Track 3B-1 single-cell worker (separated from orchestration and audit)."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase1_inputs import StateArrayMap
from navprobe_stage3b.phase1_physical_witness import (
    compute_per_frame_min_moving_geom_z_tw,
)
from navprobe_stage3b.phase1_schema import Phase1RolloutCellSpec
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_types import TRACKED_SEVEN_FIELDS
from stage3_pkg.schema import Variant3Id


@dataclass(frozen=True)
class Track1SimRunOutput:
    """Raw outputs returned by Track 1 simulation execution seam before auditing/saving."""

    pre_state: StateArrayMap
    post_state: StateArrayMap
    trace_np: dict[str, Float32Array]
    applied_ctrl_seq: Float32Array
    mj_per_step: NDArray[np.int32]
    wp_per_step: NDArray[np.int32]
    step_cursor: int
    contact_offsets: NDArray[np.int32]
    contact_worldid_flat: NDArray[np.int32]
    contact_geom_flat: NDArray[np.int32]
    body_com_z_kin: NDArray[np.float64]
    min_moving_coll_geom_z_tw: NDArray[np.float64]
    mug_bottom_z_kin: NDArray[np.float64] | None


def _overlay_variant_for_phase1(variant: str) -> Variant3Id:
    if variant in ("W_eager", "W_graph", "NONE_W"):
        return "W"
    if variant == "U_graph":
        return "U"
    if variant == "PR_graph":
        return "PR"
    raise ValueError(f"Unsupported Phase 1 rollout variant: {variant!r}")


def live_run_track1_sim(
    cell: Phase1RolloutCellSpec,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    ckpt_path: pathlib.Path | None,
    out_dir: pathlib.Path,
    qpos0: NDArray[np.float32],
    qvel0: NDArray[np.float32],
    ctrl_seq: NDArray[np.float32],
) -> Track1SimRunOutput:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    from stage2_pkg.overlay_abi import GraphObserverState
    from stage2_pkg.overlay_loader import OverlaySession
    from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
    from stage3_pkg.provenance import replay_isolated_cpu_kinematics
    from stage3_pkg.scenes import (
        PureWheelDetObserver,
        capture_continuation_state,
        load_scene_mjmodel,
        restore_continuation_state,
        snapshot_tracked_fields,
    )
    from stage3_pkg.witnesses import (
        compute_body_bottom_z_series,
        resolve_named_contact_groups,
    )

    mjm, _xml_path, spec = load_scene_mjmodel(local_scenes_dir, cell.scene)
    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL if cell.det_mode == "ALL" else mjw.DeterminismType.NONE
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=cell.nworld, nconmax=spec.nconmax, njmax=spec.njmax)
    if ckpt_path is not None:
        with np.load(str(ckpt_path), allow_pickle=False) as cz:
            ckpt_state = {k: np.asarray(cz[k]) for k in cz.files}
        restore_continuation_state(d, ckpt_state, broadcast_nworld=cell.nworld)
        mjw.forward(m, d)
        restore_continuation_state(d, ckpt_state, broadcast_nworld=cell.nworld)
    else:
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
    wp.synchronize()
    pre_state = capture_continuation_state(d)

    ov_var = _overlay_variant_for_phase1(cell.variant)
    use_graph = cell.variant != "W_eager"
    sess: OverlaySession | None = None
    pure_obs: PureWheelDetObserver | None = None
    d_step_err: WarpArrayProto | None = None
    d_step_cur: WarpArrayProto | None = None
    d_mj_hist: WarpArrayProto | None = None
    d_wp_hist: WarpArrayProto | None = None
    if ov_var != "W":
        d_step_err, d_step_cur = wp.zeros((1,), dtype=wp.int32), wp.zeros((1,), dtype=wp.int32)
        d_mj_hist, d_wp_hist = wp.zeros((cell.steps,), dtype=wp.int32), wp.zeros((cell.steps,), dtype=wp.int32)
        sess = OverlaySession(
            variant=ov_var, so_path=overlay_so_path,
            observer=GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur),
        )
        sess.install()
    else:
        pure_obs = PureWheelDetObserver()
        pure_obs.install()

    try:
        restore_continuation_state(d, pre_state)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, pre_state)
        graph = None
        if use_graph:
            if pure_obs is not None:
                pure_obs.reset_capture_tracking()
            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
                if sess is not None and d_mj_hist is not None and d_wp_hist is not None and d_step_cur is not None:
                    sess.record_step_witness(
                        stream_ptr=int(wp.get_stream("cuda:0").cuda_stream), d_mj_overflow_ptr=int(d.overflow.ptr),
                        nworld=cell.nworld, d_mj_hist_ptr=int(d_mj_hist.ptr), d_wp_hist_ptr=int(d_wp_hist.ptr),
                        d_step_cursor_ptr=int(d_step_cur.ptr), max_steps=cell.steps,
                    )
            graph = cap.graph
            wp.synchronize()
            restore_continuation_state(d, pre_state)
            wp.synchronize()

        post_state = capture_continuation_state(d)
        if d_step_err is not None and d_step_cur is not None and d_mj_hist is not None and d_wp_hist is not None:
            d_step_err.zero_()
            d_step_cur.zero_()
            d_mj_hist.zero_()
            d_wp_hist.zero_()

        trace_lists: dict[str, list[Float32Array]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        applied_ctrls: list[Float32Array] = []
        contact_offsets: list[int] = [0]
        contact_wids: list[NDArray[np.int32]] = []
        contact_geoms: list[NDArray[np.int32]] = []
        mj_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
        wp_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
        for f, arr in snapshot_tracked_fields(d).items():
            trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))

        for s_idx in range(cell.steps):
            d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            applied_ctrls.append(np.ascontiguousarray(d.ctrl.numpy(), dtype=np.dtype("<f4")))
            d.overflow.zero_()
            if pure_obs is not None:
                pure_obs.reset_step_error()
            if graph is not None:
                wp.capture_launch(graph)
            else:
                mjw.step(m, d)
            wp.synchronize()
            if cell.saves_self_t350_ckpt and (s_idx + 1) == 350:
                np.savez(str(out_dir / f"{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"), allow_pickle=False, **capture_continuation_state(d))
            for f, arr in snapshot_tracked_fields(d).items():
                trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))
            nacon = int(d.nacon.numpy()[0])
            contact_wids.append(np.asarray(d.contact.worldid.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
            contact_geoms.append(np.asarray(d.contact.geom.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
            contact_offsets.append(contact_offsets[-1] + nacon)
            mj_host[s_idx] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            if pure_obs is not None:
                wp_host[s_idx] = pure_obs.read_warp_error_union()

        mj_per_step = np.asarray(d_mj_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_mj_hist is not None else mj_host
        wp_per_step = np.asarray(d_wp_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_wp_hist is not None else wp_host
        step_cur = int(d_step_cur.numpy()[0]) if d_step_cur is not None else cell.steps
    finally:
        if sess is not None:
            sess.uninstall()
        if pure_obs is not None:
            pure_obs.uninstall()

    trace_np: dict[str, Float32Array] = {f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    geom_xpos, geom_xmat, body_z, _ = replay_isolated_cpu_kinematics(mjm, trace_np["qpos"])
    min_geom_tw = compute_per_frame_min_moving_geom_z_tw(
        geom_bodyid=np.asarray(mjm.geom_bodyid, dtype=np.int32),
        geom_contype=np.asarray(mjm.geom_contype, dtype=np.int32),
        geom_conaffinity=np.asarray(mjm.geom_conaffinity, dtype=np.int32),
        geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
        geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
        geom_dataid=np.asarray(mjm.geom_dataid, dtype=np.int32),
        mesh_vert=np.asarray(mjm.mesh_vert, dtype=np.float64),
        mesh_vertadr=np.asarray(mjm.mesh_vertadr, dtype=np.int32),
        mesh_vertnum=np.asarray(mjm.mesh_vertnum, dtype=np.int32),
        geom_xpos=np.asarray(geom_xpos, dtype=np.float64),
        geom_xmat=np.asarray(geom_xmat, dtype=np.float64),
    )
    mug_z_arr: NDArray[np.float64] | None = None
    if cell.scene == "sharpa_wave":
        _ga, _gb, mug_bid = resolve_named_contact_groups(mjm, "sharpa_wave")
        if mug_bid is None:
            raise RuntimeError("Could not resolve mug body ID for sharpa_wave")
        mug_z_arr = np.ascontiguousarray(compute_body_bottom_z_series(mjm, geom_xpos, geom_xmat, mug_bid), dtype=np.dtype("<f8"))
    return Track1SimRunOutput(
        pre_state=pre_state, post_state=post_state, trace_np=trace_np,
        applied_ctrl_seq=np.stack(applied_ctrls, axis=0), mj_per_step=mj_per_step, wp_per_step=wp_per_step,
        step_cursor=step_cur, contact_offsets=np.array(contact_offsets, dtype=np.dtype("<i4")),
        contact_worldid_flat=np.concatenate(contact_wids, axis=0) if contact_wids else np.zeros((0,), dtype=np.dtype("<i4")),
        contact_geom_flat=np.concatenate(contact_geoms, axis=0) if contact_geoms else np.zeros((0, 2), dtype=np.dtype("<i4")),
        body_com_z_kin=np.ascontiguousarray(body_z, dtype=np.dtype("<f8")),
        min_moving_coll_geom_z_tw=min_geom_tw, mug_bottom_z_kin=mug_z_arr,
    )
