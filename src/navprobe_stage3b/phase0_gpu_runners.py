"""Live GPU stage runners (witness injection, 11-state scene trace + CPU XML geometry, CUPTI) for Stage 3B Phase 0."""

from __future__ import annotations

import logging
import pathlib
from typing import Literal

import mujoco
import mujoco_warp as mjw
import numpy as np
import numpy.typing as npt
import warp as wp

from navprobe_stage3b.build_overlay import sha256_file
from navprobe_stage3b.phase0_compare import TRACKED_SEVEN_FIELDS
from navprobe_stage3b.phase0_cupti_runner import run_cupti_probe_live
from navprobe_stage3b.phase0_pipeline import (
    CAPABILITY_SCOPE_NOTE,
    PhysicalWitnessReading,
    SceneVariantLabel,
    SceneVariantOutput,
    execute_scene_probe_sequence,
)
from navprobe_stage3b.phase0_schema import (
    SceneProbeParityResult,
    WitnessInjectionResult,
)
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import (
    MjDataProto,
    MjModelWarpProto,
    NDArrayF32,
    WarpArrayProto,
)
from stage3_pkg.provenance import replay_isolated_cpu_kinematics
from stage3_pkg.scenes import (
    PureWheelDetObserver,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import SIGNED_FLOOR_THRESHOLD_M, SceneId
from stage3_pkg.wheel_helper_kernel import record_wheel_step_witness_wp_kernel
from stage3_pkg.witnesses import compute_moving_coll_floor_witness

logger = logging.getLogger(__name__)


def run_witness_injection_live() -> WitnessInjectionResult:
    try:
        d_mj_ov: WarpArrayProto = wp.array(np.array([2, 4], dtype=np.int32), dtype=wp.int32)
        d_wp_err: WarpArrayProto = wp.array(np.array([5], dtype=np.int32), dtype=wp.int32)
        d_mj_hist: WarpArrayProto = wp.zeros((4,), dtype=wp.int32)
        d_wp_hist: WarpArrayProto = wp.zeros((4,), dtype=wp.int32)
        d_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d_mj_ov, 2, d_wp_err, d_mj_hist, d_wp_hist, d_cur, 4],
            device="cuda:0",
        )
        d_mj_ov.zero_()
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d_mj_ov, 2, d_wp_err, d_mj_hist, d_wp_hist, d_cur, 4],
            device="cuda:0",
        )
        wp.synchronize()
        mj_h = np.asarray(d_mj_hist.numpy(), dtype=np.int32)
        wp_h = np.asarray(d_wp_hist.numpy(), dtype=np.int32)
        cur = int(np.asarray(d_cur.numpy(), dtype=np.int32)[0])
        ok = int(mj_h[0]) == 6 and int(wp_h[0]) == 5 and int(mj_h[1]) == 0 and int(wp_h[1]) == 0 and cur == 2
        return WitnessInjectionResult(
            attempted=True,
            passed=ok,
            step0_mj_or=int(mj_h[0]),
            step0_wp_err=int(wp_h[0]),
            step1_mj_or=int(mj_h[1]),
            step1_wp_err=int(wp_h[1]),
            cursor=cur,
            error="" if ok else "witness injection assertions failed",
        )
    except Exception as exc:
        logger.exception("run_witness_injection_live: recording the exception as a failed result")
        return WitnessInjectionResult(
            attempted=True,
            passed=False,
            step0_mj_or=-1,
            step0_wp_err=-1,
            step1_mj_or=-1,
            step1_wp_err=-1,
            cursor=-1,
            error=f"{type(exc).__name__}: {exc}",
        )


def _run_scene_variant_trace(
    *,
    root_dir: pathlib.Path,
    out_dir: pathlib.Path,
    scene: SceneId,
    variant_label: Literal["W_eager", "W_graph", "U_graph", "PR_graph"],
    steps: int,
    so_path: pathlib.Path,
) -> SceneVariantOutput:
    use_graph = variant_label != "W_eager"
    variant: Literal["W", "U", "PR"] = (
        "W" if variant_label.startswith("W_") else ("U" if variant_label == "U_graph" else "PR")
    )
    amp = 0.3 if scene == "unitree_g1_with_hands" else None
    mjm, _xml_path, spec = load_scene_mjmodel(root_dir, scene)
    qpos0, qvel0, ctrl_steps, env_ids = build_frozen_inputs(root_dir, mjm, scene, 1, steps, amp, None)
    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=1, nconmax=spec.nconmax, njmax=spec.njmax)
    d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
    d.ctrl.assign(wp.array(ctrl_steps[0], dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()

    t0_state = capture_continuation_state(d)
    t0_pre_sha = sha256_state_dict(t0_state)
    d_ctrl_steps: list[WarpArrayProto] = [
        wp.array(np.ascontiguousarray(ctrl_steps[s], dtype=np.float32), dtype=wp.float32) for s in range(steps)
    ]

    mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)

    wheel_obs: PureWheelDetObserver | None = None
    overlay_sess: OverlaySession | None = None
    if variant == "W":
        wheel_obs = PureWheelDetObserver()
        wheel_obs.install()
    else:
        obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=step_cur)
        overlay_sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
        overlay_sess.install()

    wp_err_src: WarpArrayProto = wheel_obs.step_error_buf if wheel_obs is not None else d_step_err
    try:
        restore_continuation_state(d, t0_state)
        mjw.step(m, d)
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
            device="cuda:0",
        )
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        mj_hist.zero_()
        wp_hist.zero_()
        step_cur.zero_()
        d_step_err.zero_()
        if wheel_obs is not None:
            wheel_obs.reset_step_error()
        wp.synchronize()

        cap_graph: wp.Graph | None = None
        if use_graph:
            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
                if overlay_sess is not None:
                    cur_stream = wp.get_stream("cuda:0")
                    overlay_sess.record_step_witness(
                        int(cur_stream.cuda_stream),
                        int(d.overflow.ptr),
                        1,
                        int(mj_hist.ptr),
                        int(wp_hist.ptr),
                        int(step_cur.ptr),
                        steps,
                    )
                else:
                    wp.launch(
                        record_wheel_step_witness_wp_kernel,
                        dim=1,
                        inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
                        device="cuda:0",
                    )
            cap_graph = cap.graph
            wp.synchronize()
            restore_continuation_state(d, t0_state)
            mj_hist.zero_()
            wp_hist.zero_()
            step_cur.zero_()
            d_step_err.zero_()
            if wheel_obs is not None:
                wheel_obs.reset_step_error()
            wp.synchronize()

        t0_post_sha = sha256_state_dict(capture_continuation_state(d))
        per_step_snaps: list[dict[str, NDArrayF32]] = [snapshot_tracked_fields(d)]
        nacon_hist: list[int] = [int(np.asarray(d.nacon.numpy(), dtype=np.int32)[0])]
        if t0_post_sha == t0_pre_sha:
            for s in range(steps):
                wp.copy(d.ctrl, d_ctrl_steps[s])
                if use_graph:
                    if cap_graph is None:
                        raise RuntimeError("graph capture for the probe step produced no graph")
                    wp.capture_launch(cap_graph)
                else:
                    mjw.step(m, d)
                    wp.launch(
                        record_wheel_step_witness_wp_kernel,
                        dim=1,
                        inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
                        device="cuda:0",
                    )
                wp.synchronize()
                per_step_snaps.append(snapshot_tracked_fields(d))
                nacon_hist.append(int(np.asarray(d.nacon.numpy(), dtype=np.int32)[0]))

        trace_fields: dict[str, npt.NDArray[np.generic]] = {
            k: np.stack([np.asarray(st[k], dtype=np.float32) for st in per_step_snaps], axis=0)
            for k in TRACKED_SEVEN_FIELDS
        }
        mj_h_arr = np.asarray(mj_hist.numpy(), dtype=np.int32).copy()
        wp_h_arr = np.asarray(wp_hist.numpy(), dtype=np.int32).copy()
        cur_val = int(np.asarray(step_cur.numpy(), dtype=np.int32)[0])

        trace_name = f"probe_trace_{scene}_{variant_label}.npz"
        trace_path = out_dir / trace_name
        if trace_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing probe trace: {trace_path}")
        np.savez_compressed(
            str(trace_path),
            qpos=trace_fields["qpos"],
            qvel=trace_fields["qvel"],
            qacc=trace_fields["qacc"],
            qfrc_smooth=trace_fields["qfrc_smooth"],
            qfrc_constraint=trace_fields["qfrc_constraint"],
            qacc_warmstart=trace_fields["qacc_warmstart"],
            sensordata=trace_fields["sensordata"],
            input_qpos0=qpos0,
            input_qvel0=qvel0,
            input_ctrl_seq=ctrl_steps,
            logical_env_ids=env_ids,
            mj_overflow_hist=mj_h_arr,
            warp_error_hist=wp_h_arr,
            step_cursor=np.array([cur_val], dtype=np.int32),
            nacon_hist=np.array(nacon_hist, dtype=np.int32),
        )
        return SceneVariantOutput(
            trace_fields=trace_fields,
            final_fields=per_step_snaps[-1],
            final_seven_field_sha256=sha256_state_dict(per_step_snaps[-1]),
            t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha,
            mj_overflow_hist=mj_h_arr,
            warp_error_hist=wp_h_arr,
            step_cursor=cur_val,
            trace_npz_rel=trace_name,
            trace_npz_sha256=sha256_file(trace_path),
        )
    finally:
        if wheel_obs is not None:
            wheel_obs.uninstall()
        if overlay_sess is not None:
            overlay_sess.uninstall()


def run_scene_probe_live(
    *,
    root_dir: pathlib.Path,
    out_dir: pathlib.Path,
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
    steps: int,
    so_path: pathlib.Path,
) -> SceneProbeParityResult:
    def _eval_phys(qpos_arr: npt.NDArray[np.float32]) -> PhysicalWitnessReading:
        mjm, _xml_path, _spec = load_scene_mjmodel(root_dir, scene)
        geom_xpos, geom_xmat, body_com_z, _body_xpos_z = replay_isolated_cpu_kinematics(mjm, qpos_arr)
        geom_names = tuple(
            str(mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}") for g in range(int(mjm.ngeom))
        )
        floor_bundle = compute_moving_coll_floor_witness(
            geom_bodyid=np.asarray(mjm.geom_bodyid, dtype=np.int32),
            geom_contype=np.asarray(mjm.geom_contype, dtype=np.int32),
            geom_conaffinity=np.asarray(mjm.geom_conaffinity, dtype=np.int32),
            geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
            geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
            geom_dataid=np.asarray(mjm.geom_dataid, dtype=np.int32),
            geom_names=geom_names,
            mesh_vert=np.asarray(mjm.mesh_vert, dtype=np.float64),
            mesh_vertadr=np.asarray(mjm.mesh_vertadr, dtype=np.int32),
            mesh_vertnum=np.asarray(mjm.mesh_vertnum, dtype=np.int32),
            geom_xpos=geom_xpos,
            geom_xmat=geom_xmat,
            body_com_z=body_com_z,
            logical_env_ids=np.array([0], dtype=np.int32),
            threshold_m=SIGNED_FLOOR_THRESHOLD_M,
        )
        return PhysicalWitnessReading(
            all_envs_passed=bool(floor_bundle.all_envs_passed),
            min_moving_coll_geom_z_m=float(floor_bundle.per_env[0].min_moving_coll_geom_z_m),
            min_body_com_z_m=float(floor_bundle.per_env[0].min_body_com_z_m),
        )

    def _run_var(vl: SceneVariantLabel) -> SceneVariantOutput:
        return _run_scene_variant_trace(
            root_dir=root_dir, out_dir=out_dir, scene=scene, variant_label=vl, steps=steps, so_path=so_path
        )

    return execute_scene_probe_sequence(
        scene=scene, steps=steps, run_variant=_run_var, eval_physical_witness=_eval_phys
    )


__all__ = [
    "CAPABILITY_SCOPE_NOTE",
    "SceneVariantOutput",
    "run_cupti_probe_live",
    "run_scene_probe_live",
    "run_witness_injection_live",
]
