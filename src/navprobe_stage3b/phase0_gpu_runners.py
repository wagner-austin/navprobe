"""Live GPU stage runners (witness injection, 11-state scene trace + CPU XML geometry, CUPTI) for Stage 3B Phase 0."""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass
from typing import Literal

import mujoco
import mujoco_warp as mjw
import numpy as np
import numpy.typing as npt
import warp as wp

from navprobe_stage3b.build_overlay import sha256_file
from navprobe_stage3b.phase0_compare import TRACKED_SEVEN_FIELDS, compare_native_trajectories
from navprobe_stage3b.phase0_schema import (
    CohortId,
    CuptiProbeResult,
    Hpc3GpuModel,
    SceneProbeParityResult,
    WitnessInjectionResult,
)
from stage2_pkg.cupti_profiler import LiveCuptiSession
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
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

CAPABILITY_SCOPE_NOTE = (
    "Bounded s0..10 n=1 capability probe only; verifies finite 11-state trajectories, t0 restore, "
    "per-step masks, floor/COM geometry (-0.025 m unchanged), and W/U/PR parity. "
    "Does NOT establish t350..400 grasp timing or a fresh +0.040 m lift / 200-taxel witness."
)


@dataclass(frozen=True)
class SceneVariantOutput:
    trace_fields: dict[str, npt.NDArray[np.generic]]
    final_fields: dict[str, npt.NDArray[np.generic]]
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    mj_overflow_hist: npt.NDArray[np.int32]
    warp_error_hist: npt.NDArray[np.int32]
    step_cursor: int
    trace_npz_rel: str
    trace_npz_sha256: str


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

        cap_graph: object | None = None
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
        per_step_snaps: list[dict[str, npt.NDArray[np.generic]]] = [snapshot_tracked_fields(d)]
        nacon_hist: list[int] = [int(np.asarray(d.nacon.numpy(), dtype=np.int32)[0])]
        for s in range(steps):
            wp.copy(d.ctrl, d_ctrl_steps[s])
            if use_graph:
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
    variants: tuple[Literal["W_eager", "W_graph", "U_graph", "PR_graph"], ...] = (
        "W_eager",
        "W_graph",
        "U_graph",
        "PR_graph",
    )
    outputs: dict[str, SceneVariantOutput] = {}
    for vl in variants:
        outputs[vl] = _run_scene_variant_trace(
            root_dir=root_dir, out_dir=out_dir, scene=scene, variant_label=vl, steps=steps, so_path=so_path
        )

    we, wg, ug, pg = outputs["W_eager"], outputs["W_graph"], outputs["U_graph"], outputs["PR_graph"]
    p_ew = compare_native_trajectories(we.trace_fields, wg.trace_fields)
    p_wu = compare_native_trajectories(wg.trace_fields, ug.trace_fields)
    p_wp = compare_native_trajectories(wg.trace_fields, pg.trace_fields)

    mjm, _xml_path, _spec = load_scene_mjmodel(root_dir, scene)
    qpos_arr = np.asarray(wg.trace_fields["qpos"], dtype=np.float32)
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
    min_geom_z = float(floor_bundle.per_env[0].min_moving_coll_geom_z_m)
    min_com_z = float(floor_bundle.per_env[0].min_body_com_z_m)

    t0_pre = wg.t0_pre_capture_sha256
    t0_posts = {k: v.t0_post_restore_sha256 for k, v in outputs.items()}
    t0_ok = all(v == t0_pre for v in t0_posts.values())
    cursors = {k: v.step_cursor for k, v in outputs.items()}
    mj_u = int(np.bitwise_or.reduce(np.concatenate([v.mj_overflow_hist for v in outputs.values()])))
    wp_u = int(np.bitwise_or.reduce(np.concatenate([v.warp_error_hist for v in outputs.values()])))
    all_fin = p_ew.lhs_all_finite and p_ew.rhs_all_finite and p_wu.rhs_all_finite and p_wp.rhs_all_finite

    errs: list[str] = []
    if not t0_ok:
        errs.append("t0 continuation restore SHA-256 mismatch")
    if any(c != steps for c in cursors.values()):
        errs.append(f"witness cursor mismatch: expected {steps}, got {cursors}")
    if not p_ew.passed:
        errs.append(f"W_eager vs W_graph failed: {p_ew.error}")
    if not p_wu.passed:
        errs.append(f"W_graph vs U_graph failed: {p_wu.error}")
    if not p_wp.passed:
        errs.append(f"W_graph vs PR_graph failed: {p_wp.error}")
    if mj_u != 0 or wp_u != 0:
        errs.append(f"Nonzero error masks: mj={mj_u}, warp={wp_u}")
    if not floor_bundle.all_envs_passed:
        errs.append(f"Physical floor/COM witness failed: min_z={min_geom_z}, min_com={min_com_z}")

    return SceneProbeParityResult(
        scene=scene,
        nworld=1,
        steps=steps,
        capability_scope_note=CAPABILITY_SCOPE_NOTE,
        trace_npz_rel_by_variant={k: v.trace_npz_rel for k, v in outputs.items()},
        trace_npz_sha256_by_variant={k: v.trace_npz_sha256 for k, v in outputs.items()},
        t0_pre_capture_sha256=t0_pre,
        t0_post_restore_sha256_by_variant=t0_posts,
        t0_restore_matched=t0_ok,
        step_cursor_by_variant=cursors,
        all_finite=all_fin,
        physical_witness_passed=bool(floor_bundle.all_envs_passed),
        min_moving_coll_geom_z_m=min_geom_z,
        min_body_com_z_m=min_com_z,
        compared_float32_words_per_pair=p_wp.total_compared_float32_words,
        w_eager_vs_w_graph_unequal_words=p_ew.unequal_float32_words,
        w_graph_vs_u_graph_unequal_words=p_wu.unequal_float32_words,
        w_graph_vs_pr_graph_unequal_words=p_wp.unequal_float32_words,
        w_graph_final_seven_field_sha256=sha256_state_dict(wg.final_fields),
        u_graph_final_seven_field_sha256=sha256_state_dict(ug.final_fields),
        pr_graph_final_seven_field_sha256=sha256_state_dict(pg.final_fields),
        mj_overflow_union=mj_u,
        warp_error_union=wp_u,
        passed=(len(errs) == 0),
        errors=errs,
    )


def run_cupti_probe_live(
    *,
    root_dir: pathlib.Path,
    out_dir: pathlib.Path,
    cohort: CohortId,
    gpu_model: Hpc3GpuModel,
    so_path: pathlib.Path,
    steps: int = 5,
) -> CuptiProbeResult:
    cupti_out_gz = out_dir / f"cupti_probe_{cohort}_{gpu_model}.cupti_raw.jsonl.gz"
    if cupti_out_gz.exists():
        raise FileExistsError(f"Refusing to overwrite existing CUPTI archive: {cupti_out_gz}")
    mjm, _xml_path, spec = load_scene_mjmodel(root_dir, "sharpa_wave")
    qpos0, qvel0, ctrl_steps, _env_ids = build_frozen_inputs(root_dir, mjm, "sharpa_wave", 1, steps, None, None)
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
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur)
    ov = OverlaySession(variant="PR", so_path=so_path, observer=obs)
    ov.install()
    try:
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        wp.synchronize()

        sess = LiveCuptiSession()
        sess.start()
        try:
            wp.copy(d.ctrl, d_ctrl_steps[0])
            wp.capture_launch(cap.graph)
            wp.synchronize()
            sess.finish_warmup_and_reset()
            restore_continuation_state(d, t0_state)
            wp.synchronize()
            t0_post_sha = sha256_state_dict(capture_continuation_state(d))
            t0_matched = t0_post_sha == t0_pre_sha
            t_start = time.perf_counter()
            for s in range(steps):
                wp.copy(d.ctrl, d_ctrl_steps[s])
                wp.capture_launch(cap.graph)
            wp.synchronize()
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            rep = sess.finish_measured_and_stop(wall_ms=elapsed_ms, steps=steps, raw_out_path=cupti_out_gz)
        finally:
            sess.stop()
        ok = (
            t0_matched
            and rep.health_ok
            and rep.record_count > 0
            and rep.warmup_dropped_total == 0
            and rep.measured_dropped_total == 0
            and rep.warmup_invalid_timestamp_count == 0
            and rep.invalid_timestamp_count == 0
            and len(rep.mapped_context_handles) > 0
        )
        err = (
            ""
            if ok
            else "; ".join(rep.health_errors or (["t0_restore_mismatch"] if not t0_matched else ["cupti_unhealthy"]))
        )
        return CuptiProbeResult(
            attempted=True,
            passed=ok,
            measured_wall_ms=round(elapsed_ms, 4),
            t0_restore_matched=t0_matched,
            report=rep,
            error=err,
        )
    except Exception as exc:
        return CuptiProbeResult(
            attempted=True,
            passed=False,
            measured_wall_ms=None,
            t0_restore_matched=False,
            report=None,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        ov.uninstall()
