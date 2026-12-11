"""Independent S0 (original signed g=-8,dt=1/512 free-fall), S1 (spheres), S2 (boxes+box-box witness), and fixture parity."""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from stage2_pkg.diagnostics import compute_primitive_floor_witness, count_contacts_by_world, quat_wxyz_to_xmat
from stage2_pkg.overlay_loader import GraphObserverState, OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, NDArrayF32, NDArrayF64, NDArrayI32, WarpArrayProto
from stage2_pkg.schema import SIGNED_FLOOR_THRESHOLD_M, OracleRecord, VariantId, parse_variant_id
from stage2_pkg.sim_fixtures import (
    OVERFLOW_LS_ITERATIONS,
    SIX_FIELDS,
    capture_t0,
    generate_frozen_ctrl,
    load_fixture_xml,
    restore_t0,
    snapshot_six_fields,
)

# Original signed S0 fixture: g = -8 m/s^2, h = 1/512 = 0.001953125 s (exact binary32 dyadic!).
# Semi-implicit Euler: v_n = -8 * n / 512 = -n / 64; z_n = 1 - (n*(n+1)/2) * 8 / 512^2 = 1 - n*(n+1) / 65536.
S0_XML = """<mujoco model="s0_dyadic_freefall">
  <option timestep="0.001953125" gravity="0 0 -8" integrator="Euler"/>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

S1_XML = """<mujoco model="s1_sphere_pile">
  <option timestep="0.005" iterations="20" ls_iterations="30" jacobian="sparse"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
    <body name="s0" pos="0.00 0.00 0.12"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
    <body name="s1" pos="0.02 -0.01 0.34"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
    <body name="s2" pos="-0.02 0.02 0.56"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
    <body name="s3" pos="0.18 0.00 0.12"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
    <body name="s4" pos="0.16 0.02 0.34"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
    <body name="s5" pos="0.09 0.01 0.78"><freejoint/><geom type="sphere" size="0.1" mass="1"/></body>
  </worldbody>
</mujoco>
"""

S2_XML = """<mujoco model="s2_box_pile">
  <option timestep="0.005" iterations="20" ls_iterations="30" jacobian="sparse"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
    <body name="b0" pos="0.00 0.00 0.12"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    <body name="b1" pos="0.02 -0.01 0.34" euler="5 3 10"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    <body name="b2" pos="-0.02 0.02 0.56" euler="-4 6 20"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    <body name="b3" pos="0.22 0.00 0.12"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    <body name="b4" pos="0.20 0.02 0.34" euler="3 -5 15"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
    <body name="b5" pos="0.11 0.01 0.78" euler="8 8 30"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/></body>
  </worldbody>
</mujoco>
"""

SCENE_XMLS: dict[str, str] = {"s0_freefall": S0_XML, "s1_spheres": S1_XML, "s2_boxes": S2_XML}


def run_oracle_scene(
    scene: str,
    variant: VariantId,
    nworld: int,
    steps: int,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
    amp: float = 0.0,
    rep: int = 0,
) -> OracleRecord:
    wp.init()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_fixture = scene in ("humanoid", "n_humanoid")
    if is_fixture:
        xml_path, nconmax, njmax = load_fixture_xml(scene)
        xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
        mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    else:
        xml_str = SCENE_XMLS[scene]
        xml_sha = hashlib.sha256(xml_str.encode("utf-8")).hexdigest()
        mjm = mujoco.MjModel.from_xml_string(xml_str)
        nconmax, njmax = 128, 512

    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    if scene == "s2_boxes":
        mjm.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)

    ctrl_seq: NDArrayF32 | None = None
    ctrl_sha: str | None = None
    if is_fixture and int(mjm.nu) > 0:
        ctrl_path = out_dir / f"ctrl_{scene}_n{nworld}_amp{amp}_s{steps}.npy"
        ctrl_seq, ctrl_sha = generate_frozen_ctrl(steps, nworld, int(mjm.nu), amp, ctrl_path)
    if ctrl_seq is not None and amp != 0.0:
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))

    if not is_fixture and scene != "s0_freefall":
        qpos0 = np.asarray(d.qpos.numpy(), dtype=np.float32).copy()
        for wid in range(nworld):
            qpos0[wid, 0] += np.float32(0.005 * wid)
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()
    t0 = capture_t0(d)

    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur)
    sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
    sess.install()
    try:
        restore_t0(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_t0(d, t0)
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
            sess.record_step_witness(
                stream_ptr=int(wp.get_stream("cuda:0").cuda_stream),
                d_mj_overflow_ptr=int(d.overflow.ptr),
                nworld=nworld,
                d_mj_hist_ptr=int(d_mj_hist.ptr),
                d_wp_hist_ptr=int(d_wp_hist.ptr),
                d_step_cursor_ptr=int(d_step_cur.ptr),
                max_steps=steps,
            )
        graph = cap.graph
        wp.synchronize()
        restore_t0(d, t0)
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()

        trace: dict[str, list[NDArrayF32]] = {f: [] for f in SIX_FIELDS}
        geom_xpos_list: list[NDArrayF32] = []
        geom_xmat_list: list[NDArrayF64] = []
        body_z_list: list[NDArrayF32] = []
        nacon_steps: list[int] = []
        nefc_steps: list[NDArrayI32] = []
        niter_steps: list[NDArrayI32] = []
        cum_contacts = np.zeros((nworld,), dtype=np.int64)
        cum_box_box = np.zeros((nworld,), dtype=np.int64)

        for f, arr in snapshot_six_fields(d).items():
            trace[f].append(arr)
        geom_xpos_list.append(np.asarray(d.geom_xpos.numpy(), dtype=np.float32).copy())
        geom_xmat_list.append(quat_wxyz_to_xmat(np.asarray(d.geom_xquat.numpy(), dtype=np.float32)))
        body_z_list.append(np.asarray(d.xipos.numpy()[:, 1:, 2], dtype=np.float32).copy())

        for s_idx in range(steps):
            if ctrl_seq is not None:
                d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            d.overflow.zero_()
            wp.capture_launch(graph)
            wp.synchronize()
            for f, arr in snapshot_six_fields(d).items():
                trace[f].append(arr)
            geom_xpos_list.append(np.asarray(d.geom_xpos.numpy(), dtype=np.float32).copy())
            geom_xmat_list.append(quat_wxyz_to_xmat(np.asarray(d.geom_xquat.numpy(), dtype=np.float32)))
            body_z_list.append(np.asarray(d.xipos.numpy()[:, 1:, 2], dtype=np.float32).copy())
            nacon_val = int(d.nacon.numpy()[0])
            nacon_steps.append(nacon_val)
            tot_c, non_floor_c = count_contacts_by_world(
                np.asarray(d.contact.worldid.numpy(), dtype=np.int32),
                np.asarray(d.contact.geom.numpy(), dtype=np.int32),
                nacon_val,
                nworld,
                floor_geom_id=0,
            )
            cum_contacts += tot_c
            cum_box_box += non_floor_c
            nefc_steps.append(np.asarray(d.nefc.numpy(), dtype=np.int32).copy())
            niter_steps.append(np.asarray(d.solver_niter.numpy(), dtype=np.int32).copy())

        mj_per_step = np.asarray(d_mj_hist.numpy(), dtype=np.int32).copy()
        wp_per_step = np.asarray(d_wp_hist.numpy(), dtype=np.int32).copy()
        step_cur = int(d_step_cur.numpy()[0])
        mj_ov_union = int(np.bitwise_or.reduce(mj_per_step)) if mj_per_step.size > 0 else 0
        wp_err_union = int(np.bitwise_or.reduce(wp_per_step)) if wp_per_step.size > 0 else 0

        trace_np = {f: np.stack(trace[f], axis=0) for f in SIX_FIELDS}
        geom_xpos_arr = np.stack(geom_xpos_list, axis=0)
        geom_xmat_arr = np.stack(geom_xmat_list, axis=0)
        body_z_arr = np.stack(body_z_list, axis=0)
        niter_arr = np.stack(niter_steps, axis=0)

        tag = f"{scene}_amp{amp}_r{rep}" if is_fixture else scene
        npz_path = out_dir / f"trace_{tag}_{variant}_n{nworld}_s{steps}.npz"
        np.savez(
            str(npz_path),
            qpos=trace_np["qpos"],
            qvel=trace_np["qvel"],
            qacc=trace_np["qacc"],
            qfrc_smooth=trace_np["qfrc_smooth"],
            qfrc_constraint=trace_np["qfrc_constraint"],
            qacc_warmstart=trace_np["qacc_warmstart"],
            geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
            geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
            geom_xpos=geom_xpos_arr,
            geom_xmat=geom_xmat_arr,
            body_com_z=body_z_arr,
            mj_overflow_per_step=mj_per_step,
            warp_error_per_step=wp_per_step,
            nacon_per_step=np.asarray(nacon_steps, dtype=np.int32),
            nefc_per_step=np.stack(nefc_steps, axis=0),
            solver_niter_per_step=niter_arr,
            cum_contacts_by_world=cum_contacts,
            cum_non_floor_contacts_by_world=cum_box_box,
        )
        npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

        all_finite = all(bool(np.all(np.isfinite(trace_np[f]))) for f in SIX_FIELDS)
        fatal_ov = mj_ov_union & ~OVERFLOW_LS_ITERATIONS if is_fixture else mj_ov_union
        harness_ok = all_finite and (fatal_ov == 0) and (wp_err_union == 0) and (step_cur == steps)

        s0_diffs: int | None = None
        s0_qacc_diffs: int | None = None
        s0_trans_diffs: int | None = None
        s0_quat_diffs: int | None = None
        fw = None
        min_box_box: int | None = None

        if scene == "s0_freefall":
            d_zv = 0
            d_qa = 0
            d_tr = 0
            d_qt = 0
            z_zero = np.float32(0.0).view(np.uint32)
            z_one = np.float32(1.0).view(np.uint32)
            g_acc = np.float32(-8.0).view(np.uint32)
            for n in range(steps + 1):
                exp_v = np.float32(-n / 64.0).view(np.uint32)
                exp_z = np.float32(1.0 - (n * (n + 1)) / 65536.0).view(np.uint32)
                qp = trace_np["qpos"][n].view(np.uint32)
                qv = trace_np["qvel"][n].view(np.uint32)
                qa = trace_np["qacc"][n].view(np.uint32)
                d_zv += int(np.sum(qv[:, 2] != exp_v)) + int(np.sum(qp[:, 2] != exp_z))
                d_tr += int(np.sum(qp[:, 0] != z_zero)) + int(np.sum(qp[:, 1] != z_zero))
                d_tr += int(np.sum(qv[:, 0] != z_zero)) + int(np.sum(qv[:, 1] != z_zero))
                d_tr += int(np.sum(qv[:, 3] != z_zero)) + int(np.sum(qv[:, 4] != z_zero)) + int(np.sum(qv[:, 5] != z_zero))
                d_qt += int(np.sum(qp[:, 3] != z_one)) + int(np.sum(qp[:, 4] != z_zero))
                d_qt += int(np.sum(qp[:, 5] != z_zero)) + int(np.sum(qp[:, 6] != z_zero))
                if n > 0:
                    d_qa += int(np.sum(qa[:, 2] != g_acc))
                    d_qa += int(np.sum(qa[:, 0] != z_zero)) + int(np.sum(qa[:, 1] != z_zero))
                    d_qa += int(np.sum(qa[:, 3] != z_zero)) + int(np.sum(qa[:, 4] != z_zero)) + int(np.sum(qa[:, 5] != z_zero))
            s0_diffs = d_zv
            s0_qacc_diffs = d_qa
            s0_trans_diffs = d_tr
            s0_quat_diffs = d_qt
            phys_ok = (d_zv == 0) and (d_qa == 0) and (d_tr == 0) and (d_qt == 0)
        else:
            # Strict signed -0.025m threshold ALWAYS (never relaxed!)
            fw = compute_primitive_floor_witness(
                np.asarray(mjm.geom_type, dtype=np.int32),
                np.asarray(mjm.geom_size, dtype=np.float64),
                geom_xpos_arr,
                geom_xmat_arr,
                body_z_arr,
                threshold_m=SIGNED_FLOOR_THRESHOLD_M,
            )
            phys_ok = fw.all_geom_finite and fw.passed_supported_threshold and fw.coarse_com_nonnegative and (int(np.min(cum_contacts)) > 0)
            if scene == "s2_boxes":
                min_box_box = int(np.min(cum_box_box))
                phys_ok = phys_ok and (min_box_box > 0)

        rec = OracleRecord(
            host=platform.node(),
            pid=os.getpid(),
            scene=scene,
            amp=amp,
            rep=rep,
            variant=variant,
            nworld=nworld,
            steps=steps,
            xml_sha256=xml_sha,
            ctrl_sha256=ctrl_sha,
            so_sha256=sess.overlay.so_sha256,
            all_finite=all_finite,
            mj_overflow_union=mj_ov_union,
            mj_fatal_overflow_bits=fatal_ov,
            mj_ls_iterations_triggered=bool(mj_ov_union & OVERFLOW_LS_ITERATIONS),
            warp_step_error_union=wp_err_union,
            step_witness_cursor=step_cur,
            min_env_cumulative_contacts=int(np.min(cum_contacts)),
            min_env_cumulative_box_box_contacts=min_box_box,
            solver_niter_min=int(np.min(niter_arr)),
            solver_niter_max=int(np.max(niter_arr)),
            s0_exact_binary32_diffs=s0_diffs,
            s0_qacc_diffs=s0_qacc_diffs,
            s0_transverse_diffs=s0_trans_diffs,
            s0_quat_diffs=s0_quat_diffs,
            floor_support_witness=fw,
            harness_health_ok=harness_ok,
            physical_witness_passed=phys_ok,
            oracle_ok=harness_ok and phys_ok,
            npz_path=str(npz_path),
            npz_sha256=npz_sha,
        )
        (out_dir / f"oracle_{tag}_{variant}_n{nworld}_s{steps}.json").write_text(
            rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return rec
    finally:
        sess.uninstall()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=[*list(SCENE_XMLS.keys()), "humanoid", "n_humanoid"])
    parser.add_argument("--variant", required=True)
    parser.add_argument("--nworld", type=int, default=9)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--amp", type=float, default=0.0)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--so-path", default="/home/corvis/scratch/navprobe-phase2/build/libwarp_det_overlay.so")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--allow-baseline-floor-negative", action="store_true")
    args = parser.parse_args()

    v = parse_variant_id(args.variant)
    rec = run_oracle_scene(
        args.scene,
        v,
        args.nworld,
        args.steps,
        pathlib.Path(args.so_path),
        pathlib.Path(args.out_dir),
        amp=args.amp,
        rep=args.rep,
    )
    print(
        f"[ORACLE {args.scene} amp={args.amp} r={args.rep} {v}] ok={rec.oracle_ok} harness={rec.harness_health_ok} "
        f"phys={rec.physical_witness_passed} ov={rec.mj_overflow_union} wp_err={rec.warp_step_error_union} "
        f"s0={rec.s0_exact_binary32_diffs}/{rec.s0_qacc_diffs}/{rec.s0_transverse_diffs}/{rec.s0_quat_diffs} "
        f"min_c={rec.min_env_cumulative_contacts} box_box={rec.min_env_cumulative_box_box_contacts} "
        f"floor_z={rec.floor_support_witness.min_supported_bottom_z_m if rec.floor_support_witness else None}"
    )
    if not rec.harness_health_ok:
        raise SystemExit(2)
    if not rec.physical_witness_passed and not args.allow_baseline_floor_negative:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
