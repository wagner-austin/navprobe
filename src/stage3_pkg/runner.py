"""Stage 3A CLI runner (v5): approved package/closure verification, isolated CPU kinematics, checkpoint audit binding."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from warp._src import context as wp_ctx

from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, NDArrayF32, WarpArrayProto
from stage3_pkg.gate_validators import verify_t350_audit_record
from stage3_pkg.observer import run_track31_observer_cell
from stage3_pkg.provenance import (
    compute_model_options_sha256,
    evaluate_vram_guard,
    get_and_validate_installed_packages,
    query_vram_telemetry_strict,
    replay_isolated_cpu_kinematics,
    sha256_file,
    validate_cuda_toolkit_version,
    verify_approved_package_and_closure,
)
from stage3_pkg.scenes import (
    TRACKED_SEVEN_FIELDS,
    PureWheelDetObserver,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import (
    WORLD_PERM_N9,
    DetModeId,
    RolloutRecord,
    SceneId,
    T350ContinuationAuditRecord,
    Variant3Id,
)
from stage3_pkg.synth_composite import run_composite_synthetic_suite, run_pure_wheel_overflow_fault_test
from stage3_pkg.t350_audit import OverlayDispatchSpy, run_make_and_audit_t350
from stage3_pkg.witnesses import (
    compute_body_bottom_z_series,
    compute_moving_coll_floor_witness,
    count_named_pair_contacts,
    evaluate_g1_witness,
    evaluate_sharpa_witness,
    evaluate_tactile_witness,
    hash_contact_pair_multiset,
    resolve_named_contact_groups,
)


def run_rollout(
    root_dir: pathlib.Path,
    scene: SceneId,
    det_mode: DetModeId,
    variant: Variant3Id,
    nworld: int,
    steps: int,
    amp: float | None,
    perm: tuple[int, ...] | None,
    rep: int,
    so_path: pathlib.Path | None,
    from_t350_path: pathlib.Path | None,
    out_dir: pathlib.Path,
) -> RolloutRecord:
    t_total_0 = time.perf_counter()
    host = platform.node()
    use_overlay = variant != "W"
    if use_overlay and so_path is None:
        raise ValueError(f"Variant {variant} requires --so-path")

    pins = verify_approved_package_and_closure(root_dir, host, so_path if use_overlay else None, scene=scene)
    installed_pkgs = get_and_validate_installed_packages()

    wp.init()
    dev = wp.get_device("cuda:0")
    active_uuid = str(dev.uuid)
    arch_sm = f"sm_{int(dev.arch)}"
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))

    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_check = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_check.telemetry_ok or not pre_check.guard_passed:
        raise RuntimeError(f"Pre-flight VRAM guard failed closed on {host}: {pre_check.guard_reason}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mjm, xml_path, spec = load_scene_mjmodel(root_dir, scene)
    model_opts_sha = compute_model_options_sha256(mjm)

    start_ctrl_idx = 350 if from_t350_path is not None else 0
    window_label = (
        "t350_400"
        if from_t350_path is not None
        else (f"amp{amp}_s0_{steps}" if amp is not None else f"s0_{steps}")
    )
    qpos0, qvel0, ctrl_seq, logical_ids = build_frozen_inputs(
        root_dir, mjm, scene, nworld, steps, amp, perm=perm, start_ctrl_idx=start_ctrl_idx
    )
    canonical_origin = "per_env_formula"
    t350_sha: str | None = None
    t350_audit_sha: str | None = None
    if from_t350_path is not None:
        if not from_t350_path.exists():
            raise FileNotFoundError(f"Checkpoint missing: {from_t350_path}")
        audit_path = from_t350_path.parent / "t350_continuation_audit.json"
        if not audit_path.exists():
            raise FileNotFoundError(f"Checkpoint producer audit missing: {audit_path}")
        audit_rec = T350ContinuationAuditRecord.model_validate_json(audit_path.read_text(encoding="utf-8"))
        t350_sha = sha256_file(from_t350_path)
        t350_audit_sha = sha256_file(audit_path)
        audit_errs = verify_t350_audit_record(audit_rec, audit_path, pins)
        if audit_errs or audit_rec.ckpt_sha256 != t350_sha or audit_rec.model_options_sha256 != model_opts_sha:
            raise RuntimeError(f"Checkpoint producer audit failed component verification: {audit_errs}")
        canonical_origin = "t350_W_n1_broadcast"
        raw_ctrl = np.asarray(np.load(str(root_dir / str(spec.replay_rel)))["ctrl"], dtype=np.float32)
        c_win = raw_ctrl[350 : 350 + steps]
        ctrl_seq = np.repeat(c_win[:, None, :], nworld, axis=1)
        logical_ids = np.arange(nworld, dtype=np.int32)

    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL if det_mode == "ALL" else mjw.DeterminismType.NONE
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=spec.nconmax, njmax=spec.njmax)

    t350_pre_sha: str | None = None
    t350_post_sha: str | None = None
    if from_t350_path is not None:
        ckpt_npz = np.load(str(from_t350_path))
        ckpt_state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
            k: np.asarray(ckpt_npz[k]) for k in ckpt_npz.files
        }
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
        mjw.forward(m, d)
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
        wp.synchronize()
        init_state = capture_continuation_state(d)
        t350_pre_sha = sha256_state_dict(init_state)
    else:
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
        wp.synchronize()
        init_state = capture_continuation_state(d)

    perm_tag = "perm" if perm is not None else "id"
    stem = f"{scene}_{window_label}_{det_mode}_{variant}_n{nworld}_{perm_tag}_r{rep}"
    if (out_dir / f"{stem}_record.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing rollout record: {out_dir / f'{stem}_record.json'}")
    inputs_npz_path = out_dir / f"{stem}_inputs.npz"
    ctrl_npy_path = out_dir / f"{stem}_ctrl.npy"
    np.savez(
        inputs_npz_path,
        logical_env_ids=logical_ids,
        qpos=init_state["qpos"],
        qvel=init_state["qvel"],
        qacc=init_state["qacc"],
        qfrc_smooth=init_state["qfrc_smooth"],
        qfrc_constraint=init_state["qfrc_constraint"],
        qacc_warmstart=init_state["qacc_warmstart"],
        ctrl=init_state["ctrl"],
        time=init_state["time"],
        qfrc_applied=init_state["qfrc_applied"],
        xfrc_applied=init_state["xfrc_applied"],
        sensordata=init_state["sensordata"],
    )
    np.save(ctrl_npy_path, ctrl_seq)

    group_a, group_b, mug_bid = resolve_named_contact_groups(mjm, scene)

    pure_obs: PureWheelDetObserver | None = None
    sess: OverlaySession | None = None
    spy: OverlayDispatchSpy | None = None
    d_step_err: WarpArrayProto | None = None
    d_step_cur: WarpArrayProto | None = None
    d_mj_hist: WarpArrayProto | None = None
    d_wp_hist: WarpArrayProto | None = None

    t_cap_0 = time.perf_counter()
    if use_overlay:
        assert so_path is not None
        d_step_err = wp.zeros((1,), dtype=wp.int32)
        d_step_cur = wp.zeros((1,), dtype=wp.int32)
        d_mj_hist = wp.zeros((steps,), dtype=wp.int32)
        d_wp_hist = wp.zeros((steps,), dtype=wp.int32)
        obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur)
        sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
        sess.install()
        spy = OverlayDispatchSpy(variant=variant, sess=sess)
        spy.install()
    else:
        pure_obs = PureWheelDetObserver()
        pure_obs.install()

    try:
        restore_continuation_state(d, init_state)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, init_state)
        if pure_obs is not None:
            pure_obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
            if sess is not None and d_mj_hist is not None and d_wp_hist is not None and d_step_cur is not None:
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
        t_cap_s = time.perf_counter() - t_cap_0

        restore_continuation_state(d, init_state)
        wp.synchronize()
        if from_t350_path is not None:
            t350_post_sha = sha256_state_dict(capture_continuation_state(d))
            if t350_post_sha != t350_pre_sha:
                raise RuntimeError(f"t350 restore mismatch: pre={t350_pre_sha} post={t350_post_sha}")

        if d_step_err is not None and d_step_cur is not None and d_mj_hist is not None and d_wp_hist is not None:
            d_step_err.zero_()
            d_step_cur.zero_()
            d_mj_hist.zero_()
            d_wp_hist.zero_()

        trace_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        tot_contacts_steps: list[np.ndarray[tuple[int, ...], np.dtype[np.int64]]] = []
        pair_contacts_steps: list[np.ndarray[tuple[int, ...], np.dtype[np.int64]]] = []
        pair_hashes_steps: list[np.ndarray[tuple[int, ...], np.dtype[np.uint64]]] = []
        contact_offsets: list[int] = [0]
        contact_wid_chunks: list[np.ndarray[tuple[int, ...], np.dtype[np.int32]]] = []
        contact_geom_chunks: list[np.ndarray[tuple[int, ...], np.dtype[np.int32]]] = []
        mj_per_step_host = np.zeros((steps,), dtype=np.int32)
        wp_per_step_host = np.zeros((steps,), dtype=np.int32)

        for f, arr in snapshot_tracked_fields(d).items():
            trace_lists[f].append(arr)

        t_rep_0 = time.perf_counter()
        for s_idx in range(steps):
            d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            d.overflow.zero_()
            if pure_obs is not None:
                pure_obs.reset_step_error()
            wp.capture_launch(graph)
            wp.synchronize()

            for f, arr in snapshot_tracked_fields(d).items():
                trace_lists[f].append(arr)

            nacon = int(d.nacon.numpy()[0])
            c_wid = np.asarray(d.contact.worldid.numpy(), dtype=np.int32)
            c_geom = np.asarray(d.contact.geom.numpy(), dtype=np.int32)
            tc, pc, pairs_w = count_named_pair_contacts(
                c_wid, c_geom, nacon, nworld, group_a, group_b, ngeom=int(mjm.ngeom)
            )
            tot_contacts_steps.append(tc)
            pair_contacts_steps.append(pc)
            pair_hashes_steps.append(np.array([hash_contact_pair_multiset(p) for p in pairs_w], dtype=np.uint64))
            contact_wid_chunks.append(c_wid[:nacon].copy())
            contact_geom_chunks.append(c_geom[:nacon].copy())
            contact_offsets.append(contact_offsets[-1] + nacon)

            mj_per_step_host[s_idx] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            if pure_obs is not None:
                wp_per_step_host[s_idx] = pure_obs.read_warp_error_union()
        t_rep_s = time.perf_counter() - t_rep_0

        if use_overlay and d_mj_hist is not None and d_wp_hist is not None and d_step_cur is not None:
            mj_per_step = np.asarray(d_mj_hist.numpy(), dtype=np.int32).copy()
            wp_per_step = np.asarray(d_wp_hist.numpy(), dtype=np.int32).copy()
            step_cur = int(d_step_cur.numpy()[0])
            dispatch_targets = tuple(spy.targets) if spy is not None else ()
            pw_ov_cnt: int | None = None
            pw_excl_cnt: int | None = None
        else:
            mj_per_step = mj_per_step_host
            wp_per_step = wp_per_step_host
            step_cur = steps
            dispatch_targets = tuple(pure_obs.dispatch_records) if pure_obs is not None else ()
            pw_ov_cnt = len(pure_obs.overflow_bufs) if pure_obs is not None else None
            pw_excl_cnt = pure_obs.excluded_counter_buf_count if pure_obs is not None else None
    finally:
        if spy is not None:
            spy.uninstall()
        if sess is not None:
            sess.uninstall()
        if pure_obs is not None:
            pure_obs.uninstall()

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_res = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)

    trace_np = {f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    tot_c_tw = np.stack(tot_contacts_steps, axis=0)
    pair_c_tw = np.stack(pair_contacts_steps, axis=0)
    pair_h_tw = np.stack(pair_hashes_steps, axis=0)
    c_wid_flat = np.concatenate(contact_wid_chunks, axis=0) if contact_wid_chunks else np.zeros((0,), dtype=np.int32)
    c_geom_flat = np.concatenate(contact_geom_chunks, axis=0) if contact_geom_chunks else np.zeros((0, 2), dtype=np.int32)

    geom_xpos_arr, geom_xmat_arr, body_z_arr, body_xpos_z_arr = replay_isolated_cpu_kinematics(mjm, trace_np["qpos"])
    geom_names = tuple(mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}" for g in range(int(mjm.ngeom)))
    floor_w = compute_moving_coll_floor_witness(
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
        geom_xpos=geom_xpos_arr,
        geom_xmat=geom_xmat_arr,
        body_com_z=body_z_arr,
        logical_env_ids=logical_ids,
    )

    mj_ov_union = int(np.bitwise_or.reduce(mj_per_step)) if mj_per_step.size > 0 else 0
    wp_err_union = int(np.bitwise_or.reduce(wp_per_step)) if wp_per_step.size > 0 else 0
    all_fin = all(bool(np.all(np.isfinite(trace_np[f]))) for f in TRACKED_SEVEN_FIELDS)
    harness_ok = all_fin and (mj_ov_union == 0) and (wp_err_union == 0) and (step_cur == steps) and vram_res.guard_passed

    tactile_w = None
    sharpa_w = None
    g1_w = None
    mug_bottom_tw: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = np.zeros((steps + 1, nworld), dtype=np.float64)
    if scene == "sharpa_wave":
        tactile_w = evaluate_tactile_witness(
            sensor_adr=np.asarray(mjm.sensor_adr, dtype=np.int32),
            sensor_dim=np.asarray(mjm.sensor_dim, dtype=np.int32),
            sensor_cutoff=np.asarray(mjm.sensor_cutoff, dtype=np.float64),
            sensordata=trace_np["sensordata"],
        )
        mug_bottom_tw = compute_body_bottom_z_series(mjm, geom_xpos_arr, geom_xmat_arr, mug_bid)
        mug_xpos_z_tw = body_xpos_z_arr[:, :, mug_bid]
        wk = "timing_t350_400" if from_t350_path is not None else "canonical_s600"
        sharpa_w = evaluate_sharpa_witness(
            window_kind=wk,
            logical_env_ids=logical_ids,
            total_contacts_tw=tot_c_tw,
            hand_mug_contacts_tw=pair_c_tw,
            mug_bottom_z_tw=mug_bottom_tw,
            mug_xpos_z_tw=mug_xpos_z_tw,
            tactile=tactile_w,
            floor_ok=floor_w.all_envs_passed,
            mj_overflow_union=mj_ov_union,
        )
        phys_ok = floor_w.all_envs_passed and tactile_w.passed and sharpa_w.passed
    else:
        g1_w = evaluate_g1_witness(
            total_contacts_tw=tot_c_tw,
            foot_floor_contacts_tw=pair_c_tw,
            floor_ok=floor_w.all_envs_passed,
            mj_overflow_union=mj_ov_union,
        )
        phys_ok = floor_w.all_envs_passed and g1_w.passed

    trace_npz_path = out_dir / f"{stem}_trace.npz"
    np.savez(
        trace_npz_path,
        logical_env_ids=logical_ids,
        qpos=trace_np["qpos"],
        qvel=trace_np["qvel"],
        qacc=trace_np["qacc"],
        qfrc_smooth=trace_np["qfrc_smooth"],
        qfrc_constraint=trace_np["qfrc_constraint"],
        qacc_warmstart=trace_np["qacc_warmstart"],
        sensordata=trace_np["sensordata"],
        mj_overflow_per_step=mj_per_step,
        warp_error_per_step=wp_per_step,
        total_contacts_tw=tot_c_tw,
        named_pair_contacts_tw=pair_c_tw,
        contact_pair_hashes_tw=pair_h_tw,
        contact_offsets=np.asarray(contact_offsets, dtype=np.int64),
        contact_worldid_flat=c_wid_flat,
        contact_geom_flat=c_geom_flat,
        body_com_z_kin=body_z_arr.astype(np.float64),
        mug_bottom_z_kin=mug_bottom_tw,
    )

    rec = RolloutRecord(
        host=host,
        pid=os.getpid(),
        arch_sm=arch_sm,
        gpu_name=post_vram.gpu_name,
        active_gpu_uuid=post_vram.gpu_uuid,
        driver_version=post_vram.driver_version,
        cuda_toolkit_version=cuda_tk,
        python_version=platform.python_version(),
        installed_packages=installed_pkgs,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        model_options_sha256=model_opts_sha,
        scene=scene,
        nconmax=spec.nconmax,
        njmax=spec.njmax,
        det_mode=det_mode,
        variant=variant,
        exec_mode="graph",
        nworld=nworld,
        steps=steps,
        window_label=window_label,
        canonical_input_origin=canonical_origin,
        amp=amp,
        perm=perm,
        logical_env_ids=tuple(int(x) for x in logical_ids.tolist()),
        rep=rep,
        xml_rel=spec.xml_rel,
        xml_sha256=sha256_file(xml_path),
        scene_closure_sha256=pins.scene_closure_sha256,
        scene_closure_verified_file_count=pins.scene_closure_file_count,
        inputs_npz_rel=inputs_npz_path.name,
        inputs_npz_sha256=sha256_file(inputs_npz_path),
        ctrl_npy_rel=ctrl_npy_path.name,
        ctrl_npy_sha256=sha256_file(ctrl_npy_path),
        t350_ckpt_sha256=t350_sha,
        t350_audit_sha256=t350_audit_sha,
        t350_pre_capture_sha256=t350_pre_sha,
        t350_post_restore_sha256=t350_post_sha,
        so_path_used=str(so_path) if use_overlay and so_path is not None else None,
        so_sha256=sha256_file(so_path) if use_overlay and so_path is not None else None,
        trace_npz_rel=trace_npz_path.name,
        trace_npz_sha256=sha256_file(trace_npz_path),
        kinematics_alignment_note="Floor/COM/mug witnesses evaluated via isolated CPU mj_kinematics/mj_comPos over ALL retained qpos[0..steps] including final integrated pose; contacts and sensordata[s+1] reflect pre-integration forward during step advance s->s+1.",
        pure_wheel_overflow_buf_count=pw_ov_cnt,
        pure_wheel_excluded_counter_buf_count=pw_excl_cnt,
        dispatch_targets=dispatch_targets,
        all_fields_finite=all_fin,
        mj_overflow_union=mj_ov_union,
        mj_overflow_nonzero_steps=int(np.sum(mj_per_step != 0)),
        warp_error_union=wp_err_union,
        warp_error_nonzero_steps=int(np.sum(wp_per_step != 0)),
        step_witness_cursor=step_cur,
        floor_witness=floor_w,
        tactile_witness=tactile_w,
        sharpa_witness=sharpa_w,
        g1_witness=g1_w,
        vram_guard=vram_res,
        harness_health_ok=harness_ok,
        physical_witness_passed=phys_ok,
        compile_capture_s=round(t_cap_s, 4),
        replay_s=round(t_rep_s, 4),
        total_elapsed_s=round(time.perf_counter() - t_total_0, 4),
    )
    json_path = out_dir / f"{stem}_record.json"
    json_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return rec


def build_runner_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3A runner")
    p.add_argument(
        "--mode",
        required=True,
        choices=["rollout", "observe-track31", "make-t350", "test-composite", "test-wheel-observer"],
    )
    p.add_argument("--root-dir", type=pathlib.Path, default=pathlib.Path("/home/corvis/scratch/navprobe-stage3"))
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    p.add_argument("--scene", choices=["sharpa_wave", "unitree_g1_with_hands"], default="sharpa_wave")
    p.add_argument("--det-mode", choices=["ALL", "NONE"], default="ALL")
    p.add_argument("--variant", choices=["W", "U", "E", "P", "R", "PR"], default="W")
    p.add_argument("--nworld", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--amp", type=float, default=None)
    p.add_argument("--perm-n9", action="store_true")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--so-path", type=pathlib.Path, default=None)
    p.add_argument("--from-t350", type=pathlib.Path, default=None)
    return p


def main() -> None:
    args = build_runner_arg_parser().parse_args()

    if args.mode == "make-t350":
        rec = run_make_and_audit_t350(args.root_dir, args.out_dir)
        print(rec.model_dump_json(indent=2))
        if not rec.passed:
            raise SystemExit(2)
        return

    if args.mode == "test-composite":
        assert args.so_path is not None
        crec = run_composite_synthetic_suite(args.root_dir, args.so_path, args.out_dir)
        (args.out_dir / f"composite_6comp_{platform.node()}.json").write_text(
            crec.model_dump_json(indent=2), encoding="utf-8"
        )
        print(crec.model_dump_json(indent=2))
        if not crec.passed:
            raise SystemExit(2)
        return

    if args.mode == "test-wheel-observer":
        wrec = run_pure_wheel_overflow_fault_test(args.root_dir)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"wheel_observer_fault_{platform.node()}.json").write_text(
            wrec.model_dump_json(indent=2), encoding="utf-8"
        )
        print(wrec.model_dump_json(indent=2))
        if not wrec.passed:
            raise SystemExit(2)
        return

    if args.mode == "observe-track31":
        assert args.so_path is not None
        res = run_track31_observer_cell(
            args.root_dir, args.scene, args.nworld, args.steps, args.amp, args.so_path, args.out_dir
        )
        print(
            json.dumps(
                {
                    "three_mode_parity_ok": res["three_mode_parity_ok"],
                    "mj_overflow_union": res["mj_overflow_union"],
                    "warp_error_union_measured_obs_and_eager": res["warp_error_union_measured_obs_and_eager"],
                    "ring_valid": res["ring_valid"],
                    "eager_bounds_valid": res["eager_bounds_valid"],
                    "graph_observer_truncated": res["graph_observer_truncated"],
                    "observer_health_ok": res["observer_health_ok"],
                },
                indent=2,
            )
        )
        if not bool(res["observer_health_ok"]):
            raise SystemExit(2)
        return

    perm = WORLD_PERM_N9 if args.perm_n9 else None
    rrec = run_rollout(
        root_dir=args.root_dir,
        scene=args.scene,
        det_mode=args.det_mode,
        variant=args.variant,
        nworld=args.nworld,
        steps=args.steps,
        amp=args.amp,
        perm=perm,
        rep=args.rep,
        so_path=args.so_path,
        from_t350_path=args.from_t350,
        out_dir=args.out_dir,
    )
    print(json.dumps({
        "scene": rrec.scene, "det_mode": rrec.det_mode, "variant": rrec.variant, "nworld": rrec.nworld,
        "steps": rrec.steps, "harness_health_ok": rrec.harness_health_ok,
        "physical_witness_passed": rrec.physical_witness_passed, "mj_overflow_union": rrec.mj_overflow_union,
        "warp_error_union": rrec.warp_error_union, "pool_hw_mib": rrec.vram_guard.wp_pool_highwater_mib,
        "post_free_mib": rrec.vram_guard.post.free_mib, "replay_s": rrec.replay_s,
    }, indent=2))
    if not rrec.harness_health_ok:
        raise SystemExit(2)
    if rrec.det_mode == "ALL" and not rrec.physical_witness_passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
