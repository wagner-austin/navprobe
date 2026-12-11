"""Stage 3A Phase B single-trial subprocess runner (v7_1): clean timing boundary, retained per-step masks, artifact-bound gates."""

from __future__ import annotations

import argparse
import os
import pathlib
import platform
import sys
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from warp._src import context as wp_ctx

from stage2_pkg.cupti_profiler import LiveCuptiSession
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import (
    OverlaySession,
    inspect_retained_graph_buffers,
    summarize_observe_history,
)
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
from stage2_pkg.schema import CuptiProfileReport, ObserveReport
from stage3_pkg.gate_validators import verify_t350_audit_record
from stage3_pkg.observer_validate import validate_ring_records
from stage3_pkg.phase_b_schema import (
    EXPECTED_TIMING_AMP,
    EXPECTED_TIMING_WINDOW,
    EXPECTED_WARP_ERROR_STATUS,
    PHASE_B_TIMING_SIZES,
    PHASE_B_TIMING_STEPS,
    PhaseBTrackId,
    PhaseBTrialRecord,
    TimingVariantId,
    parse_timing_variant,
)
from stage3_pkg.phase_b_validate import (
    load_and_verify_preflight_anchor,
    verify_phase_b_gate_manifest,
)
from stage3_pkg.provenance import (
    compute_model_options_sha256,
    evaluate_vram_guard,
    get_and_validate_installed_packages,
    query_vram_telemetry_strict,
    sha256_file,
    validate_cuda_toolkit_version,
    verify_approved_package_and_closure,
)
from stage3_pkg.scenes import (
    PureWheelDetObserver,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import SceneId, T350ContinuationAuditRecord
from stage3_pkg.wheel_helper_kernel import record_wheel_step_witness_wp_kernel

OBSERVE_MAX_ENTRIES: int = 500_000


def _refuse_existing_outputs(out_file: pathlib.Path, track: PhaseBTrackId) -> None:
    targets = [out_file, out_file.with_suffix(".witness.npz")]
    if track == "cupti":
        targets.append(out_file.with_suffix(".cupti_raw.jsonl.gz"))
    elif track == "observe":
        targets.append(out_file.with_suffix(".observe_raw.npz"))
    for p in targets:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing Phase B artifact: {p}")


def run_phase_b_trial(
    root_dir: pathlib.Path,
    out_file: pathlib.Path,
    track: PhaseBTrackId,
    scene: SceneId,
    timing_variant: TimingVariantId,
    nworld: int,
    steps: int,
    amp: float | None,
    from_t350_path: pathlib.Path | None,
    so_path: pathlib.Path | None,
    gate_manifest_path: pathlib.Path,
    preflight_record_path: pathlib.Path | None,
    block_id: int,
    order_in_block: int,
    schedule_seed: int,
    rep: int,
) -> PhaseBTrialRecord:
    _refuse_existing_outputs(out_file, track)
    host = platform.node()
    det_mode, variant = parse_timing_variant(timing_variant)
    use_overlay = variant != "W"
    if steps != PHASE_B_TIMING_STEPS:
        raise ValueError(f"Phase B timing/cupti/observe requires steps={PHASE_B_TIMING_STEPS}, got {steps}")
    if nworld not in PHASE_B_TIMING_SIZES[scene]:
        raise ValueError(f"Unsupported nworld={nworld} for {scene}; allowed={PHASE_B_TIMING_SIZES[scene]}")
    if amp != EXPECTED_TIMING_AMP[scene]:
        raise ValueError(f"Unexpected amp={amp} for {scene}; expected={EXPECTED_TIMING_AMP[scene]}")
    if scene == "sharpa_wave" and from_t350_path is None:
        raise ValueError("sharpa_wave Phase B trials require --from-t350")
    if scene == "unitree_g1_with_hands" and from_t350_path is not None:
        raise ValueError("unitree_g1_with_hands Phase B trials forbid --from-t350")
    if use_overlay and so_path is None:
        raise ValueError(f"Timing variant {timing_variant} requires --so-path")
    if not use_overlay and so_path is not None:
        raise ValueError(f"Timing variant {timing_variant} forbids --so-path")
    if track in ("cupti", "observe") and not use_overlay:
        raise ValueError(f"Track {track} requires overlay variant (ALL_U or ALL_PR), got {timing_variant}")
    if timing_variant != "NONE_W" and preflight_record_path is None:
        raise ValueError(f"Timing variant {timing_variant} requires --preflight-record")
    if timing_variant == "NONE_W" and preflight_record_path is not None:
        raise ValueError("Timing variant NONE_W forbids --preflight-record")

    pins = verify_approved_package_and_closure(root_dir, host, so_path if use_overlay else None, scene=scene)
    installed_pkgs = get_and_validate_installed_packages()
    if track == "cupti" and installed_pkgs.get("cupti-python", "not-installed") == "not-installed":
        raise RuntimeError("Track cupti requires installed cupti-python")

    mjm, xml_path, spec = load_scene_mjmodel(root_dir, scene)
    model_opts_sha = compute_model_options_sha256(mjm)
    xml_sha = sha256_file(xml_path)

    # Mandatory prerequisite artifact-bound gate verification BEFORE GPU initialization (including NONE_W!)
    preflight_rec_sha: str | None = None
    expected_final_sha: str | None = None
    if preflight_record_path is not None:
        gate_sha, preflight_rec_sha, expected_final_sha = load_and_verify_preflight_anchor(
            preflight_record_path=preflight_record_path,
            gate_manifest_path=gate_manifest_path,
            expected_host=host,
            expected_scene=scene,
            expected_nworld=nworld,
            expected_steps=steps,
            expected_det_mode=det_mode,
            expected_variant=variant,
            expected_model_opts_sha=model_opts_sha,
            pins=pins,
            root_dir=root_dir,
        )
    else:
        gate_sha, _gate_shas = verify_phase_b_gate_manifest(gate_manifest_path, nworld, pins)

    load_bef_raw = os.getloadavg()
    load_bef = (float(load_bef_raw[0]), float(load_bef_raw[1]), float(load_bef_raw[2]))

    wp.init()
    dev = wp.get_device("cuda:0")
    active_uuid = str(dev.uuid)
    arch_sm = f"sm_{int(dev.arch)}"
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))

    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_check = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_check.telemetry_ok or not pre_check.guard_passed:
        raise RuntimeError(f"Pre-flight VRAM guard failed closed on {host}: {pre_check.guard_reason}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    start_ctrl_idx = 350 if from_t350_path is not None else 0
    window_label = EXPECTED_TIMING_WINDOW[scene]
    qpos0, qvel0, ctrl_seq, _logical_ids = build_frozen_inputs(
        root_dir, mjm, scene, nworld, steps, amp, perm=None, start_ctrl_idx=start_ctrl_idx
    )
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
            raise RuntimeError(f"Checkpoint producer audit failed verification: {audit_errs}")
        raw_ctrl = np.asarray(np.load(str(root_dir / str(spec.replay_rel)))["ctrl"], dtype=np.float32)
        c_win = raw_ctrl[350 : 350 + steps]
        ctrl_seq = np.repeat(c_win[:, None, :], nworld, axis=1)

    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL if det_mode == "ALL" else mjw.DeterminismType.NONE
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=spec.nconmax, njmax=spec.njmax)

    if from_t350_path is not None:
        ckpt_npz = np.load(str(from_t350_path))
        ckpt_state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
            k: np.asarray(ckpt_npz[k]) for k in ckpt_npz.files
        }
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
        mjw.forward(m, d)
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
        wp.synchronize()
    else:
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
        wp.synchronize()

    init_state = capture_continuation_state(d)
    t0_pre_sha = sha256_state_dict(init_state)
    d_ctrl_steps: list[WarpArrayProto] = [
        wp.array(np.ascontiguousarray(ctrl_seq[s], dtype=np.float32), dtype=wp.float32) for s in range(steps)
    ]

    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    pure_obs: PureWheelDetObserver | None = None
    sess: OverlaySession | None = None
    obs: GraphObserverState | None = None
    cupti_sess: LiveCuptiSession | None = None

    if use_overlay:
        assert so_path is not None
        is_obs = track == "observe"
        obs = GraphObserverState(
            max_entries=OBSERVE_MAX_ENTRIES if is_obs else 16,
            d_step_error=d_step_err,
            d_step_cursor=d_step_cur,
            d_hist_site=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_hist_step=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_hist_e=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_hist_cap=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_hist_ov=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_hist_sel_b=wp.zeros((OBSERVE_MAX_ENTRIES,), dtype=wp.int32) if is_obs else None,
            d_cursor=wp.zeros((1,), dtype=wp.int32) if is_obs else None,
        )
        sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
        sess.install()
    elif det_mode == "ALL":
        pure_obs = PureWheelDetObserver()
        pure_obs.install()

    try:
        # Eager warmup (compiles mjw.step + pure-Warp witness kernel before capture)
        restore_continuation_state(d, init_state)
        mjw.step(m, d)
        if not use_overlay:
            wp_err_src = pure_obs.step_error_buf if pure_obs is not None else d_step_err
            wp.launch(
                record_wheel_step_witness_wp_kernel,
                dim=1,
                inputs=[d.overflow, nworld, wp_err_src, d_mj_hist, d_wp_hist, d_step_cur, steps],
                device="cuda:0",
            )
        wp.synchronize()
        restore_continuation_state(d, init_state)
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()

        if track == "cupti":
            cupti_sess = LiveCuptiSession()
            cupti_sess.start()

        if pure_obs is not None:
            pure_obs.reset_capture_tracking()

        t_cap0 = time.perf_counter()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
            if sess is not None:
                sess.record_step_witness(
                    stream_ptr=int(wp.get_stream("cuda:0").cuda_stream),
                    d_mj_overflow_ptr=int(d.overflow.ptr),
                    nworld=nworld,
                    d_mj_hist_ptr=int(d_mj_hist.ptr),
                    d_wp_hist_ptr=int(d_wp_hist.ptr),
                    d_step_cursor_ptr=int(d_step_cur.ptr),
                    max_steps=steps,
                )
            else:
                wp_err_src = pure_obs.step_error_buf if pure_obs is not None else d_step_err
                wp.launch(
                    record_wheel_step_witness_wp_kernel,
                    dim=1,
                    inputs=[d.overflow, nworld, wp_err_src, d_mj_hist, d_wp_hist, d_step_cur, steps],
                    device="cuda:0",
                )
        graph = cap.graph
        wp.synchronize()
        capture_ms = (time.perf_counter() - t_cap0) * 1e3

        # Unmeasured 1-step graph warmup launch
        restore_continuation_state(d, init_state)
        d.overflow.zero_()
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        if obs is not None and obs.d_cursor is not None:
            obs.d_cursor.zero_()
        if pure_obs is not None:
            pure_obs.reset_step_error()
        wp.synchronize()

        t_w0 = time.perf_counter()
        wp.copy(d.ctrl, d_ctrl_steps[0])
        wp.capture_launch(graph)
        wp.synchronize()
        first_launch_ms = (time.perf_counter() - t_w0) * 1e3

        # Full state + witness reset, followed by explicit synchronize BEFORE starting measurement clock
        restore_continuation_state(d, init_state)
        wp.synchronize()
        t0_post_sha = sha256_state_dict(capture_continuation_state(d))
        d.overflow.zero_()
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        if obs is not None and obs.d_cursor is not None:
            obs.d_cursor.zero_()
        if pure_obs is not None:
            pure_obs.reset_step_error()
        wp.synchronize()

        if cupti_sess is not None:
            cupti_sess.finish_warmup_and_reset()
            wp.synchronize()

        t_wall_0 = time.perf_counter()
        for s_idx in range(steps):
            wp.copy(d.ctrl, d_ctrl_steps[s_idx])
            wp.capture_launch(graph)
        wp.synchronize()
        wall_ms = (time.perf_counter() - t_wall_0) * 1e3

        cupti_rep: CuptiProfileReport | None = None
        if cupti_sess is not None:
            raw_gz = out_file.with_suffix(".cupti_raw.jsonl.gz")
            cupti_rep = cupti_sess.finish_measured_and_stop(wall_ms=wall_ms, steps=steps, raw_out_path=raw_gz)

        mj_per_step = np.ascontiguousarray(d_mj_hist.numpy(), dtype=np.int32)
        wp_per_step = np.ascontiguousarray(d_wp_hist.numpy(), dtype=np.int32)
        step_cur = int(d_step_cur.numpy()[0])

        obs_rep: ObserveReport | None = None
        ring_errs: list[str] = []
        if (
            track == "observe"
            and obs is not None
            and obs.d_cursor is not None
            and obs.d_hist_site is not None
            and obs.d_hist_step is not None
            and obs.d_hist_e is not None
            and obs.d_hist_cap is not None
            and obs.d_hist_ov is not None
            and obs.d_hist_sel_b is not None
        ):
            cur_tot = int(obs.d_cursor.numpy()[0])
            h_site = np.asarray(obs.d_hist_site.numpy(), dtype=np.int32)
            h_step = np.asarray(obs.d_hist_step.numpy(), dtype=np.int32)
            h_e = np.asarray(obs.d_hist_e.numpy(), dtype=np.int32)
            h_cap = np.asarray(obs.d_hist_cap.numpy(), dtype=np.int32)
            h_ov = np.asarray(obs.d_hist_ov.numpy(), dtype=np.int32)
            h_sel = np.asarray(obs.d_hist_sel_b.numpy(), dtype=np.int32)
            obs_npz = out_file.with_suffix(".observe_raw.npz")
            obs_rep = summarize_observe_history(
                sites_meta=obs.sites_meta,
                cursor_total=cur_tot,
                max_entries=obs.max_entries,
                hist_site=h_site,
                hist_step=h_step,
                hist_e=h_e,
                hist_cap=h_cap,
                hist_ov=h_ov,
                hist_sel_b=h_sel,
                raw_npz_path=obs_npz,
            )
            valid_n = max(0, min(cur_tot, obs.max_entries))
            _ring_ok, r_errs = validate_ring_records(
                obs_count=cur_tot,
                max_entries=obs.max_entries,
                obs_step_cursor=step_cur,
                steps=steps,
                sites_capacities=[m_s.capacity for m_s in obs.sites_meta],
                h_site=h_site[:valid_n],
                h_step=h_step[:valid_n],
                h_e=h_e[:valid_n],
                h_cap=h_cap[:valid_n],
                h_ov=h_ov[:valid_n],
                h_sel_b=h_sel[:valid_n],
                expect_unbucketed_u=(variant == "U"),
            )
            ring_errs.extend(r_errs)

        final_state_f32 = snapshot_tracked_fields(d)
        final_state_gen: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
            k: v for k, v in final_state_f32.items()
        }
        all_finite = all(bool(np.all(np.isfinite(arr))) for arr in final_state_f32.values())
        final_sha = sha256_state_dict(final_state_gen)
        matches_preflight: bool | None = (final_sha == expected_final_sha) if expected_final_sha is not None else None

        mj_ov_union = int(np.bitwise_or.reduce(mj_per_step)) if mj_per_step.size > 0 else 0
        mj_ov_nz = int(np.sum(mj_per_step != 0))
        wp_err_union = int(np.bitwise_or.reduce(wp_per_step)) if wp_per_step.size > 0 else 0
        wp_err_nz = int(np.sum(wp_per_step != 0))
        wp_status = EXPECTED_WARP_ERROR_STATUS[timing_variant]
        n_bufs, dedup_bytes, _ptrs = inspect_retained_graph_buffers(graph)
    finally:
        if sess is not None:
            sess.uninstall()
        if pure_obs is not None:
            pure_obs.uninstall()

    witness_npz_path = out_file.with_suffix(".witness.npz")
    np.savez_compressed(
        witness_npz_path,
        mj_overflow_per_step=mj_per_step,
        warp_error_per_step=wp_per_step,
        step_witness_cursor=np.array([step_cur], dtype=np.int32),
        qpos=final_state_f32["qpos"],
        qvel=final_state_f32["qvel"],
        qacc=final_state_f32["qacc"],
        qfrc_smooth=final_state_f32["qfrc_smooth"],
        qfrc_constraint=final_state_f32["qfrc_constraint"],
        qacc_warmstart=final_state_f32["qacc_warmstart"],
        sensordata=final_state_f32["sensordata"],
    )
    witness_sha = sha256_file(witness_npz_path)

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_res = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)
    load_aft_raw = os.getloadavg()
    load_aft = (float(load_aft_raw[0]), float(load_aft_raw[1]), float(load_aft_raw[2]))

    errs: list[str] = []
    if not vram_res.telemetry_ok or not vram_res.guard_passed:
        errs.append(f"vram_guard_failed:{vram_res.guard_reason}")
    if t0_pre_sha != t0_post_sha:
        errs.append(f"t0_restore_mismatch:{t0_pre_sha[:12]}!={t0_post_sha[:12]}")
    if not all_finite:
        errs.append("nonfinite_final_state")
    if mj_ov_union != 0 or mj_ov_nz != 0:
        errs.append(f"mj_overflow_union={mj_ov_union}:nz={mj_ov_nz}")
    if wp_err_union != 0 or wp_err_nz != 0:
        errs.append(f"warp_error_union={wp_err_union}:nz={wp_err_nz}")
    if step_cur != steps:
        errs.append(f"step_witness_cursor={step_cur}!={steps}")
    if timing_variant != "NONE_W" and matches_preflight is not True:
        errs.append(f"final_state_sha_mismatch:{final_sha[:12]}!={str(expected_final_sha)[:12]}")
    if cupti_rep is not None and not cupti_rep.health_ok:
        errs.extend(f"cupti:{e}" for e in cupti_rep.health_errors)
    if obs_rep is not None and not obs_rep.health_ok:
        errs.extend(f"observe:{e}" for e in obs_rep.health_errors)
    if ring_errs:
        errs.extend(f"observe_ring:{e}" for e in ring_errs)

    rec = PhaseBTrialRecord(
        track=track,
        host=host,
        pid=os.getpid(),
        arch_sm=arch_sm,
        gpu_name=post_vram.gpu_name,
        active_gpu_uuid=active_uuid,
        driver_version=post_vram.driver_version,
        cuda_toolkit_version=cuda_tk,
        python_version=platform.python_version(),
        installed_packages=installed_pkgs,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        scene_closure_sha256=pins.scene_closure_sha256,
        scene_closure_verified_file_count=pins.scene_closure_file_count,
        xml_sha256=xml_sha,
        model_options_sha256=model_opts_sha,
        scene=scene,
        window_label=window_label,
        nconmax=spec.nconmax,
        njmax=spec.njmax,
        nworld=nworld,
        steps=steps,
        amp=amp,
        timing_variant=timing_variant,
        det_mode=det_mode,
        variant=variant,
        block_id=block_id,
        order_in_block=order_in_block,
        schedule_seed=schedule_seed,
        rep=rep,
        so_path_used=str(so_path) if so_path is not None else None,
        so_sha256=sha256_file(so_path) if so_path is not None else None,
        t350_ckpt_sha256=t350_sha,
        t350_audit_sha256=t350_audit_sha,
        gate_manifest_sha256=gate_sha,
        preflight_record_sha256=preflight_rec_sha,
        expected_final_seven_field_sha256=expected_final_sha,
        final_seven_field_sha256=final_sha,
        matches_preflight_final_sha256=matches_preflight,
        witness_npz_rel=witness_npz_path.name,
        witness_npz_sha256=witness_sha,
        t0_pre_capture_sha256=t0_pre_sha,
        t0_post_restore_sha256=t0_post_sha,
        capture_ms=round(capture_ms, 4),
        first_launch_ms=round(first_launch_ms, 4),
        wall_ms=round(wall_ms, 4),
        ms_per_step=round(wall_ms / float(steps), 6),
        retained_graph_buf_count=n_bufs,
        retained_graph_bytes=dedup_bytes,
        all_fields_finite=all_finite,
        mj_overflow_union=mj_ov_union,
        mj_overflow_nonzero_steps=mj_ov_nz,
        warp_error_union=wp_err_union,
        warp_error_nonzero_steps=wp_err_nz,
        warp_error_status=wp_status,
        step_witness_cursor=step_cur,
        vram_guard=vram_res,
        loadavg_before=load_bef,
        loadavg_after=load_aft,
        cupti_report=cupti_rep,
        observe_report=obs_rep,
        health_ok=(len(errs) == 0),
        health_errors=tuple(errs),
    )
    out_file.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"[PHASE_B {track}] {host} {scene} n={nworld} {timing_variant} b={block_id} pos={order_in_block} r={rep} "
        f"ms/step={rec.ms_per_step:.4f} pool={vram_res.wp_pool_highwater_mib:.1f}MiB match={matches_preflight} ok={rec.health_ok}",
        flush=True,
    )
    return rec


def build_timing_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 3A Phase B single-trial subprocess runner (v7_1)")
    ap.add_argument("--root-dir", type=pathlib.Path, default=pathlib.Path("/home/corvis/scratch/navprobe-stage3"))
    ap.add_argument("--out-file", type=pathlib.Path, required=True)
    ap.add_argument("--track", choices=("timing", "cupti", "observe"), required=True)
    ap.add_argument("--scene", choices=("sharpa_wave", "unitree_g1_with_hands"), required=True)
    ap.add_argument("--timing-variant", choices=("NONE_W", "ALL_W", "ALL_U", "ALL_PR"), required=True)
    ap.add_argument("--nworld", type=int, required=True)
    ap.add_argument("--steps", type=int, default=PHASE_B_TIMING_STEPS)
    ap.add_argument("--amp", type=float, default=None)
    ap.add_argument("--from-t350", type=pathlib.Path, default=None)
    ap.add_argument("--so-path", type=pathlib.Path, default=None)
    ap.add_argument("--gate-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--preflight-record", type=pathlib.Path, default=None)
    ap.add_argument("--block-id", type=int, default=0)
    ap.add_argument("--order-in-block", type=int, default=0)
    ap.add_argument("--schedule-seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0)
    return ap


def main() -> int:
    args = build_timing_arg_parser().parse_args()
    rec = run_phase_b_trial(
        root_dir=args.root_dir,
        out_file=args.out_file,
        track=args.track,
        scene=args.scene,
        timing_variant=args.timing_variant,
        nworld=args.nworld,
        steps=args.steps,
        amp=args.amp,
        from_t350_path=args.from_t350,
        so_path=args.so_path,
        gate_manifest_path=args.gate_manifest,
        preflight_record_path=args.preflight_record,
        block_id=args.block_id,
        order_in_block=args.order_in_block,
        schedule_seed=args.schedule_seed,
        rep=args.rep,
    )
    return 0 if rec.health_ok else 2


if __name__ == "__main__":
    sys.exit(main())
