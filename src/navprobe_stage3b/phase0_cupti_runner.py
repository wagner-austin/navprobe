"""Live GPU CUPTI 5-step capability probe runner with per-step physics/error witnesses."""

from __future__ import annotations

import logging
import pathlib
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import numpy.typing as npt
import warp as wp

from navprobe_stage3b.build_overlay import sha256_file
from navprobe_stage3b.phase0_compare import (
    TRACKED_SEVEN_FIELDS,
    compare_native_trajectories,
)
from navprobe_stage3b.phase0_constants import CohortId, Hpc3GpuModel
from navprobe_stage3b.phase0_schema import CuptiProbeResult
from stage2_pkg.cupti_profiler import LiveCuptiSession
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
from stage3_pkg.scenes import (
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)

logger = logging.getLogger(__name__)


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
    cupti_state_rel = f"cupti_probe_{cohort}_{gpu_model}.final_state.npz"
    cupti_state_npz = out_dir / cupti_state_rel
    for p in (cupti_out_gz, cupti_state_npz):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing CUPTI artifact: {p}")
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
    mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur)
    ov = OverlaySession(variant="PR", so_path=so_path, observer=obs)
    ov.install()
    try:
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        mj_hist.zero_()
        wp_hist.zero_()
        d_step_cur.zero_()
        d_step_err.zero_()
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
            cur_stream = wp.get_stream("cuda:0")
            ov.record_step_witness(
                int(cur_stream.cuda_stream),
                int(d.overflow.ptr),
                1,
                int(mj_hist.ptr),
                int(wp_hist.ptr),
                int(d_step_cur.ptr),
                steps,
            )
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        mj_hist.zero_()
        wp_hist.zero_()
        d_step_cur.zero_()
        d_step_err.zero_()
        wp.synchronize()

        sess = LiveCuptiSession()
        try:
            sess.start()  # inside the try, so a partial start is undone by stop()
            wp.copy(d.ctrl, d_ctrl_steps[0])
            wp.capture_launch(cap.graph)
            wp.synchronize()
            sess.finish_warmup_and_reset()
            restore_continuation_state(d, t0_state)
            mj_hist.zero_()
            wp_hist.zero_()
            d_step_cur.zero_()
            d_step_err.zero_()
            wp.synchronize()
            t0_post_sha = sha256_state_dict(capture_continuation_state(d))
            t0_matched = t0_post_sha == t0_pre_sha
            if not t0_matched:
                return CuptiProbeResult(
                    attempted=True,
                    passed=False,
                    steps=steps,
                    measured_wall_ms=None,
                    t0_pre_capture_sha256=t0_pre_sha,
                    t0_post_restore_sha256=t0_post_sha,
                    t0_restore_matched=False,
                    step_cursor=0,
                    mj_overflow_union=0,
                    warp_error_union=0,
                    final_state_all_finite=False,
                    final_state_npz_rel="",
                    final_state_npz_sha256="",
                    cupti_vs_pr_step_parity_checked=False,
                    cupti_vs_pr_step_unequal_words=-1,
                    report=None,
                    error="CUPTI t0_restore_mismatch before measured replay",
                )
            t_start = time.perf_counter()
            for s in range(steps):
                wp.copy(d.ctrl, d_ctrl_steps[s])
                wp.capture_launch(cap.graph)
            wp.synchronize()
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            rep = sess.finish_measured_and_stop(wall_ms=elapsed_ms, steps=steps, raw_out_path=cupti_out_gz)
        finally:
            sess.stop()

        mj_h_arr = np.asarray(mj_hist.numpy(), dtype=np.int32).copy()
        wp_h_arr = np.asarray(wp_hist.numpy(), dtype=np.int32).copy()
        cur_val = int(np.asarray(d_step_cur.numpy(), dtype=np.int32)[0])
        mj_u = int(np.bitwise_or.reduce(mj_h_arr))
        wp_u = int(np.bitwise_or.reduce(wp_h_arr))
        final_snap = snapshot_tracked_fields(d)
        final_fin = all(bool(np.all(np.isfinite(arr))) for arr in final_snap.values())
        np.savez_compressed(
            str(cupti_state_npz),
            allow_pickle=False,
            **final_snap,
            mj_overflow_hist=mj_h_arr,
            warp_error_hist=wp_h_arr,
            step_cursor=np.array([cur_val], dtype=np.int32),
        )
        state_sha = sha256_file(cupti_state_npz)
        ref_trace_path = out_dir / "probe_trace_sharpa_wave_PR_graph.npz"
        parity_checked = False
        parity_unequal = -1
        parity_err = ""
        if ref_trace_path.is_file():
            with np.load(str(ref_trace_path)) as ref_npz:
                ref_slice: dict[str, npt.NDArray[np.generic]] = {
                    k: np.asarray(ref_npz[k][steps], dtype=np.float32) for k in TRACKED_SEVEN_FIELDS
                }
            cu_slice: dict[str, npt.NDArray[np.generic]] = {
                k: np.asarray(final_snap[k], dtype=np.float32) for k in TRACKED_SEVEN_FIELDS
            }
            p_res = compare_native_trajectories(ref_slice, cu_slice)
            parity_checked = True
            parity_unequal = p_res.unequal_float32_words
            if not p_res.passed:
                parity_err = f"cupti_vs_pr_step{steps}_parity_failed:{p_res.error}"
        else:
            parity_err = f"missing_reference_pr_trace:{ref_trace_path.name}"

        ok = (
            t0_matched
            and cur_val == steps
            and mj_u == 0
            and wp_u == 0
            and final_fin
            and parity_checked
            and parity_unequal == 0
            and rep.health_ok
            and len(rep.health_errors) == 0
            and rep.all_drop_queries_ok
            and len(rep.warmup_drop_queries) > 0
            and all(q.ok and q.dropped == 0 for q in rep.warmup_drop_queries)
            and len(rep.measured_drop_queries) > 0
            and all(q.ok and q.dropped == 0 for q in rep.measured_drop_queries)
            and rep.kernel_record_count > 0
            and rep.record_count >= rep.kernel_record_count
            and rep.warmup_dropped_total == 0
            and rep.measured_dropped_total == 0
            and rep.warmup_invalid_timestamp_count == 0
            and rep.invalid_timestamp_count == 0
            and len(rep.mapped_context_handles) > 0
        )
        errs_cu: list[str] = list(rep.health_errors)
        if cur_val != steps:
            errs_cu.append(f"cupti_step_cursor={cur_val}!=steps={steps}")
        if mj_u != 0 or wp_u != 0:
            errs_cu.append(f"cupti_nonzero_masks:mj={mj_u},wp={wp_u}")
        if not final_fin:
            errs_cu.append("cupti_final_state_nonfinite")
        if parity_err:
            errs_cu.append(parity_err)
        if not ok and not errs_cu:
            errs_cu.append("cupti_health_conjunction_failed")
        return CuptiProbeResult(
            attempted=True,
            passed=ok,
            steps=steps,
            measured_wall_ms=round(elapsed_ms, 4),
            t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha,
            t0_restore_matched=t0_matched,
            step_cursor=cur_val,
            mj_overflow_union=mj_u,
            warp_error_union=wp_u,
            final_state_all_finite=final_fin,
            final_state_npz_rel=cupti_state_rel,
            final_state_npz_sha256=state_sha,
            cupti_vs_pr_step_parity_checked=parity_checked,
            cupti_vs_pr_step_unequal_words=parity_unequal,
            report=rep,
            error="" if ok else "; ".join(errs_cu),
        )
    except Exception as exc:
        logger.exception("run_cupti_probe_live: recording the exception as a failed result")
        return CuptiProbeResult(
            attempted=True,
            passed=False,
            steps=steps,
            measured_wall_ms=None,
            t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256="",
            t0_restore_matched=False,
            step_cursor=-1,
            mj_overflow_union=-1,
            warp_error_union=-1,
            final_state_all_finite=False,
            final_state_npz_rel="",
            final_state_npz_sha256="",
            cupti_vs_pr_step_parity_checked=False,
            cupti_vs_pr_step_unequal_words=-1,
            report=None,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        ov.uninstall()
