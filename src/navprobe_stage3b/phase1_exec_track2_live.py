"""Live GPU CUDA execution seam for Track 3B-2 single-trial worker (separated from orchestration/verdicts)."""

from __future__ import annotations

import contextlib
import pathlib
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase1_exec_track2_job import prepare_trial_sim
from navprobe_stage3b.phase1_inputs import StateArrayMap
from navprobe_stage3b.phase1_schema import Phase1Track3b2TrialSpec
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_types import TRACKED_SEVEN_FIELDS
from stage2_pkg.schema import CuptiProfileReport, ObserveReport


@dataclass(frozen=True)
class Track2TrialSimOutput:
    """Raw outputs returned by Track 2 execution seam before verdict/persistence."""

    pre_state: StateArrayMap
    post_state: StateArrayMap
    wall_ms: float
    mj_hist: NDArray[np.int32]
    wp_hist: NDArray[np.int32]
    step_cursor: int
    final_snap: dict[str, Float32Array]
    cupti_rep: CuptiProfileReport | None = None
    cupti_raw_events_path: pathlib.Path | None = None
    obs_rep: ObserveReport | None = None
    obs_raw_npz_path: pathlib.Path | None = None
    obs_trace: dict[str, Float32Array] | None = None
    obs_contact_offsets: NDArray[np.int32] | None = None
    obs_contact_worldids: NDArray[np.int32] | None = None
    obs_contact_geoms: NDArray[np.int32] | None = None


def live_run_track2_trial_sim(
    spec: Phase1Track3b2TrialSpec,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    frozen_in_path: pathlib.Path,
    expected_in_sha: str,
    out_path: pathlib.Path,
) -> Track2TrialSimOutput:
    """Run one live CUDA Track 3B-2 timing, CUPTI, or observe trial binding pure_obs.step_error_buf (V5-1)."""
    import mujoco_warp as mjw
    import warp as wp

    from stage2_pkg.cupti_profiler import LiveCuptiSession
    from stage2_pkg.overlay_abi import GraphObserverState, summarize_observe_history
    from stage2_pkg.overlay_loader import OverlaySession
    from stage2_pkg.protocols import WarpArrayProto
    from stage3_pkg.phase_b_schema import parse_timing_variant
    from stage3_pkg.scenes import (
        PureWheelDetObserver,
        capture_continuation_state,
        restore_continuation_state,
        snapshot_tracked_fields,
    )
    from stage3_pkg.wheel_helper_kernel import record_wheel_step_witness_wp_kernel

    _det, var = parse_timing_variant(spec.timing_variant)
    m, d, ctrl_seq, init_state, _input_sha = prepare_trial_sim(
        local_scenes_dir=local_scenes_dir, scene=spec.scene, nworld=spec.nworld, steps=spec.steps,
        timing_variant=spec.timing_variant, stage3a_t350_ckpt_path=stage3a_t350_ckpt_path,
        frozen_input_bundle_path=frozen_in_path, expected_input_bundle_sha256=expected_in_sha,
    )
    d_ctrl_steps: list[WarpArrayProto] = [
        wp.array(np.ascontiguousarray(ctrl_seq[s], dtype=np.float32), dtype=wp.float32) for s in range(spec.steps)
    ]
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((spec.steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((spec.steps,), dtype=wp.int32)
    d_zero_ov: WarpArrayProto = wp.zeros((spec.nworld,), dtype=wp.int32)

    obs_state: GraphObserverState | None = None
    sess: OverlaySession | None = None
    pure_obs: PureWheelDetObserver | None = None
    if var != "W":
        is_obs = spec.track == "observe"
        max_ent = 500_000 if is_obs else 16
        obs_state = GraphObserverState(
            max_entries=max_ent, d_step_error=d_step_err, d_step_cursor=d_step_cur,
            d_hist_site=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_hist_step=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_hist_e=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_hist_cap=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_hist_ov=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_hist_sel_b=wp.zeros((max_ent,), dtype=wp.int32) if is_obs else None,
            d_cursor=wp.zeros((1,), dtype=wp.int32) if is_obs else None,
        )
        sess = OverlaySession(variant=var, so_path=overlay_so_path, observer=obs_state)
        sess.install()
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
            if sess is not None:
                sess.record_step_witness(
                    stream_ptr=int(wp.get_stream("cuda:0").cuda_stream), d_mj_overflow_ptr=int(d.overflow.ptr),
                    nworld=spec.nworld, d_mj_hist_ptr=int(d_mj_hist.ptr), d_wp_hist_ptr=int(d_wp_hist.ptr),
                    d_step_cursor_ptr=int(d_step_cur.ptr), max_steps=spec.steps,
                )
            else:
                assert pure_obs is not None
                wp.launch(
                    record_wheel_step_witness_wp_kernel,
                    dim=1,
                    inputs=[d.overflow, spec.nworld, pure_obs.step_error_buf, d_mj_hist, d_wp_hist, d_step_cur, spec.steps],
                    device="cuda:0",
                )
        graph = cap.graph
        wp.synchronize()
        restore_continuation_state(d, init_state)
        wp.synchronize()
        post_state = capture_continuation_state(d)
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        if pure_obs is not None:
            pure_obs.reset_step_error()
        wp.synchronize()

        cupti_rep: CuptiProfileReport | None = None
        cupti_raw_p: pathlib.Path | None = None
        # Leaving this block disables every enabled CUPTI kind, after a partial start, a failed
        # warmup or a failed replay too; the overlay is uninstalled only after that, in finally.
        with contextlib.ExitStack() as cupti_scope:
            cupti_sess: LiveCuptiSession | None = None
            if spec.track == "cupti":
                cupti_sess = cupti_scope.enter_context(LiveCuptiSession())
                cupti_sess.finish_warmup_and_reset()
                wp.synchronize()

            trace_lists: dict[str, list[Float32Array]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
            c_offsets: list[int] = [0]
            c_wids: list[NDArray[np.int32]] = []
            c_geoms: list[NDArray[np.int32]] = []
            if spec.track == "observe":
                for f, arr in snapshot_tracked_fields(d).items():
                    trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))

            t_loop_0 = time.perf_counter()
            for s_idx in range(spec.steps):
                wp.copy(d.ctrl, d_ctrl_steps[s_idx])
                wp.copy(d.overflow, d_zero_ov)
                wp.capture_launch(graph)
                if spec.track == "observe":
                    wp.synchronize()
                    for f, arr in snapshot_tracked_fields(d).items():
                        trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))
                    nacon = int(d.nacon.numpy()[0])
                    c_wids.append(np.asarray(d.contact.worldid.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
                    c_geoms.append(np.asarray(d.contact.geom.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
                    c_offsets.append(c_offsets[-1] + nacon)
            wp.synchronize()
            wall_ms = (time.perf_counter() - t_loop_0) * 1000.0

            if cupti_sess is not None:
                cupti_raw_p = out_path.with_suffix(".cupti_raw.jsonl.gz")
                cupti_rep = cupti_sess.finish_measured_and_stop(
                    wall_ms=wall_ms, steps=spec.steps, raw_out_path=cupti_raw_p
                )

        mj_hist = np.asarray(d_mj_hist.numpy(), dtype=np.dtype("<i4")).copy()
        wp_hist = np.asarray(d_wp_hist.numpy(), dtype=np.dtype("<i4")).copy()
        step_cur = int(d_step_cur.numpy()[0])
        final_snap: dict[str, Float32Array] = {
            f: np.ascontiguousarray(arr[None, ...], dtype=np.dtype("<f4"))
            for f, arr in snapshot_tracked_fields(d).items()
        }

        obs_rep: ObserveReport | None = None
        obs_raw_p: pathlib.Path | None = None
        obs_trace: dict[str, Float32Array] | None = None
        obs_off: NDArray[np.int32] | None = None
        obs_wid: NDArray[np.int32] | None = None
        obs_geom: NDArray[np.int32] | None = None
        if spec.track == "observe":
            assert (
                obs_state is not None and obs_state.d_cursor is not None and obs_state.d_hist_site is not None
                and obs_state.d_hist_step is not None and obs_state.d_hist_e is not None
                and obs_state.d_hist_cap is not None and obs_state.d_hist_ov is not None
                and obs_state.d_hist_sel_b is not None
            )
            obs_raw_p = out_path.with_suffix(".observe_raw.npz")
            obs_rep = summarize_observe_history(
                sites_meta=obs_state.sites_meta, cursor_total=int(obs_state.d_cursor.numpy()[0]),
                max_entries=obs_state.max_entries,
                hist_site=np.asarray(obs_state.d_hist_site.numpy(), dtype=np.int32),
                hist_step=np.asarray(obs_state.d_hist_step.numpy(), dtype=np.int32),
                hist_e=np.asarray(obs_state.d_hist_e.numpy(), dtype=np.int32),
                hist_cap=np.asarray(obs_state.d_hist_cap.numpy(), dtype=np.int32),
                hist_ov=np.asarray(obs_state.d_hist_ov.numpy(), dtype=np.int32),
                hist_sel_b=np.asarray(obs_state.d_hist_sel_b.numpy(), dtype=np.int32),
                raw_npz_path=obs_raw_p,
            )
            obs_trace = {f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
            obs_off = np.array(c_offsets, dtype=np.dtype("<i4"))
            obs_wid = np.concatenate(c_wids, axis=0) if c_wids else np.zeros((0,), dtype=np.dtype("<i4"))
            obs_geom = np.concatenate(c_geoms, axis=0) if c_geoms else np.zeros((0, 2), dtype=np.dtype("<i4"))

        return Track2TrialSimOutput(
            pre_state=init_state, post_state=post_state, wall_ms=wall_ms, mj_hist=mj_hist, wp_hist=wp_hist,
            step_cursor=step_cur, final_snap=final_snap, cupti_rep=cupti_rep, cupti_raw_events_path=cupti_raw_p,
            obs_rep=obs_rep, obs_raw_npz_path=obs_raw_p, obs_trace=obs_trace,
            obs_contact_offsets=obs_off, obs_contact_worldids=obs_wid, obs_contact_geoms=obs_geom,
        )
    finally:
        if sess is not None:
            sess.uninstall()
        if pure_obs is not None:
            pure_obs.uninstall()
