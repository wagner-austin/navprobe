"""Track 3.1 observer: retains all 3 traces (no fabricated masks), strict ring E/C/B validation, CSR fan-in frequency tables."""

from __future__ import annotations

import json
import pathlib
import platform
from dataclasses import asdict, dataclass

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from warp._src import context as wp_ctx

from stage2_pkg.diagnostics import analyze_active_keys_and_histogram, analyze_exact_binary32_by_dest
from stage2_pkg.overlay_abi import EagerCaptureRecord, GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, NDArrayF32, WarpArrayProto
from stage3_pkg.observer_validate import validate_ring_records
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
    TRACKED_SEVEN_FIELDS,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import SceneId

SHARPA_SAMPLE_STEPS: frozenset[int] = frozenset({1, 2, 17, 50, 100, 350, 450, 600})
G1_SAMPLE_STEPS: frozenset[int] = frozenset({1, 2, 17, 50, 100})


@dataclass
class _TargetHistAgg:
    kernel_key: str
    target_label: str
    components: int
    scalar_dtype: str
    capacity: int
    dest_span: int
    invocations: int = 0
    nonempty_invocations: int = 0
    sum_e_counter: int = 0
    max_e_counter: int = 0
    max_active_dest_count: int = 0
    max_component_expanded_values: int = 0
    max_group: int = 0
    max_p99_group: int = 0
    total_groups_gt_32: int = 0
    total_groups_gt_128: int = 0
    total_groups_gt_1024: int = 0


def _diff_trace_dicts(a: dict[str, NDArrayF32], b: dict[str, NDArrayF32]) -> dict[str, int]:
    diffs: dict[str, int] = {}
    for f in TRACKED_SEVEN_FIELDS:
        ua = np.ascontiguousarray(a[f], dtype=np.float32).view(np.uint32)
        ub = np.ascontiguousarray(b[f], dtype=np.float32).view(np.uint32)
        diffs[f] = int(np.sum(ua != ub))
    return diffs


def _save_trace_npz(
    path: pathlib.Path,
    logical_ids: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    trace: dict[str, NDArrayF32],
    mj_per_step: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    wp_per_step: np.ndarray[tuple[int, ...], np.dtype[np.int32]] | None,
) -> None:
    if wp_per_step is not None:
        np.savez(
            path,
            logical_env_ids=logical_ids,
            qpos=trace["qpos"],
            qvel=trace["qvel"],
            qacc=trace["qacc"],
            qfrc_smooth=trace["qfrc_smooth"],
            qfrc_constraint=trace["qfrc_constraint"],
            qacc_warmstart=trace["qacc_warmstart"],
            sensordata=trace["sensordata"],
            mj_overflow_per_step=mj_per_step,
            warp_error_per_step=wp_per_step,
        )
    else:
        np.savez(
            path,
            logical_env_ids=logical_ids,
            qpos=trace["qpos"],
            qvel=trace["qvel"],
            qacc=trace["qacc"],
            qfrc_smooth=trace["qfrc_smooth"],
            qfrc_constraint=trace["qfrc_constraint"],
            qacc_warmstart=trace["qacc_warmstart"],
            sensordata=trace["sensordata"],
            mj_overflow_per_step=mj_per_step,
        )


def run_track31_observer_cell(
    root_dir: pathlib.Path,
    scene: SceneId,
    nworld: int,
    steps: int,
    amp: float | None,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, object]:
    """Run unobserved_graph, observed_graph, and eager; retain ALL 3 traces, lossless CSR fan-in frequencies, exact _drecs."""
    host = platform.node()
    pins = verify_approved_package_and_closure(root_dir, host, so_path=so_path, scene=scene)
    _pkgs = get_and_validate_installed_packages()

    wp.init()
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))
    active_uuid = str(wp.get_device("cuda:0").uuid)
    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_guard = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_guard.telemetry_ok or not pre_guard.guard_passed:
        raise RuntimeError(f"Track 3.1 preflight VRAM guard failed closed on {host}: {pre_guard.guard_reason}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mjm, xml_path, spec = load_scene_mjmodel(root_dir, scene)
    model_opts_sha = compute_model_options_sha256(mjm)
    qpos0, qvel0, ctrl_seq, logical_ids = build_frozen_inputs(root_dir, mjm, scene, nworld, steps, amp, perm=None)

    amp_tag = "replay" if amp is None else f"amp{amp}"
    prefix = f"track31_{scene}_{amp_tag}_n{nworld}_s{steps}"

    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=spec.nconmax, njmax=spec.njmax)
    d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
    d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()
    t0 = capture_continuation_state(d)

    inputs_path = out_dir / f"{prefix}_inputs.npz"
    ctrl_path = out_dir / f"{prefix}_ctrl.npy"
    np.savez(
        inputs_path,
        logical_env_ids=logical_ids,
        qpos=t0["qpos"],
        qvel=t0["qvel"],
        qacc=t0["qacc"],
        qfrc_smooth=t0["qfrc_smooth"],
        qfrc_constraint=t0["qfrc_constraint"],
        qacc_warmstart=t0["qacc_warmstart"],
        ctrl=t0["ctrl"],
        time=t0["time"],
        qfrc_applied=t0["qfrc_applied"],
        xfrc_applied=t0["xfrc_applied"],
        sensordata=t0["sensordata"],
    )
    np.save(ctrl_path, ctrl_seq)

    # 1. Unobserved graph (U, observer=None: strictly zero observer kernels; Warp error NOT fabricated!)
    sess_unobs = OverlaySession(variant="U", so_path=so_path, observer=None)
    sess_unobs.install()
    unobs_mj = np.zeros((steps,), dtype=np.int32)
    try:
        restore_continuation_state(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0)
        with wp.ScopedCapture() as cap_u:
            mjw.step(m, d)
        graph_u = cap_u.graph
        wp.synchronize()
        restore_continuation_state(d, t0)
        unobs_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        for f, arr in snapshot_tracked_fields(d).items():
            unobs_lists[f].append(arr)
        for s in range(steps):
            d.ctrl.assign(wp.array(ctrl_seq[s], dtype=wp.float32))
            d.overflow.zero_()
            wp.capture_launch(graph_u)
            wp.synchronize()
            unobs_mj[s] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            for f, arr in snapshot_tracked_fields(d).items():
                unobs_lists[f].append(arr)
        unobs_trace = {f: np.stack(unobs_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    finally:
        sess_unobs.uninstall()

    # 2. Observed graph (U + explicit GPU observer ring + genuine device step witness)
    max_entries = max(65536, steps * 128)
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    obs_state = GraphObserverState(
        max_entries=max_entries,
        d_step_error=d_step_err,
        d_step_cursor=d_step_cur,
        d_hist_site=wp.zeros((max_entries,), dtype=wp.int32),
        d_hist_step=wp.zeros((max_entries,), dtype=wp.int32),
        d_hist_e=wp.zeros((max_entries,), dtype=wp.int32),
        d_hist_cap=wp.zeros((max_entries,), dtype=wp.int32),
        d_hist_ov=wp.zeros((max_entries,), dtype=wp.int32),
        d_hist_sel_b=wp.zeros((max_entries,), dtype=wp.int32),
        d_cursor=wp.zeros((1,), dtype=wp.int32),
    )
    sess_obs = OverlaySession(variant="U", so_path=so_path, observer=obs_state)
    sess_obs.install()
    try:
        restore_continuation_state(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0)
        with wp.ScopedCapture() as cap_o:
            mjw.step(m, d)
            sess_obs.record_step_witness(
                stream_ptr=int(wp.get_stream("cuda:0").cuda_stream),
                d_mj_overflow_ptr=int(d.overflow.ptr),
                nworld=nworld,
                d_mj_hist_ptr=int(d_mj_hist.ptr),
                d_wp_hist_ptr=int(d_wp_hist.ptr),
                d_step_cursor_ptr=int(d_step_cur.ptr),
                max_steps=steps,
            )
        graph_o = cap_o.graph
        wp.synchronize()
        restore_continuation_state(d, t0)
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        assert obs_state.d_cursor is not None
        obs_state.d_cursor.zero_()
        obs_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        for f, arr in snapshot_tracked_fields(d).items():
            obs_lists[f].append(arr)
        for s in range(steps):
            d.ctrl.assign(wp.array(ctrl_seq[s], dtype=wp.float32))
            d.overflow.zero_()
            wp.capture_launch(graph_o)
            wp.synchronize()
            for f, arr in snapshot_tracked_fields(d).items():
                obs_lists[f].append(arr)
        obs_trace = {f: np.stack(obs_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
        obs_count = int(obs_state.d_cursor.numpy()[0])
        obs_step_cursor = int(d_step_cur.numpy()[0])
        n_rec = min(obs_count, max_entries)
        assert (
            obs_state.d_hist_site is not None
            and obs_state.d_hist_step is not None
            and obs_state.d_hist_e is not None
            and obs_state.d_hist_cap is not None
            and obs_state.d_hist_ov is not None
            and obs_state.d_hist_sel_b is not None
        )
        h_site = np.asarray(obs_state.d_hist_site.numpy()[:n_rec], dtype=np.int32)
        h_step = np.asarray(obs_state.d_hist_step.numpy()[:n_rec], dtype=np.int32)
        h_e = np.asarray(obs_state.d_hist_e.numpy()[:n_rec], dtype=np.int32)
        h_cap = np.asarray(obs_state.d_hist_cap.numpy()[:n_rec], dtype=np.int32)
        h_ov = np.asarray(obs_state.d_hist_ov.numpy()[:n_rec], dtype=np.int32)
        h_sel_b = np.asarray(obs_state.d_hist_sel_b.numpy()[:n_rec], dtype=np.int32)
        g_hist_path = out_dir / f"{prefix}_graph_e_history.npz"
        np.savez(
            g_hist_path,
            total_events=np.array([obs_count], dtype=np.int64),
            site_id=h_site,
            step_idx=h_step,
            e_counter=h_e,
            capacity=h_cap,
            overflow=h_ov,
            selected_b=h_sel_b,
        )
        sites_meta_dicts = [
            {
                "site_id": sm.site_id,
                "kernel_key": sm.kernel_key,
                "target_label": sm.target_label,
                "capacity": sm.capacity,
                "dest_span": sm.dest_span,
                "buckets": list(sm.buckets),
            }
            for sm in obs_state.sites_meta
        ]
        sites_caps = [int(sm.capacity) for sm in obs_state.sites_meta]
        obs_mj = np.asarray(d_mj_hist.numpy(), dtype=np.int32).copy()
        obs_wp = np.asarray(d_wp_hist.numpy(), dtype=np.int32).copy()
    finally:
        sess_obs.uninstall()

    # 3. Eager mode with full raw (keys_i64, values_raw) capture + genuine host overflow_buf reading
    eager_recs: list[EagerCaptureRecord] = []
    sess_eager = OverlaySession(variant="U", so_path=so_path, observer=None, eager_captures=eager_recs)
    sess_eager.install()
    eager_mj = np.zeros((steps,), dtype=np.int32)
    eager_wp = np.zeros((steps,), dtype=np.int32)
    try:
        restore_continuation_state(d, t0)
        eager_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        for f, arr in snapshot_tracked_fields(d).items():
            eager_lists[f].append(arr)
        for s in range(steps):
            sess_eager.current_step_idx = s + 1
            d.ctrl.assign(wp.array(ctrl_seq[s], dtype=wp.float32))
            d.overflow.zero_()
            mjw.step(m, d)
            wp.synchronize()
            eager_mj[s] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            for f, arr in snapshot_tracked_fields(d).items():
                eager_lists[f].append(arr)
        eager_trace = {f: np.stack(eager_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    finally:
        sess_eager.uninstall()

    for rec in eager_recs:
        if rec.overflow_word != 0 and 1 <= rec.step_idx <= steps:
            eager_wp[rec.step_idx - 1] |= int(rec.overflow_word)

    unobs_npz = out_dir / f"{prefix}_unobs_trace.npz"
    obs_npz = out_dir / f"{prefix}_obs_trace.npz"
    eager_npz = out_dir / f"{prefix}_eager_trace.npz"
    # R3: Do NOT save an unmeasured zero warp_error_per_step for unobserved_graph!
    _save_trace_npz(unobs_npz, logical_ids, unobs_trace, unobs_mj, wp_per_step=None)
    _save_trace_npz(obs_npz, logical_ids, obs_trace, obs_mj, wp_per_step=obs_wp)
    _save_trace_npz(eager_npz, logical_ids, eager_trace, eager_mj, wp_per_step=eager_wp)

    diff_unobs_obs = _diff_trace_dicts(unobs_trace, obs_trace)
    diff_unobs_eager = _diff_trace_dicts(unobs_trace, eager_trace)
    parity_ok = all(v == 0 for v in diff_unobs_obs.values()) and all(v == 0 for v in diff_unobs_eager.values())

    ring_valid, ring_errors = validate_ring_records(
        obs_count=obs_count,
        max_entries=max_entries,
        obs_step_cursor=obs_step_cursor,
        steps=steps,
        sites_capacities=sites_caps,
        h_site=h_site,
        h_step=h_step,
        h_e=h_e,
        h_cap=h_cap,
        h_ov=h_ov,
        h_sel_b=h_sel_b,
        expect_unbucketed_u=True,
    )

    sample_steps = SHARPA_SAMPLE_STEPS if scene == "sharpa_wave" else G1_SAMPLE_STEPS
    per_target_agg: dict[str, _TargetHistAgg] = {}
    selected_events: list[dict[str, object]] = []
    seen_first_ctx_nonempty = False

    # R5: Lossless compact CSR fan-in frequency table per invocation so EVERY quantile & threshold is recomputable!
    inv_step: list[int] = []
    inv_idx_list: list[int] = []
    inv_target_id: list[int] = []
    inv_components: list[int] = []
    inv_e: list[int] = []
    inv_e_valid: list[int] = []
    inv_e_invalid: list[int] = []
    inv_cap: list[int] = []
    inv_dest_span: list[int] = []
    freq_offsets: list[int] = [0]
    freq_group_sizes: list[int] = []
    freq_group_counts: list[int] = []
    target_key_to_id: dict[str, int] = {}

    eager_errors: list[str] = []
    prev_step = 0
    for idx_pos, rec in enumerate(eager_recs):
        if rec.invocation_idx != idx_pos + 1:
            eager_errors.append(f"non_sequential_invocation_idx:{rec.invocation_idx}!={idx_pos + 1}")
        if rec.step_idx < 1 or rec.step_idx > steps or rec.step_idx < prev_step:
            eager_errors.append(f"invalid_or_decreasing_step_idx:{rec.step_idx}")
        prev_step = rec.step_idx
        if rec.e_counter < 0 or rec.e_counter > rec.capacity or rec.overflow_word != 0:
            eager_errors.append(f"invalid_eager_counter_or_ov:inv{rec.invocation_idx}")

        tkey = f"{rec.kernel_key}::{rec.target_label}"
        tid = target_key_to_id.setdefault(tkey, len(target_key_to_id))
        hist, valid_dests, valid_slots = analyze_active_keys_and_histogram(
            rec.keys_i64, rec.e_counter, rec.capacity, rec.dest_span
        )
        if hist.e_invalid_active != 0 or not hist.sum_active_counts_equals_e_valid:
            eager_errors.append(f"invalid_active_keys:inv{rec.invocation_idx}:invalid={hist.e_invalid_active}")

        inv_step.append(rec.step_idx)
        inv_idx_list.append(rec.invocation_idx)
        inv_target_id.append(tid)
        inv_components.append(rec.components)
        inv_e.append(rec.e_counter)
        inv_e_valid.append(hist.e_valid)
        inv_e_invalid.append(hist.e_invalid_active)
        inv_cap.append(rec.capacity)
        inv_dest_span.append(rec.dest_span)

        if valid_dests.size > 0:
            _u_d, d_cnts = np.unique(valid_dests, return_counts=True)
            g_sizes, g_freqs = np.unique(d_cnts, return_counts=True)
            freq_group_sizes.extend(int(x) for x in g_sizes.tolist())
            freq_group_counts.extend(int(x) for x in g_freqs.tolist())
        freq_offsets.append(len(freq_group_sizes))

        agg = per_target_agg.get(tkey)
        if agg is None:
            agg = _TargetHistAgg(
                kernel_key=rec.kernel_key,
                target_label=rec.target_label,
                components=rec.components,
                scalar_dtype=rec.scalar_dtype,
                capacity=rec.capacity,
                dest_span=rec.dest_span,
            )
            per_target_agg[tkey] = agg
        agg.invocations += 1
        if rec.e_counter > 0:
            agg.nonempty_invocations += 1
        agg.sum_e_counter += rec.e_counter
        agg.max_e_counter = max(agg.max_e_counter, rec.e_counter)
        agg.max_active_dest_count = max(agg.max_active_dest_count, hist.active_dest_count)
        agg.max_component_expanded_values = max(agg.max_component_expanded_values, hist.e_valid * rec.components)
        agg.max_group = max(agg.max_group, hist.max_group)
        agg.max_p99_group = max(agg.max_p99_group, hist.p99)
        agg.total_groups_gt_32 += hist.groups_gt_32
        agg.total_groups_gt_128 += hist.groups_gt_128
        agg.total_groups_gt_1024 += hist.groups_gt_1024

        is_first_ctx = ("ctx_h_out" in rec.target_label) and (rec.e_counter > 0) and (not seen_first_ctx_nonempty)
        if is_first_ctx:
            seen_first_ctx_nonempty = True

        want_sample = is_first_ctx or (
            rec.step_idx in sample_steps
            and rec.e_counter > 0
            and not any(ev["step_idx"] == rec.step_idx and ev["target_key"] == tkey for ev in selected_events)
        )
        if want_sample and "float32" in rec.scalar_dtype:
            raw_npz = out_dir / f"{prefix}_raw_s{rec.step_idx}_inv{rec.invocation_idx}_{rec.target_label}.npz"
            np.savez(
                raw_npz,
                keys_i64=rec.keys_i64,
                values_raw=rec.values_raw,
                e_counter=np.array([rec.e_counter], dtype=np.int32),
                capacity=np.array([rec.capacity], dtype=np.int32),
                components=np.array([rec.components], dtype=np.int32),
            )
            comp_exact: list[dict[str, object]] = []
            vals_arr = np.asarray(rec.values_raw, dtype=np.float32)
            drecs_by_comp: dict[str, list[dict[str, object]]] = {}
            if rec.components == 1:
                v_sel = vals_arr.reshape(-1)[valid_slots]
                esum, drecs = analyze_exact_binary32_by_dest(valid_dests, v_sel)
                comp_exact.append({"component": 0, "summary": esum.model_dump()})
                drecs_by_comp["0"] = [dr.model_dump() for dr in drecs]
            else:
                v_2d = vals_arr.reshape(-1, rec.components)
                for c_idx in range(rec.components):
                    esum, drecs = analyze_exact_binary32_by_dest(valid_dests, v_2d[valid_slots, c_idx])
                    comp_exact.append({"component": c_idx, "summary": esum.model_dump()})
                    drecs_by_comp[str(c_idx)] = [dr.model_dump() for dr in drecs]
            drecs_json = out_dir / f"{prefix}_exact_dests_s{rec.step_idx}_inv{rec.invocation_idx}_{rec.target_label}.json"
            drecs_json.write_text(json.dumps(drecs_by_comp, indent=2), encoding="utf-8")
            selected_events.append(
                {
                    "scope_note": "Exact 2^-149 integer destination sums apply strictly to this selected sampled invocation, not unseen maxima.",
                    "step_idx": rec.step_idx,
                    "invocation_idx": rec.invocation_idx,
                    "target_key": tkey,
                    "components": rec.components,
                    "e_counter": rec.e_counter,
                    "capacity": rec.capacity,
                    "raw_npz_rel": raw_npz.name,
                    "raw_npz_sha256": sha256_file(raw_npz),
                    "exact_dests_json_rel": drecs_json.name,
                    "exact_dests_json_sha256": sha256_file(drecs_json),
                    "histogram": hist.model_dump(),
                    "exact_binary32_by_component": comp_exact,
                }
            )

    inv_hist_npz = out_dir / f"{prefix}_eager_invocation_histograms.npz"
    np.savez(
        inv_hist_npz,
        step_idx=np.asarray(inv_step, dtype=np.int32),
        invocation_idx=np.asarray(inv_idx_list, dtype=np.int32),
        target_id=np.asarray(inv_target_id, dtype=np.int32),
        components=np.asarray(inv_components, dtype=np.int32),
        e_counter=np.asarray(inv_e, dtype=np.int32),
        e_valid=np.asarray(inv_e_valid, dtype=np.int32),
        e_invalid_active=np.asarray(inv_e_invalid, dtype=np.int32),
        capacity=np.asarray(inv_cap, dtype=np.int32),
        dest_span=np.asarray(inv_dest_span, dtype=np.int32),
        freq_offsets=np.asarray(freq_offsets, dtype=np.int64),
        freq_group_sizes=np.asarray(freq_group_sizes, dtype=np.int32),
        freq_group_counts=np.asarray(freq_group_counts, dtype=np.int32),
    )

    mj_union_all = int(
        np.bitwise_or.reduce(unobs_mj) | np.bitwise_or.reduce(obs_mj) | np.bitwise_or.reduce(eager_mj)
    )
    wp_union_measured = int(np.bitwise_or.reduce(obs_wp) | np.bitwise_or.reduce(eager_wp))
    all_fin = all(
        bool(np.all(np.isfinite(tr[f])))
        for tr in (unobs_trace, obs_trace, eager_trace)
        for f in TRACKED_SEVEN_FIELDS
    )
    eager_valid = len(eager_errors) == 0 and len(eager_recs) > 0

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_guard = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)
    truncated = obs_count > max_entries
    observer_health_ok = (
        parity_ok
        and all_fin
        and (mj_union_all == 0)
        and (wp_union_measured == 0)
        and ring_valid
        and eager_valid
        and (not truncated)
        and vram_guard.guard_passed
    )

    summary: dict[str, object] = {
        "schema_version": 6,
        "host": host,
        "gpu_name": post_vram.gpu_name,
        "active_gpu_uuid": post_vram.gpu_uuid,
        "driver_version": post_vram.driver_version,
        "cuda_toolkit_version": cuda_tk,
        "harness_source_sha256": pins.harness_source_sha256,
        "contract_sha256": pins.contract_sha256,
        "package_manifest_sha256": pins.package_manifest_sha256,
        "scene_closure_sha256": pins.scene_closure_sha256,
        "scene": scene,
        "amp": amp,
        "nworld": nworld,
        "steps": steps,
        "xml_sha256": sha256_file(xml_path),
        "model_options_sha256": model_opts_sha,
        "so_sha256": sha256_file(so_path),
        "inputs_npz_rel": inputs_path.name,
        "inputs_npz_sha256": sha256_file(inputs_path),
        "ctrl_npy_rel": ctrl_path.name,
        "ctrl_npy_sha256": sha256_file(ctrl_path),
        "unobs_trace_npz_rel": unobs_npz.name,
        "unobs_trace_npz_sha256": sha256_file(unobs_npz),
        "unobs_warp_error_status": "intentionally_unmeasured_unobserved_control_state_parity_only_does_not_verify_unmeasured_error_word",
        "obs_trace_npz_rel": obs_npz.name,
        "obs_trace_npz_sha256": sha256_file(obs_npz),
        "eager_trace_npz_rel": eager_npz.name,
        "eager_trace_npz_sha256": sha256_file(eager_npz),
        "graph_e_history_npz_rel": g_hist_path.name,
        "graph_e_history_npz_sha256": sha256_file(g_hist_path),
        "eager_invocation_histograms_npz_rel": inv_hist_npz.name,
        "eager_invocation_histograms_npz_sha256": sha256_file(inv_hist_npz),
        "target_key_to_id": target_key_to_id,
        "diff_unobs_vs_obs_graph": diff_unobs_obs,
        "diff_unobs_vs_eager": diff_unobs_eager,
        "three_mode_parity_ok": parity_ok,
        "all_fields_finite": all_fin,
        "mj_overflow_union": mj_union_all,
        "warp_error_union_measured_obs_and_eager": wp_union_measured,
        "obs_step_cursor": obs_step_cursor,
        "ring_valid": ring_valid,
        "ring_errors": ring_errors,
        "eager_bounds_valid": eager_valid,
        "eager_errors": eager_errors[:20],
        "graph_observer_total_events": obs_count,
        "graph_observer_truncated": truncated,
        "vram_guard": vram_guard.model_dump(),
        "observer_health_ok": observer_health_ok,
        "sites_meta": sites_meta_dicts,
        "all_invocation_target_histograms": {k: asdict(v) for k, v in per_target_agg.items()},
        "selected_exact_sum_events": selected_events,
    }
    summary_path = out_dir / f"{prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
