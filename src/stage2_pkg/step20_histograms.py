"""Step 2.0 active-key histograms, exact 2^-149 binary32 diagnostics, and explicit-ID graph E observer."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from stage2_pkg.diagnostics import (
    analyze_active_keys_and_histogram,
    analyze_exact_binary32_by_dest,
    compute_primitive_floor_witness,
    count_contacts_by_world,
    quat_wxyz_to_xmat,
)
from stage2_pkg.overlay_loader import (
    EagerCaptureRecord,
    GraphObserverState,
    OverlaySession,
    summarize_observe_history,
)
from stage2_pkg.protocols import NDArrayF32, NDArrayF64, NDArrayI32, WarpArrayProto
from stage2_pkg.schema import SIGNED_FLOOR_THRESHOLD_M, ExactBinary32DestRecord
from stage2_pkg.sim_fixtures import (
    OVERFLOW_LS_ITERATIONS,
    SIX_FIELDS,
    build_model_and_data,
    capture_t0,
    generate_frozen_ctrl,
    load_fixture_xml,
    restore_t0,
    sha256_bytes,
    snapshot_six_fields,
    t0_state_sha256,
)

SELECTED_SNAPSHOT_STEPS: frozenset[int] = frozenset({1, 2, 17, 50, 100, 200})


def _compare_traces_bitexact(
    ref: dict[str, NDArrayF32], cand: dict[str, NDArrayF32]
) -> tuple[int, int]:
    diffs = 0
    total = 0
    for f in SIX_FIELDS:
        a = ref[f].view(np.uint32)
        b = cand[f].view(np.uint32)
        diffs += int(np.sum(a != b))
        total += int(a.size)
    return diffs, total


def run_step20_cell(
    fixture: str,
    nworld: int,
    amp: float,
    steps: int,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, object]:
    wp.init()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path, nconmax, njmax = load_fixture_xml(fixture)
    xml_sha = sha256_bytes(xml_path.read_bytes())
    mjm, _mjd, m, d = build_model_and_data(xml_path, nworld, nconmax, njmax)

    cell = f"step20_{fixture}_n{nworld}_amp{amp}"
    ctrl_path = out_dir / f"ctrl_{fixture}_n{nworld}_amp{amp}_s{steps}.npy"
    ctrl_seq, ctrl_sha = generate_frozen_ctrl(steps, nworld, int(mjm.nu), amp, ctrl_path)
    if amp != 0.0:
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
        wp.synchronize()
    t0 = capture_t0(d)
    t0_sha = t0_state_sha256(t0)

    # 1) Unobserved baseline graph rollout (variant W, unmodified upstream sort-reduce)
    restore_t0(d, t0)
    mjw.step(m, d)
    wp.synchronize()
    restore_t0(d, t0)
    with wp.ScopedCapture() as cap_u:
        mjw.step(m, d)
    wp.synchronize()
    restore_t0(d, t0)
    unobs_trace_l: dict[str, list[NDArrayF32]] = {f: [] for f in SIX_FIELDS}
    geom_xpos_l: list[NDArrayF32] = []
    geom_xmat_l: list[NDArrayF64] = []
    body_z_l: list[NDArrayF32] = []
    nacon_l: list[int] = []
    nefc_l: list[NDArrayI32] = []
    niter_l: list[NDArrayI32] = []
    mj_ov_steps: list[int] = []
    cum_contacts = np.zeros((nworld,), dtype=np.int64)

    for f, arr in snapshot_six_fields(d).items():
        unobs_trace_l[f].append(arr)
    geom_xpos_l.append(np.asarray(d.geom_xpos.numpy(), dtype=np.float32).copy())
    geom_xmat_l.append(quat_wxyz_to_xmat(np.asarray(d.geom_xquat.numpy(), dtype=np.float32)))
    body_z_l.append(np.asarray(d.xipos.numpy()[:, 1:, 2], dtype=np.float32).copy())

    for s_idx in range(steps):
        d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
        d.overflow.zero_()
        wp.capture_launch(cap_u.graph)
        wp.synchronize()
        for f, arr in snapshot_six_fields(d).items():
            unobs_trace_l[f].append(arr)
        geom_xpos_l.append(np.asarray(d.geom_xpos.numpy(), dtype=np.float32).copy())
        geom_xmat_l.append(quat_wxyz_to_xmat(np.asarray(d.geom_xquat.numpy(), dtype=np.float32)))
        body_z_l.append(np.asarray(d.xipos.numpy()[:, 1:, 2], dtype=np.float32).copy())
        nacon_val = int(d.nacon.numpy()[0])
        nacon_l.append(nacon_val)
        tot_c, _nf = count_contacts_by_world(
            np.asarray(d.contact.worldid.numpy(), dtype=np.int32),
            np.asarray(d.contact.geom.numpy(), dtype=np.int32),
            nacon_val,
            nworld,
        )
        cum_contacts += tot_c
        nefc_l.append(np.asarray(d.nefc.numpy(), dtype=np.int32).copy())
        niter_l.append(np.asarray(d.solver_niter.numpy(), dtype=np.int32).copy())
        mj_ov_steps.append(int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32))))

    unobs_np = {f: np.stack(unobs_trace_l[f], axis=0) for f in SIX_FIELDS}
    unobs_npz = out_dir / f"{cell}_trace_unobserved_graph.npz"
    np.savez(
        str(unobs_npz),
        qpos=unobs_np["qpos"],
        qvel=unobs_np["qvel"],
        qacc=unobs_np["qacc"],
        qfrc_smooth=unobs_np["qfrc_smooth"],
        qfrc_constraint=unobs_np["qfrc_constraint"],
        qacc_warmstart=unobs_np["qacc_warmstart"],
        geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
        geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
        geom_xpos=np.stack(geom_xpos_l, axis=0),
        geom_xmat=np.stack(geom_xmat_l, axis=0),
        body_com_z=np.stack(body_z_l, axis=0),
        nacon_per_step=np.asarray(nacon_l, dtype=np.int32),
        nefc_per_step=np.stack(nefc_l, axis=0),
        solver_niter_per_step=np.stack(niter_l, axis=0),
        mj_overflow_per_step=np.asarray(mj_ov_steps, dtype=np.int32),
        cum_contacts_by_world=cum_contacts,
    )

    # 2) Graph-mode explicit-ID observer rollout (variant U with ABI v2 observer + per-step witness)
    max_obs_entries = 100000
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    obs = GraphObserverState(
        max_entries=max_obs_entries,
        d_step_error=d_step_err,
        d_step_cursor=d_step_cur,
        d_hist_site=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_hist_step=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_hist_e=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_hist_cap=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_hist_ov=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_hist_sel_b=wp.zeros((max_obs_entries,), dtype=wp.int32),
        d_cursor=wp.zeros((1,), dtype=wp.int32),
    )
    sess_g = OverlaySession(variant="U", so_path=so_path, observer=obs)
    sess_g.install()
    try:
        restore_t0(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_t0(d, t0)
        with wp.ScopedCapture() as cap_o:
            mjw.step(m, d)
            sess_g.record_step_witness(
                stream_ptr=int(wp.get_stream("cuda:0").cuda_stream),
                d_mj_overflow_ptr=int(d.overflow.ptr),
                nworld=nworld,
                d_mj_hist_ptr=int(d_mj_hist.ptr),
                d_wp_hist_ptr=int(d_wp_hist.ptr),
                d_step_cursor_ptr=int(d_step_cur.ptr),
                max_steps=steps,
            )
        wp.synchronize()
        restore_t0(d, t0)
        d_step_err.zero_()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        assert obs.d_cursor is not None
        obs.d_cursor.zero_()

        obs_trace_l: dict[str, list[NDArrayF32]] = {f: [] for f in SIX_FIELDS}
        for f, arr in snapshot_six_fields(d).items():
            obs_trace_l[f].append(arr)
        for s_idx in range(steps):
            d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            d.overflow.zero_()
            wp.capture_launch(cap_o.graph)
            wp.synchronize()
            for f, arr in snapshot_six_fields(d).items():
                obs_trace_l[f].append(arr)
        obs_np = {f: np.stack(obs_trace_l[f], axis=0) for f in SIX_FIELDS}
        obs_npz = out_dir / f"{cell}_trace_observed_graph.npz"
        np.savez(
            str(obs_npz),
            qpos=obs_np["qpos"],
            qvel=obs_np["qvel"],
            qacc=obs_np["qacc"],
            qfrc_smooth=obs_np["qfrc_smooth"],
            qfrc_constraint=obs_np["qfrc_constraint"],
            qacc_warmstart=obs_np["qacc_warmstart"],
        )
        assert obs.d_hist_site is not None and obs.d_hist_step is not None and obs.d_hist_e is not None
        assert obs.d_hist_cap is not None and obs.d_hist_ov is not None and obs.d_hist_sel_b is not None
        graph_obs_rep = summarize_observe_history(
            sites_meta=obs.sites_meta,
            cursor_total=int(obs.d_cursor.numpy()[0]),
            max_entries=obs.max_entries,
            hist_site=np.asarray(obs.d_hist_site.numpy(), dtype=np.int32),
            hist_step=np.asarray(obs.d_hist_step.numpy(), dtype=np.int32),
            hist_e=np.asarray(obs.d_hist_e.numpy(), dtype=np.int32),
            hist_cap=np.asarray(obs.d_hist_cap.numpy(), dtype=np.int32),
            hist_ov=np.asarray(obs.d_hist_ov.numpy(), dtype=np.int32),
            hist_sel_b=np.asarray(obs.d_hist_sel_b.numpy(), dtype=np.int32),
            raw_npz_path=out_dir / f"{cell}_graph_e_history.npz",
        )
        wp_err_per_step = [int(x) for x in d_wp_hist.numpy().tolist()]
        wp_err_union = 0
        for x in wp_err_per_step:
            wp_err_union |= x
        step_cur_obs = int(d_step_cur.numpy()[0])
    finally:
        sess_g.uninstall()

    # 3) Eager-mode active-key + exact 2^-149 binary32 capture (retaining selected raw keys/values & exact sums!)
    eager_records: list[EagerCaptureRecord] = []
    sess_e = OverlaySession(variant="U", so_path=so_path, eager_captures=eager_records)
    sess_e.install()
    eager_mj_ov_union = 0
    try:
        restore_t0(d, t0)
        eager_trace_l: dict[str, list[NDArrayF32]] = {f: [] for f in SIX_FIELDS}
        for f, arr in snapshot_six_fields(d).items():
            eager_trace_l[f].append(arr)
        for s_idx in range(steps):
            sess_e.current_step_idx = s_idx + 1
            d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            d.overflow.zero_()
            mjw.step(m, d)
            wp.synchronize()
            eager_mj_ov_union |= int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            for f, arr in snapshot_six_fields(d).items():
                eager_trace_l[f].append(arr)
        eager_np = {f: np.stack(eager_trace_l[f], axis=0) for f in SIX_FIELDS}
        eager_npz = out_dir / f"{cell}_trace_eager.npz"
        np.savez(
            str(eager_npz),
            qpos=eager_np["qpos"],
            qvel=eager_np["qvel"],
            qacc=eager_np["qacc"],
            qfrc_smooth=eager_np["qfrc_smooth"],
            qfrc_constraint=eager_np["qfrc_constraint"],
            qacc_warmstart=eager_np["qacc_warmstart"],
        )
    finally:
        sess_e.uninstall()

    obs_diffs, obs_tot = _compare_traces_bitexact(unobs_np, obs_np)
    eager_diffs, eager_tot = _compare_traces_bitexact(unobs_np, eager_np)

    # Analyze every eager invocation & persist contract-selected raw keys/values + exact integer destination sums
    per_inv_rows: list[dict[str, object]] = []
    selected_snaps_meta: list[dict[str, object]] = []
    first_nonempty_inc_saved = False
    eager_ov_union = 0
    eager_invalid_total = 0

    @dataclass
    class _PooledAcc:
        invocations: int = 0
        nonzero_invocations: int = 0
        e_values: list[int] = field(default_factory=list)
        capacities: set[int] = field(default_factory=set)
        invalid_active_total: int = 0
        p50_vals: list[int] = field(default_factory=list)
        p90_vals: list[int] = field(default_factory=list)
        p99_vals: list[int] = field(default_factory=list)
        max_vals: list[int] = field(default_factory=list)
        max_over_mean_max: float = 0.0
        top1pct_share_max: float = 0.0
        gt32_max: int = 0
        gt128_max: int = 0
        gt1024_max: int = 0
        max_exp_span_within_group: int | None = None
        max_cancellation_ratio_approx: float | None = None
        max_cancellation_exact_num_str: str | None = None
        max_cancellation_exact_den_str: str | None = None
        exact_zero_sum_groups_total: int = 0
        nonfinite_groups_total: int = 0
        subnormal_count_total: int = 0
        neg_zero_count_total: int = 0

    pooled: dict[str, _PooledAcc] = {}
    for rec in eager_records:
        eager_ov_union |= rec.overflow_word
        hist, valid_dests, valid_slots = analyze_active_keys_and_histogram(
            rec.keys_i64, rec.e_counter, rec.capacity, rec.dest_span
        )
        eager_invalid_total += hist.e_invalid_active
        b32_sum = None
        dest_recs: list[ExactBinary32DestRecord] = []
        if rec.components == 1 and "float32" in rec.scalar_dtype and valid_slots.shape[0] > 0:
            v_f32: NDArrayF32 = np.asarray(rec.values_raw[valid_slots], dtype=np.float32)
            b32_sum, dest_recs = analyze_exact_binary32_by_dest(valid_dests, v_f32)

        kt = f"{rec.kernel_key}::{rec.target_label}"
        is_hess = ("JTDACJ" in rec.kernel_key) or ("incremental" in rec.kernel_key)
        is_first_inc = ("incremental" in rec.kernel_key) and (rec.e_counter > 0) and (not first_nonempty_inc_saved)
        if is_hess and (rec.step_idx in SELECTED_SNAPSHOT_STEPS or is_first_inc):
            if is_first_inc:
                first_nonempty_inc_saved = True
            snap_stem = f"{cell}_raw_s{rec.step_idx}_i{rec.invocation_idx}_{rec.target_label}"
            snap_npz = out_dir / f"{snap_stem}.npz"
            np.savez(
                str(snap_npz),
                keys_i64=rec.keys_i64,
                values_raw=rec.values_raw,
                e_counter=np.array([rec.e_counter], dtype=np.int32),
                capacity=np.array([rec.capacity], dtype=np.int32),
                dest_span=np.array([rec.dest_span], dtype=np.int32),
            )
            dest_json = out_dir / f"{snap_stem}_exact_dests.json"
            dest_json.write_text(
                json.dumps([dr.model_dump() for dr in dest_recs], indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            selected_snaps_meta.append(
                {
                    "step_idx": rec.step_idx,
                    "invocation_idx": rec.invocation_idx,
                    "kernel_target": kt,
                    "e_counter": rec.e_counter,
                    "capacity": rec.capacity,
                    "raw_npz": str(snap_npz),
                    "raw_npz_sha256": sha256_bytes(snap_npz.read_bytes()),
                    "exact_dests_json": str(dest_json),
                    "exact_dests_sha256": sha256_bytes(dest_json.read_bytes()),
                    "is_first_nonempty_incremental": is_first_inc,
                }
            )

        per_inv_rows.append(
            {
                "step_idx": rec.step_idx,
                "invocation_idx": rec.invocation_idx,
                "kernel_target": kt,
                "overflow_word": rec.overflow_word,
                "hist": hist.model_dump(),
                "b32": b32_sum.model_dump() if b32_sum is not None else None,
            }
        )

        ent = pooled.setdefault(kt, _PooledAcc())
        ent.invocations += 1
        ent.e_values.append(hist.e_total_counter)
        ent.capacities.add(hist.capacity)
        ent.invalid_active_total += hist.e_invalid_active
        if hist.e_valid > 0:
            ent.nonzero_invocations += 1
            ent.p50_vals.append(hist.p50)
            ent.p90_vals.append(hist.p90)
            ent.p99_vals.append(hist.p99)
            ent.max_vals.append(hist.max_group)
            ent.max_over_mean_max = max(ent.max_over_mean_max, hist.max_over_mean)
            ent.top1pct_share_max = max(ent.top1pct_share_max, hist.top1pct_share)
            ent.gt32_max = max(ent.gt32_max, hist.groups_gt_32)
            ent.gt128_max = max(ent.gt128_max, hist.groups_gt_128)
            ent.gt1024_max = max(ent.gt1024_max, hist.groups_gt_1024)
        if b32_sum is not None:
            if b32_sum.max_exp_span_within_group is not None:
                if ent.max_exp_span_within_group is None or b32_sum.max_exp_span_within_group > ent.max_exp_span_within_group:
                    ent.max_exp_span_within_group = b32_sum.max_exp_span_within_group
            if b32_sum.max_cancellation_exact_num_str is not None and b32_sum.max_cancellation_exact_den_str is not None:
                c_num = int(b32_sum.max_cancellation_exact_num_str)
                c_den = int(b32_sum.max_cancellation_exact_den_str)
                if (
                    ent.max_cancellation_exact_num_str is None
                    or ent.max_cancellation_exact_den_str is None
                    or (c_num * int(ent.max_cancellation_exact_den_str) > int(ent.max_cancellation_exact_num_str) * c_den)
                ):
                    ent.max_cancellation_exact_num_str = b32_sum.max_cancellation_exact_num_str
                    ent.max_cancellation_exact_den_str = b32_sum.max_cancellation_exact_den_str
                    ent.max_cancellation_ratio_approx = b32_sum.max_cancellation_ratio_approx
            ent.exact_zero_sum_groups_total += b32_sum.exact_zero_sum_groups
            ent.nonfinite_groups_total += b32_sum.nonfinite_groups
            ent.subnormal_count_total += b32_sum.subnormal_count
            ent.neg_zero_count_total += b32_sum.neg_zero_count

    pooled_out: dict[str, dict[str, object]] = {}
    for kt, ent in sorted(pooled.items()):
        pooled_out[kt] = {
            "invocations": ent.invocations,
            "nonzero_invocations": ent.nonzero_invocations,
            "e_min": min(ent.e_values) if ent.e_values else 0,
            "e_median": int(np.median(ent.e_values)) if ent.e_values else 0,
            "e_max": max(ent.e_values) if ent.e_values else 0,
            "capacities": sorted(ent.capacities),
            "invalid_active_total": ent.invalid_active_total,
            "p50_range": [min(ent.p50_vals), max(ent.p50_vals)] if ent.p50_vals else [0, 0],
            "p90_range": [min(ent.p90_vals), max(ent.p90_vals)] if ent.p90_vals else [0, 0],
            "p99_range": [min(ent.p99_vals), max(ent.p99_vals)] if ent.p99_vals else [0, 0],
            "max_group_range": [min(ent.max_vals), max(ent.max_vals)] if ent.max_vals else [0, 0],
            "max_over_mean_max": ent.max_over_mean_max,
            "top1pct_share_max": ent.top1pct_share_max,
            "gt32_max": ent.gt32_max,
            "gt128_max": ent.gt128_max,
            "gt1024_max": ent.gt1024_max,
            "max_exp_span_within_group": ent.max_exp_span_within_group,
            "max_cancellation_ratio_approx": ent.max_cancellation_ratio_approx,
            "max_cancellation_exact_num_str": ent.max_cancellation_exact_num_str,
            "max_cancellation_exact_den_str": ent.max_cancellation_exact_den_str,
            "exact_zero_sum_groups_total": ent.exact_zero_sum_groups_total,
            "nonfinite_groups_total": ent.nonfinite_groups_total,
            "subnormal_count_total": ent.subnormal_count_total,
            "neg_zero_count_total": ent.neg_zero_count_total,
        }

    # Strict -0.025m floor witness (NEVER relaxed!)
    fw = compute_primitive_floor_witness(
        np.asarray(mjm.geom_type, dtype=np.int32),
        np.asarray(mjm.geom_size, dtype=np.float64),
        np.stack(geom_xpos_l, axis=0),
        np.stack(geom_xmat_l, axis=0),
        np.stack(body_z_l, axis=0),
        threshold_m=SIGNED_FLOOR_THRESHOLD_M,
    )
    mj_ov_union = 0
    for ov in mj_ov_steps:
        mj_ov_union |= ov
    fatal_ov = (mj_ov_union | eager_mj_ov_union) & ~OVERFLOW_LS_ITERATIONS
    all_finite = all(bool(np.all(np.isfinite(unobs_np[f]))) for f in SIX_FIELDS)
    niter_all = np.stack(niter_l, axis=0).reshape(-1)
    min_c = int(np.min(cum_contacts))

    harness_health_ok = (
        all_finite
        and fatal_ov == 0
        and wp_err_union == 0
        and eager_ov_union == 0
        and step_cur_obs == steps
        and obs_diffs == 0
        and eager_diffs == 0
        and eager_invalid_total == 0
        and graph_obs_rep.health_ok
    )
    physical_witness_passed = (
        fw.all_geom_finite
        and fw.passed_supported_threshold
        and fw.coarse_com_nonnegative
        and min_c > 0
    )

    per_inv_path = out_dir / f"{cell}_per_invocation.json"
    per_inv_path.write_text(json.dumps(per_inv_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    summary: dict[str, object] = {
        "cell": cell,
        "host": platform.node(),
        "pid": os.getpid(),
        "status": "ok" if (harness_health_ok and physical_witness_passed) else "failed",
        "harness_health_ok": harness_health_ok,
        "physical_witness_passed": physical_witness_passed,
        "fixture": fixture,
        "xml_path": str(xml_path),
        "xml_sha256": xml_sha,
        "t0_sha256": t0_sha,
        "nq": int(mjm.nq),
        "nv": int(mjm.nv),
        "nu": int(mjm.nu),
        "nworld": nworld,
        "steps": steps,
        "amp": amp,
        "ctrl_npy": str(ctrl_path),
        "ctrl_sha256": ctrl_sha,
        "nconmax": nconmax,
        "njmax": njmax,
        "all_finite": all_finite,
        "mj_overflow_union": mj_ov_union,
        "eager_mj_overflow_union": eager_mj_ov_union,
        "mj_fatal_overflow_bits": fatal_ov,
        "mj_ls_iterations_triggered": bool((mj_ov_union | eager_mj_ov_union) & OVERFLOW_LS_ITERATIONS),
        "warp_step_error_union": wp_err_union,
        "eager_warp_error_union": eager_ov_union,
        "step_witness_cursor": step_cur_obs,
        "min_env_cumulative_contacts": min_c,
        "solver_niter_min": int(np.min(niter_all)),
        "solver_niter_median": float(np.median(niter_all)),
        "solver_niter_max": int(np.max(niter_all)),
        "solver_niter_gt1_pct": round(100.0 * float(np.mean(niter_all > 1)), 2),
        "floor_support_witness": fw.model_dump(),
        "observer_vs_unobserved_graph_diffs": obs_diffs,
        "observer_vs_unobserved_graph_scalars": obs_tot,
        "eager_vs_unobserved_graph_diffs": eager_diffs,
        "eager_vs_unobserved_graph_scalars": eager_tot,
        "graph_observe_report": graph_obs_rep.model_dump(),
        "eager_pooled_by_kernel_target": pooled_out,
        "eager_invalid_active_total": eager_invalid_total,
        "selected_raw_snapshots": selected_snaps_meta,
        "trace_unobserved_graph_npz": str(unobs_npz),
        "trace_unobserved_graph_sha256": sha256_bytes(unobs_npz.read_bytes()),
        "trace_observed_graph_npz": str(obs_npz),
        "trace_observed_graph_sha256": sha256_bytes(obs_npz.read_bytes()),
        "trace_eager_npz": str(eager_npz),
        "trace_eager_sha256": sha256_bytes(eager_npz.read_bytes()),
        "per_invocation_json": str(per_inv_path),
    }
    (out_dir / f"{cell}_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True, choices=["humanoid", "n_humanoid"])
    parser.add_argument("--nworld", type=int, required=True)
    parser.add_argument("--amp", type=float, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--so-path", default="/home/corvis/scratch/navprobe-phase2/build/libwarp_det_overlay.so")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--allow-baseline-floor-negative", action="store_true")
    args = parser.parse_args()

    s = run_step20_cell(
        fixture=args.fixture,
        nworld=args.nworld,
        amp=args.amp,
        steps=args.steps,
        so_path=pathlib.Path(args.so_path),
        out_dir=pathlib.Path(args.out_dir),
    )
    fw = s["floor_support_witness"]
    min_z = fw.get("min_supported_bottom_z_m") if isinstance(fw, dict) else None
    print(
        f"[STEP20 {s['cell']}] status={s['status']} harness_ok={s['harness_health_ok']} "
        f"phys_ok={s['physical_witness_passed']} obs_diffs={s['observer_vs_unobserved_graph_diffs']} "
        f"eager_diffs={s['eager_vs_unobserved_graph_diffs']} niter=[{s['solver_niter_min']},{s['solver_niter_max']}] "
        f"floor_z={min_z} snaps={len(s['selected_raw_snapshots']) if isinstance(s['selected_raw_snapshots'], list) else 0}"
    )
    if not bool(s["harness_health_ok"]):
        raise SystemExit(2)
    if not bool(s["physical_witness_passed"]) and not args.allow_baseline_floor_negative:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
