"""GPU contract regression proofs for G2 (per-step/counter-only/selector), G3 (multi-iter/side-stream), and G7."""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import threading

import numpy as np
import warp as wp

from stage2_pkg.overlay_abi import (
    GraphObserverState,
    OverlayCDLL,
    inspect_retained_graph_buffers,
    summarize_observe_history,
)
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import WarpArrayProto
from stage2_pkg.synth_kernels import (
    reg_counter_only_kernel,
    reg_set_mj_ov_step_kernel,
    reg_while_dec_kernel,
    synth_scatter_kernel,
    synth_two_target_kernel,
)


def probe_compute_sanitizer() -> dict[str, object]:
    res = subprocess.run(["which", "compute-sanitizer"], capture_output=True, text=True, check=False)
    return {
        "command": "which compute-sanitizer",
        "returncode": res.returncode,
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
        "available": res.returncode == 0 and bool(res.stdout.strip()),
        "cuda_launch_blocking_env": os.environ.get("CUDA_LAUNCH_BLOCKING", ""),
    }


def run_g2_regressions(so_path: pathlib.Path) -> dict[str, object]:
    """G2 regressions: early-step error with clear final step, counter-only overflow, selector E<0 & E=C+1."""
    n_steps = 5
    d_mj_ov: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((n_steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((n_steps,), dtype=wp.int32)
    obs = GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur)
    sess = OverlaySession(variant="PR", so_path=so_path, observer=obs)
    sess.install()
    try:
        with wp.ScopedCapture() as cap:
            wp.launch(reg_set_mj_ov_step_kernel, dim=1, inputs=[d_step_cur, 2, d_mj_ov])
            sess.record_step_witness(
                int(wp.get_stream("cuda:0").cuda_stream),
                int(d_mj_ov.ptr),
                1,
                int(d_mj_hist.ptr),
                int(d_wp_hist.ptr),
                int(d_step_cur.ptr),
                n_steps,
            )
        wp.synchronize()
        d_step_cur.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        for _ in range(n_steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        mj_hist = [int(x) for x in d_mj_hist.numpy().tolist()]
        early_step_ok = (mj_hist == [0, 0, 4, 0, 0]) and (int(d_mj_ov.numpy()[0]) == 0)

        d_cnt: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        d_slots: WarpArrayProto = wp.zeros((16,), dtype=wp.int32)
        d_step_err.zero_()
        with wp.ScopedCapture() as cap_c:
            wp.launch(reg_counter_only_kernel, dim=16, inputs=[65, d_cnt, d_slots])
        wp.synchronize()
        d_step_err.zero_()
        wp.capture_launch(cap_c.graph)
        wp.synchronize()
        counter_only_err = int(d_step_err.numpy()[0])
        counter_only_ok = counter_only_err != 0

        cap_c_val = 1024
        d_keys: WarpArrayProto = wp.full((cap_c_val,), -1, dtype=wp.int64)
        d_vals: WarpArrayProto = wp.zeros((cap_c_val,), dtype=wp.float32)
        d_dest: WarpArrayProto = wp.zeros((16,), dtype=wp.float32)
        d_e_in: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        d_ov_in: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        d_sel_out: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        ws_sz = int(sess.overlay.lib.wp_deterministic_sort_reduce_workspace_size(cap_c_val, 0, 1, 1, 1))
        d_ws: WarpArrayProto = wp.empty((ws_sz,), dtype=wp.uint8)
        c_buckets = (ctypes.c_int * 1)(cap_c_val)
        with wp.ScopedCapture() as cap_sel:
            sess.overlay.lib.wp_overlay_set_stream(int(wp.get_stream("cuda:0").cuda_stream))
            rc = int(
                sess.overlay.lib.wp_deterministic_sort_reduce_captured_device(
                    int(d_keys.ptr),
                    int(d_vals.ptr),
                    cap_c_val,
                    int(d_e_in.ptr),
                    int(d_ov_in.ptr),
                    int(d_step_err.ptr),
                    int(d_dest.ptr),
                    16,
                    0,
                    1,
                    1,
                    1,
                    int(d_ws.ptr),
                    int(d_ws.capacity),
                    c_buckets,
                    1,
                    1,
                    int(d_sel_out.ptr),
                )
            )
            assert rc == 0
        wp.synchronize()

        sel_results: dict[str, dict[str, int]] = {}
        for lbl, e_val in (("negative_e", -1), ("c_plus_1", cap_c_val + 1)):
            d_e_in.assign(wp.array([e_val], dtype=wp.int32))
            d_ov_in.zero_()
            d_step_err.zero_()
            d_sel_out.zero_()
            wp.capture_launch(cap_sel.graph)
            wp.synchronize()
            sel_results[lbl] = {
                "raw_e": int(d_e_in.numpy()[0]),
                "capacity": cap_c_val,
                "overflow_word": int(d_ov_in.numpy()[0]),
                "step_error_word": int(d_step_err.numpy()[0]),
                "selected_bucket_out": int(d_sel_out.numpy()[0]),
            }
        selector_guards_ok = (
            sel_results["negative_e"]["overflow_word"] == 1
            and sel_results["negative_e"]["step_error_word"] == 1
            and sel_results["negative_e"]["selected_bucket_out"] == -1
            and sel_results["c_plus_1"]["overflow_word"] == 1
            and sel_results["c_plus_1"]["step_error_word"] == 1
            and sel_results["c_plus_1"]["selected_bucket_out"] == -4
        )
    finally:
        sess.uninstall()

    return {
        "early_step_mj_hist": mj_hist,
        "early_step_caught_ok": early_step_ok,
        "counter_only_step_error": counter_only_err,
        "counter_only_ok": counter_only_ok,
        "selector_guards": sel_results,
        "selector_guards_ok": selector_guards_ok,
        "all_g2_ok": early_step_ok and counter_only_ok and selector_guards_ok,
    }


def run_g3_regressions(so_path: pathlib.Path, out_dir: pathlib.Path) -> dict[str, object]:
    """G3 regressions: 0, 1, and 3 capture_while iterations + 2 streams + fail-closed truncation."""
    cap_n = 128
    d_n: WarpArrayProto = wp.array([5], dtype=wp.int32)
    d_idx: WarpArrayProto = wp.array(np.arange(cap_n, dtype=np.int32) % 8, dtype=wp.int32)
    d_val: WarpArrayProto = wp.array(np.ones(cap_n, dtype=np.float32), dtype=wp.float32)
    d_out0: WarpArrayProto = wp.zeros((8,), dtype=wp.float32)
    d_out1: WarpArrayProto = wp.zeros((8,), dtype=wp.float32)
    d_cond = wp.zeros((1,), dtype=wp.int32)
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)

    max_entries = 64
    obs = GraphObserverState(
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
    sess = OverlaySession(variant="PR", so_path=so_path, observer=obs)
    sess.install()
    side = wp.Stream("cuda:0")
    try:
        def _body() -> None:
            side.wait_stream(wp.get_stream("cuda:0"))
            with wp.ScopedStream(side):
                wp.launch(synth_scatter_kernel, dim=cap_n, inputs=[d_n, d_idx, d_val, d_out1])
            wp.launch(synth_scatter_kernel, dim=cap_n, inputs=[d_n, d_idx, d_val, d_out0])
            wp.get_stream("cuda:0").wait_stream(side)
            wp.launch(reg_while_dec_kernel, dim=1, inputs=[d_cond])

        with wp.ScopedCapture() as cap:
            wp.launch(synth_scatter_kernel, dim=cap_n, inputs=[d_n, d_idx, d_val, d_out0])
            wp.capture_while(d_cond, _body)
        wp.synchronize()

        assert obs.d_cursor is not None and obs.d_hist_site is not None and obs.d_hist_step is not None
        assert obs.d_hist_e is not None and obs.d_hist_cap is not None and obs.d_hist_ov is not None and obs.d_hist_sel_b is not None

        obs.d_cursor.zero_()
        for step_i, k_iters in enumerate((0, 1, 3)):
            d_step_cur.assign(wp.array([step_i], dtype=wp.int32))
            d_cond.assign(wp.array([k_iters], dtype=wp.int32))
            wp.capture_launch(cap.graph)
            wp.synchronize()
        cur_tot = int(obs.d_cursor.numpy()[0])
        rep = summarize_observe_history(
            sites_meta=obs.sites_meta,
            cursor_total=cur_tot,
            max_entries=max_entries,
            hist_site=np.asarray(obs.d_hist_site.numpy(), dtype=np.int32),
            hist_step=np.asarray(obs.d_hist_step.numpy(), dtype=np.int32),
            hist_e=np.asarray(obs.d_hist_e.numpy(), dtype=np.int32),
            hist_cap=np.asarray(obs.d_hist_cap.numpy(), dtype=np.int32),
            hist_ov=np.asarray(obs.d_hist_ov.numpy(), dtype=np.int32),
            hist_sel_b=np.asarray(obs.d_hist_sel_b.numpy(), dtype=np.int32),
            raw_npz_path=out_dir / "g3_observe_regression.npz",
        )
        iter_counts = {f"site_{s.site_id}_{s.target_label}": s.observed_count for s in rep.sites}
        explicit_ok = rep.health_ok and cur_tot == 11 and sorted(s.observed_count for s in rep.sites) == [3, 4, 4]

        rep_trunc = summarize_observe_history(
            sites_meta=obs.sites_meta,
            cursor_total=cur_tot,
            max_entries=4,
            hist_site=np.asarray(obs.d_hist_site.numpy(), dtype=np.int32),
            hist_step=np.asarray(obs.d_hist_step.numpy(), dtype=np.int32),
            hist_e=np.asarray(obs.d_hist_e.numpy(), dtype=np.int32),
            hist_cap=np.asarray(obs.d_hist_cap.numpy(), dtype=np.int32),
            hist_ov=np.asarray(obs.d_hist_ov.numpy(), dtype=np.int32),
            hist_sel_b=np.asarray(obs.d_hist_sel_b.numpy(), dtype=np.int32),
            raw_npz_path=out_dir / "g3_observe_trunc_test.npz",
        )
        trunc_fail_closed_ok = (not rep_trunc.health_ok) and rep_trunc.truncated
    finally:
        sess.uninstall()

    return {
        "cursor_total": cur_tot,
        "site_counts": iter_counts,
        "explicit_multi_iter_and_side_stream_ok": explicit_ok,
        "truncation_fail_closed_ok": trunc_fail_closed_ok,
        "all_g3_ok": explicit_ok and trunc_fail_closed_ok,
    }


def run_g7_regressions(so_path: pathlib.Path) -> dict[str, object]:
    """G7 regressions: thread/envelope guards, pointer inventory (same/cross/multi/growth/recreate), canary & malformed key."""
    ov = OverlayCDLL(so_path)
    ov.lib.wp_overlay_clear_last_error()
    assert int(ov.lib.wp_overlay_ensure_helper_stream()) == 0

    unbound_ctx_rc_l: list[int] = []
    foreign_thread_rc_l: list[int] = []

    def _worker_unbound() -> None:
        unbound_ctx_rc_l.append(int(ov.lib.wp_overlay_ensure_helper_stream()))

    def _worker_same_ctx() -> None:
        with wp.ScopedDevice("cuda:0"):
            foreign_thread_rc_l.append(int(ov.lib.wp_overlay_ensure_helper_stream()))

    t1 = threading.Thread(target=_worker_unbound)
    t1.start()
    t1.join()
    t2 = threading.Thread(target=_worker_same_ctx)
    t2.start()
    t2.join()
    unbound_ctx_rc = unbound_ctx_rc_l[0] if unbound_ctx_rc_l else 0
    wrong_thread_rc = foreign_thread_rc_l[0] if foreign_thread_rc_l else 0
    ov.lib.wp_overlay_clear_last_error()

    bad_op_rc = int(ov.lib.wp_overlay_sort_reduce_device_checked(0, 0, 1, 0, 1, 99, 1, 1, 1, 0, 0))
    ov.lib.wp_overlay_clear_last_error()
    bad_mode_rc = int(ov.lib.wp_overlay_sort_reduce_device_checked(0, 0, 1, 0, 1, 0, 1, 1, 99, 0, 0))
    ov.lib.wp_overlay_clear_last_error()

    d_n: WarpArrayProto = wp.array([10], dtype=wp.int32)
    d_i_sm: WarpArrayProto = wp.array(np.arange(128, dtype=np.int32) % 8, dtype=wp.int32)
    d_v_sm: WarpArrayProto = wp.array(np.ones(128, dtype=np.float32), dtype=wp.float32)
    d_i_lg: WarpArrayProto = wp.array(np.arange(4096, dtype=np.int32) % 8, dtype=wp.int32)
    d_v_lg: WarpArrayProto = wp.array(np.ones(4096, dtype=np.float32), dtype=wp.float32)
    d_o0: WarpArrayProto = wp.zeros((8,), dtype=wp.float32)
    d_o1: WarpArrayProto = wp.zeros((8,), dtype=wp.float32)
    side = wp.Stream("cuda:0")

    sess = OverlaySession(variant="PR", so_path=so_path)
    sess.install()
    try:
        with wp.ScopedCapture() as cap1:
            wp.launch(synth_scatter_kernel, dim=128, inputs=[d_n, d_i_sm, d_v_sm, d_o0])
            wp.launch(synth_scatter_kernel, dim=128, inputs=[d_n, d_i_sm, d_v_sm, d_o0])
            side.wait_stream(wp.get_stream("cuda:0"))
            with wp.ScopedStream(side):
                wp.launch(synth_scatter_kernel, dim=128, inputs=[d_n, d_i_sm, d_v_sm, d_o1])
            wp.get_stream("cuda:0").wait_stream(side)
            wp.launch(synth_two_target_kernel, dim=128, inputs=[d_n, d_i_sm, d_v_sm, d_i_sm, d_v_sm, d_o0, d_o1])
            wp.launch(synth_scatter_kernel, dim=4096, inputs=[d_n, d_i_lg, d_v_lg, d_o0])
        wp.synchronize()
        stats = list(sess.capture_branch_stats)
        n_buf1, bytes1, _ = inspect_retained_graph_buffers(cap1.graph)
        same_stream_reused = (stats[0].workspace_ptr == stats[1].workspace_ptr) and stats[1].reused_slot
        cross_stream_sep = stats[2].workspace_ptr != stats[0].workspace_ptr
        two_target_sep = stats[3].workspace_ptr != stats[4].workspace_ptr
        growth_new_slot = (stats[5].workspace_ptr != stats[0].workspace_ptr) and (stats[5].allocated_slot_bytes > stats[0].allocated_slot_bytes)
        wp.capture_launch(cap1.graph)
        wp.synchronize()
        del cap1

        with wp.ScopedCapture() as cap2:
            wp.launch(synth_scatter_kernel, dim=128, inputs=[d_n, d_i_sm, d_v_sm, d_o0])
        wp.synchronize()
        wp.capture_launch(cap2.graph)
        wp.synchronize()
        recreate_ok = True
        del cap2

        canary_val = np.float32(12345.5)
        d_can: WarpArrayProto = wp.full((8,), float(canary_val), dtype=wp.float32)
        d_bad_k: WarpArrayProto = wp.array(np.array([(999 << 32) | 0, (-5 << 32) | 1], dtype=np.int64), dtype=wp.int64)
        d_bad_v: WarpArrayProto = wp.array(np.array([77.0, 88.0], dtype=np.float32), dtype=wp.float32)
        ws_sz = int(ov.lib.wp_deterministic_sort_reduce_workspace_size(2, 0, 1, 1, 1))
        d_ws2: WarpArrayProto = wp.empty((ws_sz,), dtype=wp.uint8)
        ov.lib.wp_overlay_set_stream(int(wp.get_stream("cuda:0").cuda_stream))
        rc_mk = int(
            ov.lib.wp_overlay_sort_reduce_device_checked(
                int(d_bad_k.ptr), int(d_bad_v.ptr), 2, int(d_can.ptr), 8, 0, 1, 1, 1, int(d_ws2.ptr), int(d_ws2.capacity)
            )
        )
        wp.synchronize()
        canary_after = np.asarray(d_can.numpy(), dtype=np.float32)
        canary_intact_ok = (rc_mk == 0) and bool(np.all(canary_after.view(np.uint32) == canary_val.view(np.uint32)))
    finally:
        sess.uninstall()

    env_ok = (unbound_ctx_rc == -103) and (wrong_thread_rc == -102) and (bad_op_rc == -104) and (bad_mode_rc == -104)
    ptr_ok = same_stream_reused and cross_stream_sep and two_target_sep and growth_new_slot and recreate_ok
    return {
        "unbound_ctx_rc": unbound_ctx_rc,
        "wrong_thread_rc": wrong_thread_rc,
        "bad_op_rc": bad_op_rc,
        "bad_mode_rc": bad_mode_rc,
        "envelope_guards_ok": env_ok,
        "pointer_inventory": {
            "graph1_unique_buffers": n_buf1,
            "graph1_dedup_bytes": bytes1,
            "same_stream_reused": same_stream_reused,
            "cross_stream_separated": cross_stream_sep,
            "two_target_separated": two_target_sep,
            "arena_growth_new_slot": growth_new_slot,
            "graph_recreate_ok": recreate_ok,
        },
        "canary_malformed_key_ok": canary_intact_ok,
        "compute_sanitizer_probe": probe_compute_sanitizer(),
        "all_g7_ok": env_ok and ptr_ok and canary_intact_ok,
    }
