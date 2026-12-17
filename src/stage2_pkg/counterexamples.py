"""GPU synthetic counterexamples + G2/G3/G7 contract regression proofs (retaining raw bits and counters)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform

import numpy as np
import warp as wp

from stage2_pkg.gate_regressions import (
    run_g2_regressions,
    run_g3_regressions,
    run_g7_regressions,
)
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import NDArrayF32, NDArrayI32, NDArrayU32, WarpArrayProto
from stage2_pkg.schema import VariantId
from stage2_pkg.synth_kernels import synth_overflow_kernel, synth_scatter_kernel


def _build_edge_cases(cap: int, n_dest: int) -> list[tuple[str, int, NDArrayI32, NDArrayF32, NDArrayF32]]:
    rng = np.random.default_rng(20261211)
    base_dests = rng.integers(0, n_dest, size=cap, dtype=np.int32)
    base_vals = rng.uniform(-10.0, 10.0, size=cap).astype(np.float32)

    neg_zero_init = np.full((n_dest,), np.float32(-0.0), dtype=np.float32)
    zero_init = np.zeros((n_dest,), dtype=np.float32)

    d_num = np.zeros((cap,), dtype=np.int32)
    v_num = np.zeros((cap,), dtype=np.float32)
    d_num[:6] = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)
    v_num[:6] = np.array([16777216.0, 1.0, -16777216.0, np.uint32(1).view(np.float32), 1e30, -1e30], dtype=np.float32)

    d_nf = np.zeros((cap,), dtype=np.int32)
    v_nf = np.zeros((cap,), dtype=np.float32)
    d_nf[:4] = np.array([0, 1, 2, 2], dtype=np.int32)
    v_nf[:4] = np.array([np.float32(np.inf), np.float32(-np.inf), np.float32(np.inf), np.float32(-np.inf)], dtype=np.float32)

    return [
        ("empty_neg_zero", 0, base_dests, base_vals, neg_zero_init),
        ("c_full_5000", cap, base_dests, base_vals, zero_init),
        ("empty_after_full", 0, base_dests, base_vals, neg_zero_init),
        ("single_1", 1, base_dests, base_vals, zero_init),
        ("b1_minus1_1023", 1023, base_dests, base_vals, zero_init),
        ("b1_exact_1024", 1024, base_dests, base_vals, zero_init),
        ("b1_plus1_1025", 1025, base_dests, base_vals, zero_init),
        ("b2_minus1_4095", 4095, base_dests, base_vals, zero_init),
        ("b2_exact_4096", 4096, base_dests, base_vals, zero_init),
        ("b2_plus1_4097", 4097, base_dests, base_vals, zero_init),
        ("c_minus1_4999", cap - 1, base_dests, base_vals, zero_init),
        ("numerical_edge", 6, d_num, v_num, zero_init),
        ("nonfinite_class", 4, d_nf, v_nf, zero_init),
        ("empty_final", 0, base_dests, base_vals, neg_zero_init),
    ]


def run_synthetic_suite(so_path: pathlib.Path, out_dir: pathlib.Path) -> dict[str, object]:
    wp.init()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = 5000
    n_dest = 64
    cases = _build_edge_cases(cap, n_dest)

    variants: tuple[VariantId, ...] = ("W", "U", "E", "P", "R", "PR")
    outputs_by_var: dict[str, dict[str, NDArrayF32]] = {}

    d_n: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_in_d: WarpArrayProto = wp.zeros((cap,), dtype=wp.int32)
    d_in_v: WarpArrayProto = wp.zeros((cap,), dtype=wp.float32)
    d_out: WarpArrayProto = wp.zeros((n_dest,), dtype=wp.float32)

    for v in variants:
        sess = OverlaySession(variant=v, so_path=so_path)
        sess.install()
        try:
            with wp.ScopedCapture() as cap_g:
                wp.launch(synth_scatter_kernel, dim=cap, inputs=[d_n, d_in_d, d_in_v, d_out])
            wp.synchronize()
            out_map: dict[str, NDArrayF32] = {}
            for cname, n_emit, d_arr, v_arr, init_arr in cases:
                d_n.assign(wp.array([n_emit], dtype=wp.int32))
                d_in_d.assign(wp.array(d_arr, dtype=wp.int32))
                d_in_v.assign(wp.array(v_arr, dtype=wp.float32))
                d_out.assign(wp.array(init_arr, dtype=wp.float32))
                wp.capture_launch(cap_g.graph)
                wp.synchronize()
                out_map[cname] = np.asarray(d_out.numpy(), dtype=np.float32).copy()
            outputs_by_var[v] = out_map
        finally:
            sess.uninstall()

    ov_words: dict[str, int] = {}
    d_ov_dest: WarpArrayProto = wp.zeros((8,), dtype=wp.float32)
    for v in ("U", "E", "P", "PR"):
        d_se: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        obs = GraphObserverState(max_entries=16, d_step_error=d_se)
        sess = OverlaySession(variant=v, so_path=so_path, observer=obs)
        sess.install()
        try:
            with wp.ScopedCapture() as cap_ov:
                wp.launch(synth_overflow_kernel, dim=16, inputs=[65, d_ov_dest])
            wp.synchronize()
            d_se.zero_()
            wp.capture_launch(cap_ov.graph)
            wp.synchronize()
            ov_words[v] = int(d_se.numpy()[0])
        finally:
            sess.uninstall()

    raw_bits_npz = out_dir / "synthetic_raw_bits.npz"
    npz_payload: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
    for cname, n_emit, d_arr, v_arr, init_arr in cases:
        npz_payload[f"in_{cname}_n"] = np.array([n_emit], dtype=np.int32)
        npz_payload[f"in_{cname}_dest"] = d_arr[:n_emit]
        npz_payload[f"in_{cname}_val_u32"] = v_arr[:n_emit].view(np.uint32)
        npz_payload[f"in_{cname}_init_u32"] = init_arr.view(np.uint32)
        for v in variants:
            npz_payload[f"out_{v}_{cname}_u32"] = outputs_by_var[v][cname].view(np.uint32)
    np.savez(str(raw_bits_npz), allow_pickle=False, **npz_payload)

    u_ref = outputs_by_var["U"]
    comparisons: dict[str, dict[str, object]] = {}
    all_cmp_ok = True
    for v in ("W", "E", "P", "R", "PR"):
        by_case: dict[str, int] = {}
        fin_diffs = 0
        nf_diffs = 0
        nf_class_ok = True
        for cname, _n, _d, _v, _i in cases:
            ua: NDArrayU32 = u_ref[cname].view(np.uint32)
            va: NDArrayU32 = outputs_by_var[v][cname].view(np.uint32)
            d_cnt = int(np.sum(ua != va))
            by_case[cname] = d_cnt
            if cname == "nonfinite_class":
                nf_diffs += d_cnt
                nf_class_ok = bool(
                    np.array_equal(np.isnan(u_ref[cname]), np.isnan(outputs_by_var[v][cname]))
                    and np.array_equal(np.isposinf(u_ref[cname]), np.isposinf(outputs_by_var[v][cname]))
                    and np.array_equal(np.isneginf(u_ref[cname]), np.isneginf(outputs_by_var[v][cname]))
                )
            else:
                fin_diffs += d_cnt
        comparisons[f"{v}_vs_U"] = {
            "finite_cases_total_diffs": fin_diffs,
            "nonfinite_raw_bit_diffs": nf_diffs,
            "nonfinite_class_match": nf_class_ok,
            "by_case": by_case,
        }
        all_cmp_ok = all_cmp_ok and (fin_diffs == 0) and nf_class_ok

    neg_zero_ok = all(
        bool(np.all(outputs_by_var[v]["empty_neg_zero"].view(np.uint32) == np.uint32(0x80000000))) for v in variants
    )
    g2_rep = run_g2_regressions(so_path)
    g3_rep = run_g3_regressions(so_path, out_dir)
    g7_rep = run_g7_regressions(so_path)

    all_passed = (
        all_cmp_ok
        and neg_zero_ok
        and all(ov_words[v] == 1 for v in ("U", "E", "P", "PR"))
        and bool(g2_rep["all_g2_ok"])
        and bool(g3_rep["all_g3_ok"])
        and bool(g7_rep["all_g7_ok"])
    )

    rep: dict[str, object] = {
        "host": platform.node(),
        "pid": os.getpid(),
        "all_passed": all_passed,
        "neg_zero_preserved": neg_zero_ok,
        "overflow_c_plus_1_error_words": ov_words,
        "raw_bits_npz": str(raw_bits_npz),
        "raw_bits_sha256": hashlib.sha256(raw_bits_npz.read_bytes()).hexdigest(),
        "comparisons": comparisons,
        "g2_regressions": g2_rep,
        "g3_regressions": g3_rep,
        "g7_regressions": g7_rep,
    }
    (out_dir / "synthetic_counterexamples.json").write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return rep


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--so-path", default="/home/corvis/scratch/navprobe-phase2/build/libwarp_det_overlay.so")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    rep = run_synthetic_suite(pathlib.Path(args.so_path), pathlib.Path(args.out_dir))
    print(
        f"[SYNTH] all_passed={rep['all_passed']} neg_zero={rep['neg_zero_preserved']} "
        f"ov={rep['overflow_c_plus_1_error_words']} g2={rep['g2_regressions']} g3={rep['g3_regressions']}"
    )
    if not bool(rep["all_passed"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
