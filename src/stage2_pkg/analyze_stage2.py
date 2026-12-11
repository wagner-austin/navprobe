"""Strictly typed Stage 2.0/2A analysis: paired log-ratio CIs, bit-exact parity, and honest negative-control reporting."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from stage2_pkg.schema import OracleRecord, TrialRecord

T_CRIT_DF9: float = 2.2621571627409915
SIX_FIELDS: tuple[str, ...] = ("qpos", "qvel", "qacc", "qfrc_smooth", "qfrc_constraint", "qacc_warmstart")


def paired_log_ratio_ci(num_vals: list[float], den_vals: list[float]) -> dict[str, float | int]:
    """Compute paired log-ratio speedup exp(mean(log(num/den))) and pointwise 95% Student-t CI (df=n-1)."""
    if len(num_vals) != len(den_vals) or len(num_vals) < 2:
        raise ValueError(f"Need matched blocks >= 2, got {len(num_vals)} vs {len(den_vals)}")
    n = len(num_vals)
    logs = [math.log(a / b) for a, b in zip(num_vals, den_vals, strict=True)]
    mean_l = sum(logs) / n
    var_l = sum((x - mean_l) ** 2 for x in logs) / (n - 1)
    sd_l = math.sqrt(var_l)
    t_crit = T_CRIT_DF9 if n == 10 else 2.2621571627409915
    half = t_crit * sd_l / math.sqrt(n)
    return {
        "n_blocks": n,
        "geom_mean_ratio": round(math.exp(mean_l), 5),
        "ci95_low": round(math.exp(mean_l - half), 5),
        "ci95_high": round(math.exp(mean_l + half), 5),
        "mean_log_ratio": round(mean_l, 6),
        "sd_log_ratio": round(sd_l, 6),
    }


def analyze_timing_suite(suite_json: pathlib.Path) -> dict[str, object]:
    raw_list: object = json.loads(suite_json.read_text(encoding="utf-8"))
    if not isinstance(raw_list, list):
        raise ValueError(f"Expected JSON list in {suite_json}")
    rows = [TrialRecord.model_validate(item) for item in raw_list]
    by_var: dict[str, dict[int, TrialRecord]] = {}
    for r in rows:
        by_var.setdefault(r.variant, {})[r.block_id] = r

    var_stats: dict[str, dict[str, object]] = {}
    for v, bmap in sorted(by_var.items()):
        blocks = sorted(bmap.keys())
        ms_vals = [bmap[b].ms_per_step for b in blocks]
        cap_vals = [bmap[b].capture_ms for b in blocks]
        pool_vals = [bmap[b].resources.mempool_used_high_mib for b in blocks]
        above_vals = [bmap[b].pool_above_baseline_mib for b in blocks]
        dedup_vals = [bmap[b].graph_dedup_mib for b in blocks]
        pids = [bmap[b].pid for b in blocks]
        shas = sorted({bmap[b].final_six_field_sha256 for b in blocks})
        var_stats[v] = {
            "n_trials": len(blocks),
            "unique_pids": len(set(pids)),
            "all_ok": all(bmap[b].status == "ok" for b in blocks),
            "arith_mean_ms": round(float(np.mean(ms_vals)), 5),
            "sd_ms": round(float(np.std(ms_vals, ddof=1)), 5) if len(ms_vals) > 1 else 0.0,
            "median_ms": round(float(np.median(ms_vals)), 5),
            "min_ms": round(min(ms_vals), 5),
            "max_ms": round(max(ms_vals), 5),
            "capture_ms_median": round(float(np.median(cap_vals)), 2),
            "mempool_high_mib_min": round(min(pool_vals), 2),
            "mempool_high_mib_max": round(max(pool_vals), 2),
            "pool_above_baseline_mib_min": round(min(above_vals), 2),
            "pool_above_baseline_mib_max": round(max(above_vals), 2),
            "graph_dedup_mib_min": round(min(dedup_vals), 2),
            "graph_dedup_mib_max": round(max(dedup_vals), 2),
            "ws_reuse_hits": bmap[blocks[0]].ws_reuse_hits,
            "ws_reuse_misses": bmap[blocks[0]].ws_reuse_misses,
            "capture_branch_count_total": bmap[blocks[0]].capture_branch_count_total,
            "unique_final_sha_count": len(shas),
            "final_six_field_shas": shas,
        }

    ratios: dict[str, dict[str, float | int]] = {}
    if "U" in by_var:
        blocks = sorted(by_var["U"].keys())
        u_ms = [by_var["U"][b].ms_per_step for b in blocks]
        if len(blocks) >= 2:
            if "W" in by_var:
                w_ms = [by_var["W"][b].ms_per_step for b in blocks]
                ratios["build_effect_U_over_W"] = paired_log_ratio_ci(u_ms, w_ms)
            for v in ("E", "P", "R", "PR"):
                if v in by_var:
                    v_ms = [by_var[v][b].ms_per_step for b in blocks]
                    ratios[f"speedup_U_over_{v}"] = paired_log_ratio_ci(u_ms, v_ms)
                    u_pool = [by_var["U"][b].resources.mempool_used_high_mib for b in blocks]
                    v_pool = [by_var[v][b].resources.mempool_used_high_mib for b in blocks]
                    ratios[f"pool_ratio_U_over_{v}"] = paired_log_ratio_ci(u_pool, v_pool)
                    u_abv = [by_var["U"][b].pool_above_baseline_mib for b in blocks]
                    v_abv = [by_var[v][b].pool_above_baseline_mib for b in blocks]
                    if all(x > 0.0 for x in u_abv) and all(x > 0.0 for x in v_abv):
                        ratios[f"above_baseline_pool_ratio_U_over_{v}"] = paired_log_ratio_ci(u_abv, v_abv)

    all_shas: set[str] = set()
    for s in var_stats.values():
        fl = s["final_six_field_shas"]
        if isinstance(fl, list):
            for sh in fl:
                if isinstance(sh, str):
                    all_shas.add(sh)
    return {
        "suite_file": str(suite_json),
        "all_variants_identical_final_sha": len(all_shas) == 1,
        "shared_final_sha": next(iter(all_shas)) if len(all_shas) == 1 else sorted(all_shas),
        "variants": var_stats,
        "paired_ratios_95ci": ratios,
    }


def verify_parity_group(
    base_dir: pathlib.Path,
    prefix: str,
    variants: tuple[str, ...] = ("W", "U", "E", "P", "R", "PR"),
    reps: tuple[int | None, ...] = (None,),
) -> dict[str, object]:
    """Compare all traces bit-for-bit against W0/U0 and honestly separate parity from physical witness."""
    ref_w: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float32]]] | None = None
    ref_u: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float32]]] | None = None
    ref_w_name = ""
    ref_u_name = ""
    all_harness_ok = True
    all_phys_ok = True
    w_phys_ok: bool | None = None
    n_files = 0
    max_dw = 0
    max_du = 0

    for r in reps:
        for v in variants:
            tag = f"{prefix}_r{r}_{v}" if r is not None else f"{prefix}_{v}"
            npz_p = base_dir / f"trace_{tag}_n9_s200.npz"
            js_p = base_dir / f"oracle_{tag}_n9_s200.json"
            if not npz_p.exists() or not js_p.exists():
                raise FileNotFoundError(f"Missing parity artifact: {npz_p} or {js_p}")
            rec = OracleRecord.model_validate_json(js_p.read_text(encoding="utf-8"))
            all_harness_ok = all_harness_ok and rec.harness_health_ok
            all_phys_ok = all_phys_ok and rec.physical_witness_passed
            if v == "W" and (r is None or r == 0):
                w_phys_ok = rec.physical_witness_passed
            d = np.load(npz_p)
            arrs = {f: np.asarray(d[f], dtype=np.float32).copy() for f in SIX_FIELDS}
            if v == "W" and (r is None or r == 0):
                ref_w = arrs
                ref_w_name = npz_p.name
            if v == "U" and (r is None or r == 0):
                ref_u = arrs
                ref_u_name = npz_p.name

    assert ref_w is not None and ref_u is not None
    for r in reps:
        for v in variants:
            tag = f"{prefix}_r{r}_{v}" if r is not None else f"{prefix}_{v}"
            npz_p = base_dir / f"trace_{tag}_n9_s200.npz"
            d = np.load(npz_p)
            dw = sum(int(np.sum(np.asarray(d[f], dtype=np.float32).view(np.uint32) != ref_w[f].view(np.uint32))) for f in SIX_FIELDS)
            du = sum(int(np.sum(np.asarray(d[f], dtype=np.float32).view(np.uint32) != ref_u[f].view(np.uint32))) for f in SIX_FIELDS)
            max_dw = max(max_dw, dw)
            max_du = max(max_du, du)
            n_files += 1

    return {
        "prefix": prefix,
        "dir": str(base_dir),
        "ref_W0": ref_w_name,
        "ref_U0": ref_u_name,
        "files_checked": n_files,
        "all_harness_health_ok": all_harness_ok,
        "all_physical_witness_passed": all_phys_ok,
        "baseline_W_physical_witness_passed": w_phys_ok,
        "max_bit_diffs_vs_W0": max_dw,
        "max_bit_diffs_vs_U0": max_du,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prebench-root", required=True)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    root = pathlib.Path(args.prebench_root)
    parity_map: dict[str, dict[str, object]] = {}
    smoke_timing: dict[str, dict[str, object]] = {}
    smoke_cupti: dict[str, dict[str, object]] = {}
    smoke_observe: dict[str, dict[str, object]] = {}
    cross_diffs: dict[str, int] = {}

    specs: list[tuple[str, list[tuple[str, str, tuple[int | None, ...]]]]] = [
        (
            "demure",
            [
                ("oracles", "s0_freefall", (None,)),
                ("oracles", "s1_spheres", (None,)),
                ("oracles", "s2_boxes", (None,)),
                ("parity_humanoid", "humanoid_amp0.0", (0, 1, 2)),
                ("parity_humanoid", "humanoid_amp0.4", (0, 1, 2)),
            ],
        ),
        (
            "diphtheria",
            [
                ("oracles", "s0_freefall", (None,)),
                ("oracles", "s1_spheres", (None,)),
                ("oracles", "s2_boxes", (None,)),
                ("parity_n_humanoid", "n_humanoid_amp0.0", (0, 1, 2)),
                ("parity_n_humanoid", "n_humanoid_amp0.4", (0, 1, 2)),
            ],
        ),
    ]
    for host, extra in specs:
        hdir = root / f"smoke_{host}"
        for sub, pref, reps in extra:
            d = hdir / sub
            if d.exists():
                parity_map[f"{host}:{pref}"] = verify_parity_group(d, pref, reps=reps)

    for sc in ("s0_freefall", "s1_spheres", "s2_boxes"):
        p1 = root / "smoke_demure" / "oracles" / f"trace_{sc}_PR_n9_s200.npz"
        p2 = root / "smoke_diphtheria" / "oracles" / f"trace_{sc}_PR_n9_s200.npz"
        if p1.exists() and p2.exists():
            a1, a2 = np.load(p1), np.load(p2)
            cross_diffs[sc] = sum(
                int(np.sum(np.asarray(a1[f], dtype=np.float32).view(np.uint32) != np.asarray(a2[f], dtype=np.float32).view(np.uint32)))
                for f in SIX_FIELDS
            )

    for host in ("demure", "diphtheria"):
        tp = root / f"smoke_{host}" / "n64" / "timing_n64_results.json"
        if tp.exists():
            smoke_timing[host] = analyze_timing_suite(tp)
        cp = root / f"smoke_{host}" / "n64" / "cupti_n64_results.json"
        if cp.exists():
            raw_c: object = json.loads(cp.read_text(encoding="utf-8"))
            assert isinstance(raw_c, list)
            recs_c = [TrialRecord.model_validate(x) for x in raw_c]
            smoke_cupti[host] = {
                r.variant: {
                    "status": r.status,
                    "ms_per_step": r.ms_per_step,
                    "final_sha": r.final_six_field_sha256,
                    "cupti": r.cupti.model_dump() if r.cupti is not None else None,
                }
                for r in recs_c
            }
        op = root / f"smoke_{host}" / "n64" / "observe_n64_PR.json"
        if op.exists():
            ro = TrialRecord.model_validate_json(op.read_text(encoding="utf-8"))
            smoke_observe[host] = {
                "status": ro.status,
                "final_sha": ro.final_six_field_sha256,
                "observe": ro.observe.model_dump() if ro.observe is not None else None,
            }

    report: dict[str, object] = {
        "parity": parity_map,
        "cross_host_PR_oracle_bit_diffs": cross_diffs,
        "smoke_timing": smoke_timing,
        "smoke_cupti": smoke_cupti,
        "smoke_observe": smoke_observe,
    }
    txt = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out_json:
        pathlib.Path(args.out_json).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
