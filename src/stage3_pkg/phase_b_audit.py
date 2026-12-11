"""Fail-closed Stage 3A Phase B auditor (v7_2): exact universes, duplicate rejection, gate emission, dual timing CIs."""

from __future__ import annotations

import argparse, json, math, pathlib, random, statistics, sys
from typing import Literal

from stage3_pkg.comparator import compare_traces_bitwise
from stage3_pkg.gate_validators import verify_record_integrity, verify_track31_summary
from stage3_pkg.phase_b_schema import (
    PHASE_B_CUPTI_COUNTS,
    PHASE_B_OBSERVE_VARIANTS,
    PHASE_B_TIMING_BLOCKS,
    PHASE_B_TIMING_SEED,
    PHASE_B_TIMING_SIZES,
    PhaseBLargePreflightGateManifest,
    PhaseBTrialRecord,
    TimingVariantId,
    build_randomized_block_schedule,
    final_seven_field_sha256_from_trace_npz,
)
from stage3_pkg.phase_b_validate import rollout_gate_cell_key, validate_phase_b_trial, verify_phase_b_gate_manifest
from stage3_pkg.provenance import sha256_file, verify_approved_package_and_closure
from stage3_pkg.schema import (
    APPROVED_V6_2_PREFLIGHT_PINS,
    APPROVED_V7_1_LARGE_GATE_SHA256,
    APPROVED_V7_1_PREFLIGHT_LARGE_PINS,
    TRACK31_PHASE_B_SUMMARY_SPECS,
    ApprovedPackagePins,
    BitwiseComparisonRecord,
    RolloutRecord,
    SceneId,
)

SCENES_ALL: tuple[SceneId, ...] = ("sharpa_wave", "unitree_g1_with_hands")
SM86_HOSTS: tuple[str, ...] = ("diphtheria", "demure")
T_CRIT_DF9_95: float = 2.2621571627409915


def _paired_log_ratio_t_ci(ratios: list[float]) -> dict[str, float]:
    """Primary comparability estimator: geometric mean of paired ratios + Student-t 95% CI on log(A/B) (df=9)."""
    logs = [math.log(r) for r in ratios]
    mean_l = float(statistics.fmean(logs))
    sd_l = float(statistics.stdev(logs)) if len(logs) > 1 else 0.0
    half = T_CRIT_DF9_95 * sd_l / math.sqrt(float(len(logs)))
    return {
        "geom_mean": round(math.exp(mean_l), 5),
        "ci95_lo": round(math.exp(mean_l - half), 5),
        "ci95_hi": round(math.exp(mean_l + half), 5),
    }


def _paired_median_boot_ci(ratios: list[float], n_boot: int = 10_000, seed: int = 20261211) -> dict[str, float]:
    """Secondary exploratory estimator: median of paired per-block ratios + 10k deterministic percentile bootstrap."""
    med = float(statistics.median(ratios))
    rng = random.Random(seed)
    n = len(ratios)
    boots: list[float] = []
    for _ in range(n_boot):
        sample = [ratios[rng.randrange(n)] for _ in range(n)]
        boots.append(float(statistics.median(sample)))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    return {"median": round(med, 5), "ci95_lo": round(lo, 5), "ci95_hi": round(hi, 5)}


def _iqr(vals: list[float]) -> float:
    q = statistics.quantiles(sorted(vals), n=4, method="inclusive")
    return round(float(q[2] - q[0]), 5)


def _load_rollouts(base_dir: pathlib.Path) -> list[tuple[pathlib.Path, RolloutRecord]]:
    out: list[tuple[pathlib.Path, RolloutRecord]] = []
    if not base_dir.exists():
        return out
    for p in sorted(base_dir.rglob("*_record.json")):
        rec = RolloutRecord.model_validate_json(p.read_text(encoding="utf-8"))
        out.append((p, rec))
    return out


def _compare_pair(
    label: str,
    pa: pathlib.Path,
    ra: RolloutRecord,
    pb: pathlib.Path,
    rb: RolloutRecord,
    scene: SceneId,
    steps: int,
    env_ids: tuple[int, ...] | None = None,
    kind: Literal["determinism_check", "control_mode_diff_diagnostic"] = "determinism_check",
) -> BitwiseComparisonRecord:
    return compare_traces_bitwise(
        label=label,
        trace_a_path=pa.parent / ra.trace_npz_rel,
        trace_b_path=pb.parent / rb.trace_npz_rel,
        inputs_a_path=pa.parent / ra.inputs_npz_rel,
        inputs_b_path=pb.parent / rb.inputs_npz_rel,
        ctrl_a_path=pa.parent / ra.ctrl_npy_rel,
        ctrl_b_path=pb.parent / rb.ctrl_npy_rel,
        env_ids=env_ids,
        comparison_kind=kind,
        expected_scene=scene,
        expected_steps=steps,
    )


def audit_track31_amp0(phase_b_dir: pathlib.Path, pins: ApprovedPackagePins) -> tuple[dict[str, object], list[str]]:
    errs: list[str] = []
    shas: dict[str, str] = {}
    t31_dir = phase_b_dir / "track31_amp0"
    found = sorted(t31_dir.rglob("track31_*_summary.json")) if t31_dir.exists() else []
    extra = [p.name for p in found if p.name not in TRACK31_PHASE_B_SUMMARY_SPECS]
    if extra:
        errs.append(f"track31_amp0:extra_summaries:{extra}")
    for stem in TRACK31_PHASE_B_SUMMARY_SPECS:
        matches = [p for p in found if p.name == stem]
        if len(matches) != 1:
            errs.append(f"track31_amp0:missing_or_dup:{stem}:{len(matches)}")
            continue
        td = json.loads(matches[0].read_text(encoding="utf-8"))
        t_errs = verify_track31_summary(td, matches[0], pins)
        errs.extend(t_errs)
        if not t_errs:
            shas[stem] = sha256_file(matches[0])
    return {"verified_summaries": shas, "expected_count": len(TRACK31_PHASE_B_SUMMARY_SPECS)}, errs


def audit_track32(
    phase_b_dir: pathlib.Path,
    pins: ApprovedPackagePins,
    root_dir: pathlib.Path,
) -> tuple[dict[str, object], list[str]]:
    errs: list[str] = []
    rows = _load_rollouts(phase_b_dir / "track32")
    by_key: dict[tuple[str, SceneId, str, str, int, str, int], tuple[pathlib.Path, RolloutRecord]] = {}
    for p, rec in rows:
        errs.extend(verify_record_integrity(p.parent, rec, pins, root_dir=root_dir, require_xml_recompute=True))
        h = rec.host.split(".")[0]
        ptag = "perm" if rec.perm is not None else "id"
        k = (h, rec.scene, rec.det_mode, rec.variant, rec.nworld, ptag, rec.rep)
        if k in by_key:
            errs.append(f"track32:duplicate_key:{k}")
            continue
        by_key[k] = (p, rec)

    expected_keys: set[tuple[str, SceneId, str, str, int, str, int]] = set()
    for scene in SCENES_ALL:
        for det in ("ALL", "NONE"):
            for r in (0, 1, 2):
                expected_keys.add(("lavender", scene, det, "W", 1, "id", r))
        for h in SM86_HOSTS:
            for n in (1, 9, 33):
                for det in ("ALL", "NONE"):
                    for r in (0, 1, 2):
                        expected_keys.add((h, scene, det, "W", n, "id", r))
            for var in ("U", "PR"):
                expected_keys.add((h, scene, "ALL", var, 33, "id", 0))

    missing = sorted(expected_keys - set(by_key.keys()))
    extra = sorted(set(by_key.keys()) - expected_keys)
    if missing:
        errs.append(f"track32:missing_cells:{len(missing)}:{missing[:5]}")
    if extra:
        errs.append(f"track32:extra_cells:{len(extra)}:{extra[:5]}")

    comps: list[BitwiseComparisonRecord] = []
    none_rep_diffs: list[dict[str, object]] = []
    if not missing and not extra:
        for scene in SCENES_ALL:
            steps = 600 if scene == "sharpa_wave" else 100
            for h, ns in (("lavender", (1,)), ("diphtheria", (1, 9, 33)), ("demure", (1, 9, 33))):
                for n in ns:
                    pa0, ra0 = by_key[(h, scene, "ALL", "W", n, "id", 0)]
                    for r in (1, 2):
                        pr, rr = by_key[(h, scene, "ALL", "W", n, "id", r)]
                        comps.append(_compare_pair(f"t32_all_rep:{h}:{scene}:n{n}:r0_vs_r{r}", pa0, ra0, pr, rr, scene, steps))
                    pn0, rn0 = by_key[(h, scene, "NONE", "W", n, "id", 0)]
                    for r in (1, 2):
                        pnr, rnr = by_key[(h, scene, "NONE", "W", n, "id", r)]
                        c_none = _compare_pair(
                            f"t32_none_rep:{h}:{scene}:n{n}:r0_vs_r{r}",
                            pn0,
                            rn0,
                            pnr,
                            rnr,
                            scene,
                            steps,
                            kind="control_mode_diff_diagnostic",
                        )
                        comps.append(c_none)
                        none_rep_diffs.append(
                            {
                                "label": c_none.label,
                                "byte_match": c_none.byte_match,
                                "total_bit_diffs": c_none.total_bit_diffs,
                                "contact_pair_diffs": c_none.per_env_contact_pair_multiset_diffs,
                            }
                        )
                if 9 in ns:
                    p1, r1 = by_key[(h, scene, "ALL", "W", 1, "id", 0)]
                    p9, r9 = by_key[(h, scene, "ALL", "W", 9, "id", 0)]
                    comps.append(_compare_pair(f"t32_batch:{h}:{scene}:n1_vs_n9", p1, r1, p9, r9, scene, steps, env_ids=(0,)))
                if 33 in ns:
                    p9, r9 = by_key[(h, scene, "ALL", "W", 9, "id", 0)]
                    p33, r33 = by_key[(h, scene, "ALL", "W", 33, "id", 0)]
                    comps.append(
                        _compare_pair(
                            f"t32_batch:{h}:{scene}:n9_vs_n33", p9, r9, p33, r33, scene, steps, env_ids=tuple(range(9))
                        )
                    )
                    for var in ("U", "PR"):
                        pv, rv = by_key[(h, scene, "ALL", var, 33, "id", 0)]
                        comps.append(_compare_pair(f"t32_ov:{h}:{scene}:n33:W_vs_{var}", p33, r33, pv, rv, scene, steps))
            pl1, rl1 = by_key[("lavender", scene, "ALL", "W", 1, "id", 0)]
            pd1, rd1 = by_key[("diphtheria", scene, "ALL", "W", 1, "id", 0)]
            comps.append(_compare_pair(f"t32_xarch_samedrv:lav_vs_diph:{scene}:n1", pl1, rl1, pd1, rd1, scene, steps))
            for n in (1, 9, 33):
                vars_n: tuple[str, ...] = ("W", "U", "PR") if n == 33 else ("W",)
                for var in vars_n:
                    pm, rm = by_key[("demure", scene, "ALL", var, n, "id", 0)]
                    pd, rd = by_key[("diphtheria", scene, "ALL", var, n, "id", 0)]
                    comps.append(_compare_pair(f"t32_xhost:dem_vs_diph:{scene}:n{n}:{var}", pm, rm, pd, rd, scene, steps))

    det_comps = [c for c in comps if c.comparison_kind == "determinism_check"]
    for c in det_comps:
        if not c.valid_match or c.total_bit_diffs != 0 or not c.contacts_match:
            errs.append(f"track32:det_cmp_failed:{c.label}:diffs={c.total_bit_diffs}:reasons={c.rejection_reasons}")
    return {
        "cell_count": len(by_key),
        "expected_cell_count": len(expected_keys),
        "det_comparisons": len(det_comps),
        "det_comparisons_passed": sum(1 for c in det_comps if c.valid_match),
        "det_total_scalar_comparisons": sum(c.total_scalar_comparisons for c in det_comps),
        "none_repeatability_diagnostics": none_rep_diffs,
    }, errs


def audit_preflight_large(
    phase_b_dir: pathlib.Path,
    pins: ApprovedPackagePins,
    root_dir: pathlib.Path,
) -> tuple[
    dict[str, object],
    dict[tuple[str, SceneId, int, str], str],
    dict[tuple[str, SceneId, int, str], str],
    PhaseBLargePreflightGateManifest,
    list[str],
]:
    errs: list[str] = []
    rows = _load_rollouts(phase_b_dir / "preflight_large")
    by_key: dict[tuple[str, SceneId, int, str], tuple[pathlib.Path, RolloutRecord]] = {}
    final_shas: dict[tuple[str, SceneId, int, str], str] = {}
    rec_shas: dict[tuple[str, SceneId, int, str], str] = {}
    gate_rec_shas: dict[str, str] = {}
    gate_trace_shas: dict[str, str] = {}
    gate_final_shas: dict[str, str] = {}

    for p, rec in rows:
        errs.extend(verify_record_integrity(p.parent, rec, pins, root_dir=root_dir, require_xml_recompute=True))
        h = rec.host.split(".")[0]
        k = (h, rec.scene, rec.nworld, rec.variant)
        if k in by_key:
            errs.append(f"preflight_large:duplicate_key:{k}")
            continue
        by_key[k] = (p, rec)
        r_sha = sha256_file(p)
        rec_shas[k] = r_sha
        ck = rollout_gate_cell_key(h, rec.scene, rec.nworld, rec.variant)
        gate_rec_shas[ck] = r_sha
        trace_p = p.parent / rec.trace_npz_rel
        if trace_p.exists():
            gate_trace_shas[ck] = sha256_file(trace_p)
            f_sha = final_seven_field_sha256_from_trace_npz(trace_p, 50, expected_scene=rec.scene, expected_nworld=rec.nworld)
            final_shas[k] = f_sha
            gate_final_shas[ck] = f_sha

    expected_keys: set[tuple[str, SceneId, int, str]] = {
        (h, sc, PHASE_B_TIMING_SIZES[sc][1], var)
        for h in SM86_HOSTS
        for sc in SCENES_ALL
        for var in ("W", "U", "PR")
    }
    missing = sorted(expected_keys - set(by_key.keys()))
    extra = sorted(set(by_key.keys()) - expected_keys)
    if missing:
        errs.append(f"preflight_large:missing_cells:{missing}")
    if extra:
        errs.append(f"preflight_large:extra_cells:{extra}")

    comps: list[BitwiseComparisonRecord] = []
    if not missing and not extra:
        for sc in SCENES_ALL:
            n = PHASE_B_TIMING_SIZES[sc][1]
            for h in SM86_HOSTS:
                pw, rw = by_key[(h, sc, n, "W")]
                for var in ("U", "PR"):
                    pv, rv = by_key[(h, sc, n, var)]
                    comps.append(_compare_pair(f"pflarge:{h}:{sc}:n{n}:W_vs_{var}", pw, rw, pv, rv, sc, 50))
            for var in ("W", "U", "PR"):
                pm, rm = by_key[("demure", sc, n, var)]
                pd, rd = by_key[("diphtheria", sc, n, var)]
                comps.append(_compare_pair(f"pflarge:xhost:{sc}:n{n}:{var}", pm, rm, pd, rd, sc, 50))
    for c in comps:
        if not c.valid_match or c.total_bit_diffs != 0 or not c.contacts_match:
            errs.append(f"preflight_large:cmp_failed:{c.label}:diffs={c.total_bit_diffs}:reasons={c.rejection_reasons}")

    gate_manifest = PhaseBLargePreflightGateManifest(
        approved_pins=pins,
        expected_cell_count=len(expected_keys),
        unique_rollout_count=len(by_key),
        comparison_count=len(comps),
        comparisons_passed=sum(1 for c in comps if c.valid_match),
        rollout_record_shas=dict(sorted(gate_rec_shas.items())),
        trace_npz_shas=dict(sorted(gate_trace_shas.items())),
        final_seven_field_shas=dict(sorted(gate_final_shas.items())),
        overall_passed=(len(errs) == 0 and len(by_key) == 12 and len(comps) == 14),
    )
    return (
        {
            "cell_count": len(by_key),
            "expected_cell_count": len(expected_keys),
            "comparisons": len(comps),
            "comparisons_passed": sum(1 for c in comps if c.valid_match),
            "total_scalar_comparisons": sum(c.total_scalar_comparisons for c in comps),
        },
        final_shas,
        rec_shas,
        gate_manifest,
        errs,
    )


def audit_timing_cupti_observe(
    phase_b_dir: pathlib.Path,
    pins: ApprovedPackagePins,
    expected_final_shas: dict[tuple[str, SceneId, int, str], str],
    expected_preflight_rec_shas: dict[tuple[str, SceneId, int, str], str],
    expected_gate_shas_by_size: dict[int, str],
    size_filter: str = "all",
    root_dir: pathlib.Path | None = None,
) -> tuple[dict[str, object], list[str]]:
    errs: list[str] = []
    sizes_by_scene: list[tuple[SceneId, int]] = []
    for sc in SCENES_ALL:
        n_s, n_l = PHASE_B_TIMING_SIZES[sc]
        if size_filter in ("64", "all"):
            sizes_by_scene.append((sc, n_s))
        if size_filter in ("large", "all"):
            sizes_by_scene.append((sc, n_l))

    # 1. Timing exact universe + duplicate rejection before insertion
    exp_t_keys: dict[tuple[str, SceneId, int, int, TimingVariantId], int] = {}
    for h in SM86_HOSTS:
        for sc, n in sizes_by_scene:
            for b_id, pos, tv in build_randomized_block_schedule(h, sc, n, PHASE_B_TIMING_BLOCKS, PHASE_B_TIMING_SEED):
                exp_t_keys[(h, sc, n, b_id, tv)] = pos

    t_dir = phase_b_dir / "timing"
    t_records: dict[tuple[str, SceneId, int, int, TimingVariantId], PhaseBTrialRecord] = {}
    if t_dir.exists():
        for p in sorted(t_dir.rglob("timing_*.json")):
            rec = PhaseBTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            h = rec.host.split(".")[0]
            errs.extend(
                validate_phase_b_trial(
                    rec,
                    p,
                    "timing",
                    pins,
                    expected_final_shas,
                    expected_preflight_rec_shas,
                    expected_gate_shas_by_size,
                    f"timing:{p.name}",
                    root_dir=root_dir,
                )
            )
            tk = (h, rec.scene, rec.nworld, rec.block_id, rec.timing_variant)
            if tk in t_records:
                errs.append(f"timing:duplicate_key:{tk}:{p.name}")
                continue
            if tk not in exp_t_keys:
                errs.append(f"timing:out_of_scope_key:{tk}:{p.name}")
                continue
            if rec.order_in_block != exp_t_keys[tk] or rec.schedule_seed != PHASE_B_TIMING_SEED or rec.rep != rec.block_id:
                errs.append(f"timing:schedule_mismatch:{tk}:{p.name}")
            t_records[tk] = rec

    missing_t = sorted(set(exp_t_keys.keys()) - set(t_records.keys()))
    if missing_t:
        errs.append(f"timing:missing_keys:{len(missing_t)}:{missing_t[:5]}")

    timing_summaries: dict[str, object] = {}
    if not missing_t:
        for h in SM86_HOSTS:
            for sc, n in sizes_by_scene:
                by_v: dict[TimingVariantId, list[float]] = {
                    tv: [t_records[(h, sc, n, b, tv)].ms_per_step for b in range(PHASE_B_TIMING_BLOCKS)]
                    for tv in ("NONE_W", "ALL_W", "ALL_U", "ALL_PR")
                }
                med_v = {tv: float(statistics.median(vs)) for tv, vs in by_v.items()}
                pairs: dict[str, tuple[TimingVariantId, TimingVariantId]] = {
                    "ALL_W_over_NONE_W": ("ALL_W", "NONE_W"),
                    "ALL_W_over_ALL_PR": ("ALL_W", "ALL_PR"),
                    "ALL_U_over_ALL_PR": ("ALL_U", "ALL_PR"),
                    "ALL_PR_over_NONE_W": ("ALL_PR", "NONE_W"),
                    "ALL_U_over_ALL_W": ("ALL_U", "ALL_W"),
                }
                ratio_stats: dict[str, object] = {}
                for rname, (va, vb) in pairs.items():
                    rs = [by_v[va][b] / by_v[vb][b] for b in range(PHASE_B_TIMING_BLOCKS)]
                    ratio_stats[rname] = {
                        "paired_log_ratio_t_ci95": _paired_log_ratio_t_ci(rs),
                        "paired_median_ratio_boot_ci95": _paired_median_boot_ci(rs),
                        "ratio_of_medians": round(med_v[va] / med_v[vb], 5),
                        "paired_block_ratios": [round(x, 6) for x in rs],
                    }
                timing_summaries[f"{h}:{sc}:n{n}"] = {
                    "ms_per_step_median_iqr": {
                        tv: {"median": round(med_v[tv], 5), "iqr": _iqr(vs)} for tv, vs in by_v.items()
                    },
                    "ratios": ratio_stats,
                }

    def _collect_aux(
        track_name: Literal["cupti", "observe"],
        exp_keys: set[tuple[str, SceneId, int, TimingVariantId, int]],
    ) -> dict[tuple[str, SceneId, int, TimingVariantId, int], PhaseBTrialRecord]:
        sub_d = phase_b_dir / track_name
        recs: dict[tuple[str, SceneId, int, TimingVariantId, int], PhaseBTrialRecord] = {}
        if sub_d.exists():
            for p in sorted(sub_d.rglob(f"{track_name}_*.json")):
                rec = PhaseBTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
                h = rec.host.split(".")[0]
                errs.extend(
                    validate_phase_b_trial(
                        rec, p, track_name, pins, expected_final_shas, expected_preflight_rec_shas,
                        expected_gate_shas_by_size, f"{track_name}:{p.name}", root_dir=root_dir,
                    )
                )
                ak = (h, rec.scene, rec.nworld, rec.timing_variant, rec.rep)
                if ak in recs:
                    errs.append(f"{track_name}:duplicate_key:{ak}:{p.name}")
                    continue
                if ak not in exp_keys:
                    errs.append(f"{track_name}:out_of_scope_key:{ak}:{p.name}")
                    continue
                recs[ak] = rec
        miss = sorted(exp_keys - set(recs.keys()))
        if miss:
            errs.append(f"{track_name}:missing_keys:{len(miss)}:{miss[:5]}")
        return recs

    exp_c_keys: set[tuple[str, SceneId, int, TimingVariantId, int]] = {
        (h, sc, n, tv, r)
        for h in SM86_HOSTS for sc, n in sizes_by_scene for tv, cnt in PHASE_B_CUPTI_COUNTS.items() for r in range(cnt)
    }
    c_records = _collect_aux("cupti", exp_c_keys)
    exp_o_keys: set[tuple[str, SceneId, int, TimingVariantId, int]] = {
        (h, sc, n, tv, 0) for h in SM86_HOSTS for sc, n in sizes_by_scene for tv in PHASE_B_OBSERVE_VARIANTS
    }
    o_records = _collect_aux("observe", exp_o_keys)

    return {
        "timing_trial_count": len(t_records),
        "timing_expected_count": len(exp_t_keys),
        "timing_summaries": timing_summaries,
        "cupti_trial_count": len(c_records),
        "cupti_expected_count": len(exp_c_keys),
        "observe_trial_count": len(o_records),
        "observe_expected_count": len(exp_o_keys),
    }, errs


def collect_preflight_anchors(
    pf_dir: pathlib.Path,
    gate_manifest: pathlib.Path,
    root_dir: pathlib.Path,
    pins: ApprovedPackagePins,
    *,
    is_large: bool = False,
) -> tuple[dict[tuple[str, SceneId, int, str], str], dict[tuple[str, SceneId, int, str], str], str, list[str]]:
    final_shas: dict[tuple[str, SceneId, int, str], str] = {}
    rec_shas: dict[tuple[str, SceneId, int, str], str] = {}
    errs: list[str] = []
    gate_sha, gate_rollout_shas = verify_phase_b_gate_manifest(gate_manifest, 256 if is_large else 64, pins)
    exp_pins = (
        (APPROVED_V7_1_PREFLIGHT_LARGE_PINS if gate_sha == APPROVED_V7_1_LARGE_GATE_SHA256 else pins)
        if is_large
        else APPROVED_V6_2_PREFLIGHT_PINS
    )
    tag = "large_anchor" if is_large else "n64_anchor"
    exp_keys = {
        (h, sc, PHASE_B_TIMING_SIZES[sc][1 if is_large else 0], var)
        for h in SM86_HOSTS for sc in SCENES_ALL for var in ("W", "U", "PR")
    }
    for p, rec in _load_rollouts(pf_dir):
        if rec.steps == 50 and rec.det_mode == "ALL":
            h = rec.host.split(".")[0]
            k = (h, rec.scene, rec.nworld, rec.variant)
            if k not in exp_keys:
                continue
            if k in rec_shas:
                errs.append(f"{tag}:duplicate:{k}:{p.name}")
                continue
            r_errs = verify_record_integrity(p.parent, rec, exp_pins, root_dir=root_dir, require_xml_recompute=True)
            if r_errs:
                errs.extend(f"{tag}:{p.name}:{e}" for e in r_errs)
                continue
            r_sha = sha256_file(p)
            ck = rollout_gate_cell_key(h, rec.scene, rec.nworld, rec.variant)
            if gate_rollout_shas.get(ck) != r_sha:
                errs.append(f"{tag}:gate_sha_mismatch:{ck}")
                continue
            rec_shas[k] = r_sha
            final_shas[k] = final_seven_field_sha256_from_trace_npz(
                p.parent / rec.trace_npz_rel, 50, expected_scene=rec.scene, expected_nworld=rec.nworld
            )
    if set(rec_shas.keys()) != exp_keys:
        errs.append(f"{tag}:incomplete_set:got={len(rec_shas)}!=12")
    return final_shas, rec_shas, gate_sha, errs


def collect_n64_anchors(
    n64_dir: pathlib.Path, n64_gate_manifest: pathlib.Path, root_dir: pathlib.Path, pins: ApprovedPackagePins
) -> tuple[dict[tuple[str, SceneId, int, str], str], dict[tuple[str, SceneId, int, str], str], str, list[str]]:
    return collect_preflight_anchors(n64_dir, n64_gate_manifest, root_dir, pins, is_large=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed Stage 3A Phase B auditor (v7_2)")
    ap.add_argument("--root-dir", type=pathlib.Path, default=pathlib.Path("/home/corvis/scratch/navprobe-stage3"))
    ap.add_argument("--phase-b-dir", type=pathlib.Path, required=True)
    ap.add_argument("--n64-preflight-dir", type=pathlib.Path, default=None)
    ap.add_argument("--n64-gate-manifest", type=pathlib.Path, default=None)
    ap.add_argument("--large-preflight-dir", type=pathlib.Path, default=None)
    ap.add_argument("--large-gate-manifest", type=pathlib.Path, default=None)
    ap.add_argument("--sections", choices=("preflight_large", "track31_32", "timing_cupti_observe", "all"), default="all")
    ap.add_argument("--sizes", choices=("64", "large", "all"), default="all")
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    ap.add_argument("--gate-manifest-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    pins = verify_approved_package_and_closure(args.root_dir, "audit", None)
    all_errs: list[str] = []
    report: dict[str, object] = {"sections": args.sections, "pins": pins.model_dump()}
    expected_final_shas: dict[tuple[str, SceneId, int, str], str] = {}
    expected_rec_shas: dict[tuple[str, SceneId, int, str], str] = {}
    expected_gate_shas_by_size: dict[int, str] = {}
    if args.n64_preflight_dir is not None and args.n64_gate_manifest is not None:
        f64, r64, g64, e64 = collect_preflight_anchors(args.n64_preflight_dir, args.n64_gate_manifest, args.root_dir, pins, is_large=False)
        expected_final_shas.update(f64); expected_rec_shas.update(r64); expected_gate_shas_by_size[64] = g64; all_errs.extend(e64)
    if args.large_preflight_dir is not None and args.large_gate_manifest is not None:
        fl, rl, gl, el = collect_preflight_anchors(args.large_preflight_dir, args.large_gate_manifest, args.root_dir, pins, is_large=True)
        expected_final_shas.update(fl); expected_rec_shas.update(rl); expected_gate_shas_by_size[128] = gl; expected_gate_shas_by_size[256] = gl; all_errs.extend(el)

    if args.sections in ("track31_32", "all"):
        t31_rep, t31_errs = audit_track31_amp0(args.phase_b_dir, pins)
        report["track31_amp0"] = t31_rep; all_errs.extend(t31_errs)
        t32_rep, t32_errs = audit_track32(args.phase_b_dir, pins, args.root_dir)
        report["track32"] = t32_rep; all_errs.extend(t32_errs)

    if args.sections in ("preflight_large", "all"):
        pfl_rep, pfl_f, pfl_r, pfl_gate, pfl_errs = audit_preflight_large(args.phase_b_dir, pins, args.root_dir)
        report["preflight_large"] = pfl_rep; expected_final_shas.update(pfl_f); expected_rec_shas.update(pfl_r); all_errs.extend(pfl_errs)
        gate_out = args.gate_manifest_out or args.out_json.with_name(f"{args.out_json.stem}_gate_manifest.json")
        gate_out.parent.mkdir(parents=True, exist_ok=True)
        gate_out.write_text(pfl_gate.model_dump_json(indent=2), encoding="utf-8")
        lg_sha = sha256_file(gate_out)
        expected_gate_shas_by_size[128] = lg_sha; expected_gate_shas_by_size[256] = lg_sha
        report["preflight_large_gate_manifest_sha256"] = lg_sha

    if args.sections in ("timing_cupti_observe", "all"):
        tco_rep, tco_errs = audit_timing_cupti_observe(
            args.phase_b_dir, pins, expected_final_shas, expected_rec_shas, expected_gate_shas_by_size, size_filter=args.sizes, root_dir=args.root_dir
        )
        report["timing_cupti_observe"] = tco_rep; all_errs.extend(tco_errs)

    report["overall_passed"] = len(all_errs) == 0
    report["errors"] = all_errs
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PHASE B AUDIT [{args.sections}]: passed={len(all_errs) == 0} errors={len(all_errs)}", flush=True)
    for e in all_errs[:20]:
        print(f"  ERR: {e}", flush=True)
    return 0 if not all_errs else 2


if __name__ == "__main__":
    sys.exit(main())
