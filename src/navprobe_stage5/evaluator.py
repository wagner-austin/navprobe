"""Post-run Stage 5 archive integrity verifier, pairwise bitwise comparator, and seed-level statistical evaluator."""

from __future__ import annotations

import argparse
import pathlib
from typing import Literal

import numpy as np

from navprobe_stage5.cache_audit import CacheChainItem, verify_segment_cache_chain
from navprobe_stage5.compare import (
    bootstrap_stat_95ci,
    compare_array_sets,
    compute_iqr,
    compute_paired_seed_contrast,
    compute_sample_sd,
    load_npz_arrays,
)
from navprobe_stage5.schema import (
    EvalRunRecord,
    FixedWallProductivitySummary,
    PairwiseRlComparison,
    Stage5Contract,
    Stage5VerdictsSummary,
    TrainRunRecord,
    VariantId,
    VariantSeedStatistics,
)
from navprobe_stage5.loops import sha256_file


def _verify_file_digest(out_dir: pathlib.Path, rel: str, expected_sha: str, label: str) -> pathlib.Path:
    p = (out_dir / rel).resolve()
    if not p.is_relative_to(out_dir.resolve()) or not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {rel} under {out_dir}")
    actual = sha256_file(p)
    if actual != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {label} ({rel}): {actual} != {expected_sha}")
    return p


def _find_final_eval(
    eval_records: dict[str, EvalRunRecord],
    source_run_id: str,
    final_update: int,
) -> EvalRunRecord:
    matches = [
        e
        for e in eval_records.values()
        if e.source_run_id == source_run_id and e.checkpoint_update == final_update
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 final eval for {source_run_id} u{final_update:02d}, found {len(matches)}"
        )
    return matches[0]


def _compare_pair(
    *,
    comparison_id: str,
    category: Literal[
        "within_seed_repeat_ALL_W",
        "within_seed_repeat_ALL_PR",
        "within_seed_repeat_NONE_W",
        "cross_variant_ALL_W_vs_ALL_PR",
    ],
    rec_a: TrainRunRecord,
    rec_b: TrainRunRecord,
    eval_a: EvalRunRecord,
    eval_b: EvalRunRecord,
    out_dir: pathlib.Path,
    final_tag: str,
    expect_exact: bool,
) -> PairwiseRlComparison:
    u00_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.checkpoint_rels["u00"])),
        load_npz_arrays(str(out_dir / rec_b.checkpoint_rels["u00"])),
    )
    u01_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.checkpoint_rels["u01"])),
        load_npz_arrays(str(out_dir / rec_b.checkpoint_rels["u01"])),
    )
    uf_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.checkpoint_rels[final_tag])),
        load_npz_arrays(str(out_dir / rec_b.checkpoint_rels[final_tag])),
    )
    roll_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.rollouts_npz_rel)),
        load_npz_arrays(str(out_dir / rec_b.rollouts_npz_rel)),
    )
    eval_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / eval_a.eval_trace_npz_rel)),
        load_npz_arrays(str(out_dir / eval_b.eval_trace_npz_rel)),
    )
    exact_e2e = (
        u00_cmp.exact_match
        and u01_cmp.exact_match
        and uf_cmp.exact_match
        and roll_cmp.exact_match
        and eval_cmp.exact_match
    )
    gap = abs(eval_a.mean_return - eval_b.mean_return)
    passed = exact_e2e if expect_exact else True
    return PairwiseRlComparison(
        comparison_id=comparison_id,
        category=category,
        run_a=rec_a.run_id,
        run_b=rec_b.run_id,
        seed=rec_a.seed,
        expect_exact_match=expect_exact,
        init_checkpoint_cmp=u00_cmp,
        update1_checkpoint_cmp=u01_cmp,
        final_checkpoint_cmp=uf_cmp,
        rollouts_cmp=roll_cmp,
        final_eval_trace_cmp=eval_cmp,
        final_eval_return_a=eval_a.mean_return,
        final_eval_return_b=eval_b.mean_return,
        final_eval_abs_return_gap=gap,
        exact_end_to_end=exact_e2e,
        passed=passed,
    )


def _compute_fixed_wall_productivity(
    *,
    variants: tuple[VariantId, ...],
    train_records: dict[str, TrainRunRecord],
    seeds: tuple[int, ...],
) -> FixedWallProductivitySummary:
    """Extract strictly separate fixed-wall productivity at median ALL_PR wall budget (r0 seeds)."""
    pr_walls = [
        r.timing.total_train_wall_s
        for r in train_records.values()
        if r.variant == "ALL_PR" and r.repeat == "r0"
    ]
    budget_s = float(np.median(np.asarray(pr_walls, dtype=np.float64)))
    med_upds: dict[VariantId, float] = {}
    med_rets: dict[VariantId, float | None] = {}
    for var in variants:
        upds_at_b: list[float] = []
        rets_at_b: list[float] = []
        for s in seeds:
            rec = next(
                r
                for r in train_records.values()
                if r.variant == var and r.seed == s and r.repeat == "r0"
            )
            completed = [u for u in rec.update_summaries if u.cumulative_train_wall_s <= budget_s]
            upds_at_b.append(float(len(completed)))
            if completed and completed[-1].mean_episode_return is not None:
                rets_at_b.append(completed[-1].mean_episode_return)
        med_upds[var] = float(np.median(np.asarray(upds_at_b, dtype=np.float64)))
        med_rets[var] = (
            float(np.median(np.asarray(rets_at_b, dtype=np.float64))) if rets_at_b else None
        )
    return FixedWallProductivitySummary(
        wall_budget_s=budget_s,
        median_updates_completed_by_variant=med_upds,
        median_train_return_at_budget_by_variant=med_rets,
    )


def evaluate_stage5_archive(
    *,
    contract_path: pathlib.Path,
    out_dir: pathlib.Path,
    verify_cache_chains: bool = True,
) -> Stage5VerdictsSummary:
    """Verify full Stage 5 archive integrity, bitwise exactness, and seed-level statistical summary."""
    contract_sha = sha256_file(contract_path)
    contract = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))

    train_records: dict[str, TrainRunRecord] = {}
    for plan in contract.planned_train_runs:
        rp = out_dir / "runs" / plan.run_id / "run_record.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing train run_record.json: {rp}")
        rec = TrainRunRecord.model_validate_json(rp.read_text(encoding="utf-8"))
        if rec.contract_sha256 != contract_sha:
            raise ValueError(f"Contract SHA mismatch in {plan.run_id}")
        if rec.harness_source_manifest_sha256 != contract.harness_source_manifest_sha256:
            raise ValueError(f"Harness manifest SHA mismatch in {plan.run_id}")
        _verify_file_digest(out_dir, rec.rollouts_npz_rel, rec.rollouts_npz_sha256, f"{plan.run_id}.rollouts")
        _verify_file_digest(out_dir, rec.metrics_npz_rel, rec.metrics_npz_sha256, f"{plan.run_id}.metrics")
        for upd_idx in contract.env.checkpoint_updates:
            tag = f"u{upd_idx:02d}"
            if tag not in rec.checkpoint_rels or tag not in rec.checkpoint_sha256s:
                raise ValueError(f"Missing checkpoint {tag} in {plan.run_id}")
            _verify_file_digest(
                out_dir, rec.checkpoint_rels[tag], rec.checkpoint_sha256s[tag], f"{plan.run_id}.{tag}"
            )
        train_records[plan.run_id] = rec

    eval_records: dict[str, EvalRunRecord] = {}
    for eplan in contract.planned_eval_runs:
        ep = out_dir / "evals" / eplan.eval_id / "eval_record.json"
        if not ep.is_file():
            raise FileNotFoundError(f"Missing eval eval_record.json: {ep}")
        erec = EvalRunRecord.model_validate_json(ep.read_text(encoding="utf-8"))
        if erec.contract_sha256 != contract_sha:
            raise ValueError(f"Contract SHA mismatch in {eplan.eval_id}")
        if erec.eval_frozen_init_sha256 != contract.env.eval_frozen_init_sha256:
            raise ValueError(f"Frozen eval init SHA mismatch in {eplan.eval_id}")
        src = train_records[eplan.source_run_id]
        ckpt_tag = f"u{eplan.checkpoint_update:02d}"
        if erec.checkpoint_sha256 != src.checkpoint_sha256s[ckpt_tag]:
            raise ValueError(
                f"Eval {eplan.eval_id} checkpoint_sha256 disagrees with {eplan.source_run_id}.{ckpt_tag}"
            )
        _verify_file_digest(
            out_dir, erec.eval_trace_npz_rel, erec.eval_trace_npz_sha256, f"{eplan.eval_id}.trace"
        )
        eval_records[eplan.eval_id] = erec

    if verify_cache_chains:
        host = contract.host_limits.host
        for seg in ("seg1_none_and_pr", "seg2_all_w"):
            seg_plans = sorted(
                [p for p in contract.planned_train_runs if p.segment == seg],
                key=lambda p: p.run_order,
            )
            items = [
                CacheChainItem(
                    order=p.run_order,
                    item_id=p.run_id,
                    cache_run_id=train_records[p.run_id].cache_run_id,
                    cache_cohort_id=p.cache_cohort_id,
                    cache_role=p.cache_role,
                    xdg_init_entries=train_records[p.run_id].xdg_cache_init_entries,
                    cuda_init_entries=train_records[p.run_id].cuda_cache_init_entries,
                    xdg_pre_sha256=train_records[p.run_id].xdg_cache_pre_sha256,
                    cuda_pre_sha256=train_records[p.run_id].cuda_cache_pre_sha256,
                    xdg_pre_manifest_rel=train_records[p.run_id].xdg_cache_pre_manifest_rel,
                    cuda_pre_manifest_rel=train_records[p.run_id].cuda_cache_pre_manifest_rel,
                )
                for p in seg_plans
            ]
            verify_segment_cache_chain(
                segment_name=seg,
                host_name=host,
                items=items,
                out_dir=out_dir,
                expected_contract_sha256=contract_sha,
            )
        eval_plans = sorted(contract.planned_eval_runs, key=lambda p: p.eval_order)
        e_items = [
            CacheChainItem(
                order=p.eval_order,
                item_id=p.eval_id,
                cache_run_id=eval_records[p.eval_id].cache_run_id,
                cache_cohort_id=p.cache_cohort_id,
                cache_role=p.cache_role,
                xdg_init_entries=eval_records[p.eval_id].xdg_cache_init_entries,
                cuda_init_entries=eval_records[p.eval_id].cuda_cache_init_entries,
                xdg_pre_sha256=eval_records[p.eval_id].xdg_cache_pre_sha256,
                cuda_pre_sha256=eval_records[p.eval_id].cuda_cache_pre_sha256,
                xdg_pre_manifest_rel=eval_records[p.eval_id].xdg_cache_pre_manifest_rel,
                cuda_pre_manifest_rel=eval_records[p.eval_id].cuda_cache_pre_manifest_rel,
            )
            for p in eval_plans
        ]
        verify_segment_cache_chain(
            segment_name="seg3_heldout_eval",
            host_name=host,
            items=e_items,
            out_dir=out_dir,
            expected_contract_sha256=contract_sha,
        )

    by_key: dict[tuple[VariantId, int, str], TrainRunRecord] = {
        (r.variant, r.seed, r.repeat): r for r in train_records.values()
    }
    final_upd = contract.env.num_updates
    final_tag = f"u{final_upd:02d}"
    comparisons: list[PairwiseRlComparison] = []

    repeat_specs: tuple[
        tuple[
            VariantId,
            Literal[
                "within_seed_repeat_ALL_W",
                "within_seed_repeat_ALL_PR",
                "within_seed_repeat_NONE_W",
            ],
            bool,
        ],
        ...,
    ] = (
        ("ALL_W", "within_seed_repeat_ALL_W", True),
        ("ALL_PR", "within_seed_repeat_ALL_PR", True),
        ("NONE_W", "within_seed_repeat_NONE_W", False),
    )
    for seed in contract.training_seeds:
        for v_id, c_id, expect in repeat_specs:
            ra = by_key[(v_id, seed, "r0")]
            rb = by_key[(v_id, seed, "r1")]
            comparisons.append(
                _compare_pair(
                    comparison_id=f"{v_id}_s{seed}_r0_vs_r1",
                    category=c_id,
                    rec_a=ra,
                    rec_b=rb,
                    eval_a=_find_final_eval(eval_records, ra.run_id, final_upd),
                    eval_b=_find_final_eval(eval_records, rb.run_id, final_upd),
                    out_dir=out_dir,
                    final_tag=final_tag,
                    expect_exact=expect,
                )
            )
        ra_w = by_key[("ALL_W", seed, "r0")]
        ra_pr = by_key[("ALL_PR", seed, "r0")]
        comparisons.append(
            _compare_pair(
                comparison_id=f"ALL_W_vs_ALL_PR_s{seed}_r0",
                category="cross_variant_ALL_W_vs_ALL_PR",
                rec_a=ra_w,
                rec_b=ra_pr,
                eval_a=_find_final_eval(eval_records, ra_w.run_id, final_upd),
                eval_b=_find_final_eval(eval_records, ra_pr.run_id, final_upd),
                out_dir=out_dir,
                final_tag=final_tag,
                expect_exact=True,
            )
        )

    variant_stats: dict[VariantId, VariantSeedStatistics] = {}
    for v_idx, var in enumerate(contract.variants):
        r0_rets = tuple(
            _find_final_eval(eval_records, by_key[(var, s, "r0")].run_id, final_upd).mean_return
            for s in contract.training_seeds
        )
        r1_rets = tuple(
            _find_final_eval(eval_records, by_key[(var, s, "r1")].run_id, final_upd).mean_return
            for s in contract.training_seeds
        )
        gaps = tuple(abs(a - b) for a, b in zip(r0_rets, r1_rets, strict=True))
        b_seed = contract.bootstrap_seed + 100 * v_idx
        runs_v = [r for r in train_records.values() if r.variant == var]
        variant_stats[var] = VariantSeedStatistics(
            variant=var,
            n_independent_seeds=len(contract.training_seeds),
            r0_final_eval_returns=r0_rets,
            r1_final_eval_returns=r1_rets,
            within_seed_abs_return_gaps=gaps,
            within_seed_max_abs_gap=max(gaps),
            within_seed_mean_abs_gap=float(np.mean(np.asarray(gaps, dtype=np.float64))),
            between_seed_mean=bootstrap_stat_95ci(
                r0_rets, "mean", num_resamples=contract.bootstrap_resamples, bootstrap_seed=b_seed
            ),
            between_seed_median=bootstrap_stat_95ci(
                r0_rets,
                "median",
                num_resamples=contract.bootstrap_resamples,
                bootstrap_seed=b_seed + 1,
            ),
            between_seed_iqm=bootstrap_stat_95ci(
                r0_rets, "iqm", num_resamples=contract.bootstrap_resamples, bootstrap_seed=b_seed + 2
            ),
            between_seed_sample_sd=compute_sample_sd(r0_rets),
            between_seed_iqr=compute_iqr(r0_rets),
            median_train_wall_s=float(
                np.median([r.timing.total_train_wall_s for r in runs_v])
            ),
            median_sim_step_wall_s=float(
                np.median([r.timing.sim_step_wall_s for r in runs_v])
            ),
            median_ppo_update_wall_s=float(
                np.median([r.timing.ppo_update_wall_s for r in runs_v])
            ),
            median_env_steps_per_sec=float(
                np.median([r.timing.env_steps_per_sec for r in runs_v])
            ),
        )

    contrasts = (
        compute_paired_seed_contrast(
            contrast_id="ALL_W_minus_NONE_W_r0",
            variant_a="ALL_W",
            variant_b="NONE_W",
            returns_a_r0=variant_stats["ALL_W"].r0_final_eval_returns,
            returns_b_r0=variant_stats["NONE_W"].r0_final_eval_returns,
            num_resamples=contract.bootstrap_resamples,
            bootstrap_seed=contract.bootstrap_seed + 1000,
        ),
        compute_paired_seed_contrast(
            contrast_id="ALL_PR_minus_NONE_W_r0",
            variant_a="ALL_PR",
            variant_b="NONE_W",
            returns_a_r0=variant_stats["ALL_PR"].r0_final_eval_returns,
            returns_b_r0=variant_stats["NONE_W"].r0_final_eval_returns,
            num_resamples=contract.bootstrap_resamples,
            bootstrap_seed=contract.bootstrap_seed + 1010,
        ),
        compute_paired_seed_contrast(
            contrast_id="ALL_PR_minus_ALL_W_r0",
            variant_a="ALL_PR",
            variant_b="ALL_W",
            returns_a_r0=variant_stats["ALL_PR"].r0_final_eval_returns,
            returns_b_r0=variant_stats["ALL_W"].r0_final_eval_returns,
            num_resamples=contract.bootstrap_resamples,
            bootstrap_seed=contract.bootstrap_seed + 1020,
        ),
    )

    all_w_rep_ex = sum(
        1 for c in comparisons if c.category == "within_seed_repeat_ALL_W" and c.exact_end_to_end
    )
    all_pr_rep_ex = sum(
        1 for c in comparisons if c.category == "within_seed_repeat_ALL_PR" and c.exact_end_to_end
    )
    cross_ex = sum(
        1 for c in comparisons if c.category == "cross_variant_ALL_W_vs_ALL_PR" and c.exact_end_to_end
    )
    none_ex = sum(
        1 for c in comparisons if c.category == "within_seed_repeat_NONE_W" and c.exact_end_to_end
    )
    none_div = sum(
        1 for c in comparisons if c.category == "within_seed_repeat_NONE_W" and not c.exact_end_to_end
    )

    train_passed = sum(1 for r in train_records.values() if r.passed)
    eval_passed = sum(1 for r in eval_records.values() if r.passed)
    req_exact_ok = (
        train_passed == len(contract.planned_train_runs)
        and eval_passed == len(contract.planned_eval_runs)
        and all(c.passed for c in comparisons)
    )

    s_none = variant_stats["NONE_W"]
    s_allw = variant_stats["ALL_W"]
    s_pr = variant_stats["ALL_PR"]

    summary = Stage5VerdictsSummary(
        contract_sha256=contract_sha,
        harness_source_manifest_sha256=contract.harness_source_manifest_sha256,
        train_runs_expected=len(contract.planned_train_runs),
        train_runs_executed=len(train_records),
        train_runs_passed=train_passed,
        eval_runs_expected=len(contract.planned_eval_runs),
        eval_runs_executed=len(eval_records),
        eval_runs_passed=eval_passed,
        all_w_repeat_exact_count=all_w_rep_ex,
        all_pr_repeat_exact_count=all_pr_rep_ex,
        all_w_vs_all_pr_exact_count=cross_ex,
        none_w_repeat_exact_count=none_ex,
        none_w_repeat_diverged_count=none_div,
        required_exactness_all_passed=req_exact_ok,
        variant_stats=variant_stats,
        paired_seed_contrasts=contrasts,
        fixed_wall_productivity=_compute_fixed_wall_productivity(
            variants=contract.variants,
            train_records=train_records,
            seeds=contract.training_seeds,
        ),
        speedup_all_w_over_all_pr_sim_step=s_allw.median_sim_step_wall_s
        / max(s_pr.median_sim_step_wall_s, 1e-9),
        speedup_all_w_over_all_pr_total_train=s_allw.median_train_wall_s
        / max(s_pr.median_train_wall_s, 1e-9),
        overhead_all_w_over_none_w_total_train=s_allw.median_train_wall_s
        / max(s_none.median_train_wall_s, 1e-9),
        overhead_all_pr_over_none_w_total_train=s_pr.median_train_wall_s
        / max(s_none.median_train_wall_s, 1e-9),
        pairwise_comparisons=tuple(comparisons),
    )
    out_path = out_dir / "stage5_verdicts.json"
    out_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate and verify a frozen Stage 5 archive.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    summary = evaluate_stage5_archive(
        contract_path=args.contract,
        out_dir=args.out_dir,
        verify_cache_chains=True,
    )
    print(
        f"STAGE5_EVAL passed={summary.required_exactness_all_passed} "
        f"ALL_W_rep={summary.all_w_repeat_exact_count}/5 "
        f"ALL_PR_rep={summary.all_pr_repeat_exact_count}/5 "
        f"ALL_W_vs_PR={summary.all_w_vs_all_pr_exact_count}/5 "
        f"NONE_W_div={summary.none_w_repeat_diverged_count}/5"
    )
    return 0 if summary.required_exactness_all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
