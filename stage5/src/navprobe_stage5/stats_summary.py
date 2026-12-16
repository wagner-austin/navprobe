"""Pairwise RL comparison and retrospective fixed-wall throughput screen helpers for Stage 5 evaluator."""

from __future__ import annotations

import pathlib
from typing import Literal

import numpy as np

from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.schema import (
    ArraySetComparison,
    EvalRunRecord,
    PairwiseRlComparison,
    RetrospectiveFixedWallScreen,
    TrainRunRecord,
    VariantId,
)


_RAGGED_CSR_CONTACT_KEYS: frozenset[str] = frozenset({"contact_geom_flat", "contact_worldid_flat"})


def find_eval_record(
    eval_records: dict[str, EvalRunRecord],
    source_run_id: str,
    ckpt_update: int,
) -> EvalRunRecord:
    matches = [
        e
        for e in eval_records.values()
        if e.source_run_id == source_run_id and e.checkpoint_update == ckpt_update
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 eval for {source_run_id} u{ckpt_update:02d}, found {len(matches)}"
        )
    return matches[0]


def compare_train_eval_pair(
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
    eval_records: dict[str, EvalRunRecord],
    recomputed_eval_means: dict[str, float],
    out_dir: pathlib.Path,
    checkpoint_updates: tuple[int, ...],
    eval_updates: tuple[int, ...],
    final_upd: int,
    expect_exact: bool,
) -> PairwiseRlComparison:
    allow_ragged_csr = (
        _RAGGED_CSR_CONTACT_KEYS
        if (not expect_exact and category == "within_seed_repeat_NONE_W")
        else frozenset()
    )
    ckpt_cmps: dict[str, ArraySetComparison] = {}
    for u in checkpoint_updates:
        tag = f"u{u:02d}"
        ckpt_cmps[tag] = compare_array_sets(
            load_npz_arrays(str(out_dir / rec_a.checkpoint_rels[tag])),
            load_npz_arrays(str(out_dir / rec_b.checkpoint_rels[tag])),
        )
    roll_cmp = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.rollouts_npz_rel)),
        load_npz_arrays(str(out_dir / rec_b.rollouts_npz_rel)),
        allow_ragged_axis0_keys=allow_ragged_csr,
    )
    eval_cmps: dict[str, ArraySetComparison] = {}
    for eu in eval_updates:
        if eu == 0:
            continue
        ea = find_eval_record(eval_records, rec_a.run_id, eu)
        eb = find_eval_record(eval_records, rec_b.run_id, eu)
        eval_cmps[f"u{eu:02d}"] = compare_array_sets(
            load_npz_arrays(str(out_dir / ea.eval_trace_npz_rel)),
            load_npz_arrays(str(out_dir / eb.eval_trace_npz_rel)),
            allow_ragged_axis0_keys=allow_ragged_csr,
        )
    ea_final = find_eval_record(eval_records, rec_a.run_id, final_upd)
    eb_final = find_eval_record(eval_records, rec_b.run_id, final_upd)
    ret_a = recomputed_eval_means[ea_final.eval_id]
    ret_b = recomputed_eval_means[eb_final.eval_id]

    exact_e2e = (
        all(c.exact_match for c in ckpt_cmps.values())
        and roll_cmp.exact_match
        and all(c.exact_match for c in eval_cmps.values())
    )
    return PairwiseRlComparison(
        comparison_id=comparison_id,
        category=category,
        run_a=rec_a.run_id,
        run_b=rec_b.run_id,
        seed=rec_a.seed,
        expect_exact_match=expect_exact,
        checkpoint_cmps=ckpt_cmps,
        rollouts_cmp=roll_cmp,
        eval_trace_cmps=eval_cmps,
        final_eval_return_a=ret_a,
        final_eval_return_b=ret_b,
        final_eval_abs_return_gap=abs(ret_a - ret_b),
        exact_end_to_end=exact_e2e,
        passed=(exact_e2e if expect_exact else True),
    )


def compute_retrospective_wall_screen(
    *,
    variants: tuple[VariantId, ...],
    train_records: dict[str, TrainRunRecord],
    seeds: tuple[int, ...],
) -> RetrospectiveFixedWallScreen:
    """Retrospective capped throughput screen at data-derived median ALL_PR loop duration (r0 seeds)."""
    pr_walls = [
        r.timing.loop_total_wall_s
        for r in train_records.values()
        if r.variant == "ALL_PR" and r.repeat == "r0"
    ]
    budget_s = float(np.median(np.asarray(pr_walls, dtype=np.float64)))
    med_upds: dict[VariantId, float] = {}
    avail_cnt: dict[VariantId, int] = {}
    miss_cnt: dict[VariantId, int] = {}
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
            completed = [u for u in rec.update_summaries if u.cumulative_loop_wall_s <= budget_s]
            upds_at_b.append(float(len(completed)))
            if completed and completed[-1].mean_episode_return is not None:
                rets_at_b.append(completed[-1].mean_episode_return)
        med_upds[var] = float(np.median(np.asarray(upds_at_b, dtype=np.float64)))
        avail_cnt[var] = len(rets_at_b)
        miss_cnt[var] = len(seeds) - len(rets_at_b)
        med_rets[var] = (
            float(np.median(np.asarray(rets_at_b, dtype=np.float64))) if rets_at_b else None
        )
    return RetrospectiveFixedWallScreen(
        data_derived_wall_budget_s=budget_s,
        median_updates_completed_by_variant=med_upds,
        available_return_seed_count_by_variant=avail_cnt,
        missing_return_seed_count_by_variant=miss_cnt,
        median_train_return_at_budget_by_variant=med_rets,
    )
