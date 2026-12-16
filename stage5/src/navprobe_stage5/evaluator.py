"""Post-run Stage 5 v2 archive integrity verifier, raw recomputation auditor, bitwise comparator, and statistical evaluator."""

from __future__ import annotations

import argparse
import math
import pathlib
from typing import Literal

import numpy as np

from navprobe_stage5.cache_audit import CacheChainItem, verify_segment_cache_chain
from navprobe_stage5.checkpoint_audit import (
    verify_checkpoint_strict_schema,
    verify_telemetry_and_vram_recomputed,
)
from navprobe_stage5.compare import (
    bootstrap_stat_95ci,
    compute_iqr,
    compute_paired_seed_contrast,
    compute_sample_sd,
    load_npz_arrays,
)
from navprobe_stage5.eval_witness import verify_eval_trace_physical_witness
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.provenance_audit import (
    verify_file_digest,
    verify_preflight_receipt_on_disk,
    verify_runtime_provenance_pins,
)
from navprobe_stage5.schema import (
    EvalRunRecord,
    PairwiseRlComparison,
    Stage5Contract,
    Stage5VerdictsSummary,
    TrainRunRecord,
    VariantId,
    VariantSeedStatistics,
)
from navprobe_stage5.sim_backend import resolve_wheel_scene_xml
from navprobe_stage5.stats_summary import (
    compare_train_eval_pair,
    compute_retrospective_wall_screen,
    find_eval_record,
)
from navprobe_stage5.witness import verify_train_rollouts_physical_witness


def evaluate_stage5_archive(
    *,
    contract_path: pathlib.Path,
    out_dir: pathlib.Path,
    assets_root: pathlib.Path | None = None,
    summary_out_path: pathlib.Path | None = None,
    verify_cache_chains: bool = True,
    verify_preflight_receipts: bool = True,
    check_gpu_runtime_pins: bool = True,
) -> Stage5VerdictsSummary:
    """Fail-closed Stage 5 v3 archive audit: identities, preflights, pins, checkpoints, raw recomputation, VRAM, exactness."""
    import mujoco

    contract_sha = sha256_file(contract_path)
    contract = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    assets_dir = assets_root if assets_root is not None else contract_path.parent
    xml_path = resolve_wheel_scene_xml(contract.env)
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    qpos0 = np.asarray(mjm.qpos0, dtype=np.float64)

    eval_init_path = assets_dir / contract.env.eval_frozen_init_rel
    if not eval_init_path.is_file():
        raise FileNotFoundError(f"Missing frozen eval init asset: {eval_init_path}")
    if sha256_file(eval_init_path) != contract.env.eval_frozen_init_sha256:
        raise ValueError(f"Frozen eval init SHA mismatch on {eval_init_path}")
    with np.load(eval_init_path, allow_pickle=False) as zf:
        frozen_init_qp = np.ascontiguousarray(zf["qpos"], dtype=np.float32)
        frozen_init_qv = np.ascontiguousarray(zf["qvel"], dtype=np.float32)

    train_records: dict[str, TrainRunRecord] = {}
    train_health_ok = 0
    for plan in contract.planned_train_runs:
        rp = out_dir / "runs" / plan.run_id / "run_record.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing train run_record.json: {rp}")
        rec = TrainRunRecord.model_validate_json(rp.read_text(encoding="utf-8"))
        # Strict plan-identity binding (reject swapped identity!)
        if (
            rec.run_id != plan.run_id
            or rec.run_order != plan.run_order
            or rec.segment != plan.segment
            or rec.variant != plan.variant
            or rec.seed != plan.seed
            or rec.repeat != plan.repeat
            or rec.cache_cohort_id != plan.cache_cohort_id
            or rec.cache_role != plan.cache_role
        ):
            raise ValueError(f"Train record identity/plan mismatch on {plan.run_id}")
        if rec.contract_sha256 != contract_sha:
            raise ValueError(f"Contract SHA mismatch in {plan.run_id}")
        if rec.harness_source_manifest_sha256 != contract.harness_source_manifest_sha256:
            raise ValueError(f"Harness manifest SHA mismatch in {plan.run_id}")
        if verify_preflight_receipts:
            verify_preflight_receipt_on_disk(
                out_dir=out_dir,
                preflight_rel=rec.preflight_receipt_rel,
                expected_preflight_sha256=rec.preflight_receipt_sha256,
                contract=contract,
                contract_sha256=contract_sha,
                expected_segment=plan.segment,
            )
        verify_runtime_provenance_pins(
            label=plan.run_id,
            prov=rec.runtime_provenance,
            variant=plan.variant,
            contract=contract,
            check_gpu_pins=check_gpu_runtime_pins,
        )
        roll_p = verify_file_digest(out_dir, rec.rollouts_npz_rel, rec.rollouts_npz_sha256, f"{plan.run_id}.rollouts")
        met_p = verify_file_digest(out_dir, rec.metrics_npz_rel, rec.metrics_npz_sha256, f"{plan.run_id}.metrics")
        for upd_idx in contract.env.checkpoint_updates:
            tag = f"u{upd_idx:02d}"
            if tag not in rec.checkpoint_rels or tag not in rec.checkpoint_sha256s:
                raise ValueError(f"Missing checkpoint {tag} in {plan.run_id}")
            ck_p = verify_file_digest(out_dir, rec.checkpoint_rels[tag], rec.checkpoint_sha256s[tag], f"{plan.run_id}.{tag}")
            verify_checkpoint_strict_schema(
                arrays=load_npz_arrays(str(ck_p)),
                update_idx=upd_idx, ppo_cfg=contract.ppo, nworld=contract.env.nworld,
                label=f"{plan.run_id}.{tag}",
            )

        # Recompute telemetry & dual VRAM guard directly from raw numeric fields (never trust booleans!)
        verify_telemetry_and_vram_recomputed(
            label=plan.run_id, limits=contract.host_limits,
            telemetry_pre=rec.telemetry_pre, telemetry_post=rec.telemetry_post,
            vram_guard_post=rec.vram_guard_post, wp_pool_highwater_mib=rec.wp_pool_highwater_mib,
            check_gpu_uuid=check_gpu_runtime_pins,
        )

        # Independently re-audit FULL raw rollouts.npz + metrics.npz + resets + continuity + CPU contact oracle!
        roll_arrs = load_npz_arrays(str(roll_p))
        met_arrs = load_npz_arrays(str(met_p))
        phys = verify_train_rollouts_physical_witness(
            arrays=roll_arrs,
            env_cfg=contract.env,
            reward_cfg=contract.reward,
            ppo_cfg=contract.ppo,
            nworld=contract.env.nworld,
            num_updates=contract.env.num_updates,
            xml_path=xml_path,
            seed=plan.seed,
            qpos0=qpos0,
            expected_total_resets=rec.total_resets,
            expected_final_episode_indices=rec.final_episode_indices,
            expected_update_summaries=rec.update_summaries,
            metrics_npz=met_arrs,
        )
        independent_ok = (
            phys.passed
            and not phys.mj_overflow_summary.has_fatal_or_unknown_or_negative
            and rec.mj_overflow_union == phys.mj_overflow_union
            and rec.mj_overflow_summary == phys.mj_overflow_summary
            and rec.mj_fatal_or_unknown_overflow_union == 0
            and rec.warp_error_union == 0
            and rec.all_finite
        )
        if rec.passed and not independent_ok:
            raise ValueError(
                f"Forged or inconsistent passed=True on {plan.run_id}: "
                f"phys={phys.errors}, mj_ov={rec.mj_overflow_union}, wp_err={rec.warp_error_union}, "
                f"all_fin={rec.all_finite}, vram_post={rec.vram_guard_post.passed}"
            )
        if independent_ok and rec.passed:
            train_health_ok += 1
        train_records[plan.run_id] = rec

    eval_records: dict[str, EvalRunRecord] = {}
    recomputed_eval_means: dict[str, float] = {}
    eval_health_ok = 0
    for eplan in contract.planned_eval_runs:
        ep = out_dir / "evals" / eplan.eval_id / "eval_record.json"
        if not ep.is_file():
            raise FileNotFoundError(f"Missing eval eval_record.json: {ep}")
        erec = EvalRunRecord.model_validate_json(ep.read_text(encoding="utf-8"))
        if (
            erec.eval_id != eplan.eval_id
            or erec.eval_order != eplan.eval_order
            or erec.source_run_id != eplan.source_run_id
            or erec.source_variant != eplan.source_variant
            or erec.source_seed != eplan.source_seed
            or erec.source_repeat != eplan.source_repeat
            or erec.checkpoint_update != eplan.checkpoint_update
            or erec.cache_cohort_id != eplan.cache_cohort_id
            or erec.cache_role != eplan.cache_role
        ):
            raise ValueError(f"Eval record identity/plan mismatch on {eplan.eval_id}")
        if erec.contract_sha256 != contract_sha:
            raise ValueError(f"Contract SHA mismatch in {eplan.eval_id}")
        if erec.harness_source_manifest_sha256 != contract.harness_source_manifest_sha256:
            raise ValueError(f"Harness manifest SHA mismatch in {eplan.eval_id}")
        if erec.eval_frozen_init_sha256 != contract.env.eval_frozen_init_sha256:
            raise ValueError(f"Frozen eval init SHA mismatch in {eplan.eval_id}")
        if verify_preflight_receipts:
            verify_preflight_receipt_on_disk(
                out_dir=out_dir,
                preflight_rel=erec.preflight_receipt_rel,
                expected_preflight_sha256=erec.preflight_receipt_sha256,
                contract=contract,
                contract_sha256=contract_sha,
                expected_segment=eplan.segment,
            )
        verify_runtime_provenance_pins(
            label=eplan.eval_id,
            prov=erec.runtime_provenance,
            variant="ALL_W",
            contract=contract,
            check_gpu_pins=check_gpu_runtime_pins,
        )
        src = train_records[eplan.source_run_id]
        ckpt_tag = f"u{eplan.checkpoint_update:02d}"
        if erec.checkpoint_sha256 != src.checkpoint_sha256s[ckpt_tag]:
            raise ValueError(
                f"Eval {eplan.eval_id} checkpoint_sha256 disagrees with {eplan.source_run_id}.{ckpt_tag}"
            )
        trace_p = verify_file_digest(
            out_dir, erec.eval_trace_npz_rel, erec.eval_trace_npz_sha256, f"{eplan.eval_id}.trace"
        )
        # Recompute eval telemetry & VRAM guard directly from raw numeric fields
        verify_telemetry_and_vram_recomputed(
            label=eplan.eval_id, limits=contract.host_limits,
            telemetry_pre=erec.telemetry_pre, telemetry_post=erec.telemetry_post,
            vram_guard_post=erec.vram_guard_post, wp_pool_highwater_mib=erec.wp_pool_highwater_mib,
            check_gpu_uuid=check_gpu_runtime_pins,
        )
        # Independently recompute all evaluation summaries & CPU contact oracle directly from raw eval_trace.npz!
        trace_arrs = load_npz_arrays(str(trace_p))
        e_phys, rec_mean, rec_med, rec_std, rec_len, rec_tf = verify_eval_trace_physical_witness(
            arrays=trace_arrs,
            env_cfg=contract.env,
            reward_cfg=contract.reward,
            ppo_cfg=contract.ppo,
            nworld=contract.env.eval_nworld,
            xml_path=xml_path,
            expected_init_qpos=frozen_init_qp,
            expected_init_qvel=frozen_init_qv,
        )
        for fname, json_v, raw_v in (
            ("mean_return", erec.mean_return, rec_mean),
            ("median_return", erec.median_return, rec_med),
            ("std_return", erec.std_return, rec_std),
            ("mean_episode_length", erec.mean_episode_length, rec_len),
            ("terminated_fraction", erec.terminated_fraction, rec_tf),
        ):
            if not math.isclose(json_v, raw_v, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"Eval {eplan.eval_id} JSON {fname}={json_v!r} disagrees with raw recomputed {raw_v!r}"
                )
        e_ind_ok = (
            e_phys.passed
            and not e_phys.mj_overflow_summary.has_fatal_or_unknown_or_negative
            and erec.mj_overflow_union == e_phys.mj_overflow_union
            and erec.mj_overflow_summary == e_phys.mj_overflow_summary
            and erec.mj_fatal_or_unknown_overflow_union == 0
            and erec.warp_error_union == 0
            and erec.all_finite
            and erec.vram_guard_post.passed
            and erec.telemetry_pre.telemetry_ok
            and erec.telemetry_post.telemetry_ok
        )
        if erec.passed and not e_ind_ok:
            raise ValueError(f"Forged or inconsistent passed=True on {eplan.eval_id}: phys={e_phys.errors}")
        if e_ind_ok and erec.passed:
            eval_health_ok += 1
        eval_records[eplan.eval_id] = erec
        recomputed_eval_means[eplan.eval_id] = rec_mean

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
                segment_name=seg, host_name=host, items=items, out_dir=out_dir, expected_contract_sha256=contract_sha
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
            segment_name="seg3_heldout_eval", host_name=host, items=e_items, out_dir=out_dir, expected_contract_sha256=contract_sha
        )

    by_key: dict[tuple[VariantId, int, str], TrainRunRecord] = {
        (r.variant, r.seed, r.repeat): r for r in train_records.values()
    }
    final_upd = contract.env.num_updates
    comparisons: list[PairwiseRlComparison] = []
    repeat_specs: tuple[
        tuple[
            VariantId,
            Literal["within_seed_repeat_ALL_W", "within_seed_repeat_ALL_PR", "within_seed_repeat_NONE_W"],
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
                compare_train_eval_pair(
                    comparison_id=f"{v_id}_s{seed}_r0_vs_r1",
                    category=c_id,
                    rec_a=ra,
                    rec_b=rb,
                    eval_records=eval_records,
                    recomputed_eval_means=recomputed_eval_means,
                    out_dir=out_dir,
                    checkpoint_updates=contract.env.checkpoint_updates,
                    eval_updates=contract.env.eval_checkpoint_updates,
                    final_upd=final_upd,
                    expect_exact=expect,
                )
            )
        ra_w = by_key[("ALL_W", seed, "r0")]
        ra_pr = by_key[("ALL_PR", seed, "r0")]
        comparisons.append(
            compare_train_eval_pair(
                comparison_id=f"ALL_W_vs_ALL_PR_s{seed}_r0",
                category="cross_variant_ALL_W_vs_ALL_PR",
                rec_a=ra_w,
                rec_b=ra_pr,
                eval_records=eval_records,
                recomputed_eval_means=recomputed_eval_means,
                out_dir=out_dir,
                checkpoint_updates=contract.env.checkpoint_updates,
                eval_updates=contract.env.eval_checkpoint_updates,
                final_upd=final_upd,
                expect_exact=True,
            )
        )

    # All statistics are computed STRICTLY from raw-recomputed final eval returns on independent seeds r0!
    variant_stats: dict[VariantId, VariantSeedStatistics] = {}
    for v_idx, var in enumerate(contract.variants):
        r0_rets = tuple(
            recomputed_eval_means[find_eval_record(eval_records, by_key[(var, s, "r0")].run_id, final_upd).eval_id]
            for s in contract.training_seeds
        )
        r1_rets = tuple(
            recomputed_eval_means[find_eval_record(eval_records, by_key[(var, s, "r1")].run_id, final_upd).eval_id]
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
            between_seed_seed_median=bootstrap_stat_95ci(
                r0_rets, "median", num_resamples=contract.bootstrap_resamples, bootstrap_seed=b_seed + 1
            ),
            between_seed_iqm_rliable_floor=bootstrap_stat_95ci(
                r0_rets, "iqm", num_resamples=contract.bootstrap_resamples, bootstrap_seed=b_seed + 2
            ),
            between_seed_sample_sd_ddof1=compute_sample_sd(r0_rets),
            between_seed_iqr=compute_iqr(r0_rets),
            median_loop_train_wall_s=float(np.median([r.timing.loop_total_wall_s for r in runs_v])),
            median_end_to_end_train_wall_s=float(np.median([r.timing.end_to_end_train_wall_s for r in runs_v])),
            median_sim_step_wall_s=float(np.median([r.timing.sim_step_wall_s for r in runs_v])),
            median_ppo_update_wall_s=float(np.median([r.timing.ppo_update_wall_s for r in runs_v])),
            median_world_transitions_per_sec=float(
                np.median([r.timing.world_transitions_per_sec_loop for r in runs_v])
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

    req_exact_ok = (
        train_health_ok == len(contract.planned_train_runs)
        and eval_health_ok == len(contract.planned_eval_runs)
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
        train_runs_passed=train_health_ok,
        eval_runs_expected=len(contract.planned_eval_runs),
        eval_runs_executed=len(eval_records),
        eval_runs_passed=eval_health_ok,
        all_w_repeat_exact_count=sum(
            1 for c in comparisons if c.category == "within_seed_repeat_ALL_W" and c.exact_end_to_end
        ),
        all_pr_repeat_exact_count=sum(
            1 for c in comparisons if c.category == "within_seed_repeat_ALL_PR" and c.exact_end_to_end
        ),
        all_w_vs_all_pr_exact_count=sum(
            1 for c in comparisons if c.category == "cross_variant_ALL_W_vs_ALL_PR" and c.exact_end_to_end
        ),
        none_w_repeat_exact_count=sum(
            1 for c in comparisons if c.category == "within_seed_repeat_NONE_W" and c.exact_end_to_end
        ),
        none_w_repeat_diverged_count=sum(
            1 for c in comparisons if c.category == "within_seed_repeat_NONE_W" and not c.exact_end_to_end
        ),
        required_exactness_all_passed=req_exact_ok,
        variant_stats=variant_stats,
        paired_seed_contrasts=contrasts,
        retrospective_fixed_wall_screen=compute_retrospective_wall_screen(
            variants=contract.variants, train_records=train_records, seeds=contract.training_seeds
        ),
        speedup_all_w_over_all_pr_sim_step=s_allw.median_sim_step_wall_s / max(s_pr.median_sim_step_wall_s, 1e-9),
        speedup_all_w_over_all_pr_loop_train=s_allw.median_loop_train_wall_s / max(s_pr.median_loop_train_wall_s, 1e-9),
        overhead_all_w_over_none_w_loop_train=s_allw.median_loop_train_wall_s / max(s_none.median_loop_train_wall_s, 1e-9),
        overhead_all_pr_over_none_w_loop_train=s_pr.median_loop_train_wall_s / max(s_none.median_loop_train_wall_s, 1e-9),
        pairwise_comparisons=tuple(comparisons),
    )
    target_summary = summary_out_path if summary_out_path is not None else (out_dir / "stage5_verdicts.json")
    target_summary.parent.mkdir(parents=True, exist_ok=True)
    target_summary.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate and verify a frozen Stage 5 v3 archive.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, default=None)
    ap.add_argument("--summary-out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    summary = evaluate_stage5_archive(
        contract_path=args.contract,
        out_dir=args.out_dir,
        assets_root=args.assets_root,
        summary_out_path=args.summary_out,
    )
    print(
        f"STAGE5_EVAL_V2 passed={summary.required_exactness_all_passed} "
        f"ALL_W_rep={summary.all_w_repeat_exact_count}/5 "
        f"ALL_PR_rep={summary.all_pr_repeat_exact_count}/5 "
        f"ALL_W_vs_PR={summary.all_w_vs_all_pr_exact_count}/5 "
        f"NONE_W_div={summary.none_w_repeat_diverged_count}/5"
    )
    return 0 if summary.required_exactness_all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
