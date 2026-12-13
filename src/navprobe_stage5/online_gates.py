"""Online required-edge stop gates executed by the Stage 5 orchestrator before launching the next child."""

from __future__ import annotations

import datetime
import pathlib

from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.schema import (
    ArraySetComparison,
    EvalRunRecord,
    OnlineStopVerdict,
    PlannedEvalRun,
    PlannedTrainRun,
    Stage5Contract,
    TrainRunRecord,
)


class OnlineStopGateError(RuntimeError):
    """Raised immediately before launching the next child when a required ALL edge fails online."""

    def __init__(self, verdict: OnlineStopVerdict) -> None:
        super().__init__(
            f"Online stop gate triggered on {verdict.edge_id} ({verdict.failing_artifact}): "
            f"unequal_words={verdict.comparison.unequal_words}, "
            f"nonfin=({verdict.comparison.nonfinite_count_a},{verdict.comparison.nonfinite_count_b})"
        )
        self.verdict = verdict


def _check_train_pair_online(
    *,
    rec_a: TrainRunRecord,
    rec_b: TrainRunRecord,
    out_dir: pathlib.Path,
    checkpoint_updates: tuple[int, ...],
) -> tuple[str, ArraySetComparison] | None:
    """Compare all frozen checkpoints + rollouts.npz for a required ALL pair; return first failure or None."""
    for u in checkpoint_updates:
        tag = f"u{u:02d}"
        cmp_u = compare_array_sets(
            load_npz_arrays(str(out_dir / rec_a.checkpoint_rels[tag])),
            load_npz_arrays(str(out_dir / rec_b.checkpoint_rels[tag])),
        )
        if not cmp_u.exact_match:
            return f"ckpt_{tag}.npz", cmp_u
    cmp_roll = compare_array_sets(
        load_npz_arrays(str(out_dir / rec_a.rollouts_npz_rel)),
        load_npz_arrays(str(out_dir / rec_b.rollouts_npz_rel)),
    )
    if not cmp_roll.exact_match:
        return "rollouts.npz", cmp_roll
    return None


def check_online_required_train_edges(
    *,
    completed_plan: PlannedTrainRun,
    completed_rec: TrainRunRecord,
    contract: Stage5Contract,
    out_dir: pathlib.Path,
    segment: str,
    completed_items: list[str],
    remaining_items: list[str],
) -> OnlineStopVerdict | None:
    """Check every available required ALL repeat or cross-variant edge immediately after a training run finishes."""
    if completed_plan.variant == "NONE_W":
        return None

    peers: list[tuple[str, str]] = []
    if completed_plan.repeat == "r1":
        peers.append(
            (
                f"within_seed_repeat_{completed_plan.variant}_s{completed_plan.seed}",
                f"{completed_plan.variant}_s{completed_plan.seed}_r0",
            )
        )
    if completed_plan.variant == "ALL_W" and completed_plan.repeat == "r0":
        peers.append(
            (
                f"cross_variant_ALL_W_vs_ALL_PR_s{completed_plan.seed}_r0",
                f"ALL_PR_s{completed_plan.seed}_r0",
            )
        )
    elif completed_plan.variant == "ALL_PR" and completed_plan.repeat == "r0":
        peers.append(
            (
                f"cross_variant_ALL_W_vs_ALL_PR_s{completed_plan.seed}_r0",
                f"ALL_W_s{completed_plan.seed}_r0",
            )
        )

    for edge_id, peer_id in peers:
        peer_p = out_dir / "runs" / peer_id / "run_record.json"
        if not peer_p.is_file():
            continue
        peer_rec = TrainRunRecord.model_validate_json(peer_p.read_text(encoding="utf-8"))
        fail = _check_train_pair_online(
            rec_a=peer_rec,
            rec_b=completed_rec,
            out_dir=out_dir,
            checkpoint_updates=contract.env.checkpoint_updates,
        )
        if fail is not None:
            art_name, cmp_res = fail
            verdict = OnlineStopVerdict(
                utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                segment=segment,
                trigger_item_id=completed_plan.run_id,
                edge_id=edge_id,
                peer_item_id=peer_id,
                completed_items_before_stop=tuple(completed_items),
                unstarted_items_skipped=tuple(remaining_items),
                failing_artifact=art_name,
                comparison=cmp_res,
            )
            (out_dir / f"online_stop_verdict_{segment}.json").write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            return verdict
    return None


def check_online_required_eval_edges(
    *,
    completed_plan: PlannedEvalRun,
    completed_rec: EvalRunRecord,
    out_dir: pathlib.Path,
    segment: str,
    completed_items: list[str],
    remaining_items: list[str],
) -> OnlineStopVerdict | None:
    """Check every available required ALL repeat or cross-variant held-out eval edge immediately."""
    if completed_plan.source_variant == "NONE_W" or completed_plan.checkpoint_update == 0:
        return None
    u_tag = f"u{completed_plan.checkpoint_update:02d}"
    peers: list[tuple[str, str]] = []
    if completed_plan.source_repeat == "r1":
        peers.append(
            (
                f"eval_repeat_{completed_plan.source_variant}_s{completed_plan.source_seed}_{u_tag}",
                f"eval_{completed_plan.source_variant}_s{completed_plan.source_seed}_r0_{u_tag}",
            )
        )
    if completed_plan.source_variant == "ALL_W" and completed_plan.source_repeat == "r0":
        peers.append(
            (
                f"eval_cross_ALL_W_vs_ALL_PR_s{completed_plan.source_seed}_{u_tag}",
                f"eval_ALL_PR_s{completed_plan.source_seed}_r0_{u_tag}",
            )
        )
    for edge_id, peer_id in peers:
        peer_p = out_dir / "evals" / peer_id / "eval_record.json"
        if not peer_p.is_file():
            continue
        peer_rec = EvalRunRecord.model_validate_json(peer_p.read_text(encoding="utf-8"))
        cmp_ev = compare_array_sets(
            load_npz_arrays(str(out_dir / peer_rec.eval_trace_npz_rel)),
            load_npz_arrays(str(out_dir / completed_rec.eval_trace_npz_rel)),
        )
        if not cmp_ev.exact_match:
            verdict = OnlineStopVerdict(
                utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                segment=segment,
                trigger_item_id=completed_plan.eval_id,
                edge_id=edge_id,
                peer_item_id=peer_id,
                completed_items_before_stop=tuple(completed_items),
                unstarted_items_skipped=tuple(remaining_items),
                failing_artifact="eval_trace.npz",
                comparison=cmp_ev,
            )
            (out_dir / f"online_stop_verdict_{segment}.json").write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            return verdict
    return None
