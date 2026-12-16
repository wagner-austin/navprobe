"""Online pre-expansion health/schema validation and required-edge stop gates before launching the next child."""

from __future__ import annotations

import datetime
import pathlib

import numpy as np

from navprobe_stage5.checkpoint_audit import (
    verify_checkpoint_strict_schema,
    verify_telemetry_and_vram_recomputed,
)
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
from navprobe_stage5.eval_witness import verify_eval_trace_physical_witness
from navprobe_stage5.sim_backend import resolve_wheel_scene_xml
from navprobe_stage5.witness import verify_train_rollouts_physical_witness


class OnlineStopGateError(RuntimeError):
    """Raised immediately before launching the next child when a required ALL edge fails online."""

    def __init__(self, verdict: OnlineStopVerdict) -> None:
        super().__init__(
            f"Online stop gate triggered on {verdict.edge_id} ({verdict.failing_artifact}): "
            f"unequal_words={verdict.comparison.unequal_words}, "
            f"nonfin=({verdict.comparison.nonfinite_count_a},{verdict.comparison.nonfinite_count_b})"
        )
        self.verdict = verdict


def validate_completed_train_online(
    *,
    plan: PlannedTrainRun,
    rec: TrainRunRecord,
    contract: Stage5Contract,
    out_dir: pathlib.Path,
    check_gpu_uuid: bool = True,
) -> None:
    """Validate strict schema, checkpoints, VRAM/telemetry recomputation, and witness BEFORE peer comparison or next launch."""
    import mujoco

    xml_p = resolve_wheel_scene_xml(contract.env)
    mjm = mujoco.MjModel.from_xml_path(str(xml_p))
    qpos0 = np.asarray(mjm.qpos0, dtype=np.float64)

    verify_telemetry_and_vram_recomputed(
        label=plan.run_id, limits=contract.host_limits,
        telemetry_pre=rec.telemetry_pre, telemetry_post=rec.telemetry_post,
        vram_guard_post=rec.vram_guard_post, wp_pool_highwater_mib=rec.wp_pool_highwater_mib,
        check_gpu_uuid=check_gpu_uuid,
    )
    for u in contract.env.checkpoint_updates:
        tag = f"u{u:02d}"
        verify_checkpoint_strict_schema(
            arrays=load_npz_arrays(str(out_dir / rec.checkpoint_rels[tag])),
            update_idx=u, ppo_cfg=contract.ppo, nworld=contract.env.nworld, label=f"{plan.run_id}.{tag}",
        )
    phys = verify_train_rollouts_physical_witness(
        arrays=load_npz_arrays(str(out_dir / rec.rollouts_npz_rel)),
        env_cfg=contract.env, reward_cfg=contract.reward, ppo_cfg=contract.ppo,
        nworld=contract.env.nworld, num_updates=contract.env.num_updates, xml_path=xml_p,
        seed=plan.seed, qpos0=qpos0,
        expected_total_resets=rec.total_resets,
        expected_final_episode_indices=rec.final_episode_indices,
        expected_update_summaries=rec.update_summaries,
        metrics_npz=load_npz_arrays(str(out_dir / rec.metrics_npz_rel)),
    )
    if (
        not phys.passed
        or phys.mj_overflow_summary.has_fatal_or_unknown_or_negative
        or rec.mj_overflow_union != phys.mj_overflow_union
        or rec.mj_overflow_summary != phys.mj_overflow_summary
        or rec.mj_fatal_or_unknown_overflow_union != 0
        or rec.warp_error_union != 0
        or not rec.all_finite
    ):
        raise RuntimeError(
            f"Online pre-expansion health/schema check failed on {plan.run_id}: "
            f"phys={phys.errors}, mj_ov=0x{rec.mj_overflow_union:x}, "
            f"mj_bad=0x{rec.mj_fatal_or_unknown_overflow_union:x}, wp_err={rec.warp_error_union}"
        )


def validate_completed_eval_online(
    *,
    plan: PlannedEvalRun,
    rec: EvalRunRecord,
    contract: Stage5Contract,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    check_gpu_uuid: bool = True,
) -> None:
    """Validate eval strict schema, frozen init binding, VRAM/telemetry recomputation, and witness BEFORE next launch."""
    xml_p = resolve_wheel_scene_xml(contract.env)
    verify_telemetry_and_vram_recomputed(
        label=plan.eval_id, limits=contract.host_limits,
        telemetry_pre=rec.telemetry_pre, telemetry_post=rec.telemetry_post,
        vram_guard_post=rec.vram_guard_post, wp_pool_highwater_mib=rec.wp_pool_highwater_mib,
        check_gpu_uuid=check_gpu_uuid,
    )
    init_p = assets_root / contract.env.eval_frozen_init_rel
    with np.load(init_p, allow_pickle=False) as zf:
        iqp = np.ascontiguousarray(zf["qpos"], dtype=np.float32)
        iqv = np.ascontiguousarray(zf["qvel"], dtype=np.float32)
    phys, _, _, _, _, _ = verify_eval_trace_physical_witness(
        arrays=load_npz_arrays(str(out_dir / rec.eval_trace_npz_rel)),
        env_cfg=contract.env, reward_cfg=contract.reward, ppo_cfg=contract.ppo,
        nworld=contract.env.eval_nworld, xml_path=xml_p,
        expected_init_qpos=iqp, expected_init_qvel=iqv,
    )
    if (
        not phys.passed
        or phys.mj_overflow_summary.has_fatal_or_unknown_or_negative
        or rec.mj_overflow_union != phys.mj_overflow_union
        or rec.mj_overflow_summary != phys.mj_overflow_summary
        or rec.mj_fatal_or_unknown_overflow_union != 0
        or rec.warp_error_union != 0
        or not rec.all_finite
    ):
        raise RuntimeError(
            f"Online pre-expansion eval check failed on {plan.eval_id}: "
            f"phys={phys.errors}, mj_ov=0x{rec.mj_overflow_union:x}, "
            f"mj_bad=0x{rec.mj_fatal_or_unknown_overflow_union:x}"
        )


def _check_train_pair_online(
    *,
    rec_a: TrainRunRecord,
    rec_b: TrainRunRecord,
    out_dir: pathlib.Path,
    checkpoint_updates: tuple[int, ...],
) -> tuple[str, ArraySetComparison] | None:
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
    check_gpu_uuid: bool = True,
) -> OnlineStopVerdict | None:
    """Validate completed item health/schema (even ALL r0 with no peer yet), then check all available ALL edges."""
    if completed_plan.variant != "NONE_W":
        validate_completed_train_online(
            plan=completed_plan, rec=completed_rec, contract=contract,
            out_dir=out_dir, check_gpu_uuid=check_gpu_uuid,
        )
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
            (f"cross_variant_ALL_W_vs_ALL_PR_s{completed_plan.seed}_r0", f"ALL_PR_s{completed_plan.seed}_r0")
        )
    elif completed_plan.variant == "ALL_PR" and completed_plan.repeat == "r0":
        peers.append(
            (f"cross_variant_ALL_W_vs_ALL_PR_s{completed_plan.seed}_r0", f"ALL_W_s{completed_plan.seed}_r0")
        )

    for edge_id, peer_id in peers:
        peer_p = out_dir / "runs" / peer_id / "run_record.json"
        if not peer_p.is_file():
            continue
        peer_rec = TrainRunRecord.model_validate_json(peer_p.read_text(encoding="utf-8"))
        fail = _check_train_pair_online(
            rec_a=peer_rec, rec_b=completed_rec, out_dir=out_dir,
            checkpoint_updates=contract.env.checkpoint_updates,
        )
        if fail is not None:
            art_name, cmp_res = fail
            verdict = OnlineStopVerdict(
                utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                segment=segment, trigger_item_id=completed_plan.run_id,
                edge_id=edge_id, peer_item_id=peer_id,
                completed_items_before_stop=tuple(completed_items),
                unstarted_items_skipped=tuple(remaining_items),
                failing_artifact=art_name, comparison=cmp_res,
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
    contract: Stage5Contract,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    segment: str,
    completed_items: list[str],
    remaining_items: list[str],
    check_gpu_uuid: bool = True,
) -> OnlineStopVerdict | None:
    """Validate completed eval health/schema/frozen-init, then check available ALL repeat/cross-variant eval edges."""
    validate_completed_eval_online(
        plan=completed_plan, rec=completed_rec, contract=contract,
        assets_root=assets_root, out_dir=out_dir, check_gpu_uuid=check_gpu_uuid,
    )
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
                segment=segment, trigger_item_id=completed_plan.eval_id,
                edge_id=edge_id, peer_item_id=peer_id,
                completed_items_before_stop=tuple(completed_items),
                unstarted_items_skipped=tuple(remaining_items),
                failing_artifact="eval_trace.npz", comparison=cmp_ev,
            )
            (out_dir / f"online_stop_verdict_{segment}.json").write_text(
                verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            return verdict
    return None
