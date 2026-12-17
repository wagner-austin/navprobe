"""Endpoint-pinned comparison-edge audit and completed-ladder certification, read from disk.

Split from phase1_audit, whose rollout-artifact audit and path and pin resolvers these build on.
"""

from __future__ import annotations

import hashlib
import pathlib
from collections import Counter

import numpy as np

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_audit import (
    audit_rollout_artifact_from_disk,
    resolve_cell_endpoint_pins,
    resolve_contained_path,
)
from navprobe_stage3b.phase1_audit_csr import (
    BaseHardwarePins,
    ContactCsrAuditVerdict,
    EndpointProvenancePins,
    compare_raw_contact_multisets_csr,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_edge_rules import validate_comparison_edge
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    validate_frozen_input_manifest_strict,
)
from navprobe_stage3b.phase1_physical_witness import KinematicRecomputeFn
from navprobe_stage3b.phase1_prior_cert import (
    PreverifiedRolloutEntry,
    VerifiedRolloutArtifactReceipt,
    canonical_record_sha256,
    make_preverified_rollout_entry,
)
from navprobe_stage3b.phase1_prior_cert_schema import (
    ReviewedImageBridge,
    image_pair_explicitly_bridged,
)
from navprobe_stage3b.phase1_schema import (
    Phase1ComparisonEdge,
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_stats import (
    Float32Array,
    RawTraceComparisonVerdict,
    compare_raw_float32_arrays_strict,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_CONTROLLED_DRIVER_VERSION,
    TRACKED_SEVEN_FIELDS,
    ExecutionLadderStage,
    InterventionId,
    StratumId,
    StrictPhase1Model,
)


class VerifiedEdgeAuditReceipt(StrictPhase1Model):
    """Typed verified receipt produced ONLY by audit_frozen_comparison_edge_from_disk."""

    edge_id: str
    cell_a_id: str
    cell_b_id: str
    stratum: StratumId
    intervention: InterventionId
    expect_exact_match: bool
    shared_logical_env_ids: tuple[int, ...]
    compared_step_count: int
    endpoint_a_passed: bool
    endpoint_b_passed: bool
    trace_verdict: RawTraceComparisonVerdict | None
    contact_verdict: ContactCsrAuditVerdict | None
    edge_passed: bool
    rejection_reasons: tuple[str, ...]


def _resolve_edge_endpoint_receipt(
    *, record: Phase1RolloutRecord, cell: Phase1RolloutCellSpec, artifacts_root: pathlib.Path,
    pins: EndpointProvenancePins, preverified: PreverifiedRolloutEntry | None,
    scene_root_dir: pathlib.Path | None, scene_manifest_path: pathlib.Path | None,
    kinematic_recomputer: KinematicRecomputeFn | None,
) -> VerifiedRolloutArtifactReceipt:
    if preverified is not None:
        if (
            preverified.cell_id != cell.cell_id
            or preverified.record_canonical_sha256 != canonical_record_sha256(record)
            or preverified.artifacts_root_resolved != str(artifacts_root.resolve())
            or preverified.pins != pins
            or not preverified.receipt.passed
        ):
            raise ValueError(f"PreverifiedRolloutEntry binding mismatch for {cell.cell_id}")
        return preverified.receipt
    return audit_rollout_artifact_from_disk(
        record=record, cell=cell, artifacts_root=artifacts_root, pins=pins,
        scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
    )


def _validate_edge_stratum_pins(
    edge: Phase1ComparisonEdge,
    pins_a: EndpointProvenancePins,
    pins_b: EndpointProvenancePins,
    record_a: Phase1RolloutRecord,
    record_b: Phase1RolloutRecord,
    reviewed_image_bridge: ReviewedImageBridge | None = None,
) -> list[str]:
    errs: list[str] = []
    if edge.stratum == "within_arch":
        if not image_pair_explicitly_bridged(pins_a.approved_image_sha256, pins_b.approved_image_sha256, reviewed_image_bridge):
            errs.append("within_arch_image_pin_mismatch")
        if pins_a.approved_overlay_so_sha256 != pins_b.approved_overlay_so_sha256:
            errs.append("within_arch_overlay_pin_mismatch")
        if pins_a.approved_driver_version != pins_b.approved_driver_version:
            errs.append("within_arch_driver_pin_mismatch")
    elif edge.stratum == "same_arch_cross_model":
        if not image_pair_explicitly_bridged(pins_a.approved_image_sha256, pins_b.approved_image_sha256, reviewed_image_bridge):
            errs.append("same_arch_cross_model_image_mismatch")
        if pins_a.approved_overlay_so_sha256 != pins_b.approved_overlay_so_sha256:
            errs.append("same_arch_cross_model_overlay_mismatch")
        if pins_a.approved_driver_version != PHASE1_CONTROLLED_DRIVER_VERSION or pins_b.approved_driver_version != PHASE1_CONTROLLED_DRIVER_VERSION:
            errs.append("same_arch_cross_model_not_on_controlled_driver")
    elif edge.stratum == "controlled_same_driver_cross_arch":
        if not image_pair_explicitly_bridged(pins_a.approved_image_sha256, pins_b.approved_image_sha256, reviewed_image_bridge):
            errs.append("controlled_cross_arch_image_mismatch")
        if pins_a.approved_driver_version != PHASE1_CONTROLLED_DRIVER_VERSION or pins_b.approved_driver_version != PHASE1_CONTROLLED_DRIVER_VERSION:
            errs.append(
                f"controlled_cross_arch_driver_mismatch:{pins_a.approved_driver_version}_vs_{pins_b.approved_driver_version}"
            )
    if edge.intervention == "repeat" and record_a.process_uuid == record_b.process_uuid:
        errs.append(f"repeat_edge_same_process_uuid:{record_a.process_uuid}")
    return errs


def audit_frozen_comparison_edge_from_disk(
    *, edge: Phase1ComparisonEdge, cell_a: Phase1RolloutCellSpec, cell_b: Phase1RolloutCellSpec,
    record_a: Phase1RolloutRecord, record_b: Phase1RolloutRecord, artifacts_root: pathlib.Path,
    pins_a: EndpointProvenancePins, pins_b: EndpointProvenancePins,
    scene_root_dir: pathlib.Path | None = None, scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    preverified_a: PreverifiedRolloutEntry | None = None, preverified_b: PreverifiedRolloutEntry | None = None,
    reviewed_image_bridge: ReviewedImageBridge | None = None,
    artifacts_root_a: pathlib.Path | None = None, artifacts_root_b: pathlib.Path | None = None,
) -> VerifiedEdgeAuditReceipt:
    """Audit a frozen comparison edge using manifest-pinned endpoints, stratum rules, and real qpos witnesses."""
    validate_comparison_edge(edge, {cell_a.cell_id: cell_a, cell_b.cell_id: cell_b})
    reasons = _validate_edge_stratum_pins(edge, pins_a, pins_b, record_a, record_b, reviewed_image_bridge)
    root_a = artifacts_root if artifacts_root_a is None else artifacts_root_a
    root_b = artifacts_root if artifacts_root_b is None else artifacts_root_b
    ra = _resolve_edge_endpoint_receipt(
        record=record_a, cell=cell_a, artifacts_root=root_a, pins=pins_a, preverified=preverified_a,
        scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
    )
    rb = _resolve_edge_endpoint_receipt(
        record=record_b, cell=cell_b, artifacts_root=root_b, pins=pins_b, preverified=preverified_b,
        scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
    )
    if not ra.passed:
        reasons.append(f"endpoint_a_failed:{','.join(ra.audit_errors)}")
    if not rb.passed:
        reasons.append(f"endpoint_b_failed:{','.join(rb.audit_errors)}")
    if reasons:
        return VerifiedEdgeAuditReceipt(
            edge_id=edge.edge_id, cell_a_id=edge.cell_a_id, cell_b_id=edge.cell_b_id,
            stratum=edge.stratum, intervention=edge.intervention, expect_exact_match=edge.expect_exact_match,
            shared_logical_env_ids=edge.shared_logical_env_ids, compared_step_count=edge.compared_step_count,
            endpoint_a_passed=ra.passed, endpoint_b_passed=rb.passed,
            trace_verdict=None, contact_verdict=None, edge_passed=False, rejection_reasons=tuple(reasons),
        )

    fa, mj_a, wp_a, off_a, wf_a, gf_a, _, _, _, _ = load_rollout_npz_raw(
        pathlib.Path(ra.trace_npz_path), scene=cell_a.scene, expected_steps=cell_a.steps,
        expected_nworld=cell_a.nworld, expected_logical_env_ids=cell_a.logical_env_ids,
    )
    fb, mj_b, wp_b, off_b, wf_b, gf_b, _, _, _, _ = load_rollout_npz_raw(
        pathlib.Path(rb.trace_npz_path), scene=cell_b.scene, expected_steps=cell_b.steps,
        expected_nworld=cell_b.nworld, expected_logical_env_ids=cell_b.logical_env_ids,
    )

    slots_a = [cell_a.logical_env_ids.index(eid) for eid in edge.shared_logical_env_ids]
    slots_b = [cell_b.logical_env_ids.index(eid) for eid in edge.shared_logical_env_ids]
    t0_a, t1_a = edge.step_start_a, edge.step_start_a + edge.compared_step_count
    t0_b, t1_b = edge.step_start_b, edge.step_start_b + edge.compared_step_count
    sliced_a: dict[str, Float32Array] = {f: np.ascontiguousarray(fa[f][t0_a:t1_a, slots_a, :]) for f in TRACKED_SEVEN_FIELDS}
    sliced_b: dict[str, Float32Array] = {f: np.ascontiguousarray(fb[f][t0_b:t1_b, slots_b, :]) for f in TRACKED_SEVEN_FIELDS}

    cmp_steps = max(1, edge.compared_step_count - 1)
    csr_v = compare_raw_contact_multisets_csr(
        scene=cell_a.scene, offsets_a=off_a, worldid_flat_a=wf_a, geom_flat_a=gf_a,
        offsets_b=off_b, worldid_flat_b=wf_b, geom_flat_b=gf_b,
        steps_a=cell_a.steps, nworld_a=cell_a.nworld, steps_b=cell_b.steps, nworld_b=cell_b.nworld,
        step_start_a=edge.step_start_a, step_start_b=edge.step_start_b, compared_steps=cmp_steps,
        logical_env_ids_a=cell_a.logical_env_ids, logical_env_ids_b=cell_b.logical_env_ids,
        shared_logical_env_ids=edge.shared_logical_env_ids,
    )
    mj_or_a = int(np.bitwise_or.reduce(mj_a[edge.step_start_a : edge.step_start_a + cmp_steps]))
    wp_or_a = int(np.bitwise_or.reduce(wp_a[edge.step_start_a : edge.step_start_a + cmp_steps]))
    mj_or_b = int(np.bitwise_or.reduce(mj_b[edge.step_start_b : edge.step_start_b + cmp_steps]))
    wp_or_b = int(np.bitwise_or.reduce(wp_b[edge.step_start_b : edge.step_start_b + cmp_steps]))
    trace_v = compare_raw_float32_arrays_strict(
        sliced_a, sliced_b, mj_overflow_a=mj_or_a, warp_error_a=wp_or_a, witness_passed_a=ra.recomputed_witness_passed,
        mj_overflow_b=mj_or_b, warp_error_b=wp_or_b, witness_passed_b=rb.recomputed_witness_passed,
        contacts_matched=csr_v.matched,
    )
    edge_ok = trace_v.valid_match if edge.expect_exact_match else (
        trace_v.both_finite and trace_v.both_masks_zero and trace_v.both_witnesses_passed
    )
    if not edge_ok:
        reasons.extend(trace_v.rejection_reasons)
    return VerifiedEdgeAuditReceipt(
        edge_id=edge.edge_id, cell_a_id=edge.cell_a_id, cell_b_id=edge.cell_b_id,
        stratum=edge.stratum, intervention=edge.intervention, expect_exact_match=edge.expect_exact_match,
        shared_logical_env_ids=edge.shared_logical_env_ids, compared_step_count=edge.compared_step_count,
        endpoint_a_passed=True, endpoint_b_passed=True, trace_verdict=trace_v, contact_verdict=csr_v,
        edge_passed=edge_ok, rejection_reasons=tuple(reasons),
    )


def certify_completed_ladder_stages_from_disk(
    *, rollout_records: tuple[Phase1RolloutRecord, ...], planned_cells: tuple[Phase1RolloutCellSpec, ...],
    planned_edges: tuple[Phase1ComparisonEdge, ...], artifacts_root: pathlib.Path, gpu_model: Hpc3GpuModel,
    base_pins: BaseHardwarePins, input_manifest: FrozenInputManifest,
    scene_root_dir: pathlib.Path | None = None, scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    source_image_sha256_by_cell: dict[str, str] | None = None,
    reviewed_image_bridge: ReviewedImageBridge | None = None,
) -> tuple[set[ExecutionLadderStage], tuple[VerifiedRolloutArtifactReceipt, ...], tuple[VerifiedEdgeAuditReceipt, ...]]:
    """Certify completed within-model ladder stages strictly binding every cell to the frozen input manifest (V6-2)."""
    validate_frozen_input_manifest_strict(input_manifest)
    counts = Counter(r.cell_id for r in rollout_records)
    dup_ids = {cid for cid, cnt in counts.items() if cnt > 1}
    rec_by_id = {r.cell_id: r for r in rollout_records if r.cell_id not in dup_ids}
    cell_by_id = {c.cell_id: c for c in planned_cells if c.gpu_model == gpu_model}

    self_ckpt_sha: str | None = None
    producer_cells = [c for c in cell_by_id.values() if c.saves_self_t350_ckpt]
    if len(producer_cells) == 1:
        prod_rec = rec_by_id.get(producer_cells[0].cell_id)
        if prod_rec is not None:
            prod_trace = resolve_contained_path(artifacts_root, prod_rec.trace_npz_rel)
            if prod_trace is not None:
                cand_ckpt = prod_trace.parent / f"{gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
                if cand_ckpt.is_file():
                    self_ckpt_sha = hashlib.sha256(cand_ckpt.read_bytes()).hexdigest()

    pins_by_cell: dict[str, EndpointProvenancePins] = {}
    receipts_by_id: dict[str, VerifiedRolloutArtifactReceipt] = {}
    preverified_by_id: dict[str, PreverifiedRolloutEntry] = {}
    for cid, cell in cell_by_id.items():
        rec = rec_by_id.get(cid)
        if rec is None:
            continue
        cell_base = base_pins
        if source_image_sha256_by_cell is not None and cid in source_image_sha256_by_cell:
            cell_base = BaseHardwarePins(
                approved_image_sha256=source_image_sha256_by_cell[cid],
                approved_overlay_so_sha256=base_pins.approved_overlay_so_sha256,
                approved_driver_version=base_pins.approved_driver_version,
            )
        ep_pins = resolve_cell_endpoint_pins(
            base_pins=cell_base, cell=cell, input_manifest=input_manifest, approved_self_t350_ckpt_sha256=self_ckpt_sha
        )
        pins_by_cell[cid] = ep_pins
        aud = audit_rollout_artifact_from_disk(
            record=rec, cell=cell, artifacts_root=artifacts_root, pins=ep_pins,
            scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
        )
        receipts_by_id[cid] = aud
        if aud.passed:
            preverified_by_id[cid] = make_preverified_rollout_entry(
                record=rec, artifacts_root=artifacts_root, pins=ep_pins, receipt=aud
            )

    stage_order: tuple[ExecutionLadderStage, ...] = ("ladder_n1", "ladder_n9", "ladder_n64", "ladder_large")
    completed: set[ExecutionLadderStage] = set()
    edge_receipts: list[VerifiedEdgeAuditReceipt] = []
    cumulative_cells: set[str] = set()

    for stage in stage_order:
        stage_cells = [c for c in cell_by_id.values() if c.ladder_stage == stage]
        if not stage_cells:
            break
        stage_ok = all((c.cell_id in receipts_by_id and receipts_by_id[c.cell_id].passed) for c in stage_cells)
        cumulative_cells.update(c.cell_id for c in stage_cells)
        if not stage_ok:
            break

        stage_edges = [
            e for e in planned_edges
            if e.stratum == "within_arch" and e.expect_exact_match
            and e.cell_a_id in cumulative_cells and e.cell_b_id in cumulative_cells
            and (cell_by_id[e.cell_a_id].ladder_stage == stage or cell_by_id[e.cell_b_id].ladder_stage == stage)
        ]
        all_edges_ok = True
        for e in stage_edges:
            ev = audit_frozen_comparison_edge_from_disk(
                edge=e, cell_a=cell_by_id[e.cell_a_id], cell_b=cell_by_id[e.cell_b_id],
                record_a=rec_by_id[e.cell_a_id], record_b=rec_by_id[e.cell_b_id],
                artifacts_root=artifacts_root, pins_a=pins_by_cell[e.cell_a_id], pins_b=pins_by_cell[e.cell_b_id],
                scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path,
                kinematic_recomputer=kinematic_recomputer,
                preverified_a=preverified_by_id.get(e.cell_a_id), preverified_b=preverified_by_id.get(e.cell_b_id),
                reviewed_image_bridge=reviewed_image_bridge,
            )
            edge_receipts.append(ev)
            if not ev.edge_passed:
                all_edges_ok = False
        if not all_edges_ok:
            break
        completed.add(stage)

    return completed, tuple(receipts_by_id.values()), tuple(edge_receipts)
