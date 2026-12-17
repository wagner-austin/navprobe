"""CPU-only prior-ladder certification producer emitting sealed PriorLadderCertificationReceipt artifacts."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Literal

from navprobe_stage3b.phase0_compare import verify_scene_closure_manifest
from navprobe_stage3b.phase0_constants import GPU_MODEL_EXPECTED_ARCH, Hpc3GpuModel
from navprobe_stage3b.phase0_host_schema import ImageRecord
from navprobe_stage3b.phase0_schema import OverlayBuildReceipt
from navprobe_stage3b.phase1_audit import resolve_contained_path
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins
from navprobe_stage3b.phase1_audit_edges import (
    certify_completed_ladder_stages_from_disk,
)
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    load_verified_input_manifest,
    resolve_approved_input_entry,
)
from navprobe_stage3b.phase1_physical_witness import KinematicRecomputeFn
from navprobe_stage3b.phase1_preflight import (
    load_and_verify_frozen_contract,
    sha256_file_bytes,
)
from navprobe_stage3b.phase1_prior_cert import (
    TRACK1_STAGE_ORDER,
    resolve_strictly_contained_dir,
    resolve_strictly_contained_file,
    validate_contiguous_stage_prefix,
)
from navprobe_stage3b.phase1_prior_cert_schema import (
    PriorCertifiedCellSnapshot,
    PriorCertifiedEdgeSummary,
    PriorLadderCertificationReceipt,
    ReviewedImageBridge,
    image_pair_explicitly_bridged,
)
from navprobe_stage3b.phase1_schema import Phase1FrozenContract, Phase1RolloutRecord


def build_input_bundle_sha_by_cell(
    contract: Phase1FrozenContract,
    gpu_model: Hpc3GpuModel,
    input_manifest: FrozenInputManifest,
) -> dict[str, str]:
    """Map every Track 3B-1 cell_id for gpu_model to its frozen input manifest bundle SHA-256."""
    out: dict[str, str] = {}
    for cell in contract.track3b1_cells:
        if cell.gpu_model != gpu_model:
            continue
        ent = resolve_approved_input_entry(
            input_manifest,
            scene=cell.scene,
            window=cell.window,
            nworld=cell.nworld,
            steps=cell.steps,
            logical_env_ids=cell.logical_env_ids,
        )
        out[cell.cell_id] = ent.sha256
    return out


def certify_prior_stages_cpu(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    gpu_model: Hpc3GpuModel,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    image_record_path: pathlib.Path,
    expected_image_record_sha256: str,
    overlay_receipt_path: pathlib.Path,
    expected_overlay_receipt_sha256: str,
    expected_source_image_sha256: str,
    approved_driver_version: str,
    prior_rollouts_dirs: tuple[pathlib.Path, ...],
    artifacts_root: pathlib.Path,
    expected_certified_stages: tuple[Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"], ...],
    out_path: pathlib.Path,
    reviewed_image_bridge: ReviewedImageBridge | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
) -> tuple[PriorLadderCertificationReceipt, str]:
    """Run full canonical CPU kinematics/edge certification over immutable prior dirs and emit a sealed receipt."""
    validate_contiguous_stage_prefix(expected_certified_stages)
    if not prior_rollouts_dirs:
        raise ValueError("At least one --prior-rollouts-dir is required")

    contract, contract_sha = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    input_manifest, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    scene_closure_sha, _ = verify_scene_closure_manifest(local_scenes_dir, scene_manifest)

    if sha256_file_bytes(image_record_path) != expected_image_record_sha256:
        raise RuntimeError(f"Producer ImageRecord SHA-256 mismatch: {image_record_path}")
    producer_img_rec = ImageRecord.model_validate_json(image_record_path.read_text(encoding="utf-8"))
    producer_image_sha = producer_img_rec.image_sha256

    if sha256_file_bytes(overlay_receipt_path) != expected_overlay_receipt_sha256:
        raise RuntimeError(f"OverlayBuildReceipt SHA-256 mismatch: {overlay_receipt_path}")
    ov_rec = OverlayBuildReceipt.model_validate_json(overlay_receipt_path.read_text(encoding="utf-8"))
    if ov_rec.target_arch != GPU_MODEL_EXPECTED_ARCH[gpu_model]:
        raise RuntimeError(f"Overlay receipt arch {ov_rec.target_arch} != expected {GPU_MODEL_EXPECTED_ARCH[gpu_model]}")
    approved_overlay_sha = ov_rec.output_so_sha256

    dirs_rel: list[str] = []
    seen_dirs: set[str] = set()
    records: list[Phase1RolloutRecord] = []
    record_rel_by_cell: dict[str, str] = {}
    record_sha_by_cell: dict[str, str] = {}
    source_image_by_cell: dict[str, str] = {}

    art_root_res = artifacts_root.resolve()
    for d in prior_rollouts_dirs:
        d_res, d_rel = resolve_strictly_contained_dir(art_root_res, d)
        if d_rel in seen_dirs:
            raise ValueError(f"Duplicate prior rollouts directory: {d_rel}")
        seen_dirs.add(d_rel)
        dirs_rel.append(d_rel)
        for rp in sorted(d_res.glob("*_record.json")):
            raw = rp.read_bytes()
            rec = Phase1RolloutRecord.model_validate_json(raw.decode("utf-8"))
            if rec.gpu_model != gpu_model:
                raise RuntimeError(f"Prior record {rec.cell_id} has gpu_model {rec.gpu_model} != {gpu_model}")
            if rec.cell_id in record_rel_by_cell:
                raise RuntimeError(f"Duplicate cell_id across prior rollout dirs: {rec.cell_id}")
            if not image_pair_explicitly_bridged(rec.image_sha256, expected_source_image_sha256, reviewed_image_bridge):
                raise RuntimeError(
                    f"Prior record {rec.cell_id} image_sha256 {rec.image_sha256} does not match expected source "
                    f"{expected_source_image_sha256} (or explicit reviewed_image_bridge)"
                )
            records.append(rec)
            record_rel_by_cell[rec.cell_id] = rp.resolve().relative_to(art_root_res).as_posix()
            record_sha_by_cell[rec.cell_id] = hashlib.sha256(raw).hexdigest()
            source_image_by_cell[rec.cell_id] = rec.image_sha256

    if not records:
        raise RuntimeError(f"No *_record.json files found in {dirs_rel}")

    base_pins = BaseHardwarePins(
        approved_image_sha256=expected_source_image_sha256,
        approved_overlay_so_sha256=approved_overlay_sha,
        approved_driver_version=approved_driver_version,
    )
    certified_set, cell_receipts, edge_receipts = certify_completed_ladder_stages_from_disk(
        rollout_records=tuple(records),
        planned_cells=contract.track3b1_cells,
        planned_edges=contract.track3b1_edges,
        artifacts_root=art_root_res,
        gpu_model=gpu_model,
        base_pins=base_pins,
        input_manifest=input_manifest,
        scene_root_dir=local_scenes_dir,
        scene_manifest_path=scene_manifest,
        kinematic_recomputer=kinematic_recomputer,
        source_image_sha256_by_cell=source_image_by_cell,
        reviewed_image_bridge=reviewed_image_bridge,
    )
    got_stages = tuple(s for s in TRACK1_STAGE_ORDER if s in certified_set)
    if got_stages != expected_certified_stages:
        failed_cells = [r.cell_id for r in cell_receipts if not r.passed]
        failed_edges = [e.edge_id for e in edge_receipts if not e.edge_passed]
        raise RuntimeError(
            f"CPU prior-stage certification achieved {got_stages} != expected {expected_certified_stages}; "
            f"failed_cells={failed_cells} failed_edges={failed_edges}"
        )

    rec_by_id = {r.cell_id: r for r in records}
    aud_by_id = {a.cell_id: a for a in cell_receipts}
    cell_spec_by_id = {c.cell_id: c for c in contract.track3b1_cells if c.gpu_model == gpu_model}
    exp_stage_set = set(expected_certified_stages)

    # Resolve self_n1_t350 checkpoint relative path and hash
    self_ckpt_rel: str | None = None
    self_ckpt_sha: str | None = None
    prod_cells = [c for c in cell_spec_by_id.values() if c.saves_self_t350_ckpt and c.ladder_stage in exp_stage_set]
    if prod_cells:
        prod_rec = rec_by_id[prod_cells[0].cell_id]
        prod_trace = resolve_contained_path(art_root_res, prod_rec.trace_npz_rel)
        if prod_trace is None:
            raise RuntimeError(f"Producer trace path invalid: {prod_rec.trace_npz_rel}")
        ckpt_p = prod_trace.parent / f"{gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Expected self_n1_t350 checkpoint missing: {ckpt_p}")
        self_ckpt_rel = ckpt_p.resolve().relative_to(art_root_res).as_posix()
        self_ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

    snapshots: list[PriorCertifiedCellSnapshot] = []
    for cid in sorted(c.cell_id for c in cell_spec_by_id.values() if c.ladder_stage in exp_stage_set):
        rec = rec_by_id[cid]
        aud = aud_by_id[cid]
        if not aud.passed:
            raise RuntimeError(f"Certified cell {cid} did not pass audit: {aud.audit_errors}")
        trace_p = resolve_strictly_contained_file(art_root_res, rec.trace_npz_rel)
        t0_p = resolve_strictly_contained_file(art_root_res, rec.t0_state_npz_rel)
        trace_sha = hashlib.sha256(trace_p.read_bytes()).hexdigest()
        t0_sha = hashlib.sha256(t0_p.read_bytes()).hexdigest()
        if trace_sha != aud.verified_trace_npz_sha256 or t0_sha != aud.verified_t0_state_npz_sha256:
            raise RuntimeError(f"Hash drift during CPU certification snapshot for {cid}")
        cell_stage = cell_spec_by_id[cid].ladder_stage
        if cell_stage == "ladder_timing":
            raise RuntimeError(f"Unexpected ladder_timing cell {cid} in Track 3B-1 prior certification")
        snapshots.append(
            PriorCertifiedCellSnapshot(
                cell_id=cid,
                ladder_stage=cell_stage,
                source_slurm_job_id=rec.slurm_job_id,
                source_image_sha256=rec.image_sha256,
                source_driver_version=rec.driver_version,
                source_overlay_so_sha256=rec.overlay_so_sha256,
                record_rel=record_rel_by_cell[cid],
                record_sha256=record_sha_by_cell[cid],
                trace_rel=rec.trace_npz_rel,
                trace_sha256=trace_sha,
                t0_state_rel=rec.t0_state_npz_rel,
                t0_state_sha256=t0_sha,
                t0_eleven_field_sha256=aud.verified_t0_eleven_field_sha256,
                final_seven_field_sha256=aud.verified_final_seven_field_sha256,
                input_bundle_sha256=aud.verified_input_bundle_sha256,
                audit_passed=True,
            )
        )

    edge_summaries: list[PriorCertifiedEdgeSummary] = []
    for ev in sorted(edge_receipts, key=lambda x: x.edge_id):
        if (
            not ev.edge_passed
            or not ev.expect_exact_match
            or ev.trace_verdict is None
            or ev.contact_verdict is None
            or ev.trace_verdict.unequal_float32_words != 0
            or ev.contact_verdict.differing_world_steps != 0
        ):
            raise RuntimeError(f"Prior edge {ev.edge_id} did not pass exact verification")
        edge_summaries.append(
            PriorCertifiedEdgeSummary(
                edge_id=ev.edge_id,
                cell_a_id=ev.cell_a_id,
                cell_b_id=ev.cell_b_id,
                expect_exact_match=True,
                edge_passed=True,
                compared_float32_words=ev.trace_verdict.compared_float32_words,
                unequal_float32_words=0,
                compared_world_steps=ev.contact_verdict.compared_world_steps,
                differing_world_steps=0,
            )
        )

    receipt = PriorLadderCertificationReceipt(
        contract_sha256=contract_sha,
        input_manifest_sha256=expected_input_manifest_sha256,
        scene_closure_sha256=scene_closure_sha,
        gpu_model=gpu_model,
        producer_image_sha256=producer_image_sha,
        source_image_sha256=expected_source_image_sha256,
        reviewed_image_bridge=reviewed_image_bridge,
        approved_driver_version=approved_driver_version,
        approved_overlay_so_sha256=approved_overlay_sha,
        approved_self_t350_ckpt_rel=self_ckpt_rel,
        approved_self_t350_ckpt_sha256=self_ckpt_sha,
        prior_rollouts_dirs_rel=tuple(dirs_rel),
        certified_stages=expected_certified_stages,
        verified_cells=tuple(snapshots),
        verified_edges=tuple(edge_summaries),
        all_prior_passed=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = (receipt.model_dump_json(indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_out)
    return receipt, hashlib.sha256(raw_out).hexdigest()
