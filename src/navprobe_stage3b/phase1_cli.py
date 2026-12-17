"""Unified Stage 3B Phase 1 v7 CLI for export, staging specs, freeze-inputs, audits & allocated-node workers."""

from __future__ import annotations

import argparse
import pathlib
from typing import Literal

from navprobe_stage3b.phase0_host_schema import ImageRecord
from navprobe_stage3b.phase1_audit import (
    audit_rollout_artifact_from_disk,
    resolve_cell_endpoint_pins,
)
from navprobe_stage3b.phase1_audit_archive import (
    audit_stage3a_archive_reference_edge_from_disk,
)
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins
from navprobe_stage3b.phase1_audit_edges import audit_frozen_comparison_edge_from_disk
from navprobe_stage3b.phase1_audit_trials import audit_cell_timing_from_disk
from navprobe_stage3b.phase1_cli_args import (
    build_arg_parser,
    parse_gpu_model,
    parse_ladder_stage,
    parse_scene,
    parse_track1_stage,
    require_arg,
)
from navprobe_stage3b.phase1_inputs import load_verified_input_manifest
from navprobe_stage3b.phase1_physical_witness import KinematicRecomputeFn
from navprobe_stage3b.phase1_plan import build_phase1_frozen_contract
from navprobe_stage3b.phase1_preflight import (
    derive_approved_timing_pins_from_receipts,
    load_and_verify_frozen_contract,
    sha256_file_bytes,
)
from navprobe_stage3b.phase1_prior_cert_cpu import certify_prior_stages_cpu
from navprobe_stage3b.phase1_prior_cert_schema import (
    PriorCertBridgeOptions,
    ReviewedImageBridge,
)
from navprobe_stage3b.phase1_schema import Phase1RolloutRecord
from navprobe_stage3b.phase1_schema_trials import Phase1TimingTrialRecord
from navprobe_stage3b.phase1_slurm_wrappers import (
    Phase1PinnedRemotePaths,
    export_hpc3_submit_json,
    render_all_phase1_slurm_specs,
)


def _build_prior_cert_options(args: argparse.Namespace) -> PriorCertBridgeOptions | None:
    if not args.prior_cert_receipt:
        return None
    exp_sha = require_arg(args.expected_prior_cert_receipt_sha256, "--expected-prior-cert-receipt-sha256")
    bridge: ReviewedImageBridge | None = None
    if args.bridge_source_image_sha256:
        img_rec_p = pathlib.Path(require_arg(args.image_record, "--image-record"))
        exp_ir_sha = require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256")
        if sha256_file_bytes(img_rec_p) != exp_ir_sha:
            raise RuntimeError("ImageRecord SHA-256 mismatch while constructing ReviewedImageBridge")
        consumer_sha = ImageRecord.model_validate_json(img_rec_p.read_text(encoding="utf-8")).image_sha256
        bridge = ReviewedImageBridge(
            source_image_sha256=require_arg(args.bridge_source_image_sha256, "--bridge-source-image-sha256"),
            consumer_image_sha256=consumer_sha,
            bridge_reason=require_arg(args.bridge_reason, "--bridge-reason"),
            additional_source_image_sha256s=tuple(args.bridge_additional_source_image_sha256 or ()),
        )
    return PriorCertBridgeOptions(
        receipt_path=pathlib.Path(args.prior_cert_receipt),
        expected_receipt_sha256=exp_sha,
        reviewed_image_bridge=bridge,
        expected_producer_image_sha256=(
            str(args.expected_prior_cert_producer_image_sha256).strip()
            if args.expected_prior_cert_producer_image_sha256
            else None
        ),
    )


def _handle_cpu_modes(args: argparse.Namespace, kinematic_recomputer: KinematicRecomputeFn | None) -> int | None:
    out_p = pathlib.Path(args.out)

    if args.mode == "certify-prior-stages-cpu":
        raw_stages = tuple(s.strip() for s in require_arg(args.expected_certified_stages, "--expected-certified-stages").split(",") if s.strip())
        stages_t: tuple[Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"], ...] = tuple(
            parse_track1_stage(s) for s in raw_stages
        )
        dirs_raw: list[str] = list(args.prior_rollouts_dirs or [])
        if args.prior_rollouts_dir:
            dirs_raw.append(args.prior_rollouts_dir)
        bridge_cpu: ReviewedImageBridge | None = None
        if args.bridge_source_image_sha256:
            ir_p = pathlib.Path(require_arg(args.image_record, "--image-record"))
            if sha256_file_bytes(ir_p) != require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"):
                raise RuntimeError("Producer ImageRecord SHA-256 mismatch")
            bridge_cpu = ReviewedImageBridge(
                source_image_sha256=require_arg(args.bridge_source_image_sha256, "--bridge-source-image-sha256"),
                consumer_image_sha256=ImageRecord.model_validate_json(ir_p.read_text(encoding="utf-8")).image_sha256,
                bridge_reason=require_arg(args.bridge_reason, "--bridge-reason"),
            )
        rec_c, sha_c = certify_prior_stages_cpu(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            gpu_model=parse_gpu_model(args.gpu_model),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            image_record_path=pathlib.Path(require_arg(args.image_record, "--image-record")),
            expected_image_record_sha256=require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"),
            overlay_receipt_path=pathlib.Path(require_arg(args.overlay_receipt, "--overlay-receipt")),
            expected_overlay_receipt_sha256=require_arg(args.expected_overlay_receipt_sha256, "--expected-overlay-receipt-sha256"),
            expected_source_image_sha256=require_arg(args.expected_source_image_sha256, "--expected-source-image-sha256"),
            approved_driver_version=require_arg(args.approved_driver_version, "--approved-driver-version"),
            prior_rollouts_dirs=tuple(pathlib.Path(d) for d in dirs_raw),
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            expected_certified_stages=stages_t, out_path=out_p,
            reviewed_image_bridge=bridge_cpu, kinematic_recomputer=kinematic_recomputer,
        )
        print(f"PRIOR_CERT_CPU ok=True gpu={rec_c.gpu_model} stages={','.join(rec_c.certified_stages)} cells={len(rec_c.verified_cells)} edges={len(rec_c.verified_edges)} sha256={sha_c}")
        return 0

    if args.mode == "export-contract":
        contract = build_phase1_frozen_contract()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
        sha = sha256_file_bytes(out_p)
        print(f"EXPORTED {out_p} sha256={sha} schema_version={contract.schema_version} cells={len(contract.track3b1_cells)} edges={len(contract.track3b1_edges)} trials={len(contract.track3b2_trials)}")
        return 0

    if args.mode == "render-slurm-specs":
        contract, _ = load_and_verify_frozen_contract(
            pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        )
        remote_pins = Phase1PinnedRemotePaths.model_validate_json(
            pathlib.Path(require_arg(args.pinned_remote_paths_json, "--pinned-remote-paths-json")).read_text(encoding="utf-8")
        )
        pf_by_model = {m: f"{remote_pins.artifacts_root_remote}/track3b1_{m}" for m in contract.planned_baseline_models}
        slurm_specs = render_all_phase1_slurm_specs(
            contract=contract, pins=remote_pins, preflight_rollouts_dir_by_model=pf_by_model
        )
        out_p.mkdir(parents=True, exist_ok=True)
        for sp in slurm_specs:
            export_hpc3_submit_json(sp, out_p / f"{sp.name}.json")
        print(f"RENDERED_SLURM_SPECS count={len(slurm_specs)} dir={out_p}")
        return 0

    if args.mode == "audit-rollout":
        contract, _ = load_and_verify_frozen_contract(
            pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        )
        art_r = pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root"))
        in_man, _ = load_verified_input_manifest(
            pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            artifacts_root=art_r,
        )
        rec = Phase1RolloutRecord.model_validate_json(pathlib.Path(require_arg(args.record_json, "--record-json")).read_text(encoding="utf-8"))
        cell = {c.cell_id: c for c in contract.track3b1_cells}[rec.cell_id]
        base_pins = BaseHardwarePins(
            approved_image_sha256=require_arg(args.approved_image_sha256, "--approved-image-sha256"),
            approved_overlay_so_sha256=require_arg(args.approved_overlay_sha256, "--approved-overlay-sha256"),
            approved_driver_version=require_arg(args.approved_driver_version, "--approved-driver-version"),
        )
        ep_pins = resolve_cell_endpoint_pins(
            base_pins=base_pins, cell=cell, input_manifest=in_man,
            approved_self_t350_ckpt_sha256=args.approved_self_t350_ckpt_sha256,
        )
        aud = audit_rollout_artifact_from_disk(
            record=rec, cell=cell, artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            pins=ep_pins,
            scene_root_dir=pathlib.Path(args.local_scenes_dir) if args.local_scenes_dir else None,
            scene_manifest_path=pathlib.Path(args.scene_manifest) if args.scene_manifest else None,
            kinematic_recomputer=kinematic_recomputer,
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(aud.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"AUDIT_ROLLOUT cell={rec.cell_id} passed={aud.passed} errors={list(aud.audit_errors)}")
        return 0 if aud.passed else 2

    if args.mode == "audit-edge":
        contract, _ = load_and_verify_frozen_contract(
            pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        )
        art_r = pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root"))
        in_man, _ = load_verified_input_manifest(
            pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            artifacts_root=art_r,
        )
        edge = {e.edge_id: e for e in contract.track3b1_edges}[require_arg(args.edge_id, "--edge-id")]
        cmap = {c.cell_id: c for c in contract.track3b1_cells}
        ra = Phase1RolloutRecord.model_validate_json(pathlib.Path(require_arg(args.record_a_json, "--record-a-json")).read_text(encoding="utf-8"))
        rb = Phase1RolloutRecord.model_validate_json(pathlib.Path(require_arg(args.record_b_json, "--record-b-json")).read_text(encoding="utf-8"))
        img_sha = require_arg(args.approved_image_sha256, "--approved-image-sha256")
        ov_a = require_arg(args.approved_overlay_sha256, "--approved-overlay-sha256")
        drv_a = require_arg(args.approved_driver_version, "--approved-driver-version")
        pins_a = resolve_cell_endpoint_pins(
            base_pins=BaseHardwarePins(approved_image_sha256=img_sha, approved_overlay_so_sha256=ov_a, approved_driver_version=drv_a),
            cell=cmap[edge.cell_a_id], input_manifest=in_man, approved_self_t350_ckpt_sha256=args.approved_self_t350_ckpt_sha256,
        )
        pins_b = resolve_cell_endpoint_pins(
            base_pins=BaseHardwarePins(
                approved_image_sha256=img_sha,
                approved_overlay_so_sha256=(args.approved_overlay_b_sha256 or ov_a),
                approved_driver_version=(args.approved_driver_b_version or drv_a),
            ),
            cell=cmap[edge.cell_b_id], input_manifest=in_man, approved_self_t350_ckpt_sha256=args.approved_self_t350_ckpt_sha256,
        )
        ev = audit_frozen_comparison_edge_from_disk(
            edge=edge, cell_a=cmap[edge.cell_a_id], cell_b=cmap[edge.cell_b_id], record_a=ra, record_b=rb,
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            pins_a=pins_a, pins_b=pins_b,
            scene_root_dir=pathlib.Path(args.local_scenes_dir) if args.local_scenes_dir else None,
            scene_manifest_path=pathlib.Path(args.scene_manifest) if args.scene_manifest else None,
            kinematic_recomputer=kinematic_recomputer,
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(ev.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"AUDIT_EDGE edge={edge.edge_id} passed={ev.edge_passed} reasons={list(ev.rejection_reasons)}")
        return 0 if ev.edge_passed else 2

    if args.mode == "audit-archive-ref-edge":
        contract, _ = load_and_verify_frozen_contract(
            pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        )
        art_r = pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root"))
        in_man, _ = load_verified_input_manifest(
            pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            artifacts_root=art_r,
        )
        ref_e = {e.ref_edge_id: e for e in contract.stage3a_archive_reference_edges}[require_arg(args.ref_edge_id, "--ref-edge-id")]
        cell = {c.cell_id: c for c in contract.track3b1_cells}[ref_e.hpc3_cell_id]
        rec = Phase1RolloutRecord.model_validate_json(pathlib.Path(require_arg(args.record_json, "--record-json")).read_text(encoding="utf-8"))
        ref_pins = resolve_cell_endpoint_pins(
            base_pins=BaseHardwarePins(
                approved_image_sha256=require_arg(args.approved_image_sha256, "--approved-image-sha256"),
                approved_overlay_so_sha256=require_arg(args.approved_overlay_sha256, "--approved-overlay-sha256"),
                approved_driver_version=require_arg(args.approved_driver_version, "--approved-driver-version"),
            ),
            cell=cell, input_manifest=in_man,
        )
        rev = audit_stage3a_archive_reference_edge_from_disk(
            ref_edge=ref_e, hpc3_cell=cell, hpc3_record=rec, hpc3_pins=ref_pins,
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            stage3a_archive_root=pathlib.Path(require_arg(args.stage3a_archive_root, "--stage3a-archive-root")),
            scene_root_dir=pathlib.Path(args.local_scenes_dir) if args.local_scenes_dir else None,
            scene_manifest_path=pathlib.Path(args.scene_manifest) if args.scene_manifest else None,
            kinematic_recomputer=kinematic_recomputer,
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rev.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"AUDIT_ARCHIVE_REF edge={ref_e.ref_edge_id} passed={rev.audit_passed}")
        return 0 if rev.audit_passed else 2

    if args.mode == "audit-cell-timing":
        contract, _ = load_and_verify_frozen_contract(
            pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        )
        gpu_m = parse_gpu_model(args.gpu_model)
        scene = parse_scene(args.scene)
        if args.nworld is None or args.nworld <= 0:
            raise ValueError("Missing positive --nworld")
        art_root = pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root"))
        timing_pins = derive_approved_timing_pins_from_receipts(
            contract=contract, gpu_model=gpu_m, scene=scene, nworld=args.nworld,
            image_record_path=pathlib.Path(require_arg(args.image_record, "--image-record")),
            expected_image_record_sha256=require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"),
            overlay_receipt_path=pathlib.Path(require_arg(args.overlay_receipt, "--overlay-receipt")),
            expected_overlay_receipt_sha256=require_arg(args.expected_overlay_receipt_sha256, "--expected-overlay-receipt-sha256"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            preflight_rollouts_dir=pathlib.Path(require_arg(args.prior_rollouts_dir, "--prior-rollouts-dir")),
            artifacts_root=art_root, approved_driver_version=args.approved_driver_version,
            scene_root_dir=pathlib.Path(args.local_scenes_dir) if args.local_scenes_dir else None,
            scene_manifest_path=pathlib.Path(args.scene_manifest) if args.scene_manifest else None,
            kinematic_recomputer=kinematic_recomputer,
        )
        timing_specs = tuple(
            t for t in contract.track3b2_trials
            if t.track == "timing" and t.gpu_model == gpu_m and t.scene == scene and t.nworld == args.nworld
        )
        t_dir = pathlib.Path(require_arg(args.trials_dir, "--trials-dir"))
        recs = tuple(
            Phase1TimingTrialRecord.model_validate_json((t_dir / f"{s.trial_spec_id}.json").read_text(encoding="utf-8"))
            for s in timing_specs if (t_dir / f"{s.trial_spec_id}.json").is_file()
        )
        verdict, _receipts = audit_cell_timing_from_disk(
            trials=recs, expected_trial_specs=timing_specs, artifacts_root=art_root, approved_pins=timing_pins
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"AUDIT_TIMING valid={verdict.valid} reasons={list(verdict.rejection_reasons)}")
        return 0 if verdict.valid else 2
    return None


def main(argv: list[str] | None = None, *, kinematic_recomputer: KinematicRecomputeFn | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cpu_rc = _handle_cpu_modes(args, kinematic_recomputer)
    if cpu_rc is not None:
        return cpu_rc

    out_p = pathlib.Path(args.out)
    if args.mode == "freeze-inputs":
        from navprobe_stage3b.phase1_exec_track1_stage import freeze_phase1_inputs_live

        man, msha = freeze_phase1_inputs_live(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
            out_dir=out_p,
        )
        print(f"FROZEN_INPUTS entries={len(man.entries)} manifest_sha256={msha}")
        return 0

    if args.mode == "preflight-node-check":
        from navprobe_stage3b.phase1_exec_track1 import collect_live_node_preflight

        receipt, node_prov = collect_live_node_preflight(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            gpu_model=parse_gpu_model(args.gpu_model),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            image_record_path=pathlib.Path(require_arg(args.image_record, "--image-record")),
            expected_image_record_sha256=require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"),
            overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
            overlay_receipt_path=pathlib.Path(require_arg(args.overlay_receipt, "--overlay-receipt")),
            expected_overlay_receipt_sha256=require_arg(args.expected_overlay_receipt_sha256, "--expected-overlay-receipt-sha256"),
            prior_rollouts_dir=pathlib.Path(args.prior_rollouts_dir) if args.prior_rollouts_dir else None,
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            target_ladder_stage=parse_ladder_stage(args.target_ladder_stage),
            local_scenes_tar_path=pathlib.Path(args.local_scenes_tar) if args.local_scenes_tar else None,
            require_slurm=(not args.no_require_slurm),
            require_initial_empty_cache=(not args.allow_nonempty_cache),
            allow_unprobed_vram_profile=args.allow_unprobed_vram_profile,
            prior_cert_options=_build_prior_cert_options(args),
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(node_prov.model_dump_json(indent=2) + "\n", encoding="utf-8")
        out_p.with_suffix(".receipt.json").write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"PREFLIGHT_OK gpu={receipt.gpu_model} arch={receipt.detected_arch} tar_ok={receipt.local_scenes_tar_sha256_verified}")
        return 0

    if args.mode == "run-track3b1-stage":
        from navprobe_stage3b.phase1_exec_track1_stage import (
            execute_track3b1_ladder_stage_live,
        )

        ok, c_recs, e_recs = execute_track3b1_ladder_stage_live(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            gpu_model=parse_gpu_model(args.gpu_model),
            target_ladder_stage=parse_track1_stage(args.target_ladder_stage),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            image_record_path=pathlib.Path(require_arg(args.image_record, "--image-record")),
            expected_image_record_sha256=require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"),
            overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
            overlay_receipt_path=pathlib.Path(require_arg(args.overlay_receipt, "--overlay-receipt")),
            expected_overlay_receipt_sha256=require_arg(args.expected_overlay_receipt_sha256, "--expected-overlay-receipt-sha256"),
            stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
            out_dir=out_p, artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            job_provenance_path=pathlib.Path(args.job_provenance_json) if args.job_provenance_json else None,
            local_scenes_tar_path=pathlib.Path(args.local_scenes_tar) if args.local_scenes_tar else None,
            require_slurm=(not args.no_require_slurm),
            allow_unprobed_vram_profile=args.allow_unprobed_vram_profile,
            kinematic_recomputer=kinematic_recomputer,
            prior_cert_options=_build_prior_cert_options(args),
        )
        print(f"TRACK3B1_STAGE ok={ok} cells={len(c_recs)} edges={len(e_recs)}")
        return 0 if ok else 2

    if args.mode == "run-track3b1-single-cell":
        from navprobe_stage3b.phase1_exec_track1 import (
            execute_track3b1_single_cell_live,
        )

        rec, aud = execute_track3b1_single_cell_live(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            cell_id=require_arg(args.cell_id, "--cell-id"),
            job_provenance_path=pathlib.Path(require_arg(args.job_provenance_json, "--job-provenance-json")),
            expected_job_provenance_sha256=require_arg(args.expected_job_provenance_sha256, "--expected-job-provenance-sha256"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
            stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
            out_dir=out_p, artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            require_slurm=(not args.no_require_slurm),
        )
        print(f"TRACK3B1_CELL cell={rec.cell_id} passed={rec.passed} audit_passed={aud.passed}")
        return 0 if (rec.passed and aud.passed) else 2

    if args.mode == "run-track3b2-prewarm":
        from navprobe_stage3b.phase1_exec_track2_job import (
            run_track3b2_prewarm_subprocess_live,
        )

        wrec = run_track3b2_prewarm_subprocess_live(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            job_id_logical=require_arg(args.job_id_logical, "--job-id-logical"),
            job_provenance_path=pathlib.Path(require_arg(args.job_provenance_json, "--job-provenance-json")),
            expected_job_provenance_sha256=require_arg(args.expected_job_provenance_sha256, "--expected-job-provenance-sha256"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
            stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            out_path=out_p, require_slurm=(not args.no_require_slurm),
        )
        print(f"TRACK3B2_PREWARM passed={wrec.passed} units={wrec.completed_unit_count} elapsed_s={wrec.warmup_elapsed_s}")
        return 0 if wrec.passed else 2

    if args.mode == "run-track3b2-job":
        from navprobe_stage3b.phase1_exec_track2_job import execute_track3b2_job_live

        ok, _job_aud, verdicts = execute_track3b2_job_live(
            contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
            expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
            job_id_logical=require_arg(args.job_id_logical, "--job-id-logical"),
            input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
            expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
            local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
            scene_manifest=pathlib.Path(require_arg(args.scene_manifest, "--scene-manifest")),
            image_record_path=pathlib.Path(require_arg(args.image_record, "--image-record")),
            expected_image_record_sha256=require_arg(args.expected_image_record_sha256, "--expected-image-record-sha256"),
            overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
            overlay_receipt_path=pathlib.Path(require_arg(args.overlay_receipt, "--overlay-receipt")),
            expected_overlay_receipt_sha256=require_arg(args.expected_overlay_receipt_sha256, "--expected-overlay-receipt-sha256"),
            stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
            preflight_rollouts_dir=pathlib.Path(require_arg(args.prior_rollouts_dir, "--prior-rollouts-dir")),
            artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
            out_dir=out_p,
            local_scenes_tar_path=pathlib.Path(args.local_scenes_tar) if args.local_scenes_tar else None,
            require_slurm=(not args.no_require_slurm),
            allow_unprobed_vram_profile=args.allow_unprobed_vram_profile,
            kinematic_recomputer=kinematic_recomputer,
            prior_cert_options=_build_prior_cert_options(args),
        )
        print(f"TRACK3B2_JOB ok={ok} cells_audited={len(verdicts)}")
        return 0 if ok else 2

    from navprobe_stage3b.phase1_exec_track2 import execute_track3b2_single_trial_live

    return execute_track3b2_single_trial_live(
        contract_path=pathlib.Path(require_arg(args.frozen_contract_json, "--frozen-contract-json")),
        expected_contract_sha256=require_arg(args.expected_contract_sha256, "--expected-contract-sha256"),
        trial_spec_id=require_arg(args.trial_spec_id, "--trial-spec-id"),
        job_provenance_path=pathlib.Path(require_arg(args.job_provenance_json, "--job-provenance-json")),
        expected_job_provenance_sha256=require_arg(args.expected_job_provenance_sha256, "--expected-job-provenance-sha256"),
        certified_anchors_path=pathlib.Path(require_arg(args.certified_anchors_json, "--certified-anchors-json")),
        expected_certified_anchors_sha256=require_arg(args.expected_certified_anchors_sha256, "--expected-certified-anchors-sha256"),
        input_manifest_path=pathlib.Path(require_arg(args.input_manifest, "--input-manifest")),
        expected_input_manifest_sha256=require_arg(args.expected_input_manifest_sha256, "--expected-input-manifest-sha256"),
        local_scenes_dir=pathlib.Path(require_arg(args.local_scenes_dir, "--local-scenes-dir")),
        overlay_so_path=pathlib.Path(require_arg(args.overlay_so, "--overlay-so")),
        stage3a_t350_ckpt_path=pathlib.Path(require_arg(args.stage3a_t350_ckpt, "--stage3a-t350-ckpt")),
        artifacts_root=pathlib.Path(require_arg(args.artifacts_root, "--artifacts-root")),
        out_path=out_p, require_slurm=(not args.no_require_slurm),
    )


if __name__ == "__main__":
    raise SystemExit(main())
