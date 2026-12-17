"""Track 3B-2 job anchors: certified once per job from its node preflight, then re-verified by each child worker."""

from __future__ import annotations

import pathlib

from navprobe_stage3b.phase0_constants import GPU_MODEL_EXPECTED_ARCH
from navprobe_stage3b.phase1_audit import (
    audit_rollout_artifact_from_disk,
    resolve_cell_endpoint_pins,
)
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins
from navprobe_stage3b.phase1_inputs import (
    load_verified_input_manifest,
)
from navprobe_stage3b.phase1_physical_witness import KinematicRecomputeFn
from navprobe_stage3b.phase1_preflight import sha256_file_bytes
from navprobe_stage3b.phase1_prior_cert import (
    VerifiedPriorSnapshot,
)
from navprobe_stage3b.phase1_schema import (
    Phase1FrozenContract,
    Phase1NodeRunProvenance,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CertifiedAnchorEntry,
    Phase1CertifiedJobAnchorsReceipt,
)


def certify_track3b2_job_anchors_once(
    *, contract: Phase1FrozenContract, contract_sha256: str, job_id_logical: str,
    job_prov: Phase1NodeRunProvenance, input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str, preflight_rollouts_dir: pathlib.Path,
    artifacts_root: pathlib.Path, out_path: pathlib.Path,
    scene_root_dir: pathlib.Path | None = None, scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    verified_prior_snapshot: VerifiedPriorSnapshot | None = None,
) -> tuple[Phase1CertifiedJobAnchorsReceipt, str]:
    """Audit all Track 3B-1 preflight anchors for a Track 3B-2 job ONCE and save immutable receipt (V6-5)."""
    job = next(j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical)
    if job.gpu_model != job_prov.gpu_model:
        raise RuntimeError(f"Job {job_id_logical} model {job.gpu_model} != job provenance {job_prov.gpu_model}")
    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    base_pins = BaseHardwarePins(
        approved_image_sha256=job_prov.slurm.container_image_sha256,
        approved_overlay_so_sha256=job_prov.overlay_so_sha256,
        approved_driver_version=job_prov.detected_driver_version,
    )
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    entries: list[Phase1CertifiedAnchorEntry] = []
    seen_cells: set[str] = set()
    for nw in job.nworlds:
        t_specs = [
            s for s in contract.track3b2_trials
            if s.track == "timing" and s.gpu_model == job.gpu_model and s.scene == job.scene and s.nworld == nw
        ]
        for tv in ("ALL_W", "ALL_U", "ALL_PR"):
            cids = {s.preflight_cell_id for s in t_specs if s.timing_variant == tv and s.preflight_cell_id is not None}
            if len(cids) != 1:
                raise RuntimeError(f"Expected 1 preflight anchor for {job_id_logical} n={nw} {tv}, got {cids}")
            cid = next(iter(cids))
            if cid in seen_cells:
                continue
            seen_cells.add(cid)
            cell = cell_by_id[cid]
            if verified_prior_snapshot is not None:
                if cid not in verified_prior_snapshot.cell_snapshots_by_id:
                    raise RuntimeError(f"Preflight anchor {cid} missing from verified prior certification snapshot")
                cs = verified_prior_snapshot.cell_snapshots_by_id[cid]
                entries.append(
                    Phase1CertifiedAnchorEntry(
                        preflight_cell_id=cid, scene=cell.scene, window=cell.window, nworld=cell.nworld,
                        timing_variant=tv, approved_input_bundle_sha256=cs.input_bundle_sha256,
                        verified_trace_npz_rel=cs.trace_rel, verified_trace_npz_sha256=cs.trace_sha256,
                        verified_final_seven_field_sha256=cs.final_seven_field_sha256,
                        verified_t0_state_npz_sha256=cs.t0_state_sha256,
                        verified_t0_eleven_field_sha256=cs.t0_eleven_field_sha256,
                    )
                )
            else:
                ep_pins = resolve_cell_endpoint_pins(base_pins=base_pins, cell=cell, input_manifest=input_manifest)
                rec = Phase1RolloutRecord.model_validate_json((preflight_rollouts_dir / f"{cid}_record.json").read_text(encoding="utf-8"))
                aud = audit_rollout_artifact_from_disk(
                    record=rec, cell=cell, artifacts_root=artifacts_root, pins=ep_pins,
                    scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
                )
                if not aud.passed:
                    raise RuntimeError(f"Preflight anchor {cid} failed on-disk audit: {aud.audit_errors}")
                rel_trace = str(pathlib.Path(aud.trace_npz_path).resolve().relative_to(artifacts_root.resolve()))
                entries.append(
                    Phase1CertifiedAnchorEntry(
                        preflight_cell_id=cid, scene=cell.scene, window=cell.window, nworld=cell.nworld,
                        timing_variant=tv, approved_input_bundle_sha256=ep_pins.approved_input_bundle_sha256,
                        verified_trace_npz_rel=rel_trace, verified_trace_npz_sha256=aud.verified_trace_npz_sha256,
                        verified_final_seven_field_sha256=aud.verified_final_seven_field_sha256,
                        verified_t0_state_npz_sha256=aud.verified_t0_state_npz_sha256,
                        verified_t0_eleven_field_sha256=aud.verified_t0_eleven_field_sha256,
                    )
                )
    receipt = Phase1CertifiedJobAnchorsReceipt(
        job_id_logical=job_id_logical, gpu_model=job.gpu_model, expected_arch=GPU_MODEL_EXPECTED_ARCH[job.gpu_model],
        scene=job.scene, contract_sha256=contract_sha256, input_manifest_sha256=expected_input_manifest_sha256,
        image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
        driver_version=job_prov.detected_driver_version, anchors=tuple(entries),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return receipt, sha256_file_bytes(out_path)


def verify_certified_job_anchors_for_child(
    *,
    anchors_path: pathlib.Path,
    expected_anchors_sha256: str,
    job_prov: Phase1NodeRunProvenance,
) -> tuple[Phase1CertifiedJobAnchorsReceipt, dict[str, Phase1CertifiedAnchorEntry]]:
    """O(1) child verification of immutable job-certified Track 3B-1 anchors receipt (V6-5)."""
    actual_sha = sha256_file_bytes(anchors_path)
    if actual_sha != expected_anchors_sha256:
        raise RuntimeError(f"Certified anchors SHA-256 mismatch: {actual_sha} != {expected_anchors_sha256}")
    rec = Phase1CertifiedJobAnchorsReceipt.model_validate_json(anchors_path.read_text(encoding="utf-8"))
    if (
        rec.gpu_model != job_prov.gpu_model
        or rec.expected_arch != GPU_MODEL_EXPECTED_ARCH[job_prov.gpu_model]
        or rec.contract_sha256 != job_prov.contract_sha256
        or rec.input_manifest_sha256 != job_prov.input_manifest_sha256
        or rec.image_sha256 != job_prov.slurm.container_image_sha256
        or rec.overlay_so_sha256 != job_prov.overlay_so_sha256
        or rec.driver_version != job_prov.detected_driver_version
    ):
        raise RuntimeError("Certified job anchors receipt provenance mismatch against job provenance")
    return rec, {a.preflight_cell_id: a for a in rec.anchors}
