"""Independent on-disk rollout, cross-artifact binding, endpoint-pinned edge, and ladder auditor (V6-2, V6-3)."""

from __future__ import annotations

import hashlib
import pathlib
from collections import Counter

import numpy as np

from navprobe_stage3b.phase0_schema import Hpc3GpuModel, is_hex64
from navprobe_stage3b.phase1_audit_csr import (
    BaseHardwarePins as BaseHardwarePins,
)
from navprobe_stage3b.phase1_audit_csr import (
    ContactCsrAuditVerdict as ContactCsrAuditVerdict,
)
from navprobe_stage3b.phase1_audit_csr import (
    EndpointProvenancePins as EndpointProvenancePins,
)
from navprobe_stage3b.phase1_audit_csr import (
    KinematicRecomputeFn as KinematicRecomputeFn,
)
from navprobe_stage3b.phase1_audit_csr import (
    KinematicWitnessArrays as KinematicWitnessArrays,
)
from navprobe_stage3b.phase1_audit_csr import (
    build_scene_xml_kinematic_recomputer as build_scene_xml_kinematic_recomputer,
)
from navprobe_stage3b.phase1_audit_csr import (
    compare_raw_contact_multisets_csr as compare_raw_contact_multisets_csr,
)
from navprobe_stage3b.phase1_audit_csr import (
    compute_final_seven_field_sha256 as compute_final_seven_field_sha256,
)
from navprobe_stage3b.phase1_audit_csr import (
    evaluate_recomputed_physical_witnesses,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_edges import validate_comparison_edge
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    resolve_approved_input_entry,
    validate_frozen_input_manifest_strict,
    verify_and_load_cell_input_bundle,
    verify_checkpoint_matches_t0_state,
    verify_saved_t0_continuation_npz,
)
from navprobe_stage3b.phase1_prior_cert import (
    PreverifiedRolloutEntry as PreverifiedRolloutEntry,
)
from navprobe_stage3b.phase1_prior_cert import (
    ReviewedImageBridge as ReviewedImageBridge,
)
from navprobe_stage3b.phase1_prior_cert import (
    VerifiedRolloutArtifactReceipt as VerifiedRolloutArtifactReceipt,
)
from navprobe_stage3b.phase1_prior_cert import (
    canonical_record_sha256,
    image_pair_explicitly_bridged,
)
from navprobe_stage3b.phase1_prior_cert import (
    make_preverified_rollout_entry as make_preverified_rollout_entry,
)
from navprobe_stage3b.phase1_schema import (
    PHASE1_CONTROLLED_DRIVER_VERSION,
    STAGE3A_T350_CKPT_SHA256,
    TRACKED_SEVEN_FIELDS,
    ExecutionLadderStage,
    InterventionId,
    Phase1ComparisonEdge,
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
    StratumId,
    StrictPhase1Model,
)
from navprobe_stage3b.phase1_stats import (
    Float32Array,
    RawTraceComparisonVerdict,
    compare_raw_float32_arrays_strict,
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


def resolve_contained_path(artifacts_root: pathlib.Path, rel_str: str) -> pathlib.Path | None:
    if not rel_str.strip():
        return None
    rel_p = pathlib.Path(rel_str)
    if rel_p.is_absolute():
        return None
    resolved = (artifacts_root / rel_p).resolve()
    if not resolved.is_relative_to(artifacts_root.resolve()):
        return None
    return resolved


def _resolve_kinematic_oracle(
    *,
    scene_root_dir: pathlib.Path | None,
    scene_manifest_path: pathlib.Path | None,
    kinematic_recomputer: KinematicRecomputeFn | None,
) -> KinematicRecomputeFn | None:
    if kinematic_recomputer is not None:
        return kinematic_recomputer
    if scene_root_dir is not None and scene_manifest_path is not None:
        return build_scene_xml_kinematic_recomputer(scene_root_dir, scene_manifest_path)
    return None


def resolve_cell_endpoint_pins(
    *,
    base_pins: BaseHardwarePins,
    cell: Phase1RolloutCellSpec,
    input_manifest: FrozenInputManifest,
    approved_self_t350_ckpt_sha256: str | None = None,
) -> EndpointProvenancePins:
    """Resolve approved per-cell input bundle and checkpoint SHA-256 strictly from frozen input manifest (V6-2)."""
    ent = resolve_approved_input_entry(
        input_manifest,
        scene=cell.scene,
        window=cell.window,
        nworld=cell.nworld,
        steps=cell.steps,
        logical_env_ids=cell.logical_env_ids,
    )
    ckpt_pin: str | None = None
    if cell.checkpoint_source == "stage3a_ac59348e":
        ckpt_pin = STAGE3A_T350_CKPT_SHA256
    elif cell.checkpoint_source == "self_n1_t350":
        ckpt_pin = approved_self_t350_ckpt_sha256
    return EndpointProvenancePins(
        approved_image_sha256=base_pins.approved_image_sha256,
        approved_overlay_so_sha256=base_pins.approved_overlay_so_sha256,
        approved_driver_version=base_pins.approved_driver_version,
        approved_input_bundle_sha256=ent.sha256,
        approved_checkpoint_sha256=ckpt_pin,
    )


def _bitwise_f32_diffs(a: np.ndarray[tuple[int, ...], np.dtype[np.generic]], b: np.ndarray[tuple[int, ...], np.dtype[np.generic]]) -> int:
    fa = np.ascontiguousarray(a, dtype=np.dtype("<f4"))
    fb = np.ascontiguousarray(b, dtype=np.dtype("<f4"))
    if fa.shape != fb.shape:
        return -1
    return int(np.count_nonzero(fa.view(np.uint32) != fb.view(np.uint32)))


def audit_rollout_artifact_from_disk(
    *,
    record: Phase1RolloutRecord,
    cell: Phase1RolloutCellSpec,
    artifacts_root: pathlib.Path,
    pins: EndpointProvenancePins,
    scene_root_dir: pathlib.Path | None = None,
    scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
) -> VerifiedRolloutArtifactReceipt:
    """Audit rollout record + bind raw input bundle, checkpoint, 11-field t0, trace frame 0, applied ctrl & kinematics (V6-2)."""
    errs: list[str] = []
    if record.cell_id != cell.cell_id:
        errs.append(f"cell_id_mismatch:{record.cell_id}!={cell.cell_id}")
    if record.gpu_model != cell.gpu_model:
        errs.append(f"gpu_model_mismatch:{record.gpu_model}!={cell.gpu_model}")
    if record.expected_arch != cell.expected_arch or record.detected_arch != cell.expected_arch:
        errs.append(f"arch_mismatch:exp={record.expected_arch},det={record.detected_arch},cell={cell.expected_arch}")
    if (
        record.scene != cell.scene
        or record.window != cell.window
        or record.nworld != cell.nworld
        or record.steps != cell.steps
        or record.variant != cell.variant
        or record.ladder_stage != cell.ladder_stage
        or record.checkpoint_source != cell.checkpoint_source
    ):
        errs.append("record_metadata_mismatch_against_frozen_cell")
    if record.image_sha256 != pins.approved_image_sha256:
        errs.append("unapproved_image_sha256")
    if record.overlay_so_sha256 != pins.approved_overlay_so_sha256:
        errs.append("unapproved_overlay_so_sha256")
    if record.driver_version != pins.approved_driver_version:
        errs.append("unapproved_driver_version")
    if record.input_bundle_sha256 != pins.approved_input_bundle_sha256:
        errs.append(f"unapproved_input_bundle_sha256:{record.input_bundle_sha256}!={pins.approved_input_bundle_sha256}")
    if record.step_cursor != cell.steps:
        errs.append(f"step_cursor_mismatch:{record.step_cursor}!={cell.steps}")
    if not record.telemetry_pre.telemetry_ok or not record.telemetry_post.telemetry_ok:
        errs.append("rollout_telemetry_not_ok")
    if record.telemetry_pre.gpu_uuid != record.gpu_uuid or record.telemetry_post.gpu_uuid != record.gpu_uuid:
        errs.append("rollout_telemetry_gpu_uuid_mismatch")
    if record.wp_pool_highwater_source.strip() in ("", "unavailable"):
        errs.append(f"rollout_wp_pool_highwater_unavailable:{record.wp_pool_highwater_source}")
    if not record.passed or not record.vram_guard_passed:
        errs.append("record_reported_failed_or_vram_guard_failed")

    # 1. Verify raw on-disk input bundle against APPROVED manifest SHA-256 (never self-reported!)
    in_path = resolve_contained_path(artifacts_root, record.input_bundle_rel)
    qpos0: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    qvel0: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    ctrl_seq: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
    if in_path is None:
        errs.append(f"invalid_input_bundle_rel:{record.input_bundle_rel!r}")
    else:
        in_ok, in_errs, qpos0, qvel0, ctrl_seq = verify_and_load_cell_input_bundle(
            cell=cell, input_bundle_path=in_path, expected_sha256=pins.approved_input_bundle_sha256
        )
        if not in_ok:
            errs.extend(in_errs)

    # 2. Verify raw 11-field t0 continuation NPZ on disk
    t0_path = resolve_contained_path(artifacts_root, record.t0_state_npz_rel)
    t0_pre: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
    t0_post: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
    if t0_path is None:
        errs.append(f"invalid_t0_state_npz_rel:{record.t0_state_npz_rel!r}")
    else:
        t0_ok, t0_errs, t0_pre, t0_post = verify_saved_t0_continuation_npz(
            t0_npz_path=t0_path,
            expected_t0_npz_sha256=record.t0_state_npz_sha256,
            scene=cell.scene,
            nworld=cell.nworld,
            expected_pre_sha256=record.t0_pre_capture_sha256,
            expected_post_sha256=record.t0_post_restore_sha256,
        )
        if not t0_ok:
            errs.extend(t0_errs)

    # 3. Bind checkpoint OR initial qpos0/qvel0/ctrl0 to t0 state with proper shared/self semantics (V6-2)
    if cell.checkpoint_source == "none":
        if record.checkpoint_sha256 != "" or record.checkpoint_npz_rel != "":
            errs.append("unexpected_checkpoint_fields_for_none_source")
        if t0_post and qpos0 is not None and qvel0 is not None and ctrl_seq is not None:
            dq = _bitwise_f32_diffs(t0_post["qpos"], qpos0)
            dv = _bitwise_f32_diffs(t0_post["qvel"], qvel0)
            dc = _bitwise_f32_diffs(t0_post["ctrl"], ctrl_seq[0])
            if dq != 0:
                errs.append(f"t0_post_qpos_vs_input_qpos0_mismatch:{dq}")
            if dv != 0:
                errs.append(f"t0_post_qvel_vs_input_qvel0_mismatch:{dv}")
            if dc != 0:
                errs.append(f"t0_post_ctrl_vs_input_ctrl0_mismatch:{dc}")
    else:
        exp_ckpt_sha = STAGE3A_T350_CKPT_SHA256 if cell.checkpoint_source == "stage3a_ac59348e" else (
            pins.approved_checkpoint_sha256 or ""
        )
        if not is_hex64(exp_ckpt_sha):
            errs.append(f"missing_approved_checkpoint_sha256_for_{cell.checkpoint_source}")
        elif record.checkpoint_sha256 != exp_ckpt_sha:
            errs.append(f"checkpoint_sha256_mismatch:{record.checkpoint_sha256}!={exp_ckpt_sha}")
        ckpt_p = resolve_contained_path(artifacts_root, record.checkpoint_npz_rel)
        if ckpt_p is None:
            errs.append(f"invalid_checkpoint_npz_rel:{record.checkpoint_npz_rel!r}")
        elif is_hex64(exp_ckpt_sha) and t0_pre:
            ck_ok, ck_errs = verify_checkpoint_matches_t0_state(
                ckpt_path=ckpt_p,
                expected_ckpt_sha256=exp_ckpt_sha,
                scene=cell.scene,
                nworld=cell.nworld,
                allow_env0_broadcast=(cell.checkpoint_source == "stage3a_ac59348e"),
                t0_pre_state=t0_pre,
            )
            if not ck_ok:
                errs.extend(ck_errs)

    # 4. Verify raw trace NPZ on disk
    npz_path = resolve_contained_path(artifacts_root, record.trace_npz_rel)
    if npz_path is None or not npz_path.is_file():
        errs.append(f"trace_npz_missing_or_escaped:{record.trace_npz_rel!r}")
        return VerifiedRolloutArtifactReceipt(
            cell_id=cell.cell_id, trace_npz_path=str(npz_path or ""), verified_trace_npz_sha256="",
            verified_input_bundle_sha256=record.input_bundle_sha256, verified_t0_state_npz_sha256=record.t0_state_npz_sha256,
            verified_final_seven_field_sha256="", recomputed_mj_overflow_union=-1, recomputed_warp_error_union=-1,
            recomputed_all_finite=False, recomputed_min_world_contacts=0, recomputed_min_body_com_z_m=None,
            recomputed_min_geom_z_m=None, recomputed_witness_passed=False, passed=False, audit_errors=tuple(errs),
        )

    actual_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if actual_sha != record.trace_npz_sha256:
        errs.append(f"trace_npz_sha256_mismatch:{actual_sha}!={record.trace_npz_sha256}")

    try:
        fields, mj_m, wp_m, _offs, wflat, _gflat, bcom, mgeom, mug_z, applied_ctrl = load_rollout_npz_raw(
            npz_path, scene=cell.scene, expected_steps=cell.steps,
            expected_nworld=cell.nworld, expected_logical_env_ids=cell.logical_env_ids,
        )
    except (OSError, ValueError) as exc:
        errs.append(f"raw_npz_load_invalid:{exc}")
        return VerifiedRolloutArtifactReceipt(
            cell_id=cell.cell_id, trace_npz_path=str(npz_path), verified_trace_npz_sha256=actual_sha,
            verified_input_bundle_sha256=record.input_bundle_sha256, verified_t0_state_npz_sha256=record.t0_state_npz_sha256,
            verified_final_seven_field_sha256="", recomputed_mj_overflow_union=-1, recomputed_warp_error_union=-1,
            recomputed_all_finite=False, recomputed_min_world_contacts=0, recomputed_min_body_com_z_m=None,
            recomputed_min_geom_z_m=None, recomputed_witness_passed=False, passed=False, audit_errors=tuple(errs),
        )

    # 5. Cross-bind t0_post <-> trace frame 0 (ALL 7 fields) AND input ctrl_seq <-> applied_ctrl_seq (V6-2)!
    if t0_post:
        for fld in TRACKED_SEVEN_FIELDS:
            if fld in t0_post:
                df = _bitwise_f32_diffs(fields[fld][0], t0_post[fld])
                if df != 0:
                    errs.append(f"t0_post_vs_trace_frame0_mismatch:{fld}:{df}")
    if ctrl_seq is not None:
        dc_seq = _bitwise_f32_diffs(applied_ctrl, ctrl_seq)
        if dc_seq != 0:
            errs.append(f"applied_ctrl_seq_vs_input_bundle_mismatch:{dc_seq}")

    all_fin = all(bool(np.all(np.isfinite(fields[f]))) for f in TRACKED_SEVEN_FIELDS)
    if not all_fin:
        errs.append("nonfinite_raw_trace_fields")
    final_sha = compute_final_seven_field_sha256(fields)
    if final_sha != record.final_seven_field_sha256:
        errs.append("final_seven_field_sha256_mismatch")
    mj_or = int(np.bitwise_or.reduce(mj_m))
    wp_or = int(np.bitwise_or.reduce(wp_m))
    if mj_or != 0 or wp_or != 0:
        errs.append(f"nonzero_recomputed_masks:mj={mj_or},wp={wp_or}")

    # 6. Independently recompute kinematics from raw qpos (NEVER trust saved height arrays alone!)
    oracle = _resolve_kinematic_oracle(
        scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer
    )
    counts_w = np.bincount(wflat, minlength=cell.nworld) if wflat.size > 0 else np.zeros((cell.nworld,), dtype=np.int64)
    min_w_contacts = int(np.min(counts_w))
    wit_ok = False
    min_com: float | None = None
    min_gz: float | None = None
    if oracle is None:
        errs.append("missing_kinematic_recomputation_oracle:provide_scene_root_or_oracle")
    else:
        recomputed = oracle(cell.scene, fields["qpos"], cell.logical_env_ids)
        wit_ok, raw_min_com, raw_min_gz, wit_errs = evaluate_recomputed_physical_witnesses(
            cell=cell, fields=fields, saved_bcom=bcom, saved_mgeom=mgeom, saved_mug_z=mug_z,
            recomputed=recomputed, min_world_contacts=min_w_contacts,
        )
        errs.extend(wit_errs)
        min_com = raw_min_com if np.isfinite(raw_min_com) else None
        min_gz = raw_min_gz if np.isfinite(raw_min_gz) else None

    return VerifiedRolloutArtifactReceipt(
        cell_id=cell.cell_id, trace_npz_path=str(npz_path), verified_trace_npz_sha256=actual_sha,
        verified_input_bundle_sha256=record.input_bundle_sha256, verified_t0_state_npz_sha256=record.t0_state_npz_sha256,
        verified_t0_eleven_field_sha256=record.t0_post_restore_sha256 if t0_post else "",
        verified_final_seven_field_sha256=final_sha, recomputed_mj_overflow_union=mj_or,
        recomputed_warp_error_union=wp_or, recomputed_all_finite=all_fin,
        recomputed_min_world_contacts=min_w_contacts, recomputed_min_body_com_z_m=min_com,
        recomputed_min_geom_z_m=min_gz, recomputed_witness_passed=wit_ok,
        passed=(len(errs) == 0), audit_errors=tuple(errs),
    )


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
