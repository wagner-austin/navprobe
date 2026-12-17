"""Independent on-disk rollout-artifact audit and cross-artifact binding, with the path and pin resolvers.

The endpoint-pinned edge audit and ladder certification built on these live in phase1_audit_edges.
"""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np

from navprobe_stage3b.phase0_constants import is_hex64
from navprobe_stage3b.phase1_audit_csr import (
    BaseHardwarePins,
    EndpointProvenancePins,
    compute_final_seven_field_sha256,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    resolve_approved_input_entry,
    verify_and_load_cell_input_bundle,
    verify_checkpoint_matches_t0_state,
    verify_saved_t0_continuation_npz,
)
from navprobe_stage3b.phase1_physical_witness import (
    KinematicRecomputeFn,
    build_scene_xml_kinematic_recomputer,
    evaluate_recomputed_physical_witnesses,
)
from navprobe_stage3b.phase1_prior_cert import VerifiedRolloutArtifactReceipt
from navprobe_stage3b.phase1_schema import (
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_types import (
    STAGE3A_T350_CKPT_SHA256,
    TRACKED_SEVEN_FIELDS,
)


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


