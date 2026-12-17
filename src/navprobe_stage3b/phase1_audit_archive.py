"""Independent on-disk auditor for the 20 declared Stage 3A cross-stack archive-reference edges (V5-6)."""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np

from navprobe_stage3b.phase1_audit import (
    audit_rollout_artifact_from_disk,
)
from navprobe_stage3b.phase1_audit_csr import (
    ContactCsrAuditVerdict,
    EndpointProvenancePins,
    compare_raw_contact_multisets_csr,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_physical_witness import KinematicRecomputeFn
from navprobe_stage3b.phase1_schema import (
    Phase1ArchiveReferenceEdge,
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_stats import (
    Float32Array,
    RawTraceComparisonVerdict,
    compare_raw_float32_arrays_strict,
)
from navprobe_stage3b.phase1_types import (
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    SceneId,
    StrictPhase1Model,
)


class VerifiedArchiveReferenceAuditReceipt(StrictPhase1Model):
    """Audited cross-stack/cross-driver comparison against a frozen Stage 3A archived trace (V5-6)."""

    ref_edge_id: str
    hpc3_cell_id: str
    stage3a_host: str
    stage3a_arch: str
    stage3a_driver: str
    stage3a_cuda_toolkit: str
    stage3a_trace_path: str
    stage3a_trace_sha256_verified: bool
    hpc3_endpoint_passed: bool
    stratum: str
    expect_exact_match: bool
    shared_logical_env_ids: tuple[int, ...]
    compared_step_count: int
    trace_verdict: RawTraceComparisonVerdict | None
    contact_verdict: ContactCsrAuditVerdict | None
    audit_passed: bool
    rejection_reasons: tuple[str, ...]


def _load_stage3a_archive_trace_raw(
    npz_path: pathlib.Path,
    *,
    scene: SceneId,
    required_step_count: int,
    required_logical_ids: tuple[int, ...],
) -> tuple[
    dict[str, Float32Array],
    tuple[int, ...],
    int,
    int,
    int,
    int,
    np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    np.ndarray[tuple[int, ...], np.dtype[np.int32]],
]:
    """Load raw Stage 3A archived trace.npz (exact 7 fields, logical_env_ids, per-step masks, CSR contacts)."""
    required = set(TRACKED_SEVEN_FIELDS) | {
        "logical_env_ids", "mj_overflow_per_step", "warp_error_per_step",
        "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
    }
    dims = SCENE_FIELD_DIMS[scene]
    with np.load(str(npz_path), allow_pickle=False) as z:
        missing = sorted(required - set(z.files))
        if missing:
            raise ValueError(f"Stage 3A archive {npz_path.name} missing arrays: {missing}")
        lids_arr = np.ascontiguousarray(z["logical_env_ids"])
        if lids_arr.ndim != 1 or not np.issubdtype(lids_arr.dtype, np.integer):
            raise ValueError(f"Stage 3A archive {npz_path.name} invalid logical_env_ids")
        lids = tuple(int(x) for x in lids_arr.tolist())
        nworld = len(lids)
        for eid in required_logical_ids:
            if eid not in lids:
                raise ValueError(f"Stage 3A archive {npz_path.name} missing logical_env_id={eid}")

        fields: dict[str, Float32Array] = {}
        t_len = -1
        for f in TRACKED_SEVEN_FIELDS:
            arr = np.ascontiguousarray(z[f])
            if arr.dtype != np.dtype("<f4") or arr.ndim != 3 or arr.shape[1] != nworld or arr.shape[2] != dims[f]:
                raise ValueError(f"Stage 3A archive {npz_path.name}.{f} bad shape/dtype {arr.shape} {arr.dtype}")
            if t_len < 0:
                t_len = int(arr.shape[0])
            elif int(arr.shape[0]) != t_len:
                raise ValueError(f"Stage 3A archive {npz_path.name}.{f} inconsistent T={arr.shape[0]} vs {t_len}")
            fields[f] = arr
        if t_len < required_step_count:
            raise ValueError(f"Stage 3A archive {npz_path.name} has {t_len} frames < required {required_step_count}")

        steps = t_len - 1
        mj_m = np.ascontiguousarray(z["mj_overflow_per_step"], dtype=np.dtype("<i4"))
        wp_m = np.ascontiguousarray(z["warp_error_per_step"], dtype=np.dtype("<i4"))
        if mj_m.shape != (steps,) or wp_m.shape != (steps,):
            raise ValueError(f"Stage 3A archive {npz_path.name} mask shape mismatch: {mj_m.shape}/{wp_m.shape}")
        cmp_steps = max(1, required_step_count - 1)
        mj_or = int(np.bitwise_or.reduce(mj_m[:cmp_steps]))
        wp_or = int(np.bitwise_or.reduce(wp_m[:cmp_steps]))

        offs = np.ascontiguousarray(z["contact_offsets"], dtype=np.dtype("<i4"))
        wflat = np.ascontiguousarray(z["contact_worldid_flat"], dtype=np.dtype("<i4"))
        gflat = np.ascontiguousarray(z["contact_geom_flat"], dtype=np.dtype("<i4"))
    return fields, lids, steps, nworld, mj_or, wp_or, offs, wflat, gflat


def audit_stage3a_archive_reference_edge_from_disk(
    *,
    ref_edge: Phase1ArchiveReferenceEdge,
    hpc3_cell: Phase1RolloutCellSpec,
    hpc3_record: Phase1RolloutRecord,
    hpc3_pins: EndpointProvenancePins,
    artifacts_root: pathlib.Path,
    stage3a_archive_root: pathlib.Path,
    scene_root_dir: pathlib.Path | None = None,
    scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
) -> VerifiedArchiveReferenceAuditReceipt:
    """Audit a declared Stage 3A cross-stack reference edge against the actual frozen Stage 3A trace.npz (V5-6)."""
    reasons: list[str] = []
    if ref_edge.hpc3_cell_id != hpc3_cell.cell_id:
        raise ValueError(f"ref_edge.hpc3_cell_id {ref_edge.hpc3_cell_id!r} != hpc3_cell.cell_id {hpc3_cell.cell_id!r}")
    if ref_edge.stratum != "cross_stack_cross_driver_reference" or ref_edge.expect_exact_match is not False:
        raise ValueError(f"Invalid archive reference edge stratum/expectation: {ref_edge.ref_edge_id}")

    hpc3_audit = audit_rollout_artifact_from_disk(
        record=hpc3_record, cell=hpc3_cell, artifacts_root=artifacts_root, pins=hpc3_pins,
        scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
    )
    if not hpc3_audit.passed:
        reasons.append(f"hpc3_endpoint_failed:{','.join(hpc3_audit.audit_errors)}")

    rel_p = pathlib.Path(ref_edge.stage3a_archive_rel_path)
    arch_path = (stage3a_archive_root / rel_p).resolve()
    sha_ok = False
    if rel_p.is_absolute() or not arch_path.is_relative_to(stage3a_archive_root.resolve()) or not arch_path.is_file():
        reasons.append(f"stage3a_archive_missing_or_escaped:{ref_edge.stage3a_archive_rel_path}")
    else:
        actual_sha = hashlib.sha256(arch_path.read_bytes()).hexdigest()
        sha_ok = actual_sha == ref_edge.stage3a_trace_sha256
        if not sha_ok:
            reasons.append(f"stage3a_trace_sha256_mismatch:{actual_sha}!={ref_edge.stage3a_trace_sha256}")

    if reasons:
        return VerifiedArchiveReferenceAuditReceipt(
            ref_edge_id=ref_edge.ref_edge_id, hpc3_cell_id=ref_edge.hpc3_cell_id,
            stage3a_host=ref_edge.stage3a_host, stage3a_arch=ref_edge.stage3a_arch,
            stage3a_driver=ref_edge.stage3a_driver, stage3a_cuda_toolkit=ref_edge.stage3a_cuda_toolkit,
            stage3a_trace_path=str(arch_path), stage3a_trace_sha256_verified=sha_ok,
            hpc3_endpoint_passed=hpc3_audit.passed, stratum=ref_edge.stratum,
            expect_exact_match=ref_edge.expect_exact_match,
            shared_logical_env_ids=ref_edge.shared_logical_env_ids, compared_step_count=ref_edge.compared_step_count,
            trace_verdict=None, contact_verdict=None, audit_passed=False, rejection_reasons=tuple(reasons),
        )

    fa, mj_a, wp_a, off_a, wf_a, gf_a, _, _, _, _ = load_rollout_npz_raw(
        pathlib.Path(hpc3_audit.trace_npz_path), scene=hpc3_cell.scene, expected_steps=hpc3_cell.steps,
        expected_nworld=hpc3_cell.nworld, expected_logical_env_ids=hpc3_cell.logical_env_ids,
    )
    fb, lids_b, steps_b, nworld_b, mj_or_b, wp_or_b, off_b, wf_b, gf_b = _load_stage3a_archive_trace_raw(
        arch_path, scene=hpc3_cell.scene, required_step_count=ref_edge.compared_step_count,
        required_logical_ids=ref_edge.shared_logical_env_ids,
    )

    slots_a = [hpc3_cell.logical_env_ids.index(eid) for eid in ref_edge.shared_logical_env_ids]
    slots_b = [lids_b.index(eid) for eid in ref_edge.shared_logical_env_ids]
    n_frames = ref_edge.compared_step_count
    cmp_steps = max(1, n_frames - 1)
    sliced_a: dict[str, Float32Array] = {f: np.ascontiguousarray(fa[f][:n_frames, slots_a, :]) for f in TRACKED_SEVEN_FIELDS}
    sliced_b: dict[str, Float32Array] = {f: np.ascontiguousarray(fb[f][:n_frames, slots_b, :]) for f in TRACKED_SEVEN_FIELDS}

    csr_v = compare_raw_contact_multisets_csr(
        scene=hpc3_cell.scene, offsets_a=off_a, worldid_flat_a=wf_a, geom_flat_a=gf_a,
        offsets_b=off_b, worldid_flat_b=wf_b, geom_flat_b=gf_b,
        steps_a=hpc3_cell.steps, nworld_a=hpc3_cell.nworld, steps_b=steps_b, nworld_b=nworld_b,
        step_start_a=0, step_start_b=0, compared_steps=cmp_steps,
        logical_env_ids_a=hpc3_cell.logical_env_ids, logical_env_ids_b=lids_b,
        shared_logical_env_ids=ref_edge.shared_logical_env_ids,
    )
    mj_or_a = int(np.bitwise_or.reduce(mj_a[:cmp_steps]))
    wp_or_a = int(np.bitwise_or.reduce(wp_a[:cmp_steps]))
    trace_v = compare_raw_float32_arrays_strict(
        sliced_a, sliced_b, mj_overflow_a=mj_or_a, warp_error_a=wp_or_a, witness_passed_a=hpc3_audit.recomputed_witness_passed,
        mj_overflow_b=mj_or_b, warp_error_b=wp_or_b, witness_passed_b=True, contacts_matched=csr_v.matched,
    )
    # Cross-stack reference edges do NOT require bitwise equality, but BOTH traces must be finite & zero-mask!
    audit_ok = trace_v.both_finite and trace_v.both_masks_zero and hpc3_audit.recomputed_witness_passed
    if not audit_ok:
        reasons.extend(trace_v.rejection_reasons)
    return VerifiedArchiveReferenceAuditReceipt(
        ref_edge_id=ref_edge.ref_edge_id, hpc3_cell_id=ref_edge.hpc3_cell_id,
        stage3a_host=ref_edge.stage3a_host, stage3a_arch=ref_edge.stage3a_arch,
        stage3a_driver=ref_edge.stage3a_driver, stage3a_cuda_toolkit=ref_edge.stage3a_cuda_toolkit,
        stage3a_trace_path=str(arch_path), stage3a_trace_sha256_verified=True,
        hpc3_endpoint_passed=True, stratum=ref_edge.stratum, expect_exact_match=False,
        shared_logical_env_ids=ref_edge.shared_logical_env_ids, compared_step_count=ref_edge.compared_step_count,
        trace_verdict=trace_v, contact_verdict=csr_v, audit_passed=audit_ok, rejection_reasons=tuple(reasons),
    )
