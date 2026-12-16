"""Independent on-disk trial auditors for Track 3B-2 timing trials, cell timing and whole jobs (V7-1..V7-4).

The CUPTI trial auditor lives in phase1_audit_trials_cupti and the observe auditor in phase1_audit_trials_obs.
"""

from __future__ import annotations

import pathlib

from navprobe_stage3b.phase0_schema import is_hex64
from navprobe_stage3b.phase1_audit import resolve_contained_path
from navprobe_stage3b.phase1_audit_trials_cupti import audit_cupti_trial_from_disk
from navprobe_stage3b.phase1_audit_trials_obs import (
    audit_observe_trial_from_disk as audit_observe_trial_from_disk,
)
from navprobe_stage3b.phase1_audit_trials_obs import (
    recompute_trial_resource_and_metadata_verdict,
)
from navprobe_stage3b.phase1_inputs import (
    StateArrayMap,
    verify_saved_t0_continuation_npz,
)
from navprobe_stage3b.phase1_schema import (
    Phase1CuptiTrialAuditReceipt,
    Phase1CuptiTrialRecord,
    Phase1ObserveTrialAuditReceipt,
    Phase1ObserveTrialRecord,
    Phase1TimingTrialAuditReceipt,
    Phase1TimingTrialRecord,
    Phase1Track3b2JobSpec,
    Phase1Track3b2TrialSpec,
)
from navprobe_stage3b.phase1_stats import (
    ApprovedCellTimingPins,
    CellTimingAggregateVerdict,
    aggregate_cell_timing_ratios,
)
from navprobe_stage3b.phase1_t0_binding import verify_trial_initial_t0_binding
from navprobe_stage3b.phase1_trial_witness import verify_witness_npz_raw


def audit_timing_trial_from_disk(
    *,
    record: Phase1TimingTrialRecord,
    spec: Phase1Track3b2TrialSpec,
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
) -> Phase1TimingTrialAuditReceipt:
    """Independently audit timing witness NPZ, raw 11-field t0 & anchor/NONE binding, and recomputed VRAM predicates (V7-3, V7-4)."""
    errs: list[str] = []
    if record.trial_spec_id != spec.trial_spec_id or record.timing_variant != spec.timing_variant:
        errs.append("timing_record_spec_mismatch")
    if record.block_id != spec.block_id or record.order_in_block != spec.order_in_block or record.schedule_seed != spec.schedule_seed:
        errs.append("timing_record_schedule_mismatch")

    res_ok, res_errs = recompute_trial_resource_and_metadata_verdict(
        spec=spec, approved_pins=approved_pins, gpu_model=record.gpu_model,
        expected_arch=record.expected_arch, detected_arch=record.detected_arch, gpu_uuid=record.gpu_uuid,
        driver_version=record.driver_version, image_sha256=record.image_sha256,
        overlay_so_sha256=record.overlay_so_sha256, input_bundle_sha256=record.input_bundle_sha256,
        scene=record.scene, window=record.window, nworld=record.nworld, steps=record.steps,
        step_cursor=record.step_cursor, vram_guard_passed=record.vram_guard_passed,
        trial_passed=record.trial_passed, telemetry_pre=record.telemetry_pre, telemetry_post=record.telemetry_post,
        wp_pool_highwater_mib=record.wp_pool_highwater_mib, wp_pool_highwater_source=record.wp_pool_highwater_source,
    )
    errs.extend(res_errs)

    wit_p = resolve_contained_path(artifacts_root, record.witness_npz_rel)
    if wit_p is None or not is_hex64(record.witness_npz_sha256):
        wit_ok, mj_or, wp_or, all_fin, final_sha, w_errs = False, -1, -1, False, "", ["invalid_or_missing_witness_npz_ref"]
    else:
        wit_ok, mj_or, wp_or, all_fin, final_sha, w_errs = verify_witness_npz_raw(
            witness_path=wit_p, expected_sha256=record.witness_npz_sha256,
            scene=spec.scene, nworld=spec.nworld, steps=spec.steps,
        )
    errs.extend(w_errs)
    if final_sha and final_sha != record.final_seven_field_sha256:
        errs.append(f"record_final_sha_mismatch:{final_sha}!={record.final_seven_field_sha256}")

    t0_p = resolve_contained_path(artifacts_root, record.t0_state_npz_rel)
    t0_pre: StateArrayMap = {}
    t0_post: StateArrayMap = {}
    if t0_p is None or not is_hex64(record.t0_state_npz_sha256):
        t0_ok, t0_errs = False, ["invalid_or_missing_t0_state_npz_ref"]
    else:
        t0_ok, t0_errs, t0_pre, t0_post = verify_saved_t0_continuation_npz(
            t0_npz_path=t0_p, expected_t0_npz_sha256=record.t0_state_npz_sha256,
            scene=spec.scene, nworld=spec.nworld,
            expected_pre_sha256=record.t0_pre_capture_sha256, expected_post_sha256=record.t0_post_restore_sha256,
        )
    errs.extend(t0_errs)
    t0_bound, tb_errs = verify_trial_initial_t0_binding(
        spec=spec, timing_variant=record.timing_variant, approved_pins=approved_pins,
        artifacts_root=artifacts_root, t0_pre=t0_pre, t0_post=t0_post,
    )
    errs.extend(tb_errs)

    anchor_ok = True
    if spec.timing_variant != "NONE_W":
        exp_anchor = approved_pins.approved_preflight_final_sha_by_variant.get(spec.timing_variant)
        if exp_anchor is None or not final_sha or final_sha != exp_anchor:
            anchor_ok = False
            errs.append(f"preflight_anchor_final_sha_mismatch:{spec.timing_variant}")

    return Phase1TimingTrialAuditReceipt(
        trial_spec_id=spec.trial_spec_id, timing_variant=spec.timing_variant,
        witness_npz_sha256_verified=wit_ok, t0_state_npz_verified=t0_ok, initial_t0_bound=t0_bound,
        recomputed_mj_overflow_union=mj_or, recomputed_warp_error_union=wp_or,
        recomputed_all_finite=all_fin, recomputed_final_seven_field_sha256=final_sha,
        preflight_anchor_matched=anchor_ok, telemetry_and_pool_ok=res_ok,
        passed=(len(errs) == 0), audit_errors=tuple(errs),
    )


def audit_cell_timing_from_disk(
    *,
    trials: tuple[Phase1TimingTrialRecord, ...],
    expected_trial_specs: tuple[Phase1Track3b2TrialSpec, ...],
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
) -> tuple[CellTimingAggregateVerdict, tuple[Phase1TimingTrialAuditReceipt, ...]]:
    """Audit EVERY timing trial's raw on-disk witness, initial t0 binding & VRAM profile BEFORE aggregating ratios."""
    spec_by_id = {s.trial_spec_id: s for s in expected_trial_specs}
    receipts: list[Phase1TimingTrialAuditReceipt] = []
    for tr in trials:
        sp = spec_by_id.get(tr.trial_spec_id)
        if sp is None:
            continue
        receipts.append(
            audit_timing_trial_from_disk(record=tr, spec=sp, artifacts_root=artifacts_root, approved_pins=approved_pins)
        )
    receipts_t = tuple(receipts)
    verdict = aggregate_cell_timing_ratios(
        trials, expected_trial_specs=expected_trial_specs, approved_pins=approved_pins, audited_receipts=receipts_t
    )
    return verdict, receipts_t


def audit_track3b2_job_from_disk(
    *,
    job: Phase1Track3b2JobSpec,
    job_trial_specs: tuple[Phase1Track3b2TrialSpec, ...],
    trials_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    pins_by_nworld: dict[int, ApprovedCellTimingPins],
    anchor_trace_by_cell_id: dict[str, pathlib.Path],
) -> tuple[
    tuple[CellTimingAggregateVerdict, ...],
    tuple[Phase1TimingTrialAuditReceipt, ...],
    tuple[Phase1CuptiTrialAuditReceipt, ...],
    tuple[Phase1ObserveTrialAuditReceipt, ...],
    list[str],
]:
    """Audit ALL timing, CUPTI, and observe trials in a Track 3B-2 job from disk."""
    errs: list[str] = []
    cell_verdicts: list[CellTimingAggregateVerdict] = []
    t_receipts: list[Phase1TimingTrialAuditReceipt] = []
    c_receipts: list[Phase1CuptiTrialAuditReceipt] = []
    o_receipts: list[Phase1ObserveTrialAuditReceipt] = []

    for nw in job.nworlds:
        t_specs = tuple(s for s in job_trial_specs if s.track == "timing" and s.nworld == nw)
        t_recs: list[Phase1TimingTrialRecord] = []
        for sp in t_specs:
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_timing_record:{sp.trial_spec_id}")
                continue
            t_recs.append(Phase1TimingTrialRecord.model_validate_json(p.read_text(encoding="utf-8")))
        ver, recs = audit_cell_timing_from_disk(
            trials=tuple(t_recs), expected_trial_specs=t_specs,
            artifacts_root=artifacts_root, approved_pins=pins_by_nworld[nw],
        )
        cell_verdicts.append(ver)
        t_receipts.extend(recs)
        if not ver.valid:
            errs.append(f"timing_cell_invalid:n{nw}:{','.join(ver.rejection_reasons)}")

        for sp in (s for s in job_trial_specs if s.track == "cupti" and s.nworld == nw):
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_cupti_record:{sp.trial_spec_id}")
                continue
            crec = Phase1CuptiTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            caud = audit_cupti_trial_from_disk(
                record=crec, spec=sp, artifacts_root=artifacts_root, approved_pins=pins_by_nworld[nw]
            )
            c_receipts.append(caud)
            if not caud.passed:
                errs.append(f"cupti_trial_audit_failed:{sp.trial_spec_id}:{','.join(caud.audit_errors)}")

        for sp in (s for s in job_trial_specs if s.track == "observe" and s.nworld == nw):
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_observe_record:{sp.trial_spec_id}")
                continue
            orec = Phase1ObserveTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            anc_p = anchor_trace_by_cell_id.get(sp.preflight_cell_id or "", pathlib.Path("/nonexistent"))
            oaud = audit_observe_trial_from_disk(
                record=orec, spec=sp, artifacts_root=artifacts_root,
                approved_pins=pins_by_nworld[nw], anchor_trace_path=anc_p,
            )
            o_receipts.append(oaud)
            if not oaud.passed:
                errs.append(f"observe_trial_audit_failed:{sp.trial_spec_id}:{','.join(oaud.audit_errors)}")

    return tuple(cell_verdicts), tuple(t_receipts), tuple(c_receipts), tuple(o_receipts), errs
