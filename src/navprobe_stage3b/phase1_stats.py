"""Strict scientific full-trace parity (R1), frozen-schedule timing aggregator (V3-2), and strata."""

from __future__ import annotations

import math
from collections import Counter
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_schema import Hpc3GpuModel, is_hex64
from navprobe_stage3b.phase1_schema import (
    Phase1RatioSummary,
    Phase1RolloutCellSpec,
    Phase1Track3b2TrialSpec,
    Phase1VramGuardProfile,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1TimingTrialAuditReceipt,
    Phase1TimingTrialRecord,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_BOOTSTRAP_RESAMPLES,
    PHASE1_BOOTSTRAP_SEED,
    PHASE1_CONTROLLED_DRIVER_VERSION,
    PHASE1_SCHEDULE_SEED,
    PHASE1_TIMING_BLOCKS,
    PHASE1_TIMING_STEPS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    SceneId,
    StrictPhase1Model,
    TimingVariantId,
)

Float32Array: TypeAlias = NDArray[np.float32]
Int32Array: TypeAlias = NDArray[np.int32]

# Declared relative rounding tolerance for wall_ms_total vs wall_ms_per_step * steps
TIMING_WALL_CONSISTENCY_REL_TOL: float = 1e-3

_STUDENT_T_975: dict[int, float] = {
    1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263, 4: 2.7764451051977987,
    5: 2.5705818366147395, 6: 2.4469118487916806, 7: 2.3646242510102993, 8: 2.3060041350333704,
    9: 2.2621571627409915, 10: 2.2281388519649385, 11: 2.200985160082949, 12: 2.1788128296634177,
    14: 2.1447866879169273, 19: 2.093024054408263, 29: 2.045229642132703,
}


class CellCompletenessVerdict(StrictPhase1Model):
    complete: bool
    planned_count: int
    observed_count: int
    missing_cell_ids: tuple[str, ...]
    duplicate_cell_ids: tuple[str, ...]
    unexpected_cell_ids: tuple[str, ...]


class RawTraceComparisonVerdict(StrictPhase1Model):
    raw_bit_equal: bool
    valid_match: bool
    compared_float32_words: int
    unequal_float32_words: int
    both_finite: bool
    both_masks_zero: bool
    both_witnesses_passed: bool
    contacts_matched: bool
    rejection_reasons: tuple[str, ...]


class TrialEligibilityVerdict(StrictPhase1Model):
    eligible: bool
    trial_spec_id: str
    trial_uuid: str
    reasons: tuple[str, ...]


class ApprovedCellTimingPins(StrictPhase1Model):
    """Approved runtime, VRAM profile, initial t0 & final-state pins required by trial auditors (V7-3, V7-4)."""

    approved_gpu_model: Hpc3GpuModel
    approved_vram_profile: Phase1VramGuardProfile
    approved_image_sha256: str
    approved_overlay_so_sha256: str
    approved_input_bundle_rel: str
    approved_input_bundle_sha256: str
    approved_driver_version: str
    approved_preflight_final_sha_by_variant: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str]
    approved_preflight_t0_eleven_field_sha_by_variant: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str]
    approved_preflight_trace_sha_by_variant: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str]
    approved_checkpoint_rel: str = ""
    approved_checkpoint_sha256: str = ""


class CellTimingAggregateVerdict(StrictPhase1Model):
    valid: bool
    gpu_model: Hpc3GpuModel
    scene: SceneId
    nworld: int
    gpu_uuid: str
    driver_version: str
    slurm_job_id: str
    ratios: dict[str, Phase1RatioSummary]
    rejection_reasons: tuple[str, ...]


class DriverStratumReconciliation(StrictPhase1Model):
    controlled_driver: str
    same_driver_filled_models: tuple[Hpc3GpuModel, ...]
    same_driver_unfilled_models: tuple[Hpc3GpuModel, ...]
    reclassified_cross_driver_models: tuple[Hpc3GpuModel, ...]
    missing_models: tuple[Hpc3GpuModel, ...]


def verify_cell_manifest_completeness(
    planned_cells: tuple[Phase1RolloutCellSpec, ...],
    observed_cell_ids: tuple[str, ...],
) -> CellCompletenessVerdict:
    """Reject missing, duplicate, or unexpected cell IDs against the frozen manifest."""
    planned_ids = tuple(c.cell_id for c in planned_cells)
    planned_counts = Counter(planned_ids)
    if any(cnt > 1 for cnt in planned_counts.values()):
        dups_plan = sorted(cid for cid, cnt in planned_counts.items() if cnt > 1)
        raise ValueError(f"Frozen planned manifest contains duplicate cell_ids: {dups_plan}")

    planned_set = set(planned_ids)
    obs_counts = Counter(observed_cell_ids)
    missing = tuple(sorted(cid for cid in planned_ids if obs_counts[cid] == 0))
    duplicates = tuple(sorted(cid for cid, cnt in obs_counts.items() if cnt > 1))
    unexpected = tuple(sorted(cid for cid in obs_counts if cid not in planned_set))
    complete = len(missing) == 0 and len(duplicates) == 0 and len(unexpected) == 0
    return CellCompletenessVerdict(
        complete=complete,
        planned_count=len(planned_ids),
        observed_count=len(observed_cell_ids),
        missing_cell_ids=missing,
        duplicate_cell_ids=duplicates,
        unexpected_cell_ids=unexpected,
    )


def compare_raw_float32_arrays_strict(
    arrays_a: dict[str, Float32Array],
    arrays_b: dict[str, Float32Array],
    *,
    mj_overflow_a: int,
    warp_error_a: int,
    witness_passed_a: bool,
    mj_overflow_b: int,
    warp_error_b: int,
    witness_passed_b: bool,
    contacts_matched: bool,
) -> RawTraceComparisonVerdict:
    """Generic raw IEEE-754 float32 comparator (contacts_matched REQUIRED, no unmeasured True default)."""
    reasons: list[str] = []
    if set(arrays_a.keys()) != set(arrays_b.keys()) or len(arrays_a) == 0:
        raise ValueError(f"Field key mismatch: {sorted(arrays_a.keys())} vs {sorted(arrays_b.keys())}")

    total_words = 0
    unequal_words = 0
    all_finite = True

    for key in sorted(arrays_a.keys()):
        aa = np.ascontiguousarray(arrays_a[key])
        bb = np.ascontiguousarray(arrays_b[key])
        if aa.dtype != np.dtype("<f4") or bb.dtype != np.dtype("<f4"):
            raise ValueError(f"Field {key}: expected native little-endian float32 (<f4), got {aa.dtype} vs {bb.dtype}")
        if aa.shape != bb.shape:
            raise ValueError(f"Field {key}: shape mismatch {aa.shape} vs {bb.shape}")
        if aa.size == 0:
            raise ValueError(f"Field {key}: empty zero-element array forbidden (shape={aa.shape})")
        if not bool(np.all(np.isfinite(aa))) or not bool(np.all(np.isfinite(bb))):
            all_finite = False
        ua = aa.view(np.uint32)
        ub = bb.view(np.uint32)
        total_words += int(ua.size)
        unequal_words += int(np.count_nonzero(ua != ub))

    raw_bit_equal = unequal_words == 0 and total_words > 0
    both_masks_zero = mj_overflow_a == 0 and warp_error_a == 0 and mj_overflow_b == 0 and warp_error_b == 0
    both_witnesses_passed = witness_passed_a and witness_passed_b

    if not raw_bit_equal:
        reasons.append(f"unequal_float32_words:{unequal_words}")
    if not all_finite:
        reasons.append("non_finite_values_present")
    if not both_masks_zero:
        reasons.append(
            f"nonzero_error_masks:a=({mj_overflow_a},{warp_error_a}),b=({mj_overflow_b},{warp_error_b})"
        )
    if not both_witnesses_passed:
        reasons.append(f"physical_witness_failed:a={witness_passed_a},b={witness_passed_b}")
    if not contacts_matched:
        reasons.append("contact_multiset_mismatch")

    valid_match = raw_bit_equal and all_finite and both_masks_zero and both_witnesses_passed and contacts_matched
    return RawTraceComparisonVerdict(
        raw_bit_equal=raw_bit_equal,
        valid_match=valid_match,
        compared_float32_words=total_words,
        unequal_float32_words=unequal_words,
        both_finite=all_finite,
        both_masks_zero=both_masks_zero,
        both_witnesses_passed=both_witnesses_passed,
        contacts_matched=contacts_matched,
        rejection_reasons=tuple(reasons),
    )


def _validate_scientific_trace_bundle(
    trace: dict[str, Float32Array],
    *,
    label: str,
    scene: SceneId,
    expected_nworld: int,
    expected_steps: int,
    mj_overflow_per_step: Int32Array,
    warp_error_per_step: Int32Array,
) -> tuple[int, int]:
    """Validate exact 7 fields, per-scene (nq,nv,nsensordata) dims, native <f4, and per-step int32 masks."""
    expected_keys = set(TRACKED_SEVEN_FIELDS)
    got_keys = set(trace.keys())
    if got_keys != expected_keys:
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        raise ValueError(f"{label}: trace fields mismatch (missing={missing}, extra={extra})")

    expected_frames = expected_steps + 1
    dims = SCENE_FIELD_DIMS[scene]
    for field in TRACKED_SEVEN_FIELDS:
        arr = trace[field]
        expected_shape = (expected_frames, expected_nworld, dims[field])
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"{label}.{field}: expected native little-endian float32 (<f4), got {arr.dtype}")
        if arr.shape != expected_shape:
            raise ValueError(f"{label}.{field}: expected shape {expected_shape}, got {arr.shape}")

    for mname, marr in (("mj_overflow_per_step", mj_overflow_per_step), ("warp_error_per_step", warp_error_per_step)):
        if marr.dtype != np.dtype("<i4") or marr.shape != (expected_steps,):
            raise ValueError(
                f"{label}.{mname}: expected shape ({expected_steps},) int32 (<i4), got {marr.shape} {marr.dtype}"
            )
    mj_or = int(np.bitwise_or.reduce(mj_overflow_per_step)) if expected_steps > 0 else 0
    wp_or = int(np.bitwise_or.reduce(warp_error_per_step)) if expected_steps > 0 else 0
    return mj_or, wp_or


def verify_scientific_full_trace_parity(
    trace_a: dict[str, Float32Array],
    trace_b: dict[str, Float32Array],
    *,
    scene: SceneId,
    expected_nworld: int,
    expected_steps: int,
    mj_overflow_per_step_a: Int32Array,
    warp_error_per_step_a: Int32Array,
    witness_recomputed_a: bool,
    mj_overflow_per_step_b: Int32Array,
    warp_error_per_step_b: Int32Array,
    witness_recomputed_b: bool,
    contacts_matched: bool,
) -> RawTraceComparisonVerdict:
    """Strict scientific full-trace parity boundary (contacts_matched & witnesses REQUIRED, no default True)."""
    mj_a, wp_a = _validate_scientific_trace_bundle(
        trace_a,
        label="trace_a",
        scene=scene,
        expected_nworld=expected_nworld,
        expected_steps=expected_steps,
        mj_overflow_per_step=mj_overflow_per_step_a,
        warp_error_per_step=warp_error_per_step_a,
    )
    mj_b, wp_b = _validate_scientific_trace_bundle(
        trace_b,
        label="trace_b",
        scene=scene,
        expected_nworld=expected_nworld,
        expected_steps=expected_steps,
        mj_overflow_per_step=mj_overflow_per_step_b,
        warp_error_per_step=warp_error_per_step_b,
    )
    return compare_raw_float32_arrays_strict(
        trace_a,
        trace_b,
        mj_overflow_a=mj_a,
        warp_error_a=wp_a,
        witness_passed_a=witness_recomputed_a,
        mj_overflow_b=mj_b,
        warp_error_b=wp_b,
        witness_passed_b=witness_recomputed_b,
        contacts_matched=contacts_matched,
    )


def validate_timing_trial_eligibility(
    trial: Phase1TimingTrialRecord,
    *,
    approved_pins: ApprovedCellTimingPins | None = None,
    audited_receipt: Phase1TimingTrialAuditReceipt | None = None,
) -> TrialEligibilityVerdict:
    """Gate timing records for aggregation; enforces pool source, cursor, witness/t0 SHAs & on-disk audit (V6-3)."""
    reasons: list[str] = []
    if not trial.trial_passed:
        reasons.append(f"trial_failed:{trial.failure_reason or 'unspecified'}")
    if not (math.isfinite(trial.wall_ms_total) and trial.wall_ms_total > 0.0):
        reasons.append("invalid_wall_ms_total")
    if not (math.isfinite(trial.wall_ms_per_step) and trial.wall_ms_per_step > 0.0):
        reasons.append("invalid_wall_ms_per_step")
    if (
        math.isfinite(trial.wall_ms_total) and math.isfinite(trial.wall_ms_per_step)
        and trial.wall_ms_total > 0.0 and trial.wall_ms_per_step > 0.0
    ):
        expected_total = trial.wall_ms_per_step * float(trial.steps)
        if abs(trial.wall_ms_total - expected_total) > TIMING_WALL_CONSISTENCY_REL_TOL * max(1.0, expected_total):
            reasons.append(f"wall_total_per_step_inconsistent:{trial.wall_ms_total:.6f}!={expected_total:.6f}")
    if not (math.isfinite(trial.wp_pool_highwater_mib) and trial.wp_pool_highwater_mib >= 0.0):
        reasons.append("invalid_pool_highwater")
    if trial.wp_pool_highwater_source.strip() in ("", "unavailable"):
        reasons.append(f"wp_pool_highwater_unavailable:{trial.wp_pool_highwater_source}")
    if trial.step_cursor != trial.steps:
        reasons.append(f"step_cursor_mismatch:{trial.step_cursor}!={trial.steps}")
    if not is_hex64(trial.witness_npz_sha256) or not is_hex64(trial.t0_state_npz_sha256):
        reasons.append("missing_witness_or_t0_npz_sha256")
    if trial.detected_arch != trial.expected_arch:
        reasons.append(f"arch_mismatch:{trial.detected_arch}!={trial.expected_arch}")
    if not trial.t0_restore_matched or len(trial.t0_pre_capture_sha256) != 64 or (
        trial.t0_pre_capture_sha256 != trial.t0_post_restore_sha256
    ):
        reasons.append("t0_restore_mismatch")
    if not trial.final_state_all_finite:
        reasons.append("non_finite_final_state")
    if trial.mj_overflow_union != 0 or trial.warp_error_union != 0:
        reasons.append(f"nonzero_masks:mj={trial.mj_overflow_union},wp={trial.warp_error_union}")
    if not trial.vram_guard_passed:
        reasons.append("vram_guard_failed")
    if trial.timing_variant != "NONE_W" and (
        not trial.preflight_final_parity_checked or trial.preflight_final_unequal_words != 0
    ):
        reasons.append(f"preflight_parity_failed:checked={trial.preflight_final_parity_checked},diff={trial.preflight_final_unequal_words}")
    if not trial.telemetry_pre.telemetry_ok or not trial.telemetry_post.telemetry_ok:
        reasons.append("telemetry_not_ok")
    if trial.telemetry_pre.gpu_uuid != trial.gpu_uuid or trial.telemetry_post.gpu_uuid != trial.gpu_uuid:
        reasons.append("telemetry_gpu_uuid_mismatch")
    if approved_pins is not None:
        if trial.image_sha256 != approved_pins.approved_image_sha256:
            reasons.append("unapproved_image_sha256")
        if trial.overlay_so_sha256 != approved_pins.approved_overlay_so_sha256:
            reasons.append("unapproved_overlay_so_sha256")
        if trial.input_bundle_sha256 != approved_pins.approved_input_bundle_sha256:
            reasons.append("unapproved_input_bundle_sha256")
        if trial.driver_version != approved_pins.approved_driver_version:
            reasons.append("unapproved_driver_version")
        if trial.timing_variant != "NONE_W":
            exp_final = approved_pins.approved_preflight_final_sha_by_variant.get(trial.timing_variant)
            if exp_final is None or trial.final_seven_field_sha256 != exp_final:
                reasons.append(f"preflight_final_sha_mismatch:{trial.timing_variant}")
    if audited_receipt is not None:
        if audited_receipt.trial_spec_id != trial.trial_spec_id or not audited_receipt.passed:
            reasons.append(f"on_disk_trial_audit_failed:{','.join(audited_receipt.audit_errors)}")
    return TrialEligibilityVerdict(eligible=len(reasons) == 0, trial_spec_id=trial.trial_spec_id, trial_uuid=trial.trial_uuid, reasons=tuple(reasons))


def compute_paired_ratio_summary(
    *,
    numerator_variant: TimingVariantId,
    denominator_variant: TimingVariantId,
    numerator_by_block: tuple[float, ...],
    denominator_by_block: tuple[float, ...],
    bootstrap_resamples: int = PHASE1_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = PHASE1_BOOTSTRAP_SEED,
) -> Phase1RatioSummary:
    """Compute primary paired log-ratio Student-t 95% CI and secondary paired-block median bootstrap CI."""
    if len(numerator_by_block) != len(denominator_by_block):
        raise ValueError("numerator_by_block and denominator_by_block lengths must match")
    n_blocks = len(numerator_by_block)
    if n_blocks < 2:
        raise ValueError(f"Need at least 2 blocks for Student-t CI, got {n_blocks}")
    df = n_blocks - 1
    if df not in _STUDENT_T_975:
        raise ValueError(f"Unsupported Student-t df={df}; add verified critical value explicitly")

    ratios_list: list[float] = []
    log_ratios: list[float] = []
    for idx, (num, den) in enumerate(zip(numerator_by_block, denominator_by_block, strict=True)):
        if not (math.isfinite(num) and math.isfinite(den)) or num <= 0.0 or den <= 0.0:
            raise ValueError(f"Block {idx}: timings must be finite and positive, got {num} / {den}")
        r = num / den
        ratios_list.append(r)
        log_ratios.append(math.log(r))

    mean_log = sum(log_ratios) / float(n_blocks)
    var_log = sum((x - mean_log) ** 2 for x in log_ratios) / float(df)
    sd_log = math.sqrt(var_log)
    t_crit = _STUDENT_T_975[df]
    half_width = t_crit * sd_log / math.sqrt(float(n_blocks))

    geom_mean = math.exp(mean_log)
    geom_lo = math.exp(mean_log - half_width)
    geom_hi = math.exp(mean_log + half_width)

    ratios_arr = np.asarray(ratios_list, dtype=np.float64)
    median_ratio = float(np.median(ratios_arr))

    rng = np.random.default_rng(bootstrap_seed)
    sample_indices = rng.integers(0, n_blocks, size=(bootstrap_resamples, n_blocks))
    boot_medians = np.median(ratios_arr[sample_indices], axis=1)
    boot_lo = float(np.percentile(boot_medians, 2.5))
    boot_hi = float(np.percentile(boot_medians, 97.5))

    return Phase1RatioSummary(
        numerator_variant=numerator_variant,
        denominator_variant=denominator_variant,
        block_count=n_blocks,
        paired_ratios=tuple(ratios_list),
        geom_mean=geom_mean,
        geom_ci95_low=geom_lo,
        geom_ci95_high=geom_hi,
        median_ratio=median_ratio,
        median_boot_ci95_low=boot_lo,
        median_boot_ci95_high=boot_hi,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )


def aggregate_cell_timing_ratios(
    trials: tuple[Phase1TimingTrialRecord, ...],
    *,
    expected_trial_specs: tuple[Phase1Track3b2TrialSpec, ...],
    approved_pins: ApprovedCellTimingPins,
    audited_receipts: tuple[Phase1TimingTrialAuditReceipt, ...],
) -> CellTimingAggregateVerdict:
    """Strictly bind timing aggregation to full B=10 schedule, approved pins & on-disk audited receipts (V6-3)."""
    expected_count = 4 * PHASE1_TIMING_BLOCKS
    if len(expected_trial_specs) != expected_count:
        raise ValueError(
            f"expected_trial_specs must contain full frozen B={PHASE1_TIMING_BLOCKS} schedule ({expected_count} specs), "
            f"got {len(expected_trial_specs)}"
        )
    ref_spec = expected_trial_specs[0]
    exp_model = ref_spec.gpu_model
    exp_scene = ref_spec.scene
    exp_window = ref_spec.window
    exp_nworld = ref_spec.nworld
    expected_blocks = PHASE1_TIMING_BLOCKS
    all_variants: set[TimingVariantId] = {"NONE_W", "ALL_W", "ALL_U", "ALL_PR"}
    block_variants: dict[int, set[TimingVariantId]] = {b: set() for b in range(expected_blocks)}
    block_orders: dict[int, set[int]] = {b: set() for b in range(expected_blocks)}

    spec_by_id: dict[str, Phase1Track3b2TrialSpec] = {}
    for sp in expected_trial_specs:
        if sp.track != "timing":
            raise ValueError(f"Non-timing spec passed to timing aggregator: {sp.trial_spec_id}")
        if sp.trial_spec_id in spec_by_id:
            raise ValueError(f"Duplicate expected trial_spec_id: {sp.trial_spec_id}")
        if (
            sp.gpu_model != exp_model
            or sp.scene != exp_scene
            or sp.window != exp_window
            or sp.nworld != exp_nworld
            or sp.steps != PHASE1_TIMING_STEPS
            or sp.schedule_seed != PHASE1_SCHEDULE_SEED
        ):
            raise ValueError(f"Inconsistent or non-canonical cell spec in expected_trial_specs: {sp.trial_spec_id}")
        if sp.block_id not in block_variants:
            raise ValueError(f"Invalid block_id {sp.block_id} in {sp.trial_spec_id}")
        block_variants[sp.block_id].add(sp.timing_variant)
        block_orders[sp.block_id].add(sp.order_in_block)
        spec_by_id[sp.trial_spec_id] = sp

    for b in range(expected_blocks):
        if block_variants[b] != all_variants or block_orders[b] != {0, 1, 2, 3}:
            raise ValueError(f"Incomplete frozen block {b}: variants={block_variants[b]}, orders={block_orders[b]}")

    if len(trials) == 0:
        return CellTimingAggregateVerdict(
            valid=False, gpu_model=exp_model, scene=exp_scene, nworld=exp_nworld,
            gpu_uuid="", driver_version="", slurm_job_id="", ratios={}, rejection_reasons=("empty_trial_set",),
        )

    reasons: list[str] = []

    uuids = {t.gpu_uuid for t in trials}
    drivers = {t.driver_version for t in trials}
    jobs = {t.slurm_job_id for t in trials}
    trial_uuids = [t.trial_uuid for t in trials]

    if len(uuids) != 1:
        reasons.append(f"inconsistent_gpu_uuid:{sorted(uuids)}")
    if len(drivers) != 1:
        reasons.append(f"inconsistent_driver:{sorted(drivers)}")
    if len(jobs) != 1:
        reasons.append(f"inconsistent_slurm_job_id:{sorted(jobs)}")
    if len(trial_uuids) != len(set(trial_uuids)):
        reasons.append("duplicate_trial_uuid")

    audit_by_spec: dict[str, Phase1TimingTrialAuditReceipt] = {}
    for ar in audited_receipts:
        if ar.trial_spec_id in audit_by_spec:
            reasons.append(f"duplicate_audited_receipt:{ar.trial_spec_id}")
        audit_by_spec[ar.trial_spec_id] = ar

    seen_spec_ids: set[str] = set()
    by_key: dict[tuple[int, TimingVariantId], Phase1TimingTrialRecord] = {}
    for t in trials:
        if t.trial_spec_id not in spec_by_id:
            reasons.append(f"unknown_trial_spec_id:{t.trial_spec_id}")
        elif t.trial_spec_id in seen_spec_ids:
            reasons.append(f"duplicate_trial_spec_id:{t.trial_spec_id}")
        else:
            seen_spec_ids.add(t.trial_spec_id)
            sp = spec_by_id[t.trial_spec_id]
            if (
                t.gpu_model != sp.gpu_model or t.scene != sp.scene or t.window != sp.window
                or t.nworld != sp.nworld or t.steps != sp.steps or t.timing_variant != sp.timing_variant
                or t.block_id != sp.block_id or t.order_in_block != sp.order_in_block or t.schedule_seed != sp.schedule_seed
            ):
                reasons.append(f"frozen_schedule_field_mismatch:{t.trial_spec_id}")
        ar_opt = audit_by_spec.get(t.trial_spec_id)
        if ar_opt is None:
            reasons.append(f"missing_on_disk_trial_audit_receipt:{t.trial_spec_id}")
        elig = validate_timing_trial_eligibility(t, approved_pins=approved_pins, audited_receipt=ar_opt)
        if not elig.eligible:
            reasons.append(f"ineligible:{t.trial_spec_id}:{','.join(elig.reasons)}")
        key = (t.block_id, t.timing_variant)
        if key in by_key:
            reasons.append(f"duplicate_block_variant:b{t.block_id}:{t.timing_variant}")
        by_key[key] = t

    missing_specs = sorted(set(spec_by_id.keys()) - seen_spec_ids)
    for ms in missing_specs:
        reasons.append(f"missing_trial_spec_id:{ms}")

    first = trials[0]
    if reasons:
        return CellTimingAggregateVerdict(
            valid=False, gpu_model=exp_model, scene=exp_scene, nworld=exp_nworld,
            gpu_uuid=first.gpu_uuid, driver_version=first.driver_version, slurm_job_id=first.slurm_job_id,
            ratios={}, rejection_reasons=tuple(reasons),
        )

    def _series(tv: TimingVariantId) -> tuple[float, ...]:
        return tuple(by_key[(b, tv)].wall_ms_per_step for b in range(expected_blocks))

    ratio_pairs: tuple[tuple[str, TimingVariantId, TimingVariantId], ...] = (
        ("ALL_U_over_ALL_PR", "ALL_U", "ALL_PR"),
        ("ALL_W_over_NONE_W", "ALL_W", "NONE_W"),
        ("ALL_PR_over_NONE_W", "ALL_PR", "NONE_W"),
        ("ALL_U_over_ALL_W", "ALL_U", "ALL_W"),
    )
    ratios: dict[str, Phase1RatioSummary] = {
        name: compute_paired_ratio_summary(
            numerator_variant=num_v,
            denominator_variant=den_v,
            numerator_by_block=_series(num_v),
            denominator_by_block=_series(den_v),
        )
        for name, num_v, den_v in ratio_pairs
    }
    return CellTimingAggregateVerdict(
        valid=True,
        gpu_model=exp_model,
        scene=exp_scene,
        nworld=exp_nworld,
        gpu_uuid=first.gpu_uuid,
        driver_version=first.driver_version,
        slurm_job_id=first.slurm_job_id,
        ratios=ratios,
        rejection_reasons=(),
    )


def reconcile_driver_strata(
    planned_models: tuple[Hpc3GpuModel, ...],
    observed_driver_by_model: dict[Hpc3GpuModel, str],
    controlled_driver: str = PHASE1_CONTROLLED_DRIVER_VERSION,
) -> DriverStratumReconciliation:
    """Reclassify mismatched drivers into cross-driver stratum AND mark same-driver slot unfilled."""
    filled: list[Hpc3GpuModel] = []
    unfilled: list[Hpc3GpuModel] = []
    reclassified: list[Hpc3GpuModel] = []
    missing: list[Hpc3GpuModel] = []

    for model in planned_models:
        drv = observed_driver_by_model.get(model)
        if drv is None or not drv.strip():
            missing.append(model)
            unfilled.append(model)
        elif drv.strip() == controlled_driver:
            filled.append(model)
        else:
            reclassified.append(model)
            unfilled.append(model)

    return DriverStratumReconciliation(
        controlled_driver=controlled_driver,
        same_driver_filled_models=tuple(filled),
        same_driver_unfilled_models=tuple(unfilled),
        reclassified_cross_driver_models=tuple(reclassified),
        missing_models=tuple(missing),
    )
