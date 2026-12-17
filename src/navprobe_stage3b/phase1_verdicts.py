"""Unified fail-closed execution-health & per-track verdict evaluators (closing V5-1)."""

from __future__ import annotations

import math

from navprobe_stage3b.phase0_constants import is_hex64
from navprobe_stage3b.phase1_types import StrictPhase1Model


class CommonExecutionHealth(StrictPhase1Model):
    """Shared execution-health inputs required across Track 1 rollouts and ALL Track 2 tracks (V5-1, V6-1)."""

    all_finite: bool
    t0_state_npz_sha256: str = ""
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    t0_restore_matched: bool
    mj_overflow_union: int
    warp_error_union: int
    step_cursor: int
    expected_steps: int
    pre_telemetry_ok: bool
    post_telemetry_ok: bool
    pre_vram_guard_passed: bool
    post_vram_guard_passed: bool
    wp_pool_highwater_source: str = "wp.get_mempool_used_mem_high"
    deterministic_preflight_required: bool
    preflight_final_parity_checked: bool
    preflight_final_unequal_words: int


class ExecutionVerdict(StrictPhase1Model):
    passed: bool
    reasons: tuple[str, ...]


def evaluate_common_execution_health(health: CommonExecutionHealth) -> ExecutionVerdict:
    """Evaluate all shared execution-health invariants across timing, CUPTI, observe, and rollouts."""
    reasons: list[str] = []
    if not health.all_finite:
        reasons.append("nonfinite_state")
    if not health.t0_state_npz_sha256 or not is_hex64(health.t0_state_npz_sha256):
        reasons.append("missing_t0_state_npz_sha256")
    if (
        not health.t0_restore_matched
        or not is_hex64(health.t0_pre_capture_sha256)
        or not is_hex64(health.t0_post_restore_sha256)
        or health.t0_pre_capture_sha256 != health.t0_post_restore_sha256
    ):
        reasons.append("t0_restore_mismatch")
    if health.mj_overflow_union != 0:
        reasons.append(f"mj_overflow_nonzero:{health.mj_overflow_union}")
    if health.warp_error_union != 0:
        reasons.append(f"warp_error_nonzero:{health.warp_error_union}")
    if health.step_cursor != health.expected_steps:
        reasons.append(f"step_cursor_mismatch:{health.step_cursor}!={health.expected_steps}")
    if not health.pre_telemetry_ok or not health.post_telemetry_ok:
        reasons.append(f"telemetry_not_ok:pre={health.pre_telemetry_ok},post={health.post_telemetry_ok}")
    if not health.pre_vram_guard_passed or not health.post_vram_guard_passed:
        reasons.append(f"vram_guard_failed:pre={health.pre_vram_guard_passed},post={health.post_vram_guard_passed}")
    src_clean = health.wp_pool_highwater_source.strip()
    if not src_clean or src_clean == "unavailable":
        reasons.append(f"wp_pool_highwater_unavailable:{src_clean or 'empty'}")
    if health.deterministic_preflight_required:
        if not health.preflight_final_parity_checked or health.preflight_final_unequal_words != 0:
            reasons.append(
                f"preflight_parity_failed:checked={health.preflight_final_parity_checked},diff={health.preflight_final_unequal_words}"
            )
    return ExecutionVerdict(passed=(len(reasons) == 0), reasons=tuple(reasons))


def evaluate_timing_trial_verdict(
    *,
    health: CommonExecutionHealth,
    wall_ms_total: float,
    wall_ms_per_step: float,
    witness_npz_sha256: str,
) -> ExecutionVerdict:
    """Fail-closed Track 3B-2 timing trial verdict."""
    base = evaluate_common_execution_health(health)
    reasons = list(base.reasons)
    if not (math.isfinite(wall_ms_total) and wall_ms_total > 0.0):
        reasons.append("invalid_wall_ms_total")
    if not (math.isfinite(wall_ms_per_step) and wall_ms_per_step > 0.0):
        reasons.append("invalid_wall_ms_per_step")
    if not is_hex64(witness_npz_sha256):
        reasons.append("missing_witness_npz_sha256")
    return ExecutionVerdict(passed=(len(reasons) == 0), reasons=tuple(reasons))


def evaluate_cupti_trial_verdict(
    *,
    health: CommonExecutionHealth,
    cupti_health_ok: bool,
    all_drop_queries_ok: bool,
    warmup_dropped_total: int,
    measured_dropped_total: int,
    warmup_invalid_timestamp_count: int,
    invalid_timestamp_count: int,
    record_count: int,
    kernel_record_count: int,
    context_count_mapped: int,
    raw_events_sha256: str,
    cupti_report_sha256: str,
    witness_npz_sha256: str,
) -> ExecutionVerdict:
    """Fail-closed Track 3B-2 CUPTI trial verdict (requires profiler health_ok, nonempty kernels, VRAM, t0)."""
    base = evaluate_common_execution_health(health)
    reasons = list(base.reasons)
    if not cupti_health_ok:
        reasons.append("cupti_profiler_health_not_ok")
    if not all_drop_queries_ok or warmup_dropped_total != 0 or measured_dropped_total != 0:
        reasons.append(
            f"cupti_drop_failure:ok={all_drop_queries_ok},warm={warmup_dropped_total},meas={measured_dropped_total}"
        )
    if warmup_invalid_timestamp_count != 0 or invalid_timestamp_count != 0:
        reasons.append(f"cupti_invalid_timestamps:warm={warmup_invalid_timestamp_count},meas={invalid_timestamp_count}")
    if record_count <= 0 or kernel_record_count <= 0:
        reasons.append(f"cupti_empty_trace:records={record_count},kernels={kernel_record_count}")
    if context_count_mapped <= 0:
        reasons.append(f"cupti_no_mapped_contexts:{context_count_mapped}")
    if not is_hex64(raw_events_sha256) or not is_hex64(cupti_report_sha256) or not is_hex64(witness_npz_sha256):
        reasons.append("cupti_missing_retained_artifact_sha256")
    return ExecutionVerdict(passed=(len(reasons) == 0), reasons=tuple(reasons))


def evaluate_observe_trial_verdict(
    *,
    health: CommonExecutionHealth,
    obs_health_ok: bool,
    truncated: bool,
    observed_event_count: int,
    sum_capacity_c: int,
    full_trace_parity_valid: bool,
    contacts_multiset_matched: bool,
    witness_inherited_from_certified_anchor: bool,
    observe_trace_npz_sha256: str,
    observe_raw_npz_sha256: str,
    observe_report_json_sha256: str = "",
) -> ExecutionVerdict:
    """Fail-closed Track 3B-2 observe trial verdict (never fabricates sum_capacity_c >= 1; enforces VRAM & t0)."""
    base = evaluate_common_execution_health(health)
    reasons = list(base.reasons)
    if not obs_health_ok:
        reasons.append("observe_health_not_ok")
    if truncated:
        reasons.append("observe_ring_truncated")
    if observed_event_count <= 0:
        reasons.append(f"observe_zero_events:{observed_event_count}")
    if sum_capacity_c <= 0:
        reasons.append(f"observe_zero_capacity:{sum_capacity_c}")
    if not full_trace_parity_valid:
        reasons.append("observe_full_trace_parity_failed")
    if not contacts_multiset_matched:
        reasons.append("observe_contacts_mismatch")
    if not witness_inherited_from_certified_anchor:
        reasons.append("observe_anchor_witness_not_certified")
    if (
        not is_hex64(observe_trace_npz_sha256)
        or not is_hex64(observe_raw_npz_sha256)
        or not is_hex64(observe_report_json_sha256)
    ):
        reasons.append("observe_missing_retained_artifact_sha256")
    return ExecutionVerdict(passed=(len(reasons) == 0), reasons=tuple(reasons))
