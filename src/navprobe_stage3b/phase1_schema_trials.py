"""Track 3B-2 trial records, certified job anchors receipt, and on-disk trial audit receipts (v7)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from navprobe_stage3b.phase0_constants import ArchSm, Hpc3GpuModel
from navprobe_stage3b.phase1_types import (
    CUDA128_CUPTI_DROP_SEMANTICS_NOTE,
    Phase1GpuTelemetrySnapshot,
    SceneId,
    StrictPhase1Model,
    TimingVariantId,
    WindowId,
)


class Phase1TimingTrialRecord(StrictPhase1Model):
    """Single fresh-process Track 3B-2 timing trial (failed records serialize cleanly; gated by on-disk audit)."""

    trial_spec_id: str = Field(min_length=1)
    trial_uuid: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    pid: int = Field(gt=0)
    start_utc_iso: str = Field(min_length=1)
    hostname: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm
    gpu_uuid: str = Field(min_length=1)
    driver_version: str = Field(min_length=1)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    scene: SceneId
    window: WindowId
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    timing_variant: TimingVariantId
    block_id: int = Field(ge=0)
    order_in_block: int = Field(ge=0)
    schedule_seed: int
    wall_ms_total: float
    wall_ms_per_step: float
    t0_state_npz_rel: str = ""
    t0_state_npz_sha256: str = ""
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    t0_restore_matched: bool
    final_seven_field_sha256: str
    witness_npz_rel: str = ""
    witness_npz_sha256: str = ""
    preflight_final_parity_checked: bool
    preflight_final_unequal_words: int = Field(ge=0)
    final_state_all_finite: bool
    step_cursor: int = Field(ge=0)
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)
    wp_pool_highwater_mib: float
    wp_pool_highwater_source: str = Field(min_length=1)
    vram_guard_passed: bool
    telemetry_pre: Phase1GpuTelemetrySnapshot
    telemetry_post: Phase1GpuTelemetrySnapshot
    trial_passed: bool
    failure_reason: str = ""
    measurement_boundary_note: str = (
        "Wall time covers 50 GPU steps including async d_ctrl copies and end-step device witness kernels "
        "with zero per-step host sync; excludes process startup, cache warmup, graph capture, and t0 restore."
    )


class Phase1CuptiTrialRecord(StrictPhase1Model):
    """Separate fail-closed CUDA 12.8 CUPTI attribution trial record with full health telemetry."""

    trial_spec_id: str = Field(min_length=1)
    trial_uuid: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    pid: int = Field(gt=0)
    start_utc_iso: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm
    gpu_uuid: str = Field(min_length=1)
    driver_version: str = Field(min_length=1)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    scene: SceneId
    window: WindowId
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    timing_variant: Literal["ALL_U", "ALL_PR"]
    rep_idx: int = Field(ge=0)
    record_count: int = Field(ge=0)
    kernel_record_count: int = Field(ge=0)
    memset_record_count: int = Field(ge=0)
    memcpy_record_count: int = Field(ge=0)
    invalid_timestamp_count: int = Field(ge=0)
    context_count_mapped: int = Field(ge=0)
    drop_query_count: int = Field(ge=0)
    all_drop_queries_ok_zero: bool
    gpu_interval_union_ms_per_step: float = Field(ge=0.0)
    gpu_kernel_sum_ms_per_step: float = Field(ge=0.0)
    raw_events_rel: str = ""
    raw_events_sha256: str
    cupti_report_json_rel: str = ""
    cupti_report_json_sha256: str = ""
    witness_npz_rel: str = ""
    witness_npz_sha256: str = ""
    t0_state_npz_rel: str = ""
    t0_state_npz_sha256: str = ""
    t0_pre_capture_sha256: str = ""
    t0_post_restore_sha256: str = ""
    t0_restore_matched: bool = False
    final_seven_field_sha256: str = ""
    final_state_all_finite: bool = False
    step_cursor: int = Field(default=0, ge=0)
    wp_pool_highwater_mib: float = 0.0
    wp_pool_highwater_source: str = "unavailable"
    telemetry_pre: Phase1GpuTelemetrySnapshot
    telemetry_post: Phase1GpuTelemetrySnapshot
    cupti_health_ok: bool = False
    warmup_invalid_timestamp_count: int = Field(default=0, ge=0)
    vram_guard_passed: bool = False
    preflight_final_unequal_words: int = Field(ge=0)
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)
    trial_passed: bool
    failure_reason: str = ""
    drop_query_semantics_note: str = CUDA128_CUPTI_DROP_SEMANTICS_NOTE


class Phase1ObserveTrialRecord(StrictPhase1Model):
    """Separate explicit-ID observe trial requiring FULL-TRACE 7-field parity against certified unobserved anchor."""

    trial_spec_id: str = Field(min_length=1)
    trial_uuid: str = Field(min_length=1)
    slurm_job_id: str = Field(min_length=1)
    pid: int = Field(gt=0)
    start_utc_iso: str = Field(min_length=1)
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm
    gpu_uuid: str = Field(min_length=1)
    driver_version: str = Field(min_length=1)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    scene: SceneId
    window: WindowId
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    timing_variant: Literal["ALL_U", "ALL_PR"]
    observed_event_count: int = Field(ge=0)
    truncated_event_count: int = Field(ge=0)
    sum_emitted_e: int = Field(ge=0)
    sum_selected_b: int = Field(ge=0)
    sum_capacity_c: int = Field(ge=0)
    observe_trace_npz_rel: str = ""
    observe_trace_npz_sha256: str = ""
    observe_raw_npz_rel: str = ""
    observe_raw_npz_sha256: str = ""
    observe_report_json_rel: str = ""
    observe_report_json_sha256: str = ""
    t0_state_npz_rel: str = ""
    t0_state_npz_sha256: str = ""
    t0_pre_capture_sha256: str = ""
    t0_post_restore_sha256: str = ""
    t0_restore_matched: bool = False
    final_seven_field_sha256: str = ""
    final_state_all_finite: bool = False
    step_cursor: int = Field(default=0, ge=0)
    wp_pool_highwater_mib: float = 0.0
    wp_pool_highwater_source: str = "unavailable"
    telemetry_pre: Phase1GpuTelemetrySnapshot
    telemetry_post: Phase1GpuTelemetrySnapshot
    vram_guard_passed: bool = False
    full_trace_parity_checked: bool
    full_trace_compared_words: int = Field(ge=0)
    full_trace_unequal_words: int = Field(ge=0)
    contacts_multiset_matched: bool
    witness_inherited_from_certified_anchor: bool = False
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)
    trial_passed: bool
    failure_reason: str = ""


class Phase1CertifiedAnchorEntry(StrictPhase1Model):
    """Immutable audited Track 3B-1 preflight anchor entry certified ONCE per Track 3B-2 job (V6-5)."""

    preflight_cell_id: str
    scene: SceneId
    window: WindowId
    nworld: int = Field(gt=0)
    timing_variant: Literal["ALL_W", "ALL_U", "ALL_PR"]
    approved_input_bundle_sha256: str = Field(min_length=64, max_length=64)
    verified_trace_npz_rel: str
    verified_trace_npz_sha256: str = Field(min_length=64, max_length=64)
    verified_final_seven_field_sha256: str = Field(min_length=64, max_length=64)
    verified_t0_state_npz_sha256: str = Field(min_length=64, max_length=64)
    verified_t0_eleven_field_sha256: str = Field(min_length=64, max_length=64)


class Phase1CertifiedJobAnchorsReceipt(StrictPhase1Model):
    """Job-scoped certified Track 3B-1 preflight anchor receipt verified in O(1) by Track 3B-2 child workers (V6-5)."""

    schema_version: Literal[1] = 1
    job_id_logical: str
    gpu_model: Hpc3GpuModel
    expected_arch: ArchSm
    scene: SceneId
    contract_sha256: str = Field(min_length=64, max_length=64)
    input_manifest_sha256: str = Field(min_length=64, max_length=64)
    image_sha256: str = Field(min_length=64, max_length=64)
    overlay_so_sha256: str = Field(min_length=64, max_length=64)
    driver_version: str = Field(min_length=1)
    anchors: tuple[Phase1CertifiedAnchorEntry, ...] = Field(min_length=1)


class Phase1TimingTrialAuditReceipt(StrictPhase1Model):
    """On-disk independent audit receipt for one timing trial (V6-3, V7-3, V7-4)."""

    trial_spec_id: str
    timing_variant: TimingVariantId
    witness_npz_sha256_verified: bool
    t0_state_npz_verified: bool
    initial_t0_bound: bool
    recomputed_mj_overflow_union: int
    recomputed_warp_error_union: int
    recomputed_all_finite: bool
    recomputed_final_seven_field_sha256: str
    preflight_anchor_matched: bool
    telemetry_and_pool_ok: bool
    passed: bool
    audit_errors: tuple[str, ...]


class Phase1CuptiTrialAuditReceipt(StrictPhase1Model):
    """On-disk independent audit receipt for one CUPTI trial recomputed from raw JSONL events (V7-2..V7-4)."""

    trial_spec_id: str
    timing_variant: Literal["ALL_U", "ALL_PR"]
    report_json_verified: bool
    raw_events_gz_verified: bool
    witness_npz_verified: bool
    t0_state_npz_verified: bool
    initial_t0_bound: bool
    telemetry_and_pool_ok: bool
    recomputed_record_count: int
    recomputed_kernel_record_count: int
    recomputed_gpu_union_ms_per_step: float
    recomputed_gpu_sum_ms_per_step: float
    recomputed_mj_overflow_union: int
    recomputed_warp_error_union: int
    preflight_anchor_matched: bool
    passed: bool
    audit_errors: tuple[str, ...]


class Phase1ObserveTrialAuditReceipt(StrictPhase1Model):
    """On-disk independent audit receipt for one observe trial using real summarize_observe_history schema (V7-1, V7-3, V7-4)."""

    trial_spec_id: str
    timing_variant: Literal["ALL_U", "ALL_PR"]
    observe_raw_npz_verified: bool
    observe_report_json_verified: bool
    observe_trace_npz_verified: bool
    t0_state_npz_verified: bool
    initial_t0_bound: bool
    telemetry_and_pool_ok: bool
    recomputed_event_count: int
    recomputed_sum_emitted_e: int
    recomputed_sum_selected_b: int
    recomputed_sum_capacity_c: int
    recomputed_full_trace_unequal_words: int
    recomputed_contacts_matched: bool
    passed: bool
    audit_errors: tuple[str, ...]


class Phase1Track3b2JobAuditReceipt(StrictPhase1Model):
    """Complete end-of-job on-disk audit receipt covering timing, CUPTI, and observe tracks (V6-3)."""

    job_id_logical: str
    gpu_model: Hpc3GpuModel
    scene: SceneId
    timing_trials_audited: int
    timing_trials_passed: int
    cupti_trials_audited: int
    cupti_trials_passed: int
    observe_trials_audited: int
    observe_trials_passed: int
    all_cells_timing_valid: bool
    passed: bool
    errors: tuple[str, ...]
