"""Strict Pydantic v2 schemas for Stage 2.0 histograms, Stage 2A benchmarks, CUPTI, oracles, and guardrails."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VariantId = Literal["W", "U", "E", "P", "R", "PR"]
VALID_VARIANTS: tuple[VariantId, ...] = ("W", "U", "E", "P", "R", "PR")
TrackId = Literal["timing", "cupti", "observe"]

SIGNED_FLOOR_THRESHOLD_M: float = -0.025


def parse_variant_id(raw: str) -> VariantId:
    if raw == "W":
        return "W"
    if raw == "U":
        return "U"
    if raw == "E":
        return "E"
    if raw == "P":
        return "P"
    if raw == "R":
        return "R"
    if raw == "PR":
        return "PR"
    raise ValueError(f"Invalid Stage 2A variant: {raw!r}; expected one of {VALID_VARIANTS}")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NvidiaSmiSnapshot(StrictModel):
    gpu_name: str
    gpu_uuid: str
    driver_version: str
    mem_total_mib: int
    mem_used_mib: int
    mem_free_mib: int
    clock_sm_mhz: int
    clock_mem_mhz: int
    temp_c: int
    power_w: float | None = None
    process_vram_mib: int | None = None


class ResourceReport(StrictModel):
    smi_before: NvidiaSmiSnapshot
    smi_after: NvidiaSmiSnapshot
    vram_sampling_note: str = (
        "Discrete pre/post nvidia-smi and explicit cudaMemGetInfo snapshots with Warp pool highwater; "
        "not continuous peak VRAM polling and not an enforced hard CUDA allocator cap."
    )
    cuda_mem_source: str = "libcudart.cudaMemGetInfo"
    active_gpu_uuid: str = ""
    active_gpu_uuid_matches: bool = True
    mempool_used_high_mib: float
    mempool_used_current_mib: float
    mempool_reserved_high_mib: float | None = None
    cuda_mem_total_mib: float
    cuda_free_pre_capture_mib: float
    cuda_free_post_capture_mib: float
    cuda_free_post_replay_mib: float
    cuda_delta_capture_mib: float
    cuda_delta_replay_mib: float
    loadavg_before: list[float]
    loadavg_after: list[float]


class GuardrailThresholds(StrictModel):
    host: str
    preflight_min_free_mib: int
    post_max_pool_mib: float
    post_min_free_mib: int


HOST_GUARDRAILS: dict[str, GuardrailThresholds] = {
    "demure": GuardrailThresholds(
        host="demure",
        preflight_min_free_mib=15500,
        post_max_pool_mib=10000.0,
        post_min_free_mib=10000,
    ),
    "diphtheria": GuardrailThresholds(
        host="diphtheria",
        preflight_min_free_mib=9500,
        post_max_pool_mib=7500.0,
        post_min_free_mib=3000,
    ),
}


def evaluate_resource_guardrails(host: str, report: ResourceReport) -> list[str]:
    if host not in HOST_GUARDRAILS:
        raise ValueError(f"Unknown host for guardrails: {host!r}")
    g = HOST_GUARDRAILS[host]
    reasons: list[str] = []
    if not report.active_gpu_uuid_matches:
        reasons.append("active_gpu_uuid_mismatch")
    if report.smi_before.mem_free_mib < g.preflight_min_free_mib:
        reasons.append(f"preflight_free_mib={report.smi_before.mem_free_mib} < {g.preflight_min_free_mib}")
    if report.mempool_used_high_mib > g.post_max_pool_mib:
        reasons.append(f"mempool_high_mib={report.mempool_used_high_mib:.2f} > {g.post_max_pool_mib:.2f}")
    if report.smi_after.mem_free_mib < g.post_min_free_mib:
        reasons.append(f"post_free_mib={report.smi_after.mem_free_mib} < {g.post_min_free_mib}")
    return reasons


class PrimitiveFloorWitness(StrictModel):
    threshold_m: float = SIGNED_FLOOR_THRESHOLD_M
    supported_geom_count: int
    unsupported_geom_types: list[str] = Field(default_factory=list)
    all_geom_finite: bool = True
    min_supported_bottom_z_m: float | None = None
    passed_supported_threshold: bool
    coarse_min_body_com_z_m: float
    coarse_com_nonnegative: bool


class ActiveKeyHistogramSummary(StrictModel):
    capacity: int
    dest_span: int
    e_total_counter: int
    e_valid: int
    e_invalid_active: int
    padding_count: int
    utilization_pct: float
    active_dest_count: int
    zero_dest_count: int
    sum_active_counts_equals_e_valid: bool
    p50: int
    p90: int
    p99: int
    max_group: int
    mean_group: float
    max_over_mean: float
    top1pct_dest_count: int
    top1pct_share: float
    groups_gt_32: int
    groups_gt_128: int
    groups_gt_1024: int


class ExactBinary32DestRecord(StrictModel):
    dest_idx: int
    count: int
    all_finite: bool
    sum_scaled_int_str: str
    sum_abs_scaled_int_str: str
    min_exp_unbiased: int | None = None
    max_exp_unbiased: int | None = None
    exp_span: int | None = None


class ExactBinary32Summary(StrictModel):
    dest_groups_analyzed: int
    finite_nonzero_sum_groups: int
    exact_zero_sum_groups: int
    nonfinite_groups: int
    subnormal_count: int
    pos_zero_count: int
    neg_zero_count: int
    min_finite_nonzero_exp: int | None = None
    max_finite_nonzero_exp: int | None = None
    max_exp_span_within_group: int | None = None
    max_abs_val: float | None = None
    max_cancellation_ratio_approx: float | None = None
    max_cancellation_exact_num_str: str | None = None
    max_cancellation_exact_den_str: str | None = None
    max_cancellation_dest_idx: int | None = None
    cancellation_status: Literal["finite_nonzero", "exact_zero_only", "nonfinite_present", "empty"]


class CuptiDropQueryResult(StrictModel):
    phase: Literal["warmup", "measured"]
    context_id: int
    context_handle_hex: str = "0x0"
    stream_id: int
    ok: bool
    dropped: int
    error: str | None = None


class CuptiTopKernel(StrictModel):
    event: str
    bucket: str
    count: int
    total_ms: float
    ms_per_step: float


class CuptiProfileReport(StrictModel):
    raw_events_jsonl_gz: str
    raw_events_sha256: str
    record_count: int
    kernel_record_count: int
    memset_record_count: int
    memcpy_record_count: int
    warmup_invalid_timestamp_count: int = 0
    invalid_timestamp_count: int
    mapped_context_handles: dict[str, str] = Field(default_factory=dict)
    drop_query_semantics_note: str = (
        "Global (context_handle=0x0, stream_id=0) is the authoritative CUPTI 13.5 zero-drop witness; "
        "per-context queries pass the CUcontext handle mapped via cupti.get_context_id and fail closed "
        "on unmapped activity context IDs (live CUPTI 13.5 global-queue queries return 0 even for unknown handles)."
    )
    warmup_drop_queries: list[CuptiDropQueryResult]
    measured_drop_queries: list[CuptiDropQueryResult]
    all_drop_queries_ok: bool
    warmup_dropped_total: int
    measured_dropped_total: int
    health_ok: bool
    health_errors: list[str]
    gpu_union_ms_per_step: float
    gpu_sum_ms_per_step: float
    gpu_overlap_ms_per_step: float
    unattributed_wall_gap_ms_per_step: float
    buckets_ms_per_step: dict[str, float]
    buckets_pct_of_gpu_union: dict[str, float]
    buckets_pct_of_gpu_sum: dict[str, float]
    top_kernels: list[CuptiTopKernel]


class ObserveSiteSummary(StrictModel):
    site_id: int
    kernel_key: str
    target_label: str
    capacity: int
    buckets: list[int]
    observed_count: int
    e_min: int
    e_max: int
    sum_e: int
    sum_b: int
    padding_b_minus_e: int
    padding_pct_of_e: float
    invalid_entry_count: int


class ObserveReport(StrictModel):
    raw_history_npz: str
    raw_history_sha256: str
    cursor_total: int
    max_entries: int
    truncated: bool
    invalid_entry_total: int
    missing_site_mapping_total: int
    total_sum_e: int
    total_sum_b: int
    total_sum_c: int
    total_padding_b_minus_e: int
    total_padding_pct_of_e: float
    health_ok: bool
    health_errors: list[str]
    sites: list[ObserveSiteSummary]


class TrialProvenance(StrictModel):
    host: str
    python_version: str
    mujoco_version: str
    mujoco_warp_version: str
    warp_version: str
    numpy_version: str
    cupti_version: str | None = None
    warp_kernel_cache_dir: str
    xml_path: str
    xml_sha256: str
    so_path: str
    so_sha256: str
    build_manifest_path: str
    build_manifest_sha256: str
    harness_files_sha256: dict[str, str]
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    t0_restore_exact_match: bool


class TrialRecord(StrictModel):
    host: str
    pid: int
    track: TrackId
    variant: VariantId
    nworld: int
    steps: int
    block_id: int
    order_in_block: int
    seed: int
    status: Literal["ok", "failed", "timeout"]
    failure_reasons: list[str]
    guardrail_errors: list[str]
    all_finite: bool
    mj_overflow_per_step: list[int]
    warp_error_per_step: list[int]
    step_witness_cursor: int
    mj_overflow_union: int
    warp_error_union: int
    final_six_field_sha256: str
    wall_elapsed_ms: float
    ms_per_step: float
    capture_ms: float
    first_launch_ms: float
    baseline_pool_mib: float
    pool_above_baseline_mib: float
    graph_unique_buffers: int
    graph_dedup_mib: float
    ws_reuse_hits: int
    ws_reuse_misses: int
    capture_branch_count_total: int
    provenance: TrialProvenance
    resources: ResourceReport
    cupti: CuptiProfileReport | None = None
    observe: ObserveReport | None = None


class OracleRecord(StrictModel):
    host: str
    pid: int
    scene: str
    amp: float
    rep: int
    variant: VariantId
    nworld: int
    steps: int
    xml_sha256: str
    ctrl_sha256: str | None = None
    so_sha256: str
    all_finite: bool
    mj_overflow_union: int
    mj_fatal_overflow_bits: int
    mj_ls_iterations_triggered: bool
    warp_step_error_union: int
    step_witness_cursor: int
    min_env_cumulative_contacts: int
    min_env_cumulative_box_box_contacts: int | None = None
    solver_niter_min: int
    solver_niter_max: int
    s0_exact_binary32_diffs: int | None = None
    s0_qacc_diffs: int | None = None
    s0_transverse_diffs: int | None = None
    s0_quat_diffs: int | None = None
    floor_support_witness: PrimitiveFloorWitness | None = None
    harness_health_ok: bool
    physical_witness_passed: bool
    oracle_ok: bool
    npz_path: str
    npz_sha256: str
