"""Strict Pydantic v2 schemas for Stage 2.0 histograms, Stage 2A benchmarks, CUPTI, oracles, and guardrails."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VariantId = Literal["W", "U", "E", "P", "R", "PR"]

SIGNED_FLOOR_THRESHOLD_M: float = -0.025


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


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
