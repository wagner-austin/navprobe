"""Stage 5 segment receipts: the host preflight and cache chain an orchestrator segment writes and the audits read.

Both shapes are the ones the sealed v6 archive holds (three preflights, 95 chain rows), and the
orchestrator writes them through these models, so a reader and its writer cannot drift apart.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from typing import Annotated, Literal

from navprobe_harness.cache_store import CacheRoleId
from navprobe_harness.gpu_host import ResidentComputeProcess
from pydantic import Field, TypeAdapter

from navprobe_stage5.cuda_extension_schema import ExtensionSegmentId
from navprobe_stage5.schema import (
    GpuTelemetrySnapshot,
    StrictModel,
    VramGuardVerdict,
)

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
CacheRunId = Annotated[str, Field(pattern=r"\S")]


class Stage5SegmentPreflight(StrictModel):
    """host_preflight_<host>_<segment>.json: the segment's pins and GPU state before its first item."""

    schema_version: Literal["stage5_segment_preflight_v2"]
    captured_utc_iso: str
    host: str
    gpu_uuid: str
    segment: ExtensionSegmentId
    cache_run_id: CacheRunId
    contract_sha256: Sha256Hex
    harness_source_manifest_sha256: Sha256Hex
    venv_root: str
    venv_leaf_count: int = Field(ge=0)
    venv_installed_tree_sha256: Sha256Hex
    planned_item_count: int = Field(ge=0)
    resident_compute_apps: tuple[ResidentComputeProcess, ...]
    telemetry_pre: GpuTelemetrySnapshot
    vram_pre: VramGuardVerdict


class Stage5CacheChainRow(StrictModel):
    """One row of host_cache_chain_<host>_<segment>.json: an item's cache trees before launch and after exit."""

    order: int = Field(ge=0)
    item_id: str
    cache_run_id: CacheRunId
    cache_cohort_id: str
    cache_role: CacheRoleId
    pre_xdg_entries: int = Field(ge=0)
    pre_xdg_sha256: Sha256Hex
    pre_xdg_manifest_rel: str
    pre_cuda_entries: int = Field(ge=0)
    pre_cuda_sha256: Sha256Hex
    pre_cuda_manifest_rel: str
    post_exit_xdg_entries: int = Field(ge=0)
    post_exit_xdg_sha256: Sha256Hex
    post_exit_xdg_manifest_rel: str
    post_exit_cuda_entries: int = Field(ge=0)
    post_exit_cuda_sha256: Sha256Hex
    post_exit_cuda_manifest_rel: str
    elapsed_s: float = Field(ge=0)
    peak_device_used_mib: float


CACHE_CHAIN = TypeAdapter(tuple[Stage5CacheChainRow, ...])


def render_segment_preflight(preflight: Stage5SegmentPreflight) -> bytes:
    """The exact bytes of a preflight receipt; workers pin its SHA-256, so the format never changes."""
    return (json.dumps(preflight.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_cache_chain(path: pathlib.Path, rows: Sequence[Stage5CacheChainRow]) -> None:
    """Write the chain rows so far, in the format the sealed archive holds."""
    path.write_text(
        json.dumps([r.model_dump(mode="json") for r in rows], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
