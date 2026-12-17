"""Sealed prior-ladder certification receipts and the explicit reviewed image bridges they may carry."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, field_validator

from navprobe_stage3b.phase0_constants import Hpc3GpuModel, is_hex64
from navprobe_stage3b.phase1_audit_csr import EndpointProvenancePins
from navprobe_stage3b.phase1_schema import Phase1RolloutRecord
from navprobe_stage3b.phase1_types import ExecutionLadderStage, StrictPhase1Model


def validate_hex64(val: str, label: str) -> str:
    if not is_hex64(val):
        raise ValueError(f"{label} must be 64-hex SHA-256, got {val!r}")
    return val


def validate_contained_rel_path(rel_path: str) -> str:
    """Reject empty, absolute, backslash, or path-escaping relative paths before touching the filesystem."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = pathlib.PurePosixPath(rel_path).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Path traversal rejected: {rel_path!r}")
    return rel_path


class ReviewedImageBridge(StrictPhase1Model):
    """Explicitly reviewed source-to-consumer image bridge (never a wildcard) separating prior source image(s)."""

    source_image_sha256: str = Field(min_length=64, max_length=64)
    consumer_image_sha256: str = Field(min_length=64, max_length=64)
    bridge_reason: str = Field(min_length=16)
    additional_source_image_sha256s: tuple[str, ...] = ()

    @field_validator("source_image_sha256", "consumer_image_sha256")
    @classmethod
    def _v_hex(cls, v: str) -> str:
        return validate_hex64(v, "image_sha256")

    @field_validator("additional_source_image_sha256s")
    @classmethod
    def _v_extra_hex(cls, vals: tuple[str, ...]) -> tuple[str, ...]:
        out = tuple(validate_hex64(v, "additional_source_image_sha256") for v in vals)
        if len(set(out)) != len(out):
            raise ValueError("Duplicate entries in additional_source_image_sha256s")
        return out


def image_pair_explicitly_bridged(
    sha_a: str,
    sha_b: str,
    bridge: ReviewedImageBridge | None,
) -> bool:
    """Return True iff sha_a == sha_b OR bridge explicitly pairs {sha_a, sha_b} with consumer_image_sha256."""
    if sha_a == sha_b:
        return True
    if bridge is None:
        return False
    allowed_sources = (bridge.source_image_sha256, *bridge.additional_source_image_sha256s)
    return any({sha_a, sha_b} == {src, bridge.consumer_image_sha256} for src in allowed_sources)


@dataclass(frozen=True)
class PriorCertBridgeOptions:
    """Optional sealed prior-certification receipt + explicit reviewed image bridge passed into GPU preflight/stages."""

    receipt_path: pathlib.Path
    expected_receipt_sha256: str
    reviewed_image_bridge: ReviewedImageBridge | None = None
    expected_producer_image_sha256: str | None = None
    snapshot_root: pathlib.Path | None = None


class PriorCertifiedCellSnapshot(StrictPhase1Model):
    """Immutable per-cell hash & original source-image provenance recorded by CPU prior-stage certification."""

    cell_id: str = Field(min_length=1)
    ladder_stage: Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"]
    source_slurm_job_id: str = Field(min_length=1)
    source_image_sha256: str = Field(min_length=64, max_length=64)
    source_driver_version: str = Field(min_length=1)
    source_overlay_so_sha256: str = Field(min_length=64, max_length=64)
    record_rel: str = Field(min_length=1)
    record_sha256: str = Field(min_length=64, max_length=64)
    trace_rel: str = Field(min_length=1)
    trace_sha256: str = Field(min_length=64, max_length=64)
    t0_state_rel: str = Field(min_length=1)
    t0_state_sha256: str = Field(min_length=64, max_length=64)
    t0_eleven_field_sha256: str = Field(min_length=64, max_length=64)
    final_seven_field_sha256: str = Field(min_length=64, max_length=64)
    input_bundle_sha256: str = Field(min_length=64, max_length=64)
    audit_passed: Literal[True]

    @field_validator(
        "source_image_sha256",
        "source_overlay_so_sha256",
        "record_sha256",
        "trace_sha256",
        "t0_state_sha256",
        "t0_eleven_field_sha256",
        "final_seven_field_sha256",
        "input_bundle_sha256",
    )
    @classmethod
    def _v_hex(cls, v: str) -> str:
        return validate_hex64(v, "cell_snapshot_sha256")

    @field_validator("record_rel", "trace_rel", "t0_state_rel")
    @classmethod
    def _v_rel(cls, v: str) -> str:
        return validate_contained_rel_path(v)


class PriorCertifiedEdgeSummary(StrictPhase1Model):
    """Per-edge verified summary recorded by CPU prior-stage certification."""

    edge_id: str = Field(min_length=1)
    cell_a_id: str = Field(min_length=1)
    cell_b_id: str = Field(min_length=1)
    expect_exact_match: Literal[True]
    edge_passed: Literal[True]
    compared_float32_words: int = Field(ge=1)
    unequal_float32_words: Literal[0]
    compared_world_steps: int = Field(ge=1)
    differing_world_steps: Literal[0]


class PriorLadderCertificationReceipt(StrictPhase1Model):
    """Sealed CPU-only prior-ladder certification receipt separating source, producer, and bridged images."""

    schema_version: Literal["prior_ladder_cert_v1"] = "prior_ladder_cert_v1"
    contract_sha256: str = Field(min_length=64, max_length=64)
    input_manifest_sha256: str = Field(min_length=64, max_length=64)
    scene_closure_sha256: str = Field(min_length=64, max_length=64)
    gpu_model: Hpc3GpuModel
    producer_image_sha256: str = Field(min_length=64, max_length=64)
    source_image_sha256: str = Field(min_length=64, max_length=64)
    reviewed_image_bridge: ReviewedImageBridge | None = None
    approved_driver_version: str = Field(min_length=1)
    approved_overlay_so_sha256: str = Field(min_length=64, max_length=64)
    approved_self_t350_ckpt_rel: str | None = None
    approved_self_t350_ckpt_sha256: str | None = None
    prior_rollouts_dirs_rel: tuple[str, ...] = Field(min_length=1)
    certified_stages: tuple[Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"], ...] = Field(min_length=1)
    verified_cells: tuple[PriorCertifiedCellSnapshot, ...] = Field(min_length=1)
    verified_edges: tuple[PriorCertifiedEdgeSummary, ...] = Field(min_length=1)
    all_prior_passed: Literal[True]

    @field_validator(
        "contract_sha256",
        "input_manifest_sha256",
        "scene_closure_sha256",
        "producer_image_sha256",
        "source_image_sha256",
        "approved_overlay_so_sha256",
    )
    @classmethod
    def _v_hex(cls, v: str) -> str:
        return validate_hex64(v, "receipt_sha256")

    @field_validator("approved_self_t350_ckpt_sha256")
    @classmethod
    def _v_opt_hex(cls, v: str | None) -> str | None:
        return None if v is None else validate_hex64(v, "self_t350_ckpt_sha256")

    @field_validator("approved_self_t350_ckpt_rel")
    @classmethod
    def _v_opt_rel(cls, v: str | None) -> str | None:
        return None if v is None else validate_contained_rel_path(v)

    @field_validator("prior_rollouts_dirs_rel")
    @classmethod
    def _v_dirs(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for d in v:
            validate_contained_rel_path(d)
        if len(set(v)) != len(v):
            raise ValueError("Duplicate prior_rollouts_dirs_rel entries rejected")
        return v


@dataclass(frozen=True)
class VerifiedPriorSnapshot:
    """TOCTOU-safe materialized snapshot of verified prior artifacts hashed once and consumed exclusively from snapshot_root."""

    receipt: PriorLadderCertificationReceipt
    receipt_sha256: str
    certified_stages: set[ExecutionLadderStage]
    snapshot_root: pathlib.Path
    records_by_cell: dict[str, Phase1RolloutRecord]
    pins_by_cell: dict[str, EndpointProvenancePins]
    cell_snapshots_by_id: dict[str, PriorCertifiedCellSnapshot]
