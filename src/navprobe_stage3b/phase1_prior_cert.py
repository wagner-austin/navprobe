"""Sealed CPU-only prior-ladder certification receipts, explicit reviewed image bridges, and TOCTOU-safe snapshot verification."""

from __future__ import annotations

import hashlib
import pathlib
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, field_validator

from navprobe_stage3b.phase0_schema import Hpc3GpuModel, is_hex64
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins, EndpointProvenancePins
from navprobe_stage3b.phase1_schema import Phase1FrozenContract, Phase1RolloutRecord
from navprobe_stage3b.phase1_types import ExecutionLadderStage, StrictPhase1Model

TRACK1_STAGE_ORDER: tuple[Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"], ...] = (
    "ladder_n1",
    "ladder_n9",
    "ladder_n64",
    "ladder_large",
)


def _validate_hex64(val: str, label: str) -> str:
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


def resolve_strictly_contained_file(root: pathlib.Path, rel_path: str) -> pathlib.Path:
    """Resolve rel_path under root, rejecting symlink escapes and non-regular files."""
    validate_contained_rel_path(rel_path)
    root_res = root.resolve()
    cand = (root_res / rel_path).resolve()
    if not cand.is_relative_to(root_res):
        raise ValueError(f"Path escapes artifacts_root ({root_res}): {rel_path!r} -> {cand}")
    if not cand.is_file():
        raise FileNotFoundError(f"Required prior artifact missing: {cand}")
    return cand


def resolve_strictly_contained_dir(root: pathlib.Path, path_or_rel: pathlib.Path) -> tuple[pathlib.Path, str]:
    """Resolve a prior rollout directory strictly inside artifacts_root and return (resolved_dir, posix_rel)."""
    root_res = root.resolve()
    cand = path_or_rel.resolve()
    if not cand.is_relative_to(root_res) or cand == root_res:
        raise ValueError(f"Prior rollouts dir must be a strict subdirectory of artifacts_root ({root_res}): {cand}")
    if not cand.is_dir():
        raise FileNotFoundError(f"Prior rollouts directory missing: {cand}")
    rel = cand.relative_to(root_res).as_posix()
    validate_contained_rel_path(rel)
    return cand, rel


def canonical_record_sha256(record: Phase1RolloutRecord) -> str:
    """Deterministic SHA-256 over a Phase1RolloutRecord's canonical JSON serialization."""
    return hashlib.sha256(record.model_dump_json().encode("utf-8")).hexdigest()


class VerifiedRolloutArtifactReceipt(StrictPhase1Model):
    """Typed verified receipt produced ONLY by audit_rollout_artifact_from_disk."""

    cell_id: str
    trace_npz_path: str
    verified_trace_npz_sha256: str
    verified_input_bundle_sha256: str
    verified_t0_state_npz_sha256: str
    verified_t0_eleven_field_sha256: str = ""
    verified_final_seven_field_sha256: str
    recomputed_mj_overflow_union: int
    recomputed_warp_error_union: int
    recomputed_all_finite: bool
    recomputed_min_world_contacts: int
    recomputed_min_body_com_z_m: float | None
    recomputed_min_geom_z_m: float | None
    recomputed_witness_passed: bool
    passed: bool
    audit_errors: tuple[str, ...]


@dataclass(frozen=True)
class PreverifiedRolloutEntry:
    """In-process verified rollout binding exact (cell_id, record digest, artifacts_root, pins, passing receipt)."""

    cell_id: str
    record_canonical_sha256: str
    artifacts_root_resolved: str
    pins: EndpointProvenancePins
    receipt: VerifiedRolloutArtifactReceipt


def make_preverified_rollout_entry(
    *, record: Phase1RolloutRecord, artifacts_root: pathlib.Path, pins: EndpointProvenancePins,
    receipt: VerifiedRolloutArtifactReceipt,
) -> PreverifiedRolloutEntry:
    if not receipt.passed or receipt.cell_id != record.cell_id:
        raise ValueError(f"Refusing PreverifiedRolloutEntry for unpassed/mismatched cell {record.cell_id}")
    return PreverifiedRolloutEntry(
        cell_id=record.cell_id, record_canonical_sha256=canonical_record_sha256(record),
        artifacts_root_resolved=str(artifacts_root.resolve()), pins=pins, receipt=receipt,
    )


class ReviewedImageBridge(StrictPhase1Model):
    """Explicitly reviewed source-to-consumer image bridge (never a wildcard) separating prior source image(s)."""

    source_image_sha256: str = Field(min_length=64, max_length=64)
    consumer_image_sha256: str = Field(min_length=64, max_length=64)
    bridge_reason: str = Field(min_length=16)
    additional_source_image_sha256s: tuple[str, ...] = ()

    @field_validator("source_image_sha256", "consumer_image_sha256")
    @classmethod
    def _v_hex(cls, v: str) -> str:
        return _validate_hex64(v, "image_sha256")

    @field_validator("additional_source_image_sha256s")
    @classmethod
    def _v_extra_hex(cls, vals: tuple[str, ...]) -> tuple[str, ...]:
        out = tuple(_validate_hex64(v, "additional_source_image_sha256") for v in vals)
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
        return _validate_hex64(v, "cell_snapshot_sha256")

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
        return _validate_hex64(v, "receipt_sha256")

    @field_validator("approved_self_t350_ckpt_sha256")
    @classmethod
    def _v_opt_hex(cls, v: str | None) -> str | None:
        return None if v is None else _validate_hex64(v, "self_t350_ckpt_sha256")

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


def validate_contiguous_stage_prefix(
    stages: tuple[Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"], ...],
) -> None:
    """Require certified_stages to be a non-empty contiguous prefix of TRACK1_STAGE_ORDER without duplicates."""
    if not stages or len(stages) > len(TRACK1_STAGE_ORDER):
        raise ValueError(f"Invalid certified_stages length: {stages}")
    expected = TRACK1_STAGE_ORDER[: len(stages)]
    if stages != expected:
        raise ValueError(f"certified_stages must be contiguous prefix {expected}, got {stages}")


def _expected_stage_cells_and_edges(
    contract: Phase1FrozenContract,
    gpu_model: Hpc3GpuModel,
    stages: set[ExecutionLadderStage],
) -> tuple[set[str], set[str]]:
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells if c.gpu_model == gpu_model}
    exp_cells = {cid for cid, c in cell_by_id.items() if c.ladder_stage in stages}
    exp_edges = {
        e.edge_id
        for e in contract.track3b1_edges
        if e.stratum == "within_arch"
        and e.expect_exact_match
        and e.cell_a_id in exp_cells
        and e.cell_b_id in exp_cells
    }
    return exp_cells, exp_edges


def _copy_verified_bytes_to_snapshot(
    *,
    artifacts_root: pathlib.Path,
    snapshot_root: pathlib.Path,
    rel_path: str,
    expected_sha256: str,
) -> bytes:
    """Hash raw file bytes ONCE from artifacts_root, fail closed on mismatch, and write exact bytes into snapshot_root."""
    src = resolve_strictly_contained_file(artifacts_root, rel_path)
    raw = src.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        raise RuntimeError(f"Prior artifact SHA-256 mismatch for {rel_path}: {actual_sha} != {expected_sha256}")
    dst = snapshot_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return raw


def verify_and_materialize_prior_cert_receipt(
    *,
    options: PriorCertBridgeOptions,
    contract: Phase1FrozenContract,
    expected_contract_sha256: str,
    expected_input_manifest_sha256: str,
    expected_scene_closure_sha256: str,
    gpu_model: Hpc3GpuModel,
    consumer_image_sha256: str,
    live_driver_version: str,
    live_overlay_so_sha256: str,
    artifacts_root: pathlib.Path,
    input_manifest_bundle_sha_by_cell: dict[str, str],
    default_snapshot_root: pathlib.Path,
) -> VerifiedPriorSnapshot:
    """Fail-closed verifier: hashes receipt + every prior artifact ONCE and materializes a TOCTOU-safe snapshot."""
    _validate_hex64(options.expected_receipt_sha256, "expected_receipt_sha256")
    _validate_hex64(consumer_image_sha256, "consumer_image_sha256")
    _validate_hex64(live_overlay_so_sha256, "live_overlay_so_sha256")
    if not options.receipt_path.is_file():
        raise FileNotFoundError(f"Prior certification receipt missing: {options.receipt_path}")

    receipt_raw = options.receipt_path.read_bytes()
    receipt_sha = hashlib.sha256(receipt_raw).hexdigest()
    if receipt_sha != options.expected_receipt_sha256:
        raise RuntimeError(
            f"Prior certification receipt SHA-256 mismatch: {receipt_sha} != {options.expected_receipt_sha256}"
        )
    receipt = PriorLadderCertificationReceipt.model_validate_json(receipt_raw.decode("utf-8"))

    expected_producer = options.expected_producer_image_sha256 or consumer_image_sha256
    if receipt.producer_image_sha256 != expected_producer:
        raise RuntimeError(
            f"Prior cert producer_image_sha256 mismatch: {receipt.producer_image_sha256} != {expected_producer}"
        )
    if receipt.contract_sha256 != expected_contract_sha256:
        raise RuntimeError(f"Prior cert contract_sha256 mismatch: {receipt.contract_sha256} != {expected_contract_sha256}")
    if receipt.input_manifest_sha256 != expected_input_manifest_sha256:
        raise RuntimeError(
            f"Prior cert input_manifest_sha256 mismatch: {receipt.input_manifest_sha256} != {expected_input_manifest_sha256}"
        )
    if receipt.scene_closure_sha256 != expected_scene_closure_sha256:
        raise RuntimeError(
            f"Prior cert scene_closure_sha256 mismatch: {receipt.scene_closure_sha256} != {expected_scene_closure_sha256}"
        )
    if receipt.gpu_model != gpu_model:
        raise RuntimeError(f"Prior cert gpu_model mismatch: {receipt.gpu_model} != {gpu_model}")
    if receipt.approved_driver_version != live_driver_version:
        raise RuntimeError(
            f"Prior cert driver_version mismatch: {receipt.approved_driver_version} != {live_driver_version}"
        )
    if receipt.approved_overlay_so_sha256 != live_overlay_so_sha256:
        raise RuntimeError(
            f"Prior cert overlay_so_sha256 mismatch: {receipt.approved_overlay_so_sha256} != {live_overlay_so_sha256}"
        )

    bridge = options.reviewed_image_bridge
    if bridge is not None and bridge.consumer_image_sha256 != consumer_image_sha256:
        raise RuntimeError(
            f"ReviewedImageBridge consumer_image_sha256 {bridge.consumer_image_sha256} != live {consumer_image_sha256}"
        )
    if not image_pair_explicitly_bridged(receipt.producer_image_sha256, consumer_image_sha256, bridge):
        raise RuntimeError(
            f"Unbridged prior cert producer image {receipt.producer_image_sha256} vs consumer {consumer_image_sha256}"
        )
    if not image_pair_explicitly_bridged(receipt.source_image_sha256, consumer_image_sha256, bridge):
        raise RuntimeError(
            f"Unbridged prior source image {receipt.source_image_sha256} vs consumer {consumer_image_sha256}"
        )

    validate_contiguous_stage_prefix(receipt.certified_stages)
    stage_set: set[ExecutionLadderStage] = set(receipt.certified_stages)
    exp_cells, exp_edges = _expected_stage_cells_and_edges(contract, gpu_model, stage_set)

    cell_counts = Counter(c.cell_id for c in receipt.verified_cells)
    dups = sorted(cid for cid, n in cell_counts.items() if n > 1)
    if dups:
        raise RuntimeError(f"Duplicate cell_ids in prior certification receipt: {dups}")
    got_cells = set(cell_counts.keys())
    if got_cells != exp_cells:
        missing = sorted(exp_cells - got_cells)
        extra = sorted(got_cells - exp_cells)
        raise RuntimeError(f"Prior cert cell coverage mismatch: missing={missing} extra={extra}")

    edge_counts = Counter(e.edge_id for e in receipt.verified_edges)
    ed_dups = sorted(eid for eid, n in edge_counts.items() if n > 1)
    if ed_dups:
        raise RuntimeError(f"Duplicate edge_ids in prior certification receipt: {ed_dups}")
    got_edges = set(edge_counts.keys())
    if got_edges != exp_edges:
        missing_e = sorted(exp_edges - got_edges)
        extra_e = sorted(got_edges - exp_edges)
        raise RuntimeError(f"Prior cert edge coverage mismatch: missing={missing_e} extra={extra_e}")

    snap_root = (options.snapshot_root or default_snapshot_root).resolve()
    snap_root.mkdir(parents=True, exist_ok=True)
    (snap_root / "prior_ladder_cert_receipt.json").write_bytes(receipt_raw)

    if receipt.approved_self_t350_ckpt_rel is not None:
        if receipt.approved_self_t350_ckpt_sha256 is None:
            raise RuntimeError("approved_self_t350_ckpt_rel set without approved_self_t350_ckpt_sha256")
        _copy_verified_bytes_to_snapshot(
            artifacts_root=artifacts_root,
            snapshot_root=snap_root,
            rel_path=receipt.approved_self_t350_ckpt_rel,
            expected_sha256=receipt.approved_self_t350_ckpt_sha256,
        )
    elif "ladder_n1" in stage_set:
        raise RuntimeError("ladder_n1 certified without approved_self_t350_ckpt_rel/sha256")

    cell_spec_by_id = {c.cell_id: c for c in contract.track3b1_cells if c.gpu_model == gpu_model}
    records_by_cell: dict[str, Phase1RolloutRecord] = {}
    pins_by_cell: dict[str, EndpointProvenancePins] = {}
    cell_snapshots_by_id: dict[str, PriorCertifiedCellSnapshot] = {}
    copied_shared: set[str] = set()
    if receipt.approved_self_t350_ckpt_rel is not None:
        copied_shared.add(receipt.approved_self_t350_ckpt_rel)

    for snap in receipt.verified_cells:
        spec = cell_spec_by_id[snap.cell_id]
        if snap.ladder_stage != spec.ladder_stage:
            raise RuntimeError(f"Cell {snap.cell_id} ladder_stage {snap.ladder_stage} != contract {spec.ladder_stage}")
        if not image_pair_explicitly_bridged(snap.source_image_sha256, consumer_image_sha256, bridge):
            raise RuntimeError(
                f"Cell {snap.cell_id} source_image_sha256 {snap.source_image_sha256} not explicitly bridged to {consumer_image_sha256}"
            )
        if snap.source_driver_version != live_driver_version:
            raise RuntimeError(
                f"Cell {snap.cell_id} source_driver_version {snap.source_driver_version} != {live_driver_version}"
            )
        if snap.source_overlay_so_sha256 != live_overlay_so_sha256:
            raise RuntimeError(
                f"Cell {snap.cell_id} source_overlay_so_sha256 {snap.source_overlay_so_sha256} != {live_overlay_so_sha256}"
            )
        exp_bundle_sha = input_manifest_bundle_sha_by_cell.get(snap.cell_id)
        if exp_bundle_sha is None or snap.input_bundle_sha256 != exp_bundle_sha:
            raise RuntimeError(
                f"Cell {snap.cell_id} input_bundle_sha256 {snap.input_bundle_sha256} != manifest {exp_bundle_sha}"
            )

        rec_raw = _copy_verified_bytes_to_snapshot(
            artifacts_root=artifacts_root,
            snapshot_root=snap_root,
            rel_path=snap.record_rel,
            expected_sha256=snap.record_sha256,
        )
        _copy_verified_bytes_to_snapshot(
            artifacts_root=artifacts_root,
            snapshot_root=snap_root,
            rel_path=snap.trace_rel,
            expected_sha256=snap.trace_sha256,
        )
        _copy_verified_bytes_to_snapshot(
            artifacts_root=artifacts_root,
            snapshot_root=snap_root,
            rel_path=snap.t0_state_rel,
            expected_sha256=snap.t0_state_sha256,
        )

        rec = Phase1RolloutRecord.model_validate_json(rec_raw.decode("utf-8"))
        if (
            rec.cell_id != snap.cell_id
            or rec.ladder_stage != snap.ladder_stage
            or rec.gpu_model != gpu_model
            or not rec.passed
            or rec.slurm_job_id != snap.source_slurm_job_id
            or rec.image_sha256 != snap.source_image_sha256
            or rec.driver_version != snap.source_driver_version
            or rec.overlay_so_sha256 != snap.source_overlay_so_sha256
            or rec.trace_npz_rel != snap.trace_rel
            or rec.trace_npz_sha256 != snap.trace_sha256
            or rec.t0_state_npz_rel != snap.t0_state_rel
            or rec.t0_state_npz_sha256 != snap.t0_state_sha256
            or rec.t0_post_restore_sha256 != snap.t0_eleven_field_sha256
            or rec.final_seven_field_sha256 != snap.final_seven_field_sha256
            or rec.input_bundle_sha256 != snap.input_bundle_sha256
        ):
            raise RuntimeError(f"Verified prior record fields disagree with sealed snapshot for {snap.cell_id}")

        if rec.input_bundle_rel not in copied_shared:
            _copy_verified_bytes_to_snapshot(
                artifacts_root=artifacts_root,
                snapshot_root=snap_root,
                rel_path=rec.input_bundle_rel,
                expected_sha256=snap.input_bundle_sha256,
            )
            copied_shared.add(rec.input_bundle_rel)
        if spec.checkpoint_source == "stage3a_ac59348e":
            if not rec.checkpoint_npz_rel or not rec.checkpoint_sha256:
                raise RuntimeError(f"Shared checkpoint cell {snap.cell_id} missing checkpoint_npz_rel/sha256")
            if rec.checkpoint_npz_rel not in copied_shared:
                _copy_verified_bytes_to_snapshot(
                    artifacts_root=artifacts_root,
                    snapshot_root=snap_root,
                    rel_path=rec.checkpoint_npz_rel,
                    expected_sha256=rec.checkpoint_sha256,
                )
                copied_shared.add(rec.checkpoint_npz_rel)

        records_by_cell[snap.cell_id] = rec
        cell_snapshots_by_id[snap.cell_id] = snap
        ckpt_sha = (
            receipt.approved_self_t350_ckpt_sha256
            if spec.checkpoint_source == "self_n1_t350"
            else (rec.checkpoint_sha256 if spec.checkpoint_source == "stage3a_ac59348e" else None)
        )
        pins_by_cell[snap.cell_id] = EndpointProvenancePins(
            approved_image_sha256=snap.source_image_sha256,
            approved_overlay_so_sha256=snap.source_overlay_so_sha256,
            approved_driver_version=snap.source_driver_version,
            approved_input_bundle_sha256=snap.input_bundle_sha256,
            approved_checkpoint_sha256=ckpt_sha,
        )

    return VerifiedPriorSnapshot(
        receipt=receipt,
        receipt_sha256=receipt_sha,
        certified_stages=stage_set,
        snapshot_root=snap_root,
        records_by_cell=records_by_cell,
        pins_by_cell=pins_by_cell,
        cell_snapshots_by_id=cell_snapshots_by_id,
    )


def build_base_pins_for_source_image(
    *,
    source_image_sha256: str,
    overlay_so_sha256: str,
    driver_version: str,
) -> BaseHardwarePins:
    return BaseHardwarePins(
        approved_image_sha256=source_image_sha256,
        approved_overlay_so_sha256=overlay_so_sha256,
        approved_driver_version=driver_version,
    )
