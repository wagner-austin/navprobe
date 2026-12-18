"""Verify a sealed earlier run's archive before any of its files is read as evidence.

An archive is sealed by its SHA256SUMS.txt, whose own hash a later contract binds. The contract
also binds each host receipt and each cell file it reads, so a file must match both the seal and
the contract. A segment that ran to its end also left a run summary, checked against the cells
and stop edges the contract expects of it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

from navprobe_harness.sha256sums import parse_sha256sums

from navprobe_stage4.preflight import sha256_file_bytes
from navprobe_stage4.receipts import ArchivedA30CellRecord, Stage4SegmentRunSummary
from navprobe_stage4.rollout_io import StrictLoadedTrace, load_trace_npz_strict
from navprobe_stage4.schema import Stage4CellSpec, Stage4EdgeSpec


def verify_archive_seal(
    archive_dir: pathlib.Path, *, label: str, expected_sums_sha256: str, verify_all_entries: bool
) -> dict[str, str]:
    """The archive's seal, path to SHA-256, once SHA256SUMS.txt matches its bound hash (and, if asked, every file matches it)."""
    sums_path = archive_dir / "SHA256SUMS.txt"
    got_seal = sha256_file_bytes(sums_path)
    if got_seal != expected_sums_sha256:
        raise ValueError(f"Immutable {label} SHA256SUMS.txt mismatch: {got_seal} != {expected_sums_sha256}")
    seal = {e.rel: e.sha256 for e in parse_sha256sums(sums_path)}
    if verify_all_entries:
        for rel, expected in seal.items():
            got = sha256_file_bytes(archive_dir / rel)
            if got != expected:
                raise ValueError(f"Immutable {label} file corrupted ({rel}): {got} != {expected}")
    return seal


def verify_bound_files(
    archive_dir: pathlib.Path, seal: Mapping[str, str], files: Sequence[tuple[str, str]], *, label: str
) -> None:
    """Each (path, bound SHA-256) must be the seal's entry for that path, and the file on disk must still hash to it."""
    for rel, expected in files:
        if seal.get(rel) != expected:
            raise ValueError(f"{label} seal entry mismatch for {rel}")
        if sha256_file_bytes(archive_dir / rel) != expected:
            raise ValueError(f"{label} file hash mismatch on disk for {rel}")


def verify_segment_run_summary(
    path: pathlib.Path, *, label: str, segment_id: str, cache_run_id: str, cell_count: int, stop_edge_count: int
) -> None:
    """The segment completed every one of its cells under cache_run_id, and evaluated and passed every stop edge."""
    s = Stage4SegmentRunSummary.model_validate_json(path.read_bytes())
    if (
        s.segment_id != segment_id
        or s.cache_run_id != cache_run_id
        or not s.all_completed
        or s.completed_cells != cell_count
        or s.planned_cells != cell_count
        or s.online_stop_edges_evaluated != stop_edge_count
        or s.online_stop_edges_passed != stop_edge_count
    ):
        raise ValueError(f"{label} host_run_summary mismatch: {s}")


def load_verified_archived_a30_trace(
    *,
    edge: Stage4EdgeSpec,
    cell_a: Stage4CellSpec,
    archives_root: pathlib.Path,
) -> tuple[StrictLoadedTrace, str, str]:
    """Verify and load an archived Stage 3B A30 trace and its strict cell record for an observational edge."""
    trace_rel = edge.cell_b_archived_trace_rel_from_archives
    trace_sha = edge.cell_b_archived_trace_sha256
    rec_rel = edge.cell_b_archived_record_rel_from_archives
    rec_sha = edge.cell_b_archived_record_sha256
    if not trace_rel or not trace_sha or not rec_rel or not rec_sha:
        raise ValueError(f"Archived edge {edge.edge_id} is missing bound archived trace or record metadata")

    trace_path = archives_root / trace_rel
    record_path = archives_root / rec_rel
    if sha256_file_bytes(trace_path) != trace_sha:
        raise ValueError(f"Archived trace SHA-256 mismatch for {edge.edge_id}: {trace_path}")
    if sha256_file_bytes(record_path) != rec_sha:
        raise ValueError(f"Archived record SHA-256 mismatch for {edge.edge_id}: {record_path}")

    archived_rec = ArchivedA30CellRecord.model_validate_json(record_path.read_bytes())
    if archived_rec.scene != cell_a.scene or archived_rec.nworld != cell_a.nworld or archived_rec.steps != cell_a.steps:
        raise ValueError(
            f"Archived A30 record dimensions mismatch {edge.edge_id}: "
            f"({archived_rec.scene}, {archived_rec.nworld}, {archived_rec.steps}) != "
            f"({cell_a.scene}, {cell_a.nworld}, {cell_a.steps})"
        )
    if not archived_rec.passed or not archived_rec.t0_restore_matched or not archived_rec.all_finite:
        raise ValueError(f"Archived A30 record failed health/restore checks for {edge.edge_id}: {archived_rec.cell_id}")

    loaded = load_trace_npz_strict(
        trace_path,
        scene=cell_a.scene,
        expected_steps=cell_a.steps,
        expected_nworld=cell_a.nworld,
        require_stage4_nefc_nacon=False,
    )
    b_label = edge.cell_b_archived_producer or "archived_a30_60524975"
    return loaded, b_label, archived_rec.t0_post_restore_sha256
