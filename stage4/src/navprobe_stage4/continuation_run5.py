"""Immutable Run 5 demure archive verification for Stage 4 Contract v5.2.3."""

from __future__ import annotations

import pathlib

from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.contract_parts import RUN5_DEMURE_BINDINGS, contract_part
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import LoadedFrozenInputs
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)
from navprobe_stage4.sealed_archive import (
    verify_archive_seal,
    verify_bound_files,
    verify_segment_run_summary,
)


def verify_immutable_run5_demure_archive(
    *,
    contract_raw: dict[str, object],
    all_cells: list[Stage4CellSpec],
    all_edges: list[Stage4EdgeSpec],
    run5_dir: pathlib.Path,
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str, list[Stage4EdgeVerdict]]:
    """Verify immutable Run 5 demure archive under original v5.2.2 authority, full seal, cache chain, and 9 recomputed required edges."""
    b = contract_part(contract_raw, "immutable_run5_demure_bindings", RUN5_DEMURE_BINDINGS)
    old_csha = b.old_contract_sha256
    old_msha = b.old_harness_manifest_sha256
    exp_run5_id = b.expected_cache_run_id

    seal = verify_archive_seal(
        run5_dir, label="Run 5", expected_sums_sha256=b.sha256sums_sha256, verify_all_entries=verify_all_seal_entries
    )
    verify_bound_files(run5_dir, seal, b.host_receipts("demure"), label="Run 5")

    seg_dir = run5_dir / b.subdir
    exit_lines = {ln.strip() for ln in (seg_dir / "launch_and_exit_receipt_demure.txt").read_text(encoding="utf-8").splitlines()}
    if f"expected_contract_sha256: {old_csha}" not in exit_lines or "orchestrator_exit_code: 0" not in exit_lines:
        raise ValueError("Run 5 demure launch_and_exit_receipt missing v5.2.2 contract binding or exit 0")

    dem_cells = [c for c in all_cells if c.execution_order in set(b.execution_orders)]
    if tuple(c.execution_order for c in dem_cells) != b.execution_orders or len(dem_cells) != len(b.cell_bindings):
        raise ValueError(f"Run 5 demure cell orders mismatch binding count {len(dem_cells)} != {len(b.cell_bindings)}")

    verify_segment_run_summary(
        seg_dir / "host_run_summary_demure.json", label="Run 5 demure",
        segment_id="demure", cache_run_id=exp_run5_id,
        cell_count=len(dem_cells), stop_edge_count=len(b.expected_required_edge_ids),
    )

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract_raw, c.stack_id) for c in dem_cells}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in dem_cells:
        verify_bound_files(run5_dir, seal, b.cell_files(c.cell_id), label="Run 5")
        rec = Stage4CellRecord.model_validate_json((seg_dir / f"{c.cell_id}_record.json").read_text(encoding="utf-8"))
        if rec.cache_run_id != exp_run5_id:
            raise ValueError(f"Run 5 record {c.cell_id} cache_run_id {rec.cache_run_id!r} != {exp_run5_id!r}")
        loaded = verify_live_cell_record_and_artifacts(
            cell=c, pins=pins_by_stack[c.stack_id],
            expected_contract_sha256=old_csha, expected_harness_manifest_sha256=old_msha,
            record=rec, cell_dir=seg_dir, expected_inputs=inputs_by_sha[c.input_bundle_sha256],
        )
        records[c.cell_id] = rec
        loaded_map[c.cell_id] = loaded

    got_rid = verify_host_cache_chain(
        host_name="demure", host_cells=dem_cells, records=records,
        host_dir=seg_dir, expected_contract_sha256=old_csha,
    )
    if got_rid != exp_run5_id:
        raise ValueError(f"Run 5 demure cache chain run_id {got_rid!r} != {exp_run5_id!r}")

    cell_by_id = {c.cell_id: c for c in all_cells}
    edge_by_id = {e.edge_id: e for e in all_edges}
    req_verdicts: list[Stage4EdgeVerdict] = []
    for eid in b.expected_required_edge_ids:
        if eid not in edge_by_id:
            raise ValueError(f"Expected Run 5 required edge {eid!r} missing from contract planned_edges")
        e = edge_by_id[eid]
        if e.cell_b is None or e.cell_a not in records or e.cell_b not in records:
            raise ValueError(f"Required demure edge {eid!r} endpoints not in Run 5 demure cells")
        ev = evaluate_edge_from_loaded(
            edge=e, cell_a=cell_by_id[e.cell_a], loaded_a=loaded_map[e.cell_a], loaded_b=loaded_map[e.cell_b],
            cell_b_label=e.cell_b,
            t0_sha_a=records[e.cell_a].t0_post_restore_eleven_field_sha256,
            t0_sha_b=records[e.cell_b].t0_post_restore_eleven_field_sha256,
        )
        if not ev.edge_passed or ev.stop_triggered or ev.trace_verdict.unequal_float32_words != 0 or ev.contact_verdict.differing_world_steps != 0:
            raise ValueError(
                f"Immutable Run 5 demure edge {eid!r} failed recomputation: passed={ev.edge_passed} stop={ev.stop_triggered} "
                f"diff_words={ev.trace_verdict.unequal_float32_words} diff_contacts={ev.contact_verdict.differing_world_steps}"
            )
        req_verdicts.append(ev)
    return records, loaded_map, exp_run5_id, req_verdicts
