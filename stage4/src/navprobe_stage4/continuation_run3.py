"""Immutable Run 3 stopped-prefix archive verification for Stage 4 Contract v5.2.1."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

from navprobe_stage4.cache_audit import verify_cache_chain_rows, verify_host_cache_chain
from navprobe_stage4.contract import Stage4Contract
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import LoadedFrozenInputs
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.receipts import HOST_PREFLIGHT, HOST_WITHIN_EDGES
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    HostId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeVerdict,
)
from navprobe_stage4.sealed_archive import (
    verify_archive_seal,
    verify_bound_files,
    verify_segment_run_summary,
)

KNOWN_S4_FAILED_STOP_EDGE_ID: str = "within_rep__S4_MJW401__sharpa_n1_s0_600__ALL_W__r0_vs_r1"


def verify_stopped_prefix_host_receipts(
    *,
    host_name: HostId,
    original_host_cells: Sequence[Stage4CellSpec],
    completed_cells: Sequence[Stage4CellSpec],
    host_dir: pathlib.Path,
    expected_contract_sha256: str,
    expected_original_planned_count: int,
    expected_stop_edge_id: str,
    expected_terminal_exit_code: int = 4,
) -> str:
    """Strictly verify a sealed stopped-prefix run's preflight (planned > completed), exact prefix, stop-edge receipt, and exit receipt."""
    if expected_original_planned_count != len(original_host_cells):
        raise ValueError(
            f"Stopped-prefix original planned count mismatch on {host_name}: "
            f"{expected_original_planned_count} != {len(original_host_cells)}"
        )
    if not (0 < len(completed_cells) < expected_original_planned_count):
        raise ValueError(
            f"Stopped-prefix completed count {len(completed_cells)} must be a strict non-empty proper prefix "
            f"of original planned count {expected_original_planned_count}"
        )
    if list(original_host_cells[: len(completed_cells)]) != list(completed_cells):
        raise ValueError(f"Stopped-prefix completed cells are not the exact leading prefix of {host_name} planned cells")

    preflight_p = host_dir / f"host_preflight_{host_name}.json"
    if not preflight_p.is_file():
        raise FileNotFoundError(f"Missing mandatory stopped-prefix host preflight receipt: {preflight_p}")
    preflight = HOST_PREFLIGHT.validate_json(preflight_p.read_bytes())
    if preflight.host != host_name:
        raise ValueError(f"Stopped-prefix preflight host mismatch: {preflight.host!r} != {host_name!r}")
    if preflight.contract_sha256 != expected_contract_sha256:
        raise ValueError(
            f"Stopped-prefix preflight contract_sha256 mismatch on {host_name}: "
            f"{preflight.contract_sha256!r} != {expected_contract_sha256!r}"
        )
    if preflight.planned_cell_count != expected_original_planned_count:
        raise ValueError(
            f"Stopped-prefix preflight planned_cell_count mismatch on {host_name}: "
            f"{preflight.planned_cell_count!r} != {expected_original_planned_count}"
        )

    edges_p = host_dir / f"host_within_edges_{host_name}.json"
    if not edges_p.is_file():
        raise FileNotFoundError(f"Missing mandatory stopped-prefix stop-edge receipt: {edges_p}")
    verdicts = HOST_WITHIN_EDGES.validate_json(edges_p.read_bytes())
    if not verdicts:
        raise ValueError(f"Stopped-prefix stop-edge receipt must be a non-empty list: {edges_p}")
    for earlier in verdicts[:-1]:
        if earlier.stop_triggered:
            raise ValueError(
                f"Stopped-prefix receipt has non-terminal stop_triggered edge {earlier.edge_id!r} before final entry"
            )
    terminal = verdicts[-1]
    if terminal.edge_id != expected_stop_edge_id or not terminal.stop_triggered or terminal.edge_passed:
        raise ValueError(
            f"Stopped-prefix terminal verdict mismatch: got edge={terminal.edge_id!r} "
            f"stop={terminal.stop_triggered} passed={terminal.edge_passed}, expected {expected_stop_edge_id!r} stop=True passed=False"
        )
    final_cell_id = completed_cells[-1].cell_id
    if terminal.cell_a != final_cell_id and terminal.cell_b_label != final_cell_id:
        raise ValueError(
            f"Stopped-prefix terminal stop edge {terminal.edge_id!r} does not bind final prefix cell {final_cell_id!r}"
        )

    exit_p = host_dir / f"launch_and_exit_receipt_{host_name}.txt"
    if not exit_p.is_file():
        raise FileNotFoundError(f"Missing mandatory stopped-prefix launch/exit receipt: {exit_p}")
    exit_lines = {ln.strip() for ln in exit_p.read_text(encoding="utf-8").splitlines()}
    if f"expected_contract_sha256: {expected_contract_sha256}" not in exit_lines:
        raise ValueError(f"Stopped-prefix exit receipt missing expected_contract_sha256 binding: {exit_p}")
    if f"orchestrator_exit_code: {expected_terminal_exit_code}" not in exit_lines:
        raise ValueError(
            f"Stopped-prefix exit receipt missing orchestrator_exit_code: {expected_terminal_exit_code} in {exit_p}"
        )
    return preflight.cache_run_id


def verify_stopped_prefix_host_cache_chain(
    *,
    host_name: HostId,
    original_host_cells: Sequence[Stage4CellSpec],
    completed_cells: Sequence[Stage4CellSpec],
    records: Mapping[str, Stage4CellRecord],
    host_dir: pathlib.Path,
    expected_contract_sha256: str,
    expected_original_planned_count: int,
    expected_stop_edge_id: str,
    expected_terminal_exit_code: int = 4,
) -> str:
    """Verify a sealed stopped-prefix host archive (receipts + exact prefix + complete cache-chain & blobs)."""
    host_run_id = verify_stopped_prefix_host_receipts(
        host_name=host_name,
        original_host_cells=original_host_cells,
        completed_cells=completed_cells,
        host_dir=host_dir,
        expected_contract_sha256=expected_contract_sha256,
        expected_original_planned_count=expected_original_planned_count,
        expected_stop_edge_id=expected_stop_edge_id,
        expected_terminal_exit_code=expected_terminal_exit_code,
    )
    verify_cache_chain_rows(
        host_name=host_name,
        host_cells=completed_cells,
        records=records,
        host_dir=host_dir,
        host_run_id=host_run_id,
    )
    return host_run_id


def verify_immutable_run3_archive(
    *,
    contract: Stage4Contract,
    run3_dir: pathlib.Path,
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
    subset_orders: set[int] | None = None,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str]:
    """Verify immutable stopped-prefix Run 3 seal, old v5.1 authority, terminal stop receipts, cell bindings, and cache chain."""
    b = contract.immutable_run3_bindings
    if b is None:
        raise ValueError("Contract missing immutable_run3_bindings")
    all_cells = contract.planned_cells
    old_csha = b.old_contract_sha256
    old_msha = b.old_harness_manifest_sha256
    exp_run3_id = b.expected_cache_run_id
    exp_stop_edge = b.known_failed_required_stop_edge
    exp_orig_planned = b.original_planned_cell_count
    exp_completed_count = b.completed_cell_count
    exp_exit_code = b.terminal_orchestrator_exit_code

    seal = verify_archive_seal(
        run3_dir, label="Run 3", expected_sums_sha256=b.sha256sums_sha256, verify_all_entries=verify_all_seal_entries
    )
    verify_bound_files(run3_dir, seal, b.host_receipts("diphtheria"), label="Run 3")

    run3_cells = [c for c in all_cells if c.execution_order in set(b.execution_orders)]
    if (
        tuple(c.execution_order for c in run3_cells) != b.execution_orders
        or len(run3_cells) != exp_completed_count
        or len(run3_cells) != len(b.cell_bindings)
    ):
        raise ValueError(
            f"Run 3 cell orders mismatch completed/binding counts: "
            f"cells={len(run3_cells)}, completed={exp_completed_count}, bindings={len(b.cell_bindings)}"
        )

    original_diphtheria_cells = [c for c in all_cells if c.host == "diphtheria"]
    got_receipt_rid = verify_stopped_prefix_host_receipts(
        host_name="diphtheria",
        original_host_cells=original_diphtheria_cells,
        completed_cells=run3_cells,
        host_dir=run3_dir,
        expected_contract_sha256=old_csha,
        expected_original_planned_count=exp_orig_planned,
        expected_stop_edge_id=exp_stop_edge,
        expected_terminal_exit_code=exp_exit_code,
    )
    if got_receipt_rid != exp_run3_id:
        raise ValueError(f"Run 3 stopped-prefix preflight run_id {got_receipt_rid!r} != {exp_run3_id!r}")

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract, c.stack_id) for c in run3_cells}
    all_run3_records: dict[str, Stage4CellRecord] = {}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in run3_cells:
        verify_bound_files(run3_dir, seal, b.cell_files(c.cell_id), label="Run 3")
        rec = Stage4CellRecord.model_validate_json((run3_dir / f"{c.cell_id}_record.json").read_text(encoding="utf-8"))
        if rec.cache_run_id != exp_run3_id:
            raise ValueError(f"Run 3 record {c.cell_id} cache_run_id {rec.cache_run_id!r} != {exp_run3_id!r}")
        all_run3_records[c.cell_id] = rec
        if subset_orders is not None and c.execution_order not in subset_orders:
            continue
        loaded = verify_live_cell_record_and_artifacts(
            cell=c,
            pins=pins_by_stack[c.stack_id],
            expected_contract_sha256=old_csha,
            expected_harness_manifest_sha256=old_msha,
            record=rec,
            cell_dir=run3_dir,
            expected_inputs=inputs_by_sha[c.input_bundle_sha256],
        )
        records[c.cell_id] = rec
        loaded_map[c.cell_id] = loaded

    # ALWAYS validate the complete stopped-prefix cache chain & blobs (even when returning a baseline subset!)
    got_rid = verify_stopped_prefix_host_cache_chain(
        host_name="diphtheria",
        original_host_cells=original_diphtheria_cells,
        completed_cells=run3_cells,
        records=all_run3_records,
        host_dir=run3_dir,
        expected_contract_sha256=old_csha,
        expected_original_planned_count=exp_orig_planned,
        expected_stop_edge_id=exp_stop_edge,
        expected_terminal_exit_code=exp_exit_code,
    )
    if got_rid != exp_run3_id:
        raise ValueError(f"Run 3 cache chain run_id {got_rid!r} != {exp_run3_id!r}")
    return records, loaded_map, exp_run3_id


def verify_immutable_run4_phase1c_archive(
    *,
    contract: Stage4Contract,
    run4_dir: pathlib.Path,
    run3_records: Mapping[str, Stage4CellRecord],
    run3_loaded: Mapping[str, StrictLoadedTrace],
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str, list[Stage4EdgeVerdict]]:
    """Verify immutable Run 4 diphtheria_phase1c archive under original v5.2.1 authority, complete seal, cache chain, and 6 recomputed drift edges."""
    b = contract.immutable_run4_phase1c_bindings
    if b is None:
        raise ValueError("Contract missing immutable_run4_phase1c_bindings")
    all_cells = contract.planned_cells
    all_edges = contract.planned_edges
    old_csha = b.old_contract_sha256
    old_msha = b.old_harness_manifest_sha256
    exp_run4_id = b.expected_cache_run_id

    seal = verify_archive_seal(
        run4_dir, label="Run 4", expected_sums_sha256=b.sha256sums_sha256, verify_all_entries=verify_all_seal_entries
    )
    verify_bound_files(run4_dir, seal, b.host_receipts("diphtheria"), label="Run 4")

    seg_dir = run4_dir / b.subdir
    exit_lines = {ln.strip() for ln in (seg_dir / "launch_and_exit_receipt_diphtheria.txt").read_text(encoding="utf-8").splitlines()}
    if f"expected_contract_sha256: {old_csha}" not in exit_lines or "orchestrator_exit_code: 0" not in exit_lines:
        raise ValueError("Run 4 diphtheria_phase1c launch_and_exit_receipt missing v5.2.1 contract binding or exit 0")

    p1c_cells = [c for c in all_cells if c.execution_order in set(b.execution_orders)]
    if tuple(c.execution_order for c in p1c_cells) != b.execution_orders or len(p1c_cells) != len(b.cell_bindings):
        raise ValueError(f"Run 4 diphtheria_phase1c cell orders mismatch binding count {len(p1c_cells)} != {len(b.cell_bindings)}")

    verify_segment_run_summary(
        seg_dir / "host_run_summary_diphtheria.json", label="Run 4 diphtheria_phase1c",
        segment_id="diphtheria_phase1c", cache_run_id=exp_run4_id,
        cell_count=len(p1c_cells), stop_edge_count=len(b.expected_drift_edge_ids),
    )

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract, c.stack_id) for c in p1c_cells}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in p1c_cells:
        verify_bound_files(run4_dir, seal, b.cell_files(c.cell_id), label="Run 4")
        rec = Stage4CellRecord.model_validate_json((seg_dir / f"{c.cell_id}_record.json").read_text(encoding="utf-8"))
        if rec.cache_run_id != exp_run4_id:
            raise ValueError(f"Run 4 record {c.cell_id} cache_run_id {rec.cache_run_id!r} != {exp_run4_id!r}")
        loaded = verify_live_cell_record_and_artifacts(
            cell=c, pins=pins_by_stack[c.stack_id],
            expected_contract_sha256=old_csha, expected_harness_manifest_sha256=old_msha,
            record=rec, cell_dir=seg_dir, expected_inputs=inputs_by_sha[c.input_bundle_sha256],
        )
        records[c.cell_id] = rec
        loaded_map[c.cell_id] = loaded

    got_rid = verify_host_cache_chain(
        host_name="diphtheria", host_cells=p1c_cells, records=records,
        host_dir=seg_dir, expected_contract_sha256=old_csha,
    )
    if got_rid != exp_run4_id:
        raise ValueError(f"Run 4 diphtheria_phase1c cache chain run_id {got_rid!r} != {exp_run4_id!r}")

    # Independently recompute every drift edge against verified immutable Run 3 phase1a baselines!
    cell_by_id = {c.cell_id: c for c in all_cells}
    edge_by_id = {e.edge_id: e for e in all_edges}
    drift_verdicts: list[Stage4EdgeVerdict] = []
    for eid in b.expected_drift_edge_ids:
        if eid not in edge_by_id:
            raise ValueError(f"Expected Run 4 drift edge {eid!r} missing from contract planned_edges")
        e = edge_by_id[eid]
        if e.cell_b is None or e.cell_a not in run3_records or e.cell_b not in records:
            raise ValueError(f"Drift edge {eid!r} endpoints not in Run 3 / Run 4 phase1c")
        ev = evaluate_edge_from_loaded(
            edge=e, cell_a=cell_by_id[e.cell_a], loaded_a=run3_loaded[e.cell_a], loaded_b=loaded_map[e.cell_b],
            cell_b_label=e.cell_b,
            t0_sha_a=run3_records[e.cell_a].t0_post_restore_eleven_field_sha256,
            t0_sha_b=records[e.cell_b].t0_post_restore_eleven_field_sha256,
        )
        if not ev.edge_passed or ev.stop_triggered or ev.trace_verdict.unequal_float32_words != 0 or ev.contact_verdict.differing_world_steps != 0:
            raise ValueError(
                f"Immutable Run 4 drift edge {eid!r} failed recomputation: passed={ev.edge_passed} stop={ev.stop_triggered} "
                f"diff_words={ev.trace_verdict.unequal_float32_words} diff_contacts={ev.contact_verdict.differing_world_steps}"
            )
        drift_verdicts.append(ev)
    return records, loaded_map, exp_run4_id, drift_verdicts
