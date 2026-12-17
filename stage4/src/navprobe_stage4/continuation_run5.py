"""Immutable Run 5 demure archive verification for Stage 4 Contract v5.2.3."""

from __future__ import annotations

import json
import pathlib

from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.continuation_run3 import parse_sha256sums_file
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import LoadedFrozenInputs
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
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
    b_obj = contract_raw.get("immutable_run5_demure_bindings")
    if not isinstance(b_obj, dict):
        raise ValueError("Contract missing immutable_run5_demure_bindings")
    exp_seal_sha = str(b_obj["sha256sums_sha256"])
    old_csha = str(b_obj["old_contract_sha256"])
    old_msha = str(b_obj["old_harness_manifest_sha256"])
    exp_run5_id = str(b_obj["expected_cache_run_id"])
    subdir = str(b_obj.get("subdir", "demure"))
    exp_orders = b_obj.get("execution_orders")
    exp_req_edges = b_obj.get("expected_required_edge_ids")
    cell_bindings_raw = b_obj.get("cell_bindings")
    if (
        not isinstance(exp_orders, list) or not all(isinstance(x, int) for x in exp_orders)
        or not isinstance(exp_req_edges, list) or not all(isinstance(x, str) for x in exp_req_edges)
        or not isinstance(cell_bindings_raw, dict)
    ):
        raise ValueError("immutable_run5_demure_bindings missing execution_orders/expected_required_edge_ids/cell_bindings")

    sums_p = run5_dir / "SHA256SUMS.txt"
    got_seal = sha256_file_bytes(sums_p)
    if got_seal != exp_seal_sha:
        raise ValueError(f"Immutable Run 5 SHA256SUMS.txt mismatch: {got_seal} != {exp_seal_sha}")
    seal_map = parse_sha256sums_file(sums_p)
    if verify_all_seal_entries:
        for rel, exp_h in seal_map.items():
            got_h = sha256_file_bytes(run5_dir / rel)
            if got_h != exp_h:
                raise ValueError(f"Immutable Run 5 file corrupted ({rel}): {got_h} != {exp_h}")

    seg_dir = run5_dir / subdir
    for rel_leaf, key in (
        ("host_preflight_demure.json", "host_preflight_sha256"),
        ("host_cache_chain_demure.json", "host_cache_chain_sha256"),
        ("host_within_edges_demure.json", "host_within_edges_sha256"),
        ("host_run_summary_demure.json", "host_run_summary_sha256"),
        ("launch_and_exit_receipt_demure.txt", "launch_and_exit_receipt_sha256"),
    ):
        rel_full = f"{subdir}/{rel_leaf}" if subdir else rel_leaf
        exp_h = str(b_obj[key])
        if seal_map.get(rel_full) != exp_h:
            raise ValueError(f"Run 5 seal entry mismatch for host receipt {rel_full}")
        if sha256_file_bytes(run5_dir / rel_full) != exp_h:
            raise ValueError(f"Run 5 host receipt hash mismatch on disk for {rel_full}")

    exit_lines = {ln.strip() for ln in (seg_dir / "launch_and_exit_receipt_demure.txt").read_text(encoding="utf-8").splitlines()}
    if f"expected_contract_sha256: {old_csha}" not in exit_lines or "orchestrator_exit_code: 0" not in exit_lines:
        raise ValueError("Run 5 demure launch_and_exit_receipt missing v5.2.2 contract binding or exit 0")

    dem_cells = [c for c in all_cells if c.execution_order in set(exp_orders)]
    if [c.execution_order for c in dem_cells] != exp_orders or len(dem_cells) != len(cell_bindings_raw):
        raise ValueError(f"Run 5 demure cell orders mismatch binding count {len(dem_cells)} != {len(cell_bindings_raw)}")

    summ_obj = json.loads((seg_dir / "host_run_summary_demure.json").read_text(encoding="utf-8"))
    if (
        not isinstance(summ_obj, dict)
        or summ_obj.get("segment_id") != "demure"
        or summ_obj.get("cache_run_id") != exp_run5_id
        or summ_obj.get("all_completed") is not True
        or summ_obj.get("completed_cells") != len(dem_cells)
        or summ_obj.get("planned_cells") != len(dem_cells)
        or summ_obj.get("online_stop_edges_evaluated") != len(exp_req_edges)
        or summ_obj.get("online_stop_edges_passed") != len(exp_req_edges)
    ):
        raise ValueError(f"Run 5 demure host_run_summary mismatch: {summ_obj}")

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract_raw, c.stack_id) for c in dem_cells}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in dem_cells:
        cb = cell_bindings_raw.get(c.cell_id)
        if not isinstance(cb, dict):
            raise ValueError(f"Missing immutable Run 5 binding for {c.cell_id}")
        for leaf, key in (
            (f"{c.cell_id}_record.json", "record_sha256"),
            (f"{c.cell_id}_trace.npz", "trace_npz_sha256"),
            (f"{c.cell_id}_t0_state.npz", "t0_state_npz_sha256"),
            (f"{c.cell_id}_preflight_receipt.json", "preflight_receipt_sha256"),
        ):
            rel_full = f"{subdir}/{leaf}" if subdir else leaf
            exp_h = str(cb[key])
            if seal_map.get(rel_full) != exp_h:
                raise ValueError(f"Run 5 seal entry mismatch for {rel_full}")
            if sha256_file_bytes(run5_dir / rel_full) != exp_h:
                raise ValueError(f"Run 5 file hash mismatch on disk for {rel_full}")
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
    for eid in exp_req_edges:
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
