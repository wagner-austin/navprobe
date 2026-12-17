"""Immutable Run 3 stopped-prefix archive verification for Stage 4 Contract v5.2.1."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence

from navprobe_stage4.cache_audit import verify_cache_chain_rows, verify_host_cache_chain
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import LoadedFrozenInputs
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    HostId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)

KNOWN_S4_FAILED_STOP_EDGE_ID: str = "within_rep__S4_MJW401__sharpa_n1_s0_600__ALL_W__r0_vs_r1"


def parse_sha256sums_file(sums_path: pathlib.Path) -> dict[str, str]:
    """Parse a SHA256SUMS.txt file strictly, rejecting duplicates, empty files, or malformed hashes."""
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS.txt: {sums_path}")
    entries: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {ln!r}")
        rel = parts[1].strip()
        if rel in entries:
            raise ValueError(f"Duplicate SHA256SUMS entry {rel!r} in {sums_path}")
        entries[rel] = parts[0]
    if not entries:
        raise ValueError(f"Empty SHA256SUMS.txt: {sums_path}")
    return entries


def host_literal(host_str: str) -> HostId:
    """Narrow a host string to the literal HostId union."""
    if host_str == "diphtheria":
        return "diphtheria"
    if host_str == "demure":
        return "demure"
    if host_str == "lavender":
        return "lavender"
    raise ValueError(f"Invalid host: {host_str!r}")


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
    pre_obj = json.loads(preflight_p.read_text(encoding="utf-8"))
    if not isinstance(pre_obj, dict):
        raise ValueError(f"Malformed host preflight receipt: {preflight_p}")
    if pre_obj.get("host") != host_name:
        raise ValueError(f"Stopped-prefix preflight host mismatch: {pre_obj.get('host')!r} != {host_name!r}")
    if pre_obj.get("contract_sha256") != expected_contract_sha256:
        raise ValueError(
            f"Stopped-prefix preflight contract_sha256 mismatch on {host_name}: "
            f"{pre_obj.get('contract_sha256')!r} != {expected_contract_sha256!r}"
        )
    if pre_obj.get("planned_cell_count") != expected_original_planned_count:
        raise ValueError(
            f"Stopped-prefix preflight planned_cell_count mismatch on {host_name}: "
            f"{pre_obj.get('planned_cell_count')!r} != {expected_original_planned_count}"
        )
    host_run_id = pre_obj.get("cache_run_id")
    if not isinstance(host_run_id, str) or not host_run_id.strip():
        raise ValueError(f"Stopped-prefix preflight missing cache_run_id on {host_name}")

    edges_p = host_dir / f"host_within_edges_{host_name}.json"
    if not edges_p.is_file():
        raise FileNotFoundError(f"Missing mandatory stopped-prefix stop-edge receipt: {edges_p}")
    raw_edges = json.loads(edges_p.read_text(encoding="utf-8"))
    if not isinstance(raw_edges, list) or not raw_edges:
        raise ValueError(f"Stopped-prefix stop-edge receipt must be a non-empty list: {edges_p}")
    verdicts = [Stage4EdgeVerdict.model_validate_json(json.dumps(item)) for item in raw_edges]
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
    return host_run_id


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
    contract_raw: dict[str, object],
    all_cells: list[Stage4CellSpec],
    run3_dir: pathlib.Path,
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
    subset_orders: set[int] | None = None,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str]:
    """Verify immutable stopped-prefix Run 3 seal, old v5.1 authority, terminal stop receipts, cell bindings, and cache chain."""
    b_obj = contract_raw.get("immutable_run3_bindings")
    if not isinstance(b_obj, dict):
        raise ValueError("Contract missing immutable_run3_bindings")
    exp_seal_sha = str(b_obj["sha256sums_sha256"])
    old_csha = str(b_obj["old_contract_sha256"])
    old_msha = str(b_obj["old_harness_manifest_sha256"])
    exp_run3_id = str(b_obj["expected_cache_run_id"])
    exp_stop_edge = str(b_obj["known_failed_required_stop_edge"])
    exp_orig_planned = b_obj.get("original_planned_cell_count")
    exp_completed_count = b_obj.get("completed_cell_count")
    exp_exit_code = b_obj.get("terminal_orchestrator_exit_code", 4)
    if not isinstance(exp_orig_planned, int) or not isinstance(exp_completed_count, int) or not isinstance(exp_exit_code, int):
        raise ValueError("immutable_run3_bindings missing integer original_planned_cell_count/completed_cell_count/terminal_orchestrator_exit_code")
    cell_bindings_raw = b_obj.get("cell_bindings")
    if not isinstance(cell_bindings_raw, dict):
        raise ValueError("immutable_run3_bindings missing cell_bindings map")

    sums_p = run3_dir / "SHA256SUMS.txt"
    got_seal = sha256_file_bytes(sums_p)
    if got_seal != exp_seal_sha:
        raise ValueError(f"Immutable Run 3 SHA256SUMS.txt mismatch: {got_seal} != {exp_seal_sha}")
    seal_map = parse_sha256sums_file(sums_p)
    if verify_all_seal_entries:
        for rel, exp_h in seal_map.items():
            got_h = sha256_file_bytes(run3_dir / rel)
            if got_h != exp_h:
                raise ValueError(f"Immutable Run 3 file corrupted ({rel}): {got_h} != {exp_h}")

    for rel_name, key in (
        ("host_preflight_diphtheria.json", "host_preflight_sha256"),
        ("host_cache_chain_diphtheria.json", "host_cache_chain_sha256"),
        ("host_within_edges_diphtheria.json", "host_within_edges_sha256"),
        ("launch_and_exit_receipt_diphtheria.txt", "launch_and_exit_receipt_sha256"),
    ):
        exp_h = str(b_obj[key])
        if seal_map.get(rel_name) != exp_h:
            raise ValueError(f"Run 3 seal entry mismatch for host receipt {rel_name}")
        if sha256_file_bytes(run3_dir / rel_name) != exp_h:
            raise ValueError(f"Run 3 host receipt hash mismatch on disk for {rel_name}")

    exp_run3_orders = b_obj.get("execution_orders")
    if not isinstance(exp_run3_orders, list) or not all(isinstance(x, int) for x in exp_run3_orders):
        raise ValueError("immutable_run3_bindings missing execution_orders list")
    run3_order_set = set(exp_run3_orders)
    run3_cells = [c for c in all_cells if c.execution_order in run3_order_set]
    if (
        [c.execution_order for c in run3_cells] != exp_run3_orders
        or len(run3_cells) != exp_completed_count
        or len(run3_cells) != len(cell_bindings_raw)
    ):
        raise ValueError(
            f"Run 3 cell orders mismatch completed/binding counts: "
            f"cells={len(run3_cells)}, completed={exp_completed_count}, bindings={len(cell_bindings_raw)}"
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

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract_raw, c.stack_id) for c in run3_cells}
    all_run3_records: dict[str, Stage4CellRecord] = {}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in run3_cells:
        cb = cell_bindings_raw.get(c.cell_id)
        if not isinstance(cb, dict):
            raise ValueError(f"Missing immutable Run 3 binding for {c.cell_id}")
        for rel_name, key in (
            (f"{c.cell_id}_record.json", "record_sha256"),
            (f"{c.cell_id}_trace.npz", "trace_npz_sha256"),
            (f"{c.cell_id}_t0_state.npz", "t0_state_npz_sha256"),
            (f"{c.cell_id}_preflight_receipt.json", "preflight_receipt_sha256"),
        ):
            exp_h = str(cb[key])
            if seal_map.get(rel_name) != exp_h:
                raise ValueError(f"Run 3 seal entry mismatch for {rel_name}")
            if sha256_file_bytes(run3_dir / rel_name) != exp_h:
                raise ValueError(f"Run 3 file hash mismatch on disk for {rel_name}")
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
    contract_raw: dict[str, object],
    all_cells: list[Stage4CellSpec],
    all_edges: list[Stage4EdgeSpec],
    run4_dir: pathlib.Path,
    run3_records: Mapping[str, Stage4CellRecord],
    run3_loaded: Mapping[str, StrictLoadedTrace],
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str, list[Stage4EdgeVerdict]]:
    """Verify immutable Run 4 diphtheria_phase1c archive under original v5.2.1 authority, complete seal, cache chain, and 6 recomputed drift edges."""
    b_obj = contract_raw.get("immutable_run4_phase1c_bindings")
    if not isinstance(b_obj, dict):
        raise ValueError("Contract missing immutable_run4_phase1c_bindings")
    exp_seal_sha = str(b_obj["sha256sums_sha256"])
    old_csha = str(b_obj["old_contract_sha256"])
    old_msha = str(b_obj["old_harness_manifest_sha256"])
    exp_run4_id = str(b_obj["expected_cache_run_id"])
    subdir = str(b_obj.get("subdir", "diphtheria_phase1c"))
    exp_orders = b_obj.get("execution_orders")
    exp_drift_ids_raw = b_obj.get("expected_drift_edge_ids")
    cell_bindings_raw = b_obj.get("cell_bindings")
    if (
        not isinstance(exp_orders, list) or not all(isinstance(x, int) for x in exp_orders)
        or not isinstance(exp_drift_ids_raw, list) or not all(isinstance(x, str) for x in exp_drift_ids_raw)
        or not isinstance(cell_bindings_raw, dict)
    ):
        raise ValueError("immutable_run4_phase1c_bindings missing execution_orders/expected_drift_edge_ids/cell_bindings")

    sums_p = run4_dir / "SHA256SUMS.txt"
    got_seal = sha256_file_bytes(sums_p)
    if got_seal != exp_seal_sha:
        raise ValueError(f"Immutable Run 4 SHA256SUMS.txt mismatch: {got_seal} != {exp_seal_sha}")
    seal_map = parse_sha256sums_file(sums_p)
    if verify_all_seal_entries:
        for rel, exp_h in seal_map.items():
            got_h = sha256_file_bytes(run4_dir / rel)
            if got_h != exp_h:
                raise ValueError(f"Immutable Run 4 file corrupted ({rel}): {got_h} != {exp_h}")

    seg_dir = run4_dir / subdir
    for rel_leaf, key in (
        ("host_preflight_diphtheria.json", "host_preflight_sha256"),
        ("host_cache_chain_diphtheria.json", "host_cache_chain_sha256"),
        ("host_within_edges_diphtheria.json", "host_within_edges_sha256"),
        ("host_run_summary_diphtheria.json", "host_run_summary_sha256"),
        ("launch_and_exit_receipt_diphtheria.txt", "launch_and_exit_receipt_sha256"),
    ):
        rel_full = f"{subdir}/{rel_leaf}" if subdir else rel_leaf
        exp_h = str(b_obj[key])
        if seal_map.get(rel_full) != exp_h:
            raise ValueError(f"Run 4 seal entry mismatch for host receipt {rel_full}")
        if sha256_file_bytes(run4_dir / rel_full) != exp_h:
            raise ValueError(f"Run 4 host receipt hash mismatch on disk for {rel_full}")

    exit_lines = {ln.strip() for ln in (seg_dir / "launch_and_exit_receipt_diphtheria.txt").read_text(encoding="utf-8").splitlines()}
    if f"expected_contract_sha256: {old_csha}" not in exit_lines or "orchestrator_exit_code: 0" not in exit_lines:
        raise ValueError("Run 4 diphtheria_phase1c launch_and_exit_receipt missing v5.2.1 contract binding or exit 0")

    p1c_cells = [c for c in all_cells if c.execution_order in set(exp_orders)]
    if [c.execution_order for c in p1c_cells] != exp_orders or len(p1c_cells) != len(cell_bindings_raw):
        raise ValueError(f"Run 4 diphtheria_phase1c cell orders mismatch binding count {len(p1c_cells)} != {len(cell_bindings_raw)}")

    summ_obj = json.loads((seg_dir / "host_run_summary_diphtheria.json").read_text(encoding="utf-8"))
    if (
        not isinstance(summ_obj, dict)
        or summ_obj.get("segment_id") != "diphtheria_phase1c"
        or summ_obj.get("cache_run_id") != exp_run4_id
        or summ_obj.get("all_completed") is not True
        or summ_obj.get("completed_cells") != len(p1c_cells)
        or summ_obj.get("planned_cells") != len(p1c_cells)
        or summ_obj.get("online_stop_edges_evaluated") != len(exp_drift_ids_raw)
        or summ_obj.get("online_stop_edges_passed") != len(exp_drift_ids_raw)
    ):
        raise ValueError(f"Run 4 diphtheria_phase1c host_run_summary mismatch: {summ_obj}")

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract_raw, c.stack_id) for c in p1c_cells}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in p1c_cells:
        cb = cell_bindings_raw.get(c.cell_id)
        if not isinstance(cb, dict):
            raise ValueError(f"Missing immutable Run 4 binding for {c.cell_id}")
        for leaf, key in (
            (f"{c.cell_id}_record.json", "record_sha256"),
            (f"{c.cell_id}_trace.npz", "trace_npz_sha256"),
            (f"{c.cell_id}_t0_state.npz", "t0_state_npz_sha256"),
            (f"{c.cell_id}_preflight_receipt.json", "preflight_receipt_sha256"),
        ):
            rel_full = f"{subdir}/{leaf}" if subdir else leaf
            exp_h = str(cb[key])
            if seal_map.get(rel_full) != exp_h:
                raise ValueError(f"Run 4 seal entry mismatch for {rel_full}")
            if sha256_file_bytes(run4_dir / rel_full) != exp_h:
                raise ValueError(f"Run 4 file hash mismatch on disk for {rel_full}")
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
    for eid in exp_drift_ids_raw:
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
