"""Evaluate the full v5.2 continuation matrix from the sealed Run 3 to Run 6 archives into the final verdicts."""

from __future__ import annotations

import json
import pathlib

from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.continuation_run3 import (
    KNOWN_S4_FAILED_STOP_EDGE_ID,
    host_literal,
    verify_immutable_run3_archive,
    verify_immutable_run4_phase1c_archive,
)
from navprobe_stage4.continuation_run5 import verify_immutable_run5_demure_archive
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import (
    LoadedFrozenInputs,
    verify_and_load_frozen_input_bundle,
)
from navprobe_stage4.guards import (
    validate_schedule_and_edges,
)
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.rollout_io import load_trace_npz_strict
from navprobe_stage4.schema import (
    HostId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)


def evaluate_v5_2_continuation_matrix(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    expected_harness_manifest_sha256: str,
    run3_dir: pathlib.Path,
    continuation_dir: pathlib.Path,
    archives_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_path: pathlib.Path,
    run4_dir: pathlib.Path | None = None,
    run5_dir: pathlib.Path | None = None,
    verify_all_run3_seal_entries: bool = True,
) -> tuple[dict[str, object], int]:
    """Evaluate 98 executed cells (66 immutable Run 3 + 32 v5.2 continuation) and 119 edges without swallowing S4 failure."""
    got_csha = sha256_file_bytes(contract_path)
    if got_csha != expected_contract_sha256:
        raise ValueError(f"Authoritative v5.2 contract SHA-256 mismatch: {got_csha} != {expected_contract_sha256}")

    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    all_edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(all_cells, all_edges)
    cell_by_id = {c.cell_id: c for c in all_cells}

    inputs_by_sha: dict[str, LoadedFrozenInputs] = {}
    for c in all_cells:
        if c.input_bundle_sha256 not in inputs_by_sha:
            inputs_by_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                assets_root / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    # 1. Verify immutable Run 3 (cells 0..65) under OLD v5.1 authority + full seal!
    records, loaded_live, run3_rid = verify_immutable_run3_archive(
        contract_raw=raw, all_cells=all_cells, run3_dir=run3_dir,
        inputs_by_sha=inputs_by_sha, verify_all_seal_entries=verify_all_run3_seal_entries,
    )

    # 2. Enforce halted S4_MJW401 cells remain strictly unexecuted and partition 0..N-1 completely with zero gaps/overlaps!
    halted_orders_raw = raw.get("halted_s4_execution_orders")
    segs_raw = raw.get("v5_2_continuation_segments")
    b_obj = raw.get("immutable_run3_bindings")
    if (
        not isinstance(halted_orders_raw, list) or not all(isinstance(x, int) for x in halted_orders_raw)
        or not isinstance(segs_raw, dict) or not isinstance(b_obj, dict)
    ):
        raise ValueError("Contract missing halted_s4_execution_orders / v5_2_continuation_segments / immutable_run3_bindings")
    run3_orders = [int(x) for x in b_obj["execution_orders"]]
    halted_orders = [int(x) for x in halted_orders_raw]
    halted_cells = [c for c in all_cells if c.execution_order in set(halted_orders)]
    halted_ids = {c.cell_id for c in halted_cells}

    has_run4_binding = isinstance(raw.get("immutable_run4_phase1c_bindings"), dict)
    has_run5_binding = isinstance(raw.get("immutable_run5_demure_bindings"), dict)
    segment_run_ids: dict[str, str] = {"run3_diphtheria": run3_rid}
    cont_ids: set[str] = set()
    imported_orders: list[int] = []
    rogue_check_dirs: list[pathlib.Path] = [run3_dir]
    if has_run4_binding:
        if run4_dir is None:
            raise ValueError("Contract binds immutable_run4_phase1c_bindings; --run4-dir is required")
        r4_recs, r4_loaded, run4_rid, _dvs = verify_immutable_run4_phase1c_archive(
            contract_raw=raw, all_cells=all_cells, all_edges=all_edges, run4_dir=run4_dir,
            run3_records=records, run3_loaded=loaded_live, inputs_by_sha=inputs_by_sha,
            verify_all_seal_entries=verify_all_run3_seal_entries,
        )
        r4_b = raw["immutable_run4_phase1c_bindings"]
        assert isinstance(r4_b, dict)
        imported_orders.extend(int(x) for x in r4_b["execution_orders"])
        rogue_check_dirs.append(run4_dir / str(r4_b.get("subdir", "diphtheria_phase1c")))
        records.update(r4_recs)
        loaded_live.update(r4_loaded)
        cont_ids.update(r4_recs.keys())
        segment_run_ids["run4_diphtheria_phase1c"] = run4_rid
    if has_run5_binding:
        if run5_dir is None:
            raise ValueError("Contract binds immutable_run5_demure_bindings; --run5-dir is required")
        r5_recs, r5_loaded, run5_rid, _rvs = verify_immutable_run5_demure_archive(
            contract_raw=raw, all_cells=all_cells, all_edges=all_edges, run5_dir=run5_dir,
            inputs_by_sha=inputs_by_sha, verify_all_seal_entries=verify_all_run3_seal_entries,
        )
        r5_b = raw["immutable_run5_demure_bindings"]
        assert isinstance(r5_b, dict)
        imported_orders.extend(int(x) for x in r5_b["execution_orders"])
        rogue_check_dirs.append(run5_dir / str(r5_b.get("subdir", "demure")))
        records.update(r5_recs)
        loaded_live.update(r5_loaded)
        cont_ids.update(r5_recs.keys())
        segment_run_ids["run5_demure"] = run5_rid
    required_live_segs: tuple[str, ...] = (
        ("lavender",) if has_run5_binding else (("demure", "lavender") if has_run4_binding else ("diphtheria_phase1c", "demure", "lavender"))
    )

    seg_dirs: dict[str, tuple[HostId, pathlib.Path, list[Stage4CellSpec]]] = {}
    all_cont_orders: list[int] = list(imported_orders)
    for seg_id in required_live_segs:
        if seg_id not in segs_raw or not isinstance(segs_raw[seg_id], dict):
            raise ValueError(f"Contract missing required continuation segment {seg_id!r}")
        s_def = segs_raw[seg_id]
        s_host = host_literal(str(s_def["host"]))
        s_orders = [int(x) for x in s_def["execution_orders"]]
        s_cells = [c for c in all_cells if c.execution_order in set(s_orders)]
        if [c.execution_order for c in s_cells] != s_orders:
            raise ValueError(f"Segment {seg_id} cell orders mismatch contract")
        seg_dirs[seg_id] = (s_host, continuation_dir / seg_id, s_cells)
        rogue_check_dirs.append(continuation_dir / seg_id)
        all_cont_orders.extend(s_orders)

    combined = run3_orders + halted_orders + all_cont_orders
    if len(combined) != len(set(combined)) or sorted(combined) != [c.execution_order for c in all_cells]:
        raise ValueError("Run 3 + halted S4 + continuation segments do not form an exact disjoint partition of planned_cells")

    for hc in halted_cells:
        for check_d in rogue_check_dirs:
            if (check_d / f"{hc.cell_id}_record.json").is_file():
                raise ValueError(f"Rogue record found for halted S4 cell {hc.cell_id} in {check_d}")

    # 3. Verify remaining live continuation cells under NEW contract pins + mandatory host_preflight & host_cache_chain per segment!
    pins_by_stack = {c.stack_id: extract_expected_stack_pins(raw, c.stack_id) for c in all_cells}
    for seg_id, (host_name, seg_dir, seg_cells) in seg_dirs.items():
        seg_records: dict[str, Stage4CellRecord] = {}
        for c in seg_cells:
            rp = seg_dir / f"{c.cell_id}_record.json"
            if not rp.is_file():
                raise FileNotFoundError(f"Missing continuation record for {c.cell_id}: {rp}")
            rec = Stage4CellRecord.model_validate_json(rp.read_text(encoding="utf-8"))
            loaded = verify_live_cell_record_and_artifacts(
                cell=c, pins=pins_by_stack[c.stack_id],
                expected_contract_sha256=expected_contract_sha256,
                expected_harness_manifest_sha256=expected_harness_manifest_sha256,
                record=rec, cell_dir=seg_dir, expected_inputs=inputs_by_sha[c.input_bundle_sha256],
            )
            seg_records[c.cell_id] = rec
            records[c.cell_id] = rec
            loaded_live[c.cell_id] = loaded
            cont_ids.add(c.cell_id)
        seg_rid = verify_host_cache_chain(
            host_name=host_name, host_cells=seg_cells, records=seg_records,
            host_dir=seg_dir, expected_contract_sha256=expected_contract_sha256,
        )
        segment_run_ids[seg_id] = seg_rid

    if len(set(segment_run_ids.values())) != 4:
        raise ValueError(f"Segment cache_run_ids must all be mutually distinct (4 segments): {segment_run_ids}")

    # 4. Evaluate all 104 evaluable edges and record 15 halted edges explicitly — NEVER swallow S4 failure!
    evaluated_verdicts: list[Stage4EdgeVerdict] = []
    unexecuted_edges: list[dict[str, object]] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    known_prior_failures: list[str] = []
    unexpected_failures: list[str] = []
    cont_failed = False
    run3_410_failed = False

    for e in all_edges:
        sc = stratum_counts.setdefault(
            e.stratum, {"total": 0, "evaluated": 0, "unexecuted_halted": 0, "exact_match": 0, "differed": 0, "passed": 0, "stop_triggered": 0}
        )
        sc["total"] += 1
        if e.cell_a in halted_ids or (e.cell_b is not None and e.cell_b in halted_ids):
            sc["unexecuted_halted"] += 1
            unexecuted_edges.append({
                "edge_id": e.edge_id, "stratum": e.stratum, "cell_a": e.cell_a, "cell_b": e.cell_b,
                "disposition": "unexecuted_halted_by_s4_stop_edge",
            })
            continue

        ca, ra, la = cell_by_id[e.cell_a], records[e.cell_a], loaded_live[e.cell_a]
        if e.cell_b is not None:
            lb, b_label = loaded_live[e.cell_b], e.cell_b
            t0_b: str | None = records[e.cell_b].t0_post_restore_eleven_field_sha256
        else:
            assert e.cell_b_archived_trace_rel_from_archives and e.cell_b_archived_trace_sha256
            assert e.cell_b_archived_record_rel_from_archives and e.cell_b_archived_record_sha256
            tb = archives_root / e.cell_b_archived_trace_rel_from_archives
            rb_p = archives_root / e.cell_b_archived_record_rel_from_archives
            if sha256_file_bytes(tb) != e.cell_b_archived_trace_sha256:
                raise ValueError(f"Archived trace SHA-256 mismatch for {e.edge_id}")
            if sha256_file_bytes(rb_p) != e.cell_b_archived_record_sha256:
                raise ValueError(f"Archived record SHA-256 mismatch for {e.edge_id}")
            lb = load_trace_npz_strict(tb, scene=ca.scene, expected_steps=ca.steps, expected_nworld=ca.nworld, require_stage4_nefc_nacon=False)
            b_label = e.cell_b_archived_producer or "archived_a30_60524975"
            t0_b = str(json.loads(rb_p.read_text(encoding="utf-8")).get("t0_post_restore_sha256", "")) or None

        ev = evaluate_edge_from_loaded(
            edge=e, cell_a=ca, loaded_a=la, loaded_b=lb, cell_b_label=b_label,
            t0_sha_a=ra.t0_post_restore_eleven_field_sha256, t0_sha_b=t0_b,
        )
        evaluated_verdicts.append(ev)
        sc["evaluated"] += 1
        if ev.trace_verdict.exact_match and ev.contact_verdict.matched:
            sc["exact_match"] += 1
        else:
            sc["differed"] += 1
        if ev.edge_passed:
            sc["passed"] += 1
        if ev.stop_triggered:
            sc["stop_triggered"] += 1

        is_cont_edge = e.cell_a in cont_ids or (e.cell_b is not None and e.cell_b in cont_ids)
        if not ev.edge_passed or ev.stop_triggered:
            if e.edge_id == KNOWN_S4_FAILED_STOP_EDGE_ID:
                known_prior_failures.append(e.edge_id)
            else:
                unexpected_failures.append(e.edge_id)
                if is_cont_edge:
                    cont_failed = True
                else:
                    run3_410_failed = True

    cont_valid = not cont_failed
    run3_410_valid = not run3_410_failed
    expected_known_ok = known_prior_failures == [KNOWN_S4_FAILED_STOP_EDGE_ID]
    global_all_119_passed = (len(unexecuted_edges) == 0) and (len(known_prior_failures) == 0) and (len(unexpected_failures) == 0)
    operational_exit = 0 if (cont_valid and run3_410_valid and expected_known_ok and not unexpected_failures) else 2

    payload: dict[str, object] = {
        "schema_version": "stage4_v5_2_continuation_verdicts_v1",
        "expected_contract_sha256": expected_contract_sha256,
        "expected_harness_manifest_sha256": expected_harness_manifest_sha256,
        "segment_cache_run_ids": segment_run_ids,
        "executed_cells_count": len(records),
        "unexecuted_halted_cells_count": len(halted_cells),
        "evaluated_edge_count": len(evaluated_verdicts),
        "unexecuted_halted_edges_count": len(unexecuted_edges),
        "archive_and_provenance_valid": True,
        "run3_410_64cells_and_65edges_valid": run3_410_valid,
        "continuation_32cells_and_37edges_valid": cont_valid,
        "known_prior_scientific_failure_edges": known_prior_failures,
        "unexpected_required_failures": unexpected_failures,
        "global_all_119_edges_passed": global_all_119_passed,
        "stratum_summary": stratum_counts,
        "unexecuted_halted_edges": unexecuted_edges,
        "verdicts": [v.model_dump() for v in evaluated_verdicts],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload, operational_exit
