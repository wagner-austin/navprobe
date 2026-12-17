"""Bounded Stage 4 v5.2 continuation runner and evaluator binding immutable Run 3 evidence (0..65) and 32 remaining 4.1.0 cells (80..111)."""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import time
import uuid

from navprobe_stage4.cache_audit import persist_cache_snapshot, verify_host_cache_chain
from navprobe_stage4.continuation_run3 import (
    KNOWN_S4_FAILED_STOP_EDGE_ID as KNOWN_S4_FAILED_STOP_EDGE_ID,
)
from navprobe_stage4.continuation_run3 import (
    host_literal,
)
from navprobe_stage4.continuation_run3 import (
    verify_immutable_run3_archive as verify_immutable_run3_archive,
)
from navprobe_stage4.continuation_run3 import (
    verify_immutable_run4_phase1c_archive as verify_immutable_run4_phase1c_archive,
)
from navprobe_stage4.continuation_run5 import (
    verify_immutable_run5_demure_archive as verify_immutable_run5_demure_archive,
)
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    exclusive_gpu_lock,
    limits_for_host,
    query_resident_compute_apps,
    snapshot_cache_dir_leaves,
    validate_schedule_and_edges,
)
from navprobe_stage4.orchestrator import evaluate_edge_from_loaded, run_cell_with_guards
from navprobe_stage4.preflight import (
    StrictLoadedTrace,
    extract_expected_stack_pins,
    load_trace_npz_strict,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
    verify_staged_harness_manifest,
)
from navprobe_stage4.schema import (
    EMPTY_CACHE_TREE_SHA256,
    HostId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)
from navprobe_stage4.witness import (
    LoadedFrozenInputs,
    verify_and_load_frozen_input_bundle,
)


def run_host_continuation_segment(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    expected_harness_manifest_sha256: str,
    segment_id: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    prior_run3_dir: pathlib.Path | None = None,
) -> int:
    """Execute one frozen v5.2 continuation segment (diphtheria_phase1c, demure, or lavender) with online stop/drift gates."""
    got_csha = sha256_file_bytes(contract_path)
    if got_csha != expected_contract_sha256:
        raise RuntimeError(f"Authoritative v5.2 contract SHA-256 mismatch: {got_csha} != {expected_contract_sha256}")
    got_msha = verify_staged_harness_manifest(harness_root=harness_root, manifest_path=harness_manifest_path)
    if got_msha != expected_harness_manifest_sha256:
        raise RuntimeError(f"Authoritative v5.2 harness manifest SHA-256 mismatch: {got_msha} != {expected_harness_manifest_sha256}")

    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    segs = raw.get("v5_2_continuation_segments")
    if not isinstance(segs, dict) or segment_id not in segs or not isinstance(segs[segment_id], dict):
        raise ValueError(f"Unauthorized continuation segment: {segment_id!r}")
    seg = segs[segment_id]
    host = host_literal(str(seg["host"]))
    phase = str(seg["execution_phase"])
    cap_min = int(seg["host_wall_cap_minutes"])
    orders_list = [int(x) for x in seg["execution_orders"]]

    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    all_edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(all_cells, all_edges)
    cell_by_id = {c.cell_id: c for c in all_cells}

    seg_cells = [c for c in all_cells if c.execution_order in set(orders_list)]
    if [c.execution_order for c in seg_cells] != orders_list:
        raise ValueError(f"Segment {segment_id} cells do not match frozen execution_orders {orders_list}")
    if any(c.host != host or c.execution_phase != phase for c in seg_cells):
        raise ValueError(f"Segment {segment_id} contains cells outside ({host}, {phase})")

    inputs_by_sha: dict[str, LoadedFrozenInputs] = {}
    for c in all_cells:
        if c.input_bundle_sha256 not in inputs_by_sha:
            inputs_by_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                assets_root / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    completed_records: dict[str, Stage4CellRecord] = {}
    loaded_traces: dict[str, StrictLoadedTrace] = {}
    prior_run3_id: str | None = None
    if segment_id == "diphtheria_phase1c":
        if prior_run3_dir is None:
            raise ValueError("diphtheria_phase1c requires --prior-run3-dir for online drift-gate verification")
        base_orders = {c.execution_order for c in all_cells if c.execution_phase == "phase1a_diphtheria_baseline"}
        r3_recs, r3_loaded, prior_run3_id = verify_immutable_run3_archive(
            contract_raw=raw, all_cells=all_cells, run3_dir=prior_run3_dir,
            inputs_by_sha=inputs_by_sha, verify_all_seal_entries=True, subset_orders=base_orders,
        )
        completed_records.update(r3_recs)
        loaded_traces.update(r3_loaded)

    limits = limits_for_host(host)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_run_id = f"v5_2_{segment_id}_{datetime.datetime.now(tz=datetime.UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    if prior_run3_id is not None and cache_run_id == prior_run3_id:
        raise RuntimeError("Generated continuation cache_run_id collided with Run 3")

    apps = query_resident_compute_apps(limits.gpu_uuid)
    pre_tel = capture_gpu_telemetry(limits.gpu_uuid)
    preflight_obj = {
        "host": host, "segment_id": segment_id, "execution_phase": phase, "gpu_uuid": limits.gpu_uuid,
        "cache_run_id": cache_run_id, "contract_sha256": got_csha,
        "captured_utc_iso": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "resident_compute_apps": [a.model_dump() for a in apps], "telemetry": pre_tel.model_dump(),
        "planned_cell_count": len(seg_cells), "host_wall_cap_minutes": cap_min,
        "max_total_device_used_mib": limits.max_total_device_used_mib,
        "vram_poll_interval_s": 1.0, "max_retries": 0,
    }
    (out_dir / f"host_preflight_{host}.json").write_text(json.dumps(preflight_obj, indent=2) + "\n", encoding="utf-8")
    if host in ("diphtheria", "lavender") and len(apps) > 0:
        raise RuntimeError(f"Host {host} has active foreign GPU compute apps: {apps}")
    if (
        not pre_tel.telemetry_ok or pre_tel.mem_free_mib is None or pre_tel.mem_used_mib is None
        or pre_tel.mem_free_mib < limits.preflight_min_free_mib or pre_tel.mem_used_mib > limits.max_total_device_used_mib
    ):
        raise RuntimeError(f"Host {host} failed preflight VRAM/telemetry check: {pre_tel}")

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(raw, c.stack_id) for c in seg_cells}
    host_t0 = time.monotonic()
    host_wall_cap_s = float(cap_min * 60)
    host_deadline = host_t0 + host_wall_cap_s
    within_verdicts: list[Stage4EdgeVerdict] = []
    evaluated_edges: set[str] = set()
    cohort_post_exit_sha: dict[str, tuple[str, str]] = {}
    cache_chain_rows: list[dict[str, object]] = []
    seg_cell_ids = {c.cell_id for c in seg_cells}
    expected_stop_edge_ids: set[str] = set()
    for edge in all_edges:
        if not edge.triggers_stop_on_diff:
            continue
        touches_seg = edge.cell_a in seg_cell_ids or (edge.cell_b is not None and edge.cell_b in seg_cell_ids)
        if not touches_seg:
            continue
        if edge.cell_b is None:
            raise RuntimeError(f"Required segment stop edge {edge.edge_id!r} has no live cell_b endpoint")
        for ep in (edge.cell_a, edge.cell_b):
            if ep not in seg_cell_ids and ep not in completed_records:
                raise RuntimeError(
                    f"Required segment stop edge {edge.edge_id!r} lacks preloaded predecessor {ep!r} for segment {segment_id!r}"
                )
        expected_stop_edge_ids.add(edge.edge_id)

    with exclusive_gpu_lock(scratch_root / "gpu_locks", limits.gpu_uuid):
        for cell in seg_cells:
            remaining_s = host_deadline - time.monotonic()
            if remaining_s <= 0.0:
                print(f"[{segment_id}] STOP: Segment wall cap exhausted before {cell.cell_id}", flush=True)
                return 3
            cell_apps = query_resident_compute_apps(limits.gpu_uuid)
            cell_tel = capture_gpu_telemetry(limits.gpu_uuid)
            if host in ("diphtheria", "lavender") and len(cell_apps) > 0:
                print(f"[{segment_id}] STOP: Foreign compute apps appeared before {cell.cell_id}", flush=True)
                return 5
            if (
                not cell_tel.telemetry_ok or cell_tel.mem_free_mib is None or cell_tel.mem_used_mib is None
                or cell_tel.mem_free_mib < limits.preflight_min_free_mib or cell_tel.mem_used_mib > limits.max_total_device_used_mib
            ):
                print(f"[{segment_id}] STOP: Pre-cell VRAM check failed before {cell.cell_id}", flush=True)
                return 5

            venv_py = scratch_root / "venvs" / cell.stack_id / "bin" / "python"
            c_base = scratch_root / "caches" / cache_run_id / cell.host / cell.cache_cohort_id
            if cell.cache_role == "cohort_reuse":
                pre_x_n, pre_x_sha = snapshot_cache_dir_leaves(c_base / "xdg")
                pre_c_n, pre_c_sha = snapshot_cache_dir_leaves(c_base / "cuda")
                if cohort_post_exit_sha.get(cell.cache_cohort_id) != (pre_x_sha, pre_c_sha):
                    raise RuntimeError(f"Cache chain broken before {cell.cell_id}")
            else:
                pre_x_n, pre_x_sha = 0, EMPTY_CACHE_TREE_SHA256
                pre_c_n, pre_c_sha = 0, EMPTY_CACHE_TREE_SHA256

            eff_s = min(float(cell.watchdog_timeout_s), remaining_s)
            print(f"[{segment_id}] ({cell.execution_order}) Running {cell.cell_id} (cohort={cell.cache_cohort_id}/{cell.cache_role}, eff_timeout={eff_s:.1f}s) ...", flush=True)
            rc, timeout_rec, vram_rec = run_cell_with_guards(
                cell=cell, limits=limits, venv_python=venv_py,
                contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
                harness_root=harness_root, harness_manifest_path=harness_manifest_path,
                expected_harness_manifest_sha256=expected_harness_manifest_sha256,
                scratch_root=scratch_root, assets_root=assets_root, out_dir=out_dir,
                cache_run_id=cache_run_id, host_deadline_monotonic=host_deadline,
            )
            if timeout_rec is not None:
                print(f"[{segment_id}] STOP: {timeout_rec.timeout_reason} on {cell.cell_id}", flush=True)
                return 3
            if vram_rec is not None:
                print(f"[{segment_id}] STOP: VRAM guard ({vram_rec.stop_reason}) on {cell.cell_id}", flush=True)
                return 5
            rec_path = out_dir / f"{cell.cell_id}_record.json"
            if rc != 0 or not rec_path.is_file():
                print(f"[{segment_id}] STOP: Worker failed on {cell.cell_id} rc={rc}", flush=True)
                return 2

            rec = Stage4CellRecord.model_validate_json(rec_path.read_text(encoding="utf-8"))
            loaded = verify_live_cell_record_and_artifacts(
                cell=cell, pins=pins_by_stack[cell.stack_id],
                expected_contract_sha256=expected_contract_sha256,
                expected_harness_manifest_sha256=expected_harness_manifest_sha256,
                record=rec, cell_dir=out_dir, expected_inputs=inputs_by_sha[cell.input_bundle_sha256],
            )
            if rec.cache_run_id != cache_run_id or (
                rec.xdg_cache_init_entries, rec.xdg_cache_pre_sha256, rec.cuda_cache_init_entries, rec.cuda_cache_pre_sha256
            ) != (pre_x_n, pre_x_sha, pre_c_n, pre_c_sha):
                raise RuntimeError(f"Worker pre-cache disagreed with orchestrator snapshot on {cell.cell_id}")

            post_x_rec = persist_cache_snapshot(
                cache_dir=c_base / "xdg", out_dir=out_dir,
                manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_xdg_leaves.tsv",
            )
            post_c_rec = persist_cache_snapshot(
                cache_dir=c_base / "cuda", out_dir=out_dir,
                manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_cuda_leaves.tsv",
            )
            cohort_post_exit_sha[cell.cache_cohort_id] = (post_x_rec.tree_sha256, post_c_rec.tree_sha256)
            cache_chain_rows.append({
                "execution_order": cell.execution_order, "cell_id": cell.cell_id, "cache_run_id": cache_run_id,
                "cache_cohort_id": cell.cache_cohort_id, "cache_role": cell.cache_role,
                "pre_xdg_entries": pre_x_n, "pre_xdg_sha256": pre_x_sha, "pre_xdg_manifest_rel": rec.xdg_cache_pre_manifest_rel,
                "pre_cuda_entries": pre_c_n, "pre_cuda_sha256": pre_c_sha, "pre_cuda_manifest_rel": rec.cuda_cache_pre_manifest_rel,
                "post_exit_xdg_entries": post_x_rec.entries, "post_exit_xdg_sha256": post_x_rec.tree_sha256,
                "post_exit_xdg_manifest_rel": post_x_rec.manifest_rel,
                "post_exit_cuda_entries": post_c_rec.entries, "post_exit_cuda_sha256": post_c_rec.tree_sha256,
                "post_exit_cuda_manifest_rel": post_c_rec.manifest_rel,
            })
            (out_dir / f"host_cache_chain_{host}.json").write_text(json.dumps(cache_chain_rows, indent=2) + "\n", encoding="utf-8")

            completed_records[cell.cell_id] = rec
            loaded_traces[cell.cell_id] = loaded

            # Online evaluation of EVERY newly ready required stop edge (including all 6 diphtheria_phase1c drift edges!)
            for edge in all_edges:
                if edge.edge_id in evaluated_edges or edge.cell_b is None or not edge.triggers_stop_on_diff:
                    continue
                if (edge.cell_a in seg_cell_ids or edge.cell_b in seg_cell_ids) and (
                    edge.cell_a in completed_records and edge.cell_b in completed_records
                ):
                    ra, rb = completed_records[edge.cell_a], completed_records[edge.cell_b]
                    ev = evaluate_edge_from_loaded(
                        edge=edge, cell_a=cell_by_id[edge.cell_a],
                        loaded_a=loaded_traces[edge.cell_a], loaded_b=loaded_traces[edge.cell_b],
                        cell_b_label=edge.cell_b,
                        t0_sha_a=ra.t0_post_restore_eleven_field_sha256,
                        t0_sha_b=rb.t0_post_restore_eleven_field_sha256,
                    )
                    within_verdicts.append(ev)
                    evaluated_edges.add(edge.edge_id)
                    print(
                        f"[{segment_id}] GATE EDGE {ev.edge_id}: passed={ev.edge_passed} stop={ev.stop_triggered} "
                        f"diff_words={ev.trace_verdict.unequal_float32_words} diff_contacts={ev.contact_verdict.differing_world_steps}",
                        flush=True,
                    )
                    if ev.stop_triggered:
                        (out_dir / f"host_within_edges_{host}.json").write_text(
                            json.dumps([v.model_dump() for v in within_verdicts], indent=2) + "\n", encoding="utf-8"
                        )
                        print(f"[{segment_id}] STOP TRIGGERED on {ev.edge_id}!", flush=True)
                        return 4

    missing_stop_edges = sorted(expected_stop_edge_ids - evaluated_edges)
    if missing_stop_edges:
        raise RuntimeError(
            f"[{segment_id}] Required segment stop edges unevaluated at completion: {missing_stop_edges}"
        )

    summary = {
        "segment_id": segment_id, "host": host, "execution_phase": phase, "cache_run_id": cache_run_id,
        "completed_cells": len(cache_chain_rows), "planned_cells": len(seg_cells),
        "elapsed_wall_s": time.monotonic() - host_t0, "host_wall_cap_s": host_wall_cap_s,
        "online_stop_edges_evaluated": len(within_verdicts),
        "online_stop_edges_passed": sum(1 for v in within_verdicts if v.edge_passed),
        "expected_online_stop_edge_ids": sorted(expected_stop_edge_ids),
        "evaluated_online_stop_edge_ids": sorted(evaluated_edges),
        "all_completed": len(cache_chain_rows) == len(seg_cells),
    }
    (out_dir / f"host_within_edges_{host}.json").write_text(
        json.dumps([v.model_dump() for v in within_verdicts], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"host_run_summary_{host}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{segment_id}] SEGMENT COMPLETE: {summary}", flush=True)
    return 0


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
            rb, lb, b_label = records[e.cell_b], loaded_live[e.cell_b], e.cell_b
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4 v5.2 bounded continuation runner & evaluator.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--contract", type=pathlib.Path, required=True)
    p_run.add_argument("--expected-contract-sha256", type=str, required=True)
    p_run.add_argument("--harness-root", type=pathlib.Path, required=True)
    p_run.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    p_run.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    p_run.add_argument("--segment-id", type=str, choices=("diphtheria_phase1c", "demure", "lavender"), required=True)
    p_run.add_argument("--scratch-root", type=pathlib.Path, required=True)
    p_run.add_argument("--assets-root", type=pathlib.Path, required=True)
    p_run.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--prior-run3-dir", type=pathlib.Path, default=None)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--contract", type=pathlib.Path, required=True)
    p_ev.add_argument("--expected-contract-sha256", type=str, required=True)
    p_ev.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    p_ev.add_argument("--run3-dir", type=pathlib.Path, required=True)
    p_ev.add_argument("--run4-dir", type=pathlib.Path, default=None)
    p_ev.add_argument("--run5-dir", type=pathlib.Path, default=None)
    p_ev.add_argument("--continuation-dir", type=pathlib.Path, required=True)
    p_ev.add_argument("--archives-root", type=pathlib.Path, default=pathlib.Path("/home/corvis/archives"))
    p_ev.add_argument("--assets-root", type=pathlib.Path, required=True)
    p_ev.add_argument("--out", type=pathlib.Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "run":
        return run_host_continuation_segment(
            contract_path=args.contract, expected_contract_sha256=args.expected_contract_sha256,
            harness_root=args.harness_root, harness_manifest_path=args.harness_manifest,
            expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
            segment_id=args.segment_id, scratch_root=args.scratch_root, assets_root=args.assets_root,
            out_dir=args.out_dir, prior_run3_dir=args.prior_run3_dir,
        )
    payload, rc = evaluate_v5_2_continuation_matrix(
        contract_path=args.contract, expected_contract_sha256=args.expected_contract_sha256,
        expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
        run3_dir=args.run3_dir, run4_dir=args.run4_dir, run5_dir=args.run5_dir, continuation_dir=args.continuation_dir,
        archives_root=args.archives_root, assets_root=args.assets_root, out_path=args.out,
    )
    print(json.dumps({
        "global_all_119_edges_passed": payload["global_all_119_edges_passed"],
        "continuation_32cells_and_37edges_valid": payload["continuation_32cells_and_37edges_valid"],
        "known_prior_scientific_failure_edges": payload["known_prior_scientific_failure_edges"],
        "unexpected_required_failures": payload["unexpected_required_failures"],
        "stratum_summary": payload["stratum_summary"],
    }, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
