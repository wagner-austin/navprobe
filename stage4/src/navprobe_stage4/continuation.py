"""Bounded Stage 4 v5.2 continuation runner and evaluator binding immutable Run 3 evidence (0..65) and 32 remaining 4.1.0 cells (80..111)."""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import time
import uuid

from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    persist_cache_snapshot,
    snapshot_cache_dir_leaves,
)
from navprobe_harness.gpu_host import exclusive_gpu_lock, query_resident_compute_apps
from navprobe_harness.staging import verify_staged_harness

from navprobe_stage4.continuation_eval import evaluate_v5_2_continuation_matrix
from navprobe_stage4.continuation_run3 import (
    host_literal,
    verify_immutable_run3_archive,
)
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import (
    LoadedFrozenInputs,
    verify_and_load_frozen_input_bundle,
)
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    limits_for_host,
    validate_schedule_and_edges,
)
from navprobe_stage4.orchestrator import run_cell_with_guards
from navprobe_stage4.preflight import (
    STAGE4_STAGED_PACKAGES,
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
    verify_staged_harness(
        harness_root=harness_root,
        manifest_path=harness_manifest_path,
        expected_manifest_sha256=expected_harness_manifest_sha256,
        packages=STAGE4_STAGED_PACKAGES,
    )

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
    p_ev.add_argument("--archives-root", type=pathlib.Path, required=True)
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
