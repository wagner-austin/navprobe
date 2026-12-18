"""Host-level sequential Stage 4 orchestrator: one host's planned cells in order under a shared wall-clock deadline.

Each cell runs through cell_launch.run_cell_with_guards; this module verifies the staged harness, writes the
host preflight and cache chain, and stops the host at the first failed online stop edge.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import time
import uuid

from navprobe_harness.cache_store import (
    persist_cache_snapshot,
    refuse_forbidden_cuda_jit_env,
    snapshot_cache_dir_leaves,
)
from navprobe_harness.gpu_host import exclusive_gpu_lock, query_resident_compute_apps
from navprobe_harness.staging import verify_staged_harness

from navprobe_stage4.cell_launch import run_cell_with_guards
from navprobe_stage4.codegen_schema import Stage4CodegenEvidence
from navprobe_stage4.contract import load_stage4_contract
from navprobe_stage4.edge_eval import evaluate_edge_from_loaded
from navprobe_stage4.frozen_inputs import verify_and_load_frozen_input_bundle
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    limits_for_host,
    validate_codegen_schedule_and_edges,
    validate_schedule_and_edges,
)
from navprobe_stage4.preflight import (
    STAGE4_STAGED_PACKAGES,
    extract_expected_stack_pins,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.receipts import (
    Stage4CacheChainRow,
    Stage4HostPreflight,
    Stage4HostRunSummary,
    write_cache_chain,
    write_receipt,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    HostId,
    Stage4CellRecord,
    Stage4EdgeVerdict,
)
from navprobe_stage4.worker_codegen import (
    resolve_cell_codegen_arm,
    verify_codegen_compile_recipe_invariance,
)


def _persist_failure_cache_snapshots(c_base: pathlib.Path, out_dir: pathlib.Path, cell_id: str) -> None:
    """Archive XDG and CUDA cache snapshots on worker failure/timeout/VRAM stop so failure evidence is retained."""
    for label, sub in (("xdg", c_base / "xdg"), ("cuda", c_base / "cuda")):
        if sub.is_dir():
            persist_cache_snapshot(
                cache_dir=sub,
                out_dir=out_dir,
                manifest_rel=f"cache_manifests/{cell_id}_failure_{label}_leaves.tsv",
            )


def run_host_matrix(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    expected_harness_manifest_sha256: str,
    host: HostId,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> int:
    """Execute all planned Stage 4 cells for host in strict execution_order with authoritative hash bindings and fail-closed gates."""
    contract = load_stage4_contract(contract_path, expected_sha256=expected_contract_sha256)
    contract_sha = expected_contract_sha256
    verify_staged_harness(
        harness_root=harness_root,
        manifest_path=harness_manifest_path,
        expected_manifest_sha256=expected_harness_manifest_sha256,
        packages=STAGE4_STAGED_PACKAGES,
    )

    all_cells = list(contract.planned_cells)
    all_edges = list(contract.planned_edges)
    codegen_spec = contract.cuda_output_path_experiment
    if codegen_spec is not None:
        validate_codegen_schedule_and_edges(all_cells, all_edges, codegen_spec)
        refuse_forbidden_cuda_jit_env(os.environ)
    else:
        validate_schedule_and_edges(all_cells, all_edges)

    host_cells = [c for c in all_cells if c.host == host]
    if not host_cells:
        raise ValueError(f"No cells planned for host {host}")
    cell_by_id = {c.cell_id: c for c in host_cells}
    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract, c.stack_id) for c in host_cells}
    limits = limits_for_host(host)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-verify frozen input bundles for all host cells
    inputs_by_bundle_sha = {}
    for c in host_cells:
        if c.input_bundle_sha256 not in inputs_by_bundle_sha:
            inputs_by_bundle_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                assets_root / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    # Live resident compute-app + VRAM preflight gate (fail-closed!)
    cache_run_id = f"v5_{host}_{datetime.datetime.now(tz=datetime.UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    apps = query_resident_compute_apps(limits.gpu_uuid)
    pre_tel = capture_gpu_telemetry(limits.gpu_uuid)
    preflight = Stage4HostPreflight(
        host=host,
        gpu_uuid=limits.gpu_uuid,
        cache_run_id=cache_run_id,
        contract_sha256=contract_sha,
        captured_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        resident_compute_apps=tuple(apps),
        telemetry=pre_tel,
        planned_cell_count=len(host_cells),
        host_wall_cap_minutes=limits.host_wall_cap_minutes,
        max_total_device_used_mib=limits.max_total_device_used_mib,
        vram_poll_interval_s=1.0,
        vram_monitor_scope_note="Nominal 1.0s sleep + synchronous nvidia-smi query (up to 5.0s) + up to 0.2s floor + 5.0s teardown grace; not strict 1 Hz or instantaneous VRAM guarantee.",
        cache_policy="run+host+cohort isolated caches wiped empty once per cohort (separate fresh cohort for S0_BASE phase1c r2_drift); fresh Python/CUDA process per cell.",
        max_retries=0,
    )
    write_receipt(out_dir / f"host_preflight_{host}.json", preflight)
    if host in ("diphtheria", "lavender") and len(apps) > 0:
        raise RuntimeError(f"Host {host} has active foreign GPU compute apps; refusing launch: {apps}")
    if (
        not pre_tel.telemetry_ok
        or pre_tel.mem_free_mib is None
        or pre_tel.mem_used_mib is None
        or pre_tel.mem_free_mib < limits.preflight_min_free_mib
        or pre_tel.mem_used_mib > limits.max_total_device_used_mib
    ):
        raise RuntimeError(f"Host {host} failed preflight VRAM/telemetry check: {pre_tel}")

    host_t0 = time.monotonic()
    host_wall_cap_s = float(limits.host_wall_cap_minutes * 60)
    if codegen_spec is not None:
        host_wall_cap_s = min(host_wall_cap_s, float(codegen_spec.max_aggregate_wall_s))
    host_deadline = host_t0 + host_wall_cap_s
    completed_records: dict[str, Stage4CellRecord] = {}
    loaded_traces: dict[str, StrictLoadedTrace] = {}
    codegen_evidences: dict[str, Stage4CodegenEvidence] = {}
    within_verdicts: list[Stage4EdgeVerdict] = []
    evaluated_edges: set[str] = set()
    cohort_post_exit_sha: dict[str, tuple[str, str]] = {}
    cache_chain_rows: list[Stage4CacheChainRow] = []

    with exclusive_gpu_lock(scratch_root / "gpu_locks", limits.gpu_uuid):
        for cell in host_cells:
            remaining_s = host_deadline - time.monotonic()
            if remaining_s <= 0.0:
                print(f"[{host}] STOP: Shared host wall-clock cap exhausted before {cell.cell_id}", flush=True)
                return 3

            # Per-cell fresh resident compute-app & VRAM check (never kills foreign services; halts cleanly)
            cell_apps = query_resident_compute_apps(limits.gpu_uuid)
            cell_tel = capture_gpu_telemetry(limits.gpu_uuid)
            if host in ("diphtheria", "lavender") and len(cell_apps) > 0:
                print(f"[{host}] STOP: Foreign compute apps appeared before {cell.cell_id}: {cell_apps}", flush=True)
                return 5
            if (
                not cell_tel.telemetry_ok
                or cell_tel.mem_free_mib is None
                or cell_tel.mem_used_mib is None
                or cell_tel.mem_free_mib < limits.preflight_min_free_mib
                or cell_tel.mem_used_mib > limits.max_total_device_used_mib
            ):
                print(f"[{host}] STOP: Pre-cell VRAM freshness check failed before {cell.cell_id}: {cell_tel}", flush=True)
                return 5

            venv_py = scratch_root / "venvs" / cell.stack_id / "bin" / "python"
            if not venv_py.is_file():
                raise FileNotFoundError(f"Missing isolated venv python: {venv_py}")

            c_base = scratch_root / "caches" / cache_run_id / cell.host / cell.cache_cohort_id
            if cell.cache_role == "cohort_reuse":
                pre_x_n, pre_x_sha = snapshot_cache_dir_leaves(c_base / "xdg")
                pre_c_n, pre_c_sha = snapshot_cache_dir_leaves(c_base / "cuda")
                if cohort_post_exit_sha.get(cell.cache_cohort_id) != (pre_x_sha, pre_c_sha):
                    raise RuntimeError(
                        f"Cache chain broken before {cell.cell_id}: expected {cohort_post_exit_sha.get(cell.cache_cohort_id)}, got {(pre_x_sha, pre_c_sha)}"
                    )
            else:
                pre_x_n, pre_x_sha = 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                pre_c_n, pre_c_sha = 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

            eff_s = min(float(cell.watchdog_timeout_s), remaining_s)
            print(f"[{host}] ({cell.execution_order}) Running {cell.cell_id} (cohort={cell.cache_cohort_id}/{cell.cache_role}, eff_timeout={eff_s:.1f}s) ...", flush=True)
            cell_warp_debug = (
                resolve_cell_codegen_arm(cell, codegen_spec).warp_debug if codegen_spec is not None else False
            )
            rc, timeout_rec, vram_rec = run_cell_with_guards(
                cell=cell,
                limits=limits,
                venv_python=venv_py,
                contract_path=contract_path,
                expected_contract_sha256=expected_contract_sha256,
                harness_root=harness_root,
                harness_manifest_path=harness_manifest_path,
                expected_harness_manifest_sha256=expected_harness_manifest_sha256,
                scratch_root=scratch_root,
                assets_root=assets_root,
                out_dir=out_dir,
                cache_run_id=cache_run_id,
                host_deadline_monotonic=host_deadline,
                refuse_cuda_jit_env=(codegen_spec is not None),
                warp_debug=cell_warp_debug,
            )
            if timeout_rec is not None:
                if codegen_spec is not None:
                    _persist_failure_cache_snapshots(c_base, out_dir, cell.cell_id)
                print(f"[{host}] STOP: {timeout_rec.timeout_reason} on {cell.cell_id} (max_retries=0)", flush=True)
                return 3
            if vram_rec is not None:
                if codegen_spec is not None:
                    _persist_failure_cache_snapshots(c_base, out_dir, cell.cell_id)
                print(
                    f"[{host}] STOP: In-flight VRAM guard ({vram_rec.stop_reason}) on {cell.cell_id}: "
                    f"used={vram_rec.observed_mem_used_mib} limit={vram_rec.max_total_device_used_mib:.1f} MiB err={vram_rec.telemetry_error}",
                    flush=True,
                )
                return 5

            rec_path = out_dir / f"{cell.cell_id}_record.json"
            if rc != 0 or not rec_path.is_file():
                if codegen_spec is not None:
                    _persist_failure_cache_snapshots(c_base, out_dir, cell.cell_id)
                print(f"[{host}] STOP: Worker failed on {cell.cell_id} rc={rc}", flush=True)
                return 2

            rec = Stage4CellRecord.model_validate_json(rec_path.read_text(encoding="utf-8"))
            loaded = verify_live_cell_record_and_artifacts(
                cell=cell,
                pins=pins_by_stack[cell.stack_id],
                expected_contract_sha256=expected_contract_sha256,
                expected_harness_manifest_sha256=expected_harness_manifest_sha256,
                record=rec,
                cell_dir=out_dir,
                expected_inputs=inputs_by_bundle_sha[cell.input_bundle_sha256],
                codegen_spec=codegen_spec,
            )
            completed_records[cell.cell_id] = rec
            loaded_traces[cell.cell_id] = loaded
            if codegen_spec is not None and rec.codegen_evidence_rel is not None:
                curr_ev = Stage4CodegenEvidence.model_validate_json(
                    (out_dir / rec.codegen_evidence_rel).read_text(encoding="utf-8")
                )
                for prev_id, prev_ev in codegen_evidences.items():
                    verify_codegen_compile_recipe_invariance(
                        prev_ev,
                        curr_ev,
                        same_arm=(codegen_spec.cell_arms[prev_id] == codegen_spec.cell_arms[cell.cell_id]),
                    )
                codegen_evidences[cell.cell_id] = curr_ev
            if rec.cache_run_id != cache_run_id or (
                rec.xdg_cache_init_entries, rec.xdg_cache_pre_sha256, rec.cuda_cache_init_entries, rec.cuda_cache_pre_sha256
            ) != (pre_x_n, pre_x_sha, pre_c_n, pre_c_sha):
                raise RuntimeError(f"Worker pre-cache state disagreed with orchestrator snapshot on {cell.cell_id}")
            post_x_rec = persist_cache_snapshot(
                cache_dir=c_base / "xdg", out_dir=out_dir,
                manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_xdg_leaves.tsv",
            )
            post_c_rec = persist_cache_snapshot(
                cache_dir=c_base / "cuda", out_dir=out_dir,
                manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_cuda_leaves.tsv",
            )
            cohort_post_exit_sha[cell.cache_cohort_id] = (post_x_rec.tree_sha256, post_c_rec.tree_sha256)
            cache_chain_rows.append(Stage4CacheChainRow(
                execution_order=cell.execution_order, cell_id=cell.cell_id, cache_run_id=cache_run_id,
                cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
                pre_xdg_entries=pre_x_n, pre_xdg_sha256=pre_x_sha, pre_xdg_manifest_rel=rec.xdg_cache_pre_manifest_rel,
                pre_cuda_entries=pre_c_n, pre_cuda_sha256=pre_c_sha, pre_cuda_manifest_rel=rec.cuda_cache_pre_manifest_rel,
                post_exit_xdg_entries=post_x_rec.entries, post_exit_xdg_sha256=post_x_rec.tree_sha256,
                post_exit_xdg_manifest_rel=post_x_rec.manifest_rel,
                post_exit_cuda_entries=post_c_rec.entries, post_exit_cuda_sha256=post_c_rec.tree_sha256,
                post_exit_cuda_manifest_rel=post_c_rec.manifest_rel,
            ))
            write_cache_chain(out_dir / f"host_cache_chain_{host}.json", cache_chain_rows)

            # Immediately evaluate any ready triggers_stop_on_diff edge BEFORE advancing to next cell/stack!
            for edge in all_edges:
                if edge.edge_id in evaluated_edges or edge.cell_b is None:
                    continue
                if edge.cell_a in completed_records and edge.cell_b in completed_records and edge.triggers_stop_on_diff:
                    ra = completed_records[edge.cell_a]
                    rb = completed_records[edge.cell_b]
                    if codegen_spec is not None and ra.process_uuid == rb.process_uuid:
                        raise ValueError(
                            f"Gate edge {edge.edge_id}: repeat cells {edge.cell_a!r} and {edge.cell_b!r} share process_uuid {ra.process_uuid!r}"
                        )
                    ev = evaluate_edge_from_loaded(
                        edge=edge,
                        cell_a=cell_by_id[edge.cell_a],
                        loaded_a=loaded_traces[edge.cell_a],
                        loaded_b=loaded_traces[edge.cell_b],
                        cell_b_label=edge.cell_b,
                        t0_sha_a=ra.t0_post_restore_eleven_field_sha256,
                        t0_sha_b=rb.t0_post_restore_eleven_field_sha256,
                        strict_scientific_arrays=(codegen_spec is not None),
                    )
                    within_verdicts.append(ev)
                    evaluated_edges.add(edge.edge_id)
                    print(
                        f"[{host}] GATE EDGE {ev.edge_id}: passed={ev.edge_passed} stop={ev.stop_triggered} "
                        f"diff_words={ev.trace_verdict.unequal_float32_words} diff_contacts={ev.contact_verdict.differing_world_steps}",
                        flush=True,
                    )
                    if ev.stop_triggered:
                        (out_dir / f"host_within_edges_{host}.json").write_text(
                            json.dumps([v.model_dump() for v in within_verdicts], indent=2) + "\n", encoding="utf-8"
                        )
                        print(f"[{host}] STOP TRIGGERED on {ev.edge_id}!", flush=True)
                        return 4

    summary = Stage4HostRunSummary(
        host=host,
        completed_cells=len(completed_records),
        planned_cells=len(host_cells),
        elapsed_wall_s=time.monotonic() - host_t0,
        host_wall_cap_s=host_wall_cap_s,
        within_stop_edges_evaluated=len(within_verdicts),
        within_stop_edges_passed=sum(1 for v in within_verdicts if v.edge_passed),
        all_completed=len(completed_records) == len(host_cells),
    )
    (out_dir / f"host_within_edges_{host}.json").write_text(
        json.dumps([v.model_dump() for v in within_verdicts], indent=2) + "\n", encoding="utf-8"
    )
    write_receipt(out_dir / f"host_run_summary_{host}.json", summary)
    print(f"[{host}] HOST MATRIX COMPLETE: {summary}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4 host benchmark matrix in strict execution order.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--harness-root", type=pathlib.Path, required=True)
    ap.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    ap.add_argument("--host", type=str, choices=("diphtheria", "demure", "lavender"), required=True)
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    host_lit: HostId = args.host
    return run_host_matrix(
        contract_path=args.contract,
        expected_contract_sha256=args.expected_contract_sha256,
        harness_root=args.harness_root,
        harness_manifest_path=args.harness_manifest,
        expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
        host=host_lit,
        scratch_root=args.scratch_root,
        assets_root=args.assets_root,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
