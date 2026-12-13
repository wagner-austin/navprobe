"""Host-level sequential Stage 4 orchestrator with strict DAG order, watchdogs, GPU lock, and edge evaluator."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import shutil
import signal
import subprocess
import time

import numpy as np

from navprobe_stage4.compare import (
    Float32Array,
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
)
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    exclusive_gpu_lock,
    limits_for_host,
    query_resident_compute_apps,
    validate_schedule_and_edges,
)
from navprobe_stage4.schema import (
    TRACKED_SEVEN_FIELDS,
    HostId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
    Stage4TimeoutReceipt,
)


def _load_trace_for_edge(trace_path: pathlib.Path) -> tuple[
    dict[str, Float32Array],
    tuple[int, ...],
    Int32Array,
    Int32Array,
    Int32Array,
    int,
]:
    with np.load(str(trace_path), allow_pickle=False) as z:
        fields: dict[str, Float32Array] = {
            f: np.ascontiguousarray(z[f], dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS
        }
        lids = tuple(int(x) for x in np.asarray(z["logical_env_ids"], dtype=np.int32).tolist())
        offs: Int32Array = np.ascontiguousarray(z["contact_offsets"], dtype=np.dtype("<i4"))
        wflat: Int32Array = np.ascontiguousarray(z["contact_worldid_flat"], dtype=np.dtype("<i4"))
        gflat: Int32Array = np.ascontiguousarray(z["contact_geom_flat"], dtype=np.dtype("<i4"))
        steps = int(offs.shape[0]) - 1
    return fields, lids, offs, wflat, gflat, steps


def evaluate_edge_from_disk(
    *,
    edge: Stage4EdgeSpec,
    cell_a: Stage4CellSpec,
    trace_a_path: pathlib.Path,
    trace_b_path: pathlib.Path,
    cell_b_label: str,
    t0_sha_a: str | None = None,
    t0_sha_b: str | None = None,
) -> Stage4EdgeVerdict:
    """Evaluate one comparison edge strictly from raw on-disk trace NPZs."""
    fa, lids_a, off_a, wf_a, gf_a, steps_a = _load_trace_for_edge(trace_a_path)
    fb, lids_b, off_b, wf_b, gf_b, steps_b = _load_trace_for_edge(trace_b_path)
    if steps_a != steps_b:
        raise ValueError(f"Edge {edge.edge_id}: step count mismatch {steps_a} vs {steps_b}")

    tv = compare_traces_raw_u32(
        fields_a=fa,
        fields_b=fb,
        logical_env_ids_a=lids_a,
        logical_env_ids_b=lids_b,
    )
    cv = compare_contact_multisets_csr(
        scene=cell_a.scene,
        offsets_a=off_a,
        worldid_flat_a=wf_a,
        geom_flat_a=gf_a,
        offsets_b=off_b,
        worldid_flat_b=wf_b,
        geom_flat_b=gf_b,
        steps=steps_a,
        logical_env_ids_a=lids_a,
        logical_env_ids_b=lids_b,
    )
    both_exact = tv.exact_match and cv.matched
    t0_match = (t0_sha_a == t0_sha_b) if (t0_sha_a is not None and t0_sha_b is not None) else None
    if edge.expect_exact_match is True:
        passed = both_exact
    else:
        passed = True
    stop_trig = bool(edge.triggers_stop_on_diff and not both_exact)
    note = "exact_match" if both_exact else f"diff_words={tv.unequal_float32_words},diff_contact_ws={cv.differing_world_steps}"
    return Stage4EdgeVerdict(
        edge_id=edge.edge_id,
        stratum=edge.stratum,
        factor=edge.factor,
        cell_a=edge.cell_a,
        cell_b_label=cell_b_label,
        expect_exact_match=edge.expect_exact_match,
        triggers_stop_on_diff=edge.triggers_stop_on_diff,
        trace_verdict=tv,
        contact_verdict=cv,
        t0_eleven_field_matched=t0_match,
        edge_passed=passed,
        stop_triggered=stop_trig,
        note=note,
    )


def _run_cell_with_watchdog(
    *,
    cell: Stage4CellSpec,
    venv_python: pathlib.Path,
    contract_path: pathlib.Path,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    gpu_uuid: str,
) -> tuple[int, Stage4TimeoutReceipt | None]:
    """Launch fresh-process worker with isolated empty caches, nice -n 10, OMP_NUM_THREADS=4, and hard watchdog."""
    cache_base = scratch_root / "caches" / cell.stack_id / cell.cell_id
    if cache_base.exists():
        shutil.rmtree(cache_base)
    xdg_dir = cache_base / "xdg"
    cuda_dir = cache_base / "cuda"
    xdg_dir.mkdir(parents=True, exist_ok=True)
    cuda_dir.mkdir(parents=True, exist_ok=True)

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_p = logs_dir / f"{cell.cell_id}.stdout.log"
    stderr_p = logs_dir / f"{cell.cell_id}.stderr.log"

    env = dict(os.environ)
    env["XDG_CACHE_HOME"] = str(xdg_dir)
    env["CUDA_CACHE_PATH"] = str(cuda_dir)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTHONUNBUFFERED"] = "1"
    src_dir = scratch_root / "src_navprobe_stage4" / "src"
    if src_dir.is_dir():
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}:{prev_pp}" if prev_pp else str(src_dir)

    cmd = [
        "nice", "-n", "10",
        str(venv_python), "-m", "navprobe_stage4.worker",
        "--contract", str(contract_path),
        "--cell-id", cell.cell_id,
        "--scratch-root", str(scratch_root),
        "--assets-root", str(assets_root),
        "--out-dir", str(out_dir),
    ]
    t0 = time.monotonic()
    with stdout_p.open("w", encoding="utf-8") as fout, stderr_p.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr, start_new_session=True)
        try:
            rc = proc.wait(timeout=float(cell.watchdog_timeout_s))
            return rc, None
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
            receipt = Stage4TimeoutReceipt(
                cell_id=cell.cell_id,
                execution_order=cell.execution_order,
                host=cell.host,
                stack_id=cell.stack_id,
                watchdog_timeout_s=cell.watchdog_timeout_s,
                elapsed_wall_s=time.monotonic() - t0,
                terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                exit_code=rc,
                stdout_log_rel=f"logs/{stdout_p.name}",
                stderr_log_rel=f"logs/{stderr_p.name}",
            )
            (out_dir / f"{cell.cell_id}_timeout_receipt.json").write_text(
                receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            return rc, receipt


def run_host_matrix(
    *,
    contract_path: pathlib.Path,
    host: HostId,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> int:
    """Execute all planned Stage 4 cells for host in strict execution_order with fail-closed gates."""
    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    all_edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(all_cells, all_edges)

    host_cells = [c for c in all_cells if c.host == host]
    if not host_cells:
        raise ValueError(f"No cells planned for host {host}")
    cell_by_id = {c.cell_id: c for c in host_cells}
    limits = limits_for_host(host)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check live resident GPU apps & pre-run telemetry before starting
    apps = query_resident_compute_apps(limits.gpu_uuid)
    pre_tel = capture_gpu_telemetry(limits.gpu_uuid)
    preflight_obj = {
        "host": host,
        "gpu_uuid": limits.gpu_uuid,
        "captured_utc_iso": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "resident_compute_apps": [a.model_dump() for a in apps],
        "telemetry": pre_tel.model_dump(),
        "planned_cell_count": len(host_cells),
        "host_wall_cap_minutes": limits.host_wall_cap_minutes,
        "max_retries": 0,
    }
    (out_dir / f"host_preflight_{host}.json").write_text(json.dumps(preflight_obj, indent=2) + "\n", encoding="utf-8")
    if not pre_tel.telemetry_ok or pre_tel.mem_free_mib is None or pre_tel.mem_free_mib < limits.preflight_min_free_mib:
        raise RuntimeError(f"Host {host} failed preflight VRAM/telemetry check: {pre_tel}")

    host_t0 = time.monotonic()
    host_wall_cap_s = float(limits.host_wall_cap_minutes * 60)
    completed_records: dict[str, Stage4CellRecord] = {}
    within_verdicts: list[Stage4EdgeVerdict] = []
    evaluated_edges: set[str] = set()

    with exclusive_gpu_lock(scratch_root / "gpu_locks", limits.gpu_uuid):
        for cell in host_cells:
            elapsed_host = time.monotonic() - host_t0
            if elapsed_host >= host_wall_cap_s:
                raise RuntimeError(f"Host wall cap reached on {host}: {elapsed_host:.1f}s >= {host_wall_cap_s:.1f}s before {cell.cell_id}")

            venv_py = scratch_root / "venvs" / cell.stack_id / "bin" / "python"
            if not venv_py.is_file():
                raise FileNotFoundError(f"Missing isolated venv python: {venv_py}")

            print(f"[{host}] ({cell.execution_order}) Running {cell.cell_id} (watchdog={cell.watchdog_timeout_s}s) ...", flush=True)
            rc, timeout_rec = _run_cell_with_watchdog(
                cell=cell,
                venv_python=venv_py,
                contract_path=contract_path,
                scratch_root=scratch_root,
                assets_root=assets_root,
                out_dir=out_dir,
                gpu_uuid=limits.gpu_uuid,
            )
            if timeout_rec is not None:
                print(f"[{host}] STOP: Watchdog timeout on {cell.cell_id} (receipt written, max_retries=0)", flush=True)
                return 3

            rec_path = out_dir / f"{cell.cell_id}_record.json"
            if rc != 0 or not rec_path.is_file():
                print(f"[{host}] STOP: Worker failed on {cell.cell_id} rc={rc}", flush=True)
                return 2

            rec = Stage4CellRecord.model_validate_json(rec_path.read_text(encoding="utf-8"))
            completed_records[cell.cell_id] = rec
            if not rec.passed and cell.variant != "NONE_W":
                print(f"[{host}] STOP: Cell {cell.cell_id} failed checks: {rec.failure_reason}", flush=True)
                return 2

            # Immediately evaluate any ready triggers_stop_on_diff edge (repeatability / W-vs-PR / drift) BEFORE advancing!
            for edge in all_edges:
                if edge.edge_id in evaluated_edges or edge.cell_b is None:
                    continue
                if edge.cell_a in completed_records and edge.cell_b in completed_records:
                    if not edge.triggers_stop_on_diff:
                        continue
                    ra = completed_records[edge.cell_a]
                    rb = completed_records[edge.cell_b]
                    ev = evaluate_edge_from_disk(
                        edge=edge,
                        cell_a=cell_by_id[edge.cell_a],
                        trace_a_path=out_dir / ra.trace_npz_rel,
                        trace_b_path=out_dir / rb.trace_npz_rel,
                        cell_b_label=edge.cell_b,
                        t0_sha_a=ra.t0_post_restore_eleven_field_sha256,
                        t0_sha_b=rb.t0_post_restore_eleven_field_sha256,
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

    summary = {
        "host": host,
        "completed_cells": len(completed_records),
        "planned_cells": len(host_cells),
        "elapsed_wall_s": time.monotonic() - host_t0,
        "host_wall_cap_s": host_wall_cap_s,
        "within_stop_edges_evaluated": len(within_verdicts),
        "within_stop_edges_passed": sum(1 for v in within_verdicts if v.edge_passed),
        "all_completed": len(completed_records) == len(host_cells),
    }
    (out_dir / f"host_within_edges_{host}.json").write_text(
        json.dumps([v.model_dump() for v in within_verdicts], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"host_run_summary_{host}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{host}] HOST MATRIX COMPLETE: {summary}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4 host benchmark matrix in strict execution order.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--host", type=str, choices=("diphtheria", "demure", "lavender"), required=True)
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    host_lit: HostId = args.host
    return run_host_matrix(
        contract_path=args.contract,
        host=host_lit,
        scratch_root=args.scratch_root,
        assets_root=args.assets_root,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
