"""Host-level sequential Stage 4 orchestrator with shared wall-clock deadline, in-flight VRAM monitor, and strict gates."""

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
from collections.abc import Callable
from typing import Literal

from navprobe_stage4.compare import (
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
from navprobe_stage4.preflight import (
    StrictLoadedTrace,
    extract_expected_stack_pins,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
    verify_staged_harness_manifest,
)
from navprobe_stage4.schema import (
    GpuTelemetrySnapshot,
    HostId,
    HostVramLimits,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
    Stage4TimeoutReceipt,
    Stage4VramStopReceipt,
)
from navprobe_stage4.witness import verify_and_load_frozen_input_bundle


def evaluate_edge_from_loaded(
    *,
    edge: Stage4EdgeSpec,
    cell_a: Stage4CellSpec,
    loaded_a: StrictLoadedTrace,
    loaded_b: StrictLoadedTrace,
    cell_b_label: str,
    t0_sha_a: str | None = None,
    t0_sha_b: str | None = None,
) -> Stage4EdgeVerdict:
    """Evaluate one comparison edge strictly from pre-verified raw trace arrays."""
    if loaded_a.steps != loaded_b.steps:
        raise ValueError(f"Edge {edge.edge_id}: step count mismatch {loaded_a.steps} vs {loaded_b.steps}")

    tv = compare_traces_raw_u32(
        fields_a=loaded_a.fields,
        fields_b=loaded_b.fields,
        logical_env_ids_a=loaded_a.logical_env_ids,
        logical_env_ids_b=loaded_b.logical_env_ids,
    )
    cv = compare_contact_multisets_csr(
        scene=cell_a.scene,
        offsets_a=loaded_a.contact_offsets,
        worldid_flat_a=loaded_a.contact_worldid_flat,
        geom_flat_a=loaded_a.contact_geom_flat,
        offsets_b=loaded_b.contact_offsets,
        worldid_flat_b=loaded_b.contact_worldid_flat,
        geom_flat_b=loaded_b.contact_geom_flat,
        steps=loaded_a.steps,
        logical_env_ids_a=loaded_a.logical_env_ids,
        logical_env_ids_b=loaded_b.logical_env_ids,
    )
    both_exact = tv.exact_match and cv.matched
    t0_match = (t0_sha_a == t0_sha_b) if (t0_sha_a is not None and t0_sha_b is not None) else None
    passed = both_exact if (edge.expect_exact_match is True) else True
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


def _terminate_process_group(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> int:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return proc.wait()


def run_cell_with_guards(
    *,
    cell: Stage4CellSpec,
    limits: HostVramLimits,
    venv_python: pathlib.Path,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    expected_harness_manifest_sha256: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    host_deadline_monotonic: float,
    poll_interval_s: float = 1.0,
    telemetry_fn: Callable[[str, float], GpuTelemetrySnapshot] | None = None,
    cmd_override: list[str] | None = None,
) -> tuple[int, Stage4TimeoutReceipt | None, Stage4VramStopReceipt | None]:
    """Run fresh-process worker enforcing BOTH shared host wall-clock deadline AND in-flight total-device VRAM cap."""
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
    env["CUDA_VISIBLE_DEVICES"] = limits.gpu_uuid
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTHONUNBUFFERED"] = "1"
    src_dir = harness_root / "src"
    # Replace inherited PYTHONPATH strictly with staged harness src_dir (no inherited foreign path injection!)
    env["PYTHONPATH"] = str(src_dir)

    cmd = (
        list(cmd_override)
        if cmd_override is not None
        else [
            "nice", "-n", "10",
            str(venv_python), "-m", "navprobe_stage4.worker",
            "--contract", str(contract_path),
            "--expected-contract-sha256", expected_contract_sha256,
            "--harness-root", str(harness_root),
            "--harness-manifest", str(harness_manifest_path),
            "--expected-harness-manifest-sha256", expected_harness_manifest_sha256,
            "--cell-id", cell.cell_id,
            "--scratch-root", str(scratch_root),
            "--assets-root", str(assets_root),
            "--out-dir", str(out_dir),
        ]
    )

    t0 = time.monotonic()
    remaining_host_s = host_deadline_monotonic - t0
    if remaining_host_s <= 0.0:
        raise RuntimeError(f"Shared host wall-clock deadline already exhausted before {cell.cell_id}")
    cell_cap_s = float(cell.watchdog_timeout_s)
    if remaining_host_s < cell_cap_s:
        effective_timeout_s = remaining_host_s
        timeout_reason: Literal["cell_watchdog", "host_wall_cap"] = "host_wall_cap"
    else:
        effective_timeout_s = cell_cap_s
        timeout_reason = "cell_watchdog"
    effective_deadline = t0 + effective_timeout_s

    with stdout_p.open("w", encoding="utf-8") as fout, stderr_p.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr, start_new_session=True)
        try:
            while True:
                rc_opt = proc.poll()
                if rc_opt is not None:
                    return rc_opt, None, None

                now = time.monotonic()
                if now >= effective_deadline:
                    rc = _terminate_process_group(proc)
                    receipt = Stage4TimeoutReceipt(
                        cell_id=cell.cell_id,
                        execution_order=cell.execution_order,
                        host=cell.host,
                        stack_id=cell.stack_id,
                        watchdog_timeout_s=cell.watchdog_timeout_s,
                        effective_timeout_s=effective_timeout_s,
                        timeout_reason=timeout_reason,
                        elapsed_wall_s=time.monotonic() - t0,
                        terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        exit_code=rc,
                        stdout_log_rel=f"logs/{stdout_p.name}",
                        stderr_log_rel=f"logs/{stderr_p.name}",
                    )
                    (out_dir / f"{cell.cell_id}_timeout_receipt.json").write_text(
                        receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    return rc, receipt, None

                # Bounded in-flight total-device VRAM monitor: fails closed on exception, unhealthy telemetry, slow overrun, or cap breach!
                tel_timeout = min(5.0, max(0.2, effective_deadline - time.monotonic()))
                try:
                    if telemetry_fn is not None:
                        tel = telemetry_fn(limits.gpu_uuid, tel_timeout)
                    else:
                        tel = capture_gpu_telemetry(limits.gpu_uuid, timeout_s=tel_timeout)
                except Exception as exc:
                    rc = _terminate_process_group(proc)
                    v_receipt = Stage4VramStopReceipt(
                        cell_id=cell.cell_id,
                        execution_order=cell.execution_order,
                        host=cell.host,
                        stack_id=cell.stack_id,
                        stop_reason="telemetry_exception",
                        max_total_device_used_mib=limits.max_total_device_used_mib,
                        observed_mem_used_mib=None,
                        observed_mem_free_mib=None,
                        telemetry_error=f"{type(exc).__name__}:{exc}",
                        elapsed_wall_s=time.monotonic() - t0,
                        terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        exit_code=rc,
                        stdout_log_rel=f"logs/{stdout_p.name}",
                        stderr_log_rel=f"logs/{stderr_p.name}",
                    )
                    (out_dir / f"{cell.cell_id}_vram_stop_receipt.json").write_text(
                        v_receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    return rc, None, v_receipt

                # Re-check deadline right after synchronous telemetry in case slow telemetry crossed the deadline!
                if time.monotonic() >= effective_deadline:
                    rc = _terminate_process_group(proc)
                    receipt = Stage4TimeoutReceipt(
                        cell_id=cell.cell_id,
                        execution_order=cell.execution_order,
                        host=cell.host,
                        stack_id=cell.stack_id,
                        watchdog_timeout_s=cell.watchdog_timeout_s,
                        effective_timeout_s=effective_timeout_s,
                        timeout_reason=timeout_reason,
                        elapsed_wall_s=time.monotonic() - t0,
                        terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        exit_code=rc,
                        stdout_log_rel=f"logs/{stdout_p.name}",
                        stderr_log_rel=f"logs/{stderr_p.name}",
                    )
                    (out_dir / f"{cell.cell_id}_timeout_receipt.json").write_text(
                        receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    return rc, receipt, None

                if not tel.telemetry_ok or tel.mem_used_mib is None:
                    rc = _terminate_process_group(proc)
                    v_receipt = Stage4VramStopReceipt(
                        cell_id=cell.cell_id,
                        execution_order=cell.execution_order,
                        host=cell.host,
                        stack_id=cell.stack_id,
                        stop_reason="telemetry_unhealthy",
                        max_total_device_used_mib=limits.max_total_device_used_mib,
                        observed_mem_used_mib=tel.mem_used_mib,
                        observed_mem_free_mib=tel.mem_free_mib,
                        telemetry_error=tel.error or "unhealthy_telemetry_or_missing_vram",
                        elapsed_wall_s=time.monotonic() - t0,
                        terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        exit_code=rc,
                        stdout_log_rel=f"logs/{stdout_p.name}",
                        stderr_log_rel=f"logs/{stderr_p.name}",
                    )
                    (out_dir / f"{cell.cell_id}_vram_stop_receipt.json").write_text(
                        v_receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    return rc, None, v_receipt

                if tel.mem_used_mib > limits.max_total_device_used_mib:
                    rc = _terminate_process_group(proc)
                    v_receipt = Stage4VramStopReceipt(
                        cell_id=cell.cell_id,
                        execution_order=cell.execution_order,
                        host=cell.host,
                        stack_id=cell.stack_id,
                        stop_reason="vram_cap_exceeded",
                        max_total_device_used_mib=limits.max_total_device_used_mib,
                        observed_mem_used_mib=tel.mem_used_mib,
                        observed_mem_free_mib=tel.mem_free_mib,
                        telemetry_error="",
                        elapsed_wall_s=time.monotonic() - t0,
                        terminated_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
                        exit_code=rc,
                        stdout_log_rel=f"logs/{stdout_p.name}",
                        stderr_log_rel=f"logs/{stderr_p.name}",
                    )
                    (out_dir / f"{cell.cell_id}_vram_stop_receipt.json").write_text(
                        v_receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    return rc, None, v_receipt

                sleep_s = min(poll_interval_s, max(0.01, effective_deadline - time.monotonic()))
                time.sleep(sleep_s)
        finally:
            if proc.poll() is None:
                _terminate_process_group(proc)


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
    contract_sha = sha256_file_bytes(contract_path)
    if contract_sha != expected_contract_sha256:
        raise RuntimeError(f"Authoritative contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}")
    manifest_sha = verify_staged_harness_manifest(harness_root=harness_root, manifest_path=harness_manifest_path)
    if manifest_sha != expected_harness_manifest_sha256:
        raise RuntimeError(
            f"Authoritative harness manifest SHA-256 mismatch: {manifest_sha} != {expected_harness_manifest_sha256}"
        )

    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    all_cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    all_edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(all_cells, all_edges)

    host_cells = [c for c in all_cells if c.host == host]
    if not host_cells:
        raise ValueError(f"No cells planned for host {host}")
    cell_by_id = {c.cell_id: c for c in host_cells}
    pins_by_stack = {c.stack_id: extract_expected_stack_pins(raw, c.stack_id) for c in host_cells}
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
    apps = query_resident_compute_apps(limits.gpu_uuid)
    pre_tel = capture_gpu_telemetry(limits.gpu_uuid)
    preflight_obj = {
        "host": host,
        "gpu_uuid": limits.gpu_uuid,
        "contract_sha256": contract_sha,
        "captured_utc_iso": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "resident_compute_apps": [a.model_dump() for a in apps],
        "telemetry": pre_tel.model_dump(),
        "planned_cell_count": len(host_cells),
        "host_wall_cap_minutes": limits.host_wall_cap_minutes,
        "max_total_device_used_mib": limits.max_total_device_used_mib,
        "vram_poll_interval_s": 1.0,
        "vram_monitor_scope_note": "1 Hz discrete in-flight total-device VRAM sampling + termination guard; does not prove absence of sub-second transient spikes.",
        "max_retries": 0,
    }
    (out_dir / f"host_preflight_{host}.json").write_text(json.dumps(preflight_obj, indent=2) + "\n", encoding="utf-8")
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
    host_deadline = host_t0 + host_wall_cap_s
    completed_records: dict[str, Stage4CellRecord] = {}
    loaded_traces: dict[str, StrictLoadedTrace] = {}
    within_verdicts: list[Stage4EdgeVerdict] = []
    evaluated_edges: set[str] = set()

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

            eff_s = min(float(cell.watchdog_timeout_s), remaining_s)
            print(f"[{host}] ({cell.execution_order}) Running {cell.cell_id} (eff_timeout={eff_s:.1f}s) ...", flush=True)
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
                host_deadline_monotonic=host_deadline,
            )
            if timeout_rec is not None:
                print(f"[{host}] STOP: {timeout_rec.timeout_reason} on {cell.cell_id} (max_retries=0)", flush=True)
                return 3
            if vram_rec is not None:
                print(
                    f"[{host}] STOP: In-flight VRAM guard ({vram_rec.stop_reason}) on {cell.cell_id}: "
                    f"used={vram_rec.observed_mem_used_mib} limit={vram_rec.max_total_device_used_mib:.1f} MiB err={vram_rec.telemetry_error}",
                    flush=True,
                )
                return 5

            rec_path = out_dir / f"{cell.cell_id}_record.json"
            if rc != 0 or not rec_path.is_file():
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
            )
            completed_records[cell.cell_id] = rec
            loaded_traces[cell.cell_id] = loaded

            # Immediately evaluate any ready triggers_stop_on_diff edge BEFORE advancing to next cell/stack!
            for edge in all_edges:
                if edge.edge_id in evaluated_edges or edge.cell_b is None:
                    continue
                if edge.cell_a in completed_records and edge.cell_b in completed_records and edge.triggers_stop_on_diff:
                    ra = completed_records[edge.cell_a]
                    rb = completed_records[edge.cell_b]
                    ev = evaluate_edge_from_loaded(
                        edge=edge,
                        cell_a=cell_by_id[edge.cell_a],
                        loaded_a=loaded_traces[edge.cell_a],
                        loaded_b=loaded_traces[edge.cell_b],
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
