"""Launch one Stage 4 cell's worker in a fresh process under the host deadline, the VRAM cap and cache isolation.

The host orchestrator and the continuation segment both launch cells through run_cell_with_guards, which
ends the worker's whole process group whenever the cell ends, and writes a timeout or VRAM-stop receipt
when a guard rather than the worker ended it.
"""

from __future__ import annotations

import datetime
import logging
import os
import pathlib
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from navprobe_harness.cache_store import refuse_forbidden_cuda_jit_env
from navprobe_harness.gpu_host import (
    DEFAULT_OPENGL_DRIVER_LIB_DIR,
    append_opengl_driver_lib_dir,
)
from navprobe_harness.process_group import leader_has_exited, terminate_process_group

from navprobe_stage4.guards import capture_gpu_telemetry
from navprobe_stage4.receipts import Stage4TimeoutReceipt, Stage4VramStopReceipt
from navprobe_stage4.schema import GpuTelemetrySnapshot, HostVramLimits, Stage4CellSpec

__all__ = ["DEFAULT_OPENGL_DRIVER_LIB_DIR", "build_worker_subprocess_env", "run_cell_with_guards"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _TimeoutStop:
    """The cell's watchdog or the shared host deadline ran out."""


@dataclass(frozen=True)
class _VramStop:
    """The in-flight VRAM guard stopped the cell: over the cap, or telemetry it could not trust."""

    reason: Literal["vram_cap_exceeded", "telemetry_unhealthy", "telemetry_exception"]
    used_mib: float | None
    free_mib: float | None
    error: str


def build_worker_subprocess_env(
    *,
    base_env: Mapping[str, str],
    xdg_dir: pathlib.Path,
    cuda_dir: pathlib.Path,
    gpu_uuid: str,
    harness_src_dir: pathlib.Path,
    opengl_driver_lib_dir: pathlib.Path = DEFAULT_OPENGL_DRIVER_LIB_DIR,
    refuse_cuda_jit_env: bool = False,
    warp_debug: bool = False,
) -> dict[str, str]:
    """Build isolated worker subprocess env; optionally refuse inherited CUDA JIT overrides and enable WARP_DEBUG."""
    if refuse_cuda_jit_env:
        refuse_forbidden_cuda_jit_env(base_env)
        if not warp_debug and "WARP_DEBUG" in base_env:
            raise ValueError("Inherited WARP_DEBUG env var forbidden when warp_debug=False (Warp C++ checks getenv != nullptr)")
    env = dict(base_env)
    env["XDG_CACHE_HOME"] = str(xdg_dir)
    env["CUDA_CACHE_PATH"] = str(cuda_dir)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(harness_src_dir)
    if warp_debug:
        env["WARP_DEBUG"] = "1"
    return append_opengl_driver_lib_dir(env, opengl_driver_lib_dir=opengl_driver_lib_dir)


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
    cache_run_id: str,
    host_deadline_monotonic: float,
    poll_interval_s: float = 1.0,
    telemetry_fn: Callable[[str, float], GpuTelemetrySnapshot] | None = None,
    cmd_override: list[str] | None = None,
    refuse_cuda_jit_env: bool = False,
    warp_debug: bool = False,
) -> tuple[int, Stage4TimeoutReceipt | None, Stage4VramStopReceipt | None]:
    """Run fresh-process worker enforcing shared host wall-clock deadline, in-flight VRAM cap, and run+host+cohort cache isolation."""
    cache_base = scratch_root / "caches" / cache_run_id / cell.host / cell.cache_cohort_id
    xdg_dir = cache_base / "xdg"
    cuda_dir = cache_base / "cuda"
    if cell.cache_role == "cohort_first_empty":
        if cache_base.exists():
            shutil.rmtree(cache_base)
        xdg_dir.mkdir(parents=True, exist_ok=True)
        cuda_dir.mkdir(parents=True, exist_ok=True)
    elif not (xdg_dir.is_dir() and cuda_dir.is_dir()):
        raise RuntimeError(f"Missing prior cohort cache dir for cohort_reuse cell {cell.cell_id}: {cache_base}")

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_p = logs_dir / f"{cell.cell_id}.stdout.log"
    stderr_p = logs_dir / f"{cell.cell_id}.stderr.log"

    src_dir = harness_root / "src"
    env = build_worker_subprocess_env(
        base_env=os.environ,
        xdg_dir=xdg_dir,
        cuda_dir=cuda_dir,
        gpu_uuid=limits.gpu_uuid,
        harness_src_dir=src_dir,
        refuse_cuda_jit_env=refuse_cuda_jit_env,
        warp_debug=warp_debug,
    )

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

    def _emit_timeout(rc_val: int) -> tuple[int, Stage4TimeoutReceipt, None]:
        rec = Stage4TimeoutReceipt(
            cell_id=cell.cell_id, execution_order=cell.execution_order, host=cell.host, stack_id=cell.stack_id,
            watchdog_timeout_s=cell.watchdog_timeout_s, effective_timeout_s=effective_timeout_s,
            timeout_reason=timeout_reason, elapsed_wall_s=time.monotonic() - t0,
            terminated_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            exit_code=rc_val, stdout_log_rel=f"logs/{stdout_p.name}", stderr_log_rel=f"logs/{stderr_p.name}",
        )
        (out_dir / f"{cell.cell_id}_timeout_receipt.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return rc_val, rec, None

    def _emit_vram_stop(
        rc_val: int,
        reason: Literal["vram_cap_exceeded", "telemetry_unhealthy", "telemetry_exception"],
        used_mib: float | None,
        free_mib: float | None,
        err: str,
    ) -> tuple[int, None, Stage4VramStopReceipt]:
        vrec = Stage4VramStopReceipt(
            cell_id=cell.cell_id, execution_order=cell.execution_order, host=cell.host, stack_id=cell.stack_id,
            stop_reason=reason, max_total_device_used_mib=limits.max_total_device_used_mib,
            observed_mem_used_mib=used_mib, observed_mem_free_mib=free_mib, telemetry_error=err,
            elapsed_wall_s=time.monotonic() - t0,
            terminated_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            exit_code=rc_val, stdout_log_rel=f"logs/{stdout_p.name}", stderr_log_rel=f"logs/{stderr_p.name}",
        )
        (out_dir / f"{cell.cell_id}_vram_stop_receipt.json").write_text(vrec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return rc_val, None, vrec

    # Why the guard stopped the worker; None when the worker exited on its own. The worker's whole
    # process group is ended once, in the finally below, on every way out, so a process it left
    # running never outlives the cell, and the receipt carries the status that call reaped.
    stop: _TimeoutStop | _VramStop | None = None
    with stdout_p.open("w", encoding="utf-8") as fout, stderr_p.open("w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, env=env, stdout=fout, stderr=ferr, start_new_session=True)
        try:
            while not leader_has_exited(proc):
                if time.monotonic() >= effective_deadline:
                    stop = _TimeoutStop()
                    break

                tel_timeout = min(5.0, max(0.2, effective_deadline - time.monotonic()))
                try:
                    tel = telemetry_fn(limits.gpu_uuid, tel_timeout) if telemetry_fn is not None else capture_gpu_telemetry(limits.gpu_uuid, timeout_s=tel_timeout)
                except Exception as exc:
                    logger.exception("run_cell_with_guards: recording the exception as a failed result")
                    stop = _VramStop("telemetry_exception", None, None, f"{type(exc).__name__}:{exc}")
                    break

                if time.monotonic() >= effective_deadline:
                    stop = _TimeoutStop()
                    break
                if not tel.telemetry_ok or tel.mem_used_mib is None:
                    stop = _VramStop(
                        "telemetry_unhealthy", tel.mem_used_mib, tel.mem_free_mib,
                        tel.error or "unhealthy_telemetry_or_missing_vram",
                    )
                    break
                if tel.mem_used_mib > limits.max_total_device_used_mib:
                    stop = _VramStop("vram_cap_exceeded", tel.mem_used_mib, tel.mem_free_mib, "")
                    break
                time.sleep(min(poll_interval_s, max(0.01, effective_deadline - time.monotonic())))
        finally:
            rc = terminate_process_group(proc)
    if isinstance(stop, _TimeoutStop):
        return _emit_timeout(rc)
    if isinstance(stop, _VramStop):
        return _emit_vram_stop(rc, stop.reason, stop.used_mib, stop.free_mib, stop.error)
    return rc, None, None
