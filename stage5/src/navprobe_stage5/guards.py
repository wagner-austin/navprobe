"""Stage 5 v2 host safety guards: 10-col telemetry, dual VRAM guard, GPU lockfile, isolated caches, live-draining watchdog."""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import logging
import math
import os
import pathlib
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from navprobe_stage5.schema import (
    EMPTY_CACHE_TREE_SHA256,
    CacheRoleId,
    GpuTelemetrySnapshot,
    HostLimits,
    ResidentComputeProcess,
    VramGuardVerdict,
)

logger = logging.getLogger(__name__)

VRAM_ACCOUNTING_TOLERANCE_MIB: float = 16.0


def _parse_opt_int(raw: str) -> tuple[int | None, bool]:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None, False
    try:
        val = float(s)
        if not math.isfinite(val):
            return None, True
        return int(round(val)), False
    except (ValueError, OverflowError):
        return None, True


def _parse_opt_float(raw: str) -> tuple[float | None, bool]:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None, False
    try:
        val = float(s)
        if not math.isfinite(val):
            return None, True
        return val, False
    except (ValueError, OverflowError):
        return None, True


def parse_nvidia_smi_csv(
    csv_line: str,
    expected_gpu_uuid: str,
    captured_utc_iso: str,
    *,
    tolerance_mib: float = VRAM_ACCOUNTING_TOLERANCE_MIB,
) -> GpuTelemetrySnapshot:
    """Parse and strictly validate one 10-column nvidia-smi CSV row (including memory.reserved)."""
    parts = [p.strip() for p in csv_line.strip().split(",")]
    if len(parts) != 10:
        return GpuTelemetrySnapshot(
            captured_utc_iso=captured_utc_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_reserved_mib=None,
            mem_total_mib=None,
            accounting_residual_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"expected_10_csv_fields_got_{len(parts)}",
        )
    gpu_uuid = parts[0]
    sm_clk, sm_bad = _parse_opt_int(parts[1])
    mem_clk, mc_bad = _parse_opt_int(parts[2])
    temp_c, t_bad = _parse_opt_int(parts[3])
    power_w, p_bad = _parse_opt_float(parts[4])
    util_pct, u_bad = _parse_opt_int(parts[5])
    mem_used, mu_bad = _parse_opt_float(parts[6])
    mem_free, mf_bad = _parse_opt_float(parts[7])
    mem_reserved, mr_bad = _parse_opt_float(parts[8])
    mem_total, mt_bad = _parse_opt_float(parts[9])

    unavailable = tuple(
        name
        for name, val in (
            ("sm_clock_mhz", sm_clk),
            ("mem_clock_mhz", mem_clk),
            ("temp_c", temp_c),
            ("power_w", power_w),
            ("gpu_util_pct", util_pct),
            ("mem_used_mib", mem_used),
            ("mem_free_mib", mem_free),
            ("mem_reserved_mib", mem_reserved),
            ("mem_total_mib", mem_total),
        )
        if val is None
    )
    errs: list[str] = []
    residual: float | None = None
    if not gpu_uuid or gpu_uuid != expected_gpu_uuid:
        errs.append(f"gpu_uuid_mismatch:{gpu_uuid}!={expected_gpu_uuid}")
    if any((sm_bad, mc_bad, t_bad, p_bad, u_bad, mu_bad, mf_bad, mr_bad, mt_bad)):
        errs.append("malformed_telemetry_field")
    if mem_used is None or mem_free is None or mem_reserved is None or mem_total is None:
        errs.append("missing_required_vram_fields")
    else:
        if mem_total <= 0.0 or mem_used < 0.0 or mem_free < 0.0 or mem_reserved < 0.0:
            errs.append("negative_or_nonpositive_vram")
        elif mem_used > mem_total or mem_free > mem_total or mem_reserved > mem_total:
            errs.append("vram_exceeds_total")
        else:
            accounted = mem_used + mem_free + mem_reserved
            residual = abs(accounted - mem_total)
            if residual > tolerance_mib:
                errs.append(f"vram_sum_inconsistent:{accounted:.1f}_vs_{mem_total:.1f}")
    return GpuTelemetrySnapshot(
        captured_utc_iso=captured_utc_iso,
        gpu_uuid=gpu_uuid,
        sm_clock_mhz=sm_clk,
        mem_clock_mhz=mem_clk,
        temp_c=temp_c,
        power_w=power_w,
        gpu_util_pct=util_pct,
        mem_used_mib=mem_used,
        mem_free_mib=mem_free,
        mem_reserved_mib=mem_reserved,
        mem_total_mib=mem_total,
        accounting_residual_mib=residual,
        telemetry_ok=(len(errs) == 0),
        unavailable_fields=unavailable,
        error=";".join(errs),
    )


def capture_gpu_telemetry(
    expected_gpu_uuid: str,
    *,
    timeout_s: float = 5.0,
    tolerance_mib: float = VRAM_ACCOUNTING_TOLERANCE_MIB,
) -> GpuTelemetrySnapshot:
    """Query nvidia-smi for point-in-time 10-column GPU telemetry with bounded timeout."""
    now_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    cmd = [
        "nvidia-smi",
        f"--id={expected_gpu_uuid}",
        "--query-gpu=uuid,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free,memory.reserved,memory.total",
        "--format=csv,noheader,nounits",
    ]
    bounded_t = max(0.2, float(timeout_s))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=bounded_t, check=False)
    except (subprocess.TimeoutExpired, OSError, subprocess.SubprocessError) as exc:
        return GpuTelemetrySnapshot(
            captured_utc_iso=now_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_reserved_mib=None,
            mem_total_mib=None,
            accounting_residual_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"nvidia_smi_exception:{type(exc).__name__}:{exc}",
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        return GpuTelemetrySnapshot(
            captured_utc_iso=now_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_reserved_mib=None,
            mem_total_mib=None,
            accounting_residual_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"nvidia_smi_rc_{proc.returncode}:{proc.stderr.strip()}",
        )
    return parse_nvidia_smi_csv(
        proc.stdout.strip().splitlines()[0],
        expected_gpu_uuid,
        now_iso,
        tolerance_mib=tolerance_mib,
    )


def query_resident_compute_apps(expected_gpu_uuid: str) -> tuple[ResidentComputeProcess, ...]:
    """Query live GPU compute processes on expected_gpu_uuid via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        f"--id={expected_gpu_uuid}",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi query-compute-apps failed rc={proc.returncode}: {proc.stderr.strip()}"
        )
    rows: list[ResidentComputeProcess] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 3:
            continue
        pid_v, pid_bad = _parse_opt_int(parts[0])
        mem_v, _ = _parse_opt_float(parts[2])
        if pid_v is not None and not pid_bad:
            rows.append(
                ResidentComputeProcess(pid=pid_v, process_name=parts[1], used_memory_mib=mem_v)
            )
    return tuple(rows)


def evaluate_dual_vram_guard(
    *,
    limits: HostLimits,
    phase: Literal["prelaunch", "post_run"],
    telemetry: GpuTelemetrySnapshot,
    wp_pool_highwater_mib: float,
    wp_pool_highwater_source: str,
) -> VramGuardVerdict:
    """Enforce BOTH total-device nvidia-smi VRAM caps AND Warp mempool highwater caps."""
    reasons: list[str] = []
    if not telemetry.telemetry_ok or telemetry.mem_used_mib is None or telemetry.mem_free_mib is None:
        reasons.append(f"telemetry_unhealthy:{telemetry.error}")
        return VramGuardVerdict(
            passed=False,
            host=limits.host,
            phase=phase,
            total_device_used_mib=-1.0,
            total_device_free_mib=-1.0,
            wp_pool_highwater_mib=wp_pool_highwater_mib,
            wp_pool_highwater_source=wp_pool_highwater_source,
            reasons=tuple(reasons),
        )

    used_mib = telemetry.mem_used_mib
    free_mib = telemetry.mem_free_mib
    if used_mib > limits.max_total_device_used_mib:
        reasons.append(f"total_device_used_{used_mib:.1f}>{limits.max_total_device_used_mib:.1f}")
    if phase == "prelaunch" and free_mib < limits.preflight_min_free_mib:
        reasons.append(f"preflight_free_{free_mib:.1f}<{limits.preflight_min_free_mib:.1f}")
    if phase == "post_run":
        if free_mib < limits.post_run_min_free_mib:
            reasons.append(f"post_free_{free_mib:.1f}<{limits.post_run_min_free_mib:.1f}")
        src = wp_pool_highwater_source.strip()
        if (
            not src
            or src == "unavailable"
            or not math.isfinite(wp_pool_highwater_mib)
            or wp_pool_highwater_mib < 0.0
        ):
            reasons.append(f"invalid_wp_pool_highwater:{wp_pool_highwater_mib}({src})")
        elif wp_pool_highwater_mib > limits.post_run_max_pool_mib:
            reasons.append(
                f"wp_pool_highwater_{wp_pool_highwater_mib:.1f}>{limits.post_run_max_pool_mib:.1f}"
            )

    return VramGuardVerdict(
        passed=(len(reasons) == 0),
        host=limits.host,
        phase=phase,
        total_device_used_mib=used_mib,
        total_device_free_mib=free_mib,
        wp_pool_highwater_mib=wp_pool_highwater_mib,
        wp_pool_highwater_source=wp_pool_highwater_source,
        reasons=tuple(reasons),
    )


def snapshot_cache_dir_leaves(cache_dir: pathlib.Path) -> tuple[int, str]:
    """Return (leaf_file_count, canonical_sha256) over all regular files under cache_dir sorted by POSIX relpath."""
    root = cache_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Cache directory does not exist: {root}")
    leaves: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink inside isolated cache dir: {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            leaves.append((rel, hashlib.sha256(p.read_bytes()).hexdigest()))
    leaves.sort(key=lambda pair: pair[0])
    h = hashlib.sha256()
    for rel, digest in leaves:
        h.update(f"{rel}\t{digest}\n".encode())
    return len(leaves), h.hexdigest()


def verify_isolated_caches(
    env: Mapping[str, str],
    *,
    scratch_root: pathlib.Path,
    expected_host: str,
    expected_cohort_id: str,
    cache_role: CacheRoleId,
) -> tuple[pathlib.Path, pathlib.Path, int, int, str, str, str]:
    """Verify run+host+cohort isolated XDG/CUDA caches under scratch_root/caches."""
    raw_xdg = env.get("XDG_CACHE_HOME", "").strip()
    raw_cuda = env.get("CUDA_CACHE_PATH", "").strip()
    if not raw_xdg or not raw_cuda:
        raise ValueError(f"Missing XDG_CACHE_HOME={raw_xdg!r} or CUDA_CACHE_PATH={raw_cuda!r}")
    caches_root = (scratch_root / "caches").resolve()
    xdg_p = pathlib.Path(raw_xdg).resolve()
    cuda_p = pathlib.Path(raw_cuda).resolve()
    if not xdg_p.is_relative_to(caches_root) or not cuda_p.is_relative_to(caches_root):
        raise ValueError(f"Cache dirs must reside under {caches_root}: xdg={xdg_p}, cuda={cuda_p}")
    xdg_rel = xdg_p.relative_to(caches_root).parts
    cuda_rel = cuda_p.relative_to(caches_root).parts
    if len(xdg_rel) != 4 or len(cuda_rel) != 4:
        raise ValueError(
            f"Cache paths must match caches/<run_id>/<host>/<cohort>/(xdg|cuda): {xdg_rel}, {cuda_rel}"
        )
    if xdg_rel[:3] != cuda_rel[:3] or xdg_rel[3] != "xdg" or cuda_rel[3] != "cuda":
        raise ValueError(f"Mismatched XDG/CUDA cache cohort paths: {xdg_rel} vs {cuda_rel}")
    run_id, path_host, path_cohort = xdg_rel[0], xdg_rel[1], xdg_rel[2]
    if not run_id or path_host != expected_host or path_cohort != expected_cohort_id:
        raise ValueError(
            f"Cache cohort mismatch: got ({run_id}, {path_host}, {path_cohort}) "
            f"!= expected (*, {expected_host}, {expected_cohort_id})"
        )
    if not xdg_p.is_dir() or not cuda_p.is_dir():
        raise ValueError(f"Cache dirs must exist: xdg={xdg_p}, cuda={cuda_p}")
    xdg_n, xdg_sha = snapshot_cache_dir_leaves(xdg_p)
    cuda_n, cuda_sha = snapshot_cache_dir_leaves(cuda_p)
    if cache_role == "cohort_first_empty" and (
        xdg_n != 0
        or cuda_n != 0
        or xdg_sha != EMPTY_CACHE_TREE_SHA256
        or cuda_sha != EMPTY_CACHE_TREE_SHA256
    ):
        raise ValueError(
            f"cohort_first_empty caches must start empty: "
            f"xdg=({xdg_n},{xdg_sha[:12]}), cuda=({cuda_n},{cuda_sha[:12]})"
        )
    return xdg_p, cuda_p, xdg_n, cuda_n, xdg_sha, cuda_sha, run_id


@contextlib.contextmanager
def exclusive_gpu_lock(lock_dir: pathlib.Path, gpu_uuid: str) -> Iterator[pathlib.Path]:
    """Enforce strictly at most ONE Stage 5 worker per physical GPU via non-blocking fcntl.flock."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{gpu_uuid}.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"GPU {gpu_uuid} already locked by another Stage 5 process ({lock_path})"
            ) from exc
        yield lock_path
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


@dataclass(frozen=True)
class MonitoredSubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    killed_reason: str | None
    peak_device_used_mib: float
    samples_checked: int


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=5.0)


def run_monitored_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    watchdog_s: float,
    max_total_device_used_mib: float,
    telemetry_fn: Callable[[float], GpuTelemetrySnapshot],
    poll_interval_s: float = 1.0,
    stdout_log_path: pathlib.Path | None = None,
    stderr_log_path: pathlib.Path | None = None,
) -> MonitoredSubprocessResult:
    """Run child in its own process group, writing stdout/stderr directly to files (zero PIPE deadlock) with 1 Hz guard."""
    if watchdog_s <= 0.0:
        raise ValueError(f"watchdog_s must be positive, got {watchdog_s}")

    cleanup_tmp = False
    if stdout_log_path is None or stderr_log_path is None:
        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="s5_mon_"))
        cleanup_tmp = True
        out_p = stdout_log_path or (tmp_dir / "stdout.log")
        err_p = stderr_log_path or (tmp_dir / "stderr.log")
    else:
        out_p = stdout_log_path
        err_p = stderr_log_path
        out_p.parent.mkdir(parents=True, exist_ok=True)
        err_p.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    killed_reason: str | None = None
    peak_used_mib = -1.0
    samples = 0
    returncode = -9

    try:
        with out_p.open("wb") as fout, err_p.open("wb") as ferr:
            proc = subprocess.Popen(
                list(cmd),
                env=dict(env),
                stdout=fout,
                stderr=ferr,
                start_new_session=True,
            )
            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        returncode = int(rc)
                        break
                    elapsed = time.monotonic() - t0
                    if elapsed >= watchdog_s:
                        killed_reason = f"watchdog_exceeded:{elapsed:.2f}s>={watchdog_s:.2f}s"
                        _terminate_process_group(proc)
                        returncode = int(proc.returncode if proc.returncode is not None else -9)
                        break
                    rem = max(0.2, min(5.0, watchdog_s - elapsed))
                    try:
                        snap = telemetry_fn(rem)
                    except Exception as exc:
                        logger.exception("run_monitored_subprocess: recording the exception as a failed result")
                        killed_reason = f"inflight_telemetry_exception:{type(exc).__name__}:{exc}"
                        _terminate_process_group(proc)
                        returncode = int(proc.returncode if proc.returncode is not None else -9)
                        break
                    samples += 1
                    if not snap.telemetry_ok or snap.mem_used_mib is None:
                        killed_reason = f"inflight_telemetry_unhealthy:{snap.error}"
                        _terminate_process_group(proc)
                        returncode = int(proc.returncode if proc.returncode is not None else -9)
                        break
                    peak_used_mib = max(peak_used_mib, snap.mem_used_mib)
                    if snap.mem_used_mib > max_total_device_used_mib:
                        killed_reason = (
                            f"inflight_vram_exceeded:{snap.mem_used_mib:.1f}>{max_total_device_used_mib:.1f}"
                        )
                        _terminate_process_group(proc)
                        returncode = int(proc.returncode if proc.returncode is not None else -9)
                        break
                    rem_after = watchdog_s - (time.monotonic() - t0)
                    if rem_after > 0.0:
                        time.sleep(min(poll_interval_s, rem_after))
            finally:
                if proc.poll() is None:
                    _terminate_process_group(proc)
                    returncode = int(proc.returncode if proc.returncode is not None else -9)

        stdout_txt = out_p.read_text(encoding="utf-8", errors="replace")
        stderr_txt = err_p.read_text(encoding="utf-8", errors="replace")
    finally:
        if cleanup_tmp:
            for p in (out_p, err_p):
                p.unlink(missing_ok=True)
            if out_p.parent.is_dir():
                out_p.parent.rmdir()

    return MonitoredSubprocessResult(
        returncode=returncode,
        stdout=stdout_txt,
        stderr=stderr_txt,
        elapsed_s=time.monotonic() - t0,
        killed_reason=killed_reason,
        peak_device_used_mib=peak_used_mib,
        samples_checked=samples,
    )
