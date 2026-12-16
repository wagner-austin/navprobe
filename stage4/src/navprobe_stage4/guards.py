"""Stage 4 host safety guards: telemetry, dual device+pool VRAM guard, GPU lockfile, cache isolation, and schedule DAG."""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import math
import pathlib
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal

from navprobe_stage4.schema import (
    EMPTY_CACHE_TREE_SHA256,
    HOST_VRAM_LIMITS,
    CacheRoleId,
    GpuTelemetrySnapshot,
    HostId,
    HostVramLimits,
    ResidentComputeProcess,
    Stage4CellSpec,
    Stage4EdgeSpec,
    VramGuardVerdict,
)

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


def parse_nvidia_smi_csv(csv_line: str, expected_gpu_uuid: str, captured_utc_iso: str) -> GpuTelemetrySnapshot:
    """Parse and strictly range-validate one 10-column nvidia-smi CSV row (including driver-reserved memory.reserved)."""
    parts = [p.strip() for p in csv_line.strip().split(",")]
    if len(parts) != 10:
        return GpuTelemetrySnapshot(
            captured_utc_iso=captured_utc_iso, gpu_uuid="", sm_clock_mhz=None, mem_clock_mhz=None,
            temp_c=None, power_w=None, gpu_util_pct=None, mem_used_mib=None, mem_free_mib=None,
            mem_reserved_mib=None, mem_total_mib=None, telemetry_ok=False, unavailable_fields=("all",),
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
        name for name, val in (
            ("sm_clock_mhz", sm_clk), ("mem_clock_mhz", mem_clk), ("temp_c", temp_c),
            ("power_w", power_w), ("gpu_util_pct", util_pct), ("mem_used_mib", mem_used),
            ("mem_free_mib", mem_free), ("mem_reserved_mib", mem_reserved), ("mem_total_mib", mem_total),
        ) if val is None
    )
    errs: list[str] = []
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
            if abs(accounted - mem_total) > VRAM_ACCOUNTING_TOLERANCE_MIB:
                errs.append(f"vram_sum_inconsistent:{accounted:.1f}_vs_{mem_total:.1f}")
    return GpuTelemetrySnapshot(
        captured_utc_iso=captured_utc_iso, gpu_uuid=gpu_uuid, sm_clock_mhz=sm_clk, mem_clock_mhz=mem_clk,
        temp_c=temp_c, power_w=power_w, gpu_util_pct=util_pct, mem_used_mib=mem_used,
        mem_free_mib=mem_free, mem_reserved_mib=mem_reserved, mem_total_mib=mem_total,
        telemetry_ok=(len(errs) == 0), unavailable_fields=unavailable, error=";".join(errs),
    )


def capture_gpu_telemetry(expected_gpu_uuid: str, *, timeout_s: float = 5.0) -> GpuTelemetrySnapshot:
    """Query nvidia-smi for point-in-time GPU telemetry (including driver-reserved memory.reserved) with bounded timeout."""
    now_iso = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
    cmd = [
        "nvidia-smi", f"--id={expected_gpu_uuid}",
        "--query-gpu=uuid,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free,memory.reserved,memory.total",
        "--format=csv,noheader,nounits",
    ]
    bounded_t = max(0.2, float(timeout_s))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=bounded_t, check=False)
    except (subprocess.TimeoutExpired, OSError, subprocess.SubprocessError) as exc:
        return GpuTelemetrySnapshot(
            captured_utc_iso=now_iso, gpu_uuid="", sm_clock_mhz=None, mem_clock_mhz=None,
            temp_c=None, power_w=None, gpu_util_pct=None, mem_used_mib=None, mem_free_mib=None,
            mem_reserved_mib=None, mem_total_mib=None, telemetry_ok=False, unavailable_fields=("all",),
            error=f"nvidia_smi_exception:{type(exc).__name__}:{exc}",
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        return GpuTelemetrySnapshot(
            captured_utc_iso=now_iso, gpu_uuid="", sm_clock_mhz=None, mem_clock_mhz=None,
            temp_c=None, power_w=None, gpu_util_pct=None, mem_used_mib=None, mem_free_mib=None,
            mem_reserved_mib=None, mem_total_mib=None, telemetry_ok=False, unavailable_fields=("all",),
            error=f"nvidia_smi_rc_{proc.returncode}:{proc.stderr.strip()}",
        )
    return parse_nvidia_smi_csv(proc.stdout.strip().splitlines()[0], expected_gpu_uuid, now_iso)


def query_resident_compute_apps(expected_gpu_uuid: str) -> tuple[ResidentComputeProcess, ...]:
    """Query live GPU compute processes on expected_gpu_uuid via nvidia-smi."""
    cmd = [
        "nvidia-smi", f"--id={expected_gpu_uuid}",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi query-compute-apps failed rc={proc.returncode}: {proc.stderr.strip()}")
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
            rows.append(ResidentComputeProcess(pid=pid_v, process_name=parts[1], used_memory_mib=mem_v))
    return tuple(rows)


def evaluate_dual_vram_guard(
    *,
    limits: HostVramLimits,
    phase: Literal["prelaunch", "post_cell"],
    telemetry: GpuTelemetrySnapshot,
    wp_pool_highwater_mib: float,
    wp_pool_highwater_source: str,
) -> VramGuardVerdict:
    """Enforce BOTH total-device nvidia-smi VRAM caps AND Warp mempool highwater caps."""
    reasons: list[str] = []
    if not telemetry.telemetry_ok or telemetry.mem_used_mib is None or telemetry.mem_free_mib is None:
        reasons.append(f"telemetry_unhealthy:{telemetry.error}")
        return VramGuardVerdict(
            passed=False, host=limits.host, phase=phase, total_device_used_mib=-1.0,
            total_device_free_mib=-1.0, wp_pool_highwater_mib=wp_pool_highwater_mib,
            wp_pool_highwater_source=wp_pool_highwater_source, reasons=tuple(reasons),
        )

    used_mib = telemetry.mem_used_mib
    free_mib = telemetry.mem_free_mib
    if used_mib > limits.max_total_device_used_mib:
        reasons.append(f"total_device_used_{used_mib:.1f}>{limits.max_total_device_used_mib:.1f}")
    if phase == "prelaunch" and free_mib < limits.preflight_min_free_mib:
        reasons.append(f"preflight_free_{free_mib:.1f}<{limits.preflight_min_free_mib:.1f}")
    if phase == "post_cell":
        if free_mib < limits.post_cell_min_free_mib:
            reasons.append(f"post_free_{free_mib:.1f}<{limits.post_cell_min_free_mib:.1f}")
        src = wp_pool_highwater_source.strip()
        if not src or src == "unavailable" or not math.isfinite(wp_pool_highwater_mib) or wp_pool_highwater_mib < 0.0:
            reasons.append(f"invalid_wp_pool_highwater:{wp_pool_highwater_mib}({src})")
        elif wp_pool_highwater_mib > limits.post_cell_max_pool_mib:
            reasons.append(f"wp_pool_highwater_{wp_pool_highwater_mib:.1f}>{limits.post_cell_max_pool_mib:.1f}")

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
        h.update(f"{rel}\t{digest}\n".encode("utf-8"))
    return len(leaves), h.hexdigest()


def verify_isolated_cell_caches(
    env: Mapping[str, str],
    *,
    scratch_root: pathlib.Path,
    expected_host: HostId,
    expected_cohort_id: str,
    cache_role: CacheRoleId,
) -> tuple[pathlib.Path, pathlib.Path, int, int, str, str, str]:
    """Verify run+host+cohort isolated XDG/CUDA caches under scratch_root/caches and return leaf counts, hashes, and run_id."""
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
        raise ValueError(f"Cache paths must match caches/<run_id>/<host>/<cohort>/(xdg|cuda): {xdg_rel}, {cuda_rel}")
    if xdg_rel[:3] != cuda_rel[:3] or xdg_rel[3] != "xdg" or cuda_rel[3] != "cuda":
        raise ValueError(f"Mismatched XDG/CUDA cache cohort paths: {xdg_rel} vs {cuda_rel}")
    run_id, path_host, path_cohort = xdg_rel[0], xdg_rel[1], xdg_rel[2]
    if not run_id or path_host != expected_host or path_cohort != expected_cohort_id:
        raise ValueError(
            f"Cache cohort mismatch: got ({run_id}, {path_host}, {path_cohort}) != expected (*, {expected_host}, {expected_cohort_id})"
        )
    if not xdg_p.is_dir() or not cuda_p.is_dir():
        raise ValueError(f"Cache dirs must exist: xdg={xdg_p}, cuda={cuda_p}")
    xdg_n, xdg_sha = snapshot_cache_dir_leaves(xdg_p)
    cuda_n, cuda_sha = snapshot_cache_dir_leaves(cuda_p)
    if cache_role == "cohort_first_empty" and (
        xdg_n != 0 or cuda_n != 0 or xdg_sha != EMPTY_CACHE_TREE_SHA256 or cuda_sha != EMPTY_CACHE_TREE_SHA256
    ):
        raise ValueError(
            f"cohort_first_empty caches must start empty: xdg=({xdg_n},{xdg_sha[:12]}), cuda=({cuda_n},{cuda_sha[:12]})"
        )
    return xdg_p, cuda_p, xdg_n, cuda_n, xdg_sha, cuda_sha, run_id


@contextlib.contextmanager
def exclusive_gpu_lock(lock_dir: pathlib.Path, gpu_uuid: str) -> Iterator[pathlib.Path]:
    """Enforce strictly at most ONE benchmark cell per physical GPU via non-blocking fcntl.flock."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{gpu_uuid}.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"GPU {gpu_uuid} already locked by another Stage 4 cell ({lock_path})") from exc
        yield lock_path
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def validate_schedule_and_edges(
    cells: Sequence[Stage4CellSpec],
    edges: Sequence[Stage4EdgeSpec],
) -> None:
    """Validate strict Stage 4 execution order DAG, r2_drift post-intervention invariant, and edge bindings."""
    if not cells:
        raise ValueError("Empty planned_cells")
    orders = [c.execution_order for c in cells]
    if orders != list(range(len(cells))):
        raise ValueError("planned_cells must be strictly ordered 0..N-1 with zero gaps or duplicates")
    by_id: dict[str, Stage4CellSpec] = {}
    for c in cells:
        if c.cell_id in by_id:
            raise ValueError(f"Duplicate cell_id: {c.cell_id}")
        by_id[c.cell_id] = c

    # Enforce strict phase ordering on diphtheria: phase1a (S0 r0/r1) < phase1b (S1..S4) < phase1c (S0 r2_drift)
    p1a = [c.execution_order for c in cells if c.execution_phase == "phase1a_diphtheria_baseline"]
    p1b = [c.execution_order for c in cells if c.execution_phase == "phase1b_diphtheria_interventions"]
    p1c = [c.execution_order for c in cells if c.execution_phase == "phase1c_diphtheria_post_intervention_drift_screen"]
    if not (p1a and p1b and p1c):
        raise ValueError("Missing one of diphtheria phases phase1a/phase1b/phase1c")
    if max(p1a) >= min(p1b):
        raise ValueError(f"phase1a baseline ({max(p1a)}) must complete strictly before phase1b interventions ({min(p1b)})")
    if max(p1b) >= min(p1c):
        raise ValueError(f"phase1b interventions ({max(p1b)}) must complete strictly before phase1c r2_drift ({min(p1c)})")

    # Enforce every stack executes contiguously and cache cohorts never cross stacks, hosts, or phase1a/phase1c!
    seen_stacks: set[str] = set()
    prev_stack: str | None = None
    cohort_owner: dict[str, tuple[str, str, bool]] = {}
    cohort_seen_count: dict[str, int] = {}
    closed_cohorts: set[str] = set()
    prev_cohort: str | None = None
    for c in cells:
        key = f"{c.execution_phase}:{c.stack_id}"
        if key != prev_stack:
            if key in seen_stacks:
                raise ValueError(f"Non-contiguous stack execution in schedule for {key}")
            seen_stacks.add(key)
            prev_stack = key

        is_p1c = c.execution_phase == "phase1c_diphtheria_post_intervention_drift_screen"
        owner = (c.host, c.stack_id, is_p1c)
        if c.cache_cohort_id in cohort_owner and cohort_owner[c.cache_cohort_id] != owner:
            raise ValueError(
                f"Cross-stack/host/phase cache cohort reuse forbidden: {c.cache_cohort_id} "
                f"owned by {cohort_owner[c.cache_cohort_id]} vs {owner} on {c.cell_id}"
            )
        cohort_owner[c.cache_cohort_id] = owner
        if c.cache_cohort_id != prev_cohort:
            if c.cache_cohort_id in closed_cohorts:
                raise ValueError(f"Non-contiguous cache cohort {c.cache_cohort_id} on {c.cell_id}")
            if prev_cohort is not None:
                closed_cohorts.add(prev_cohort)
            prev_cohort = c.cache_cohort_id
        idx_in_cohort = cohort_seen_count.get(c.cache_cohort_id, 0)
        expected_role: CacheRoleId = "cohort_first_empty" if idx_in_cohort == 0 else "cohort_reuse"
        if c.cache_role != expected_role:
            raise ValueError(
                f"Cache role mismatch for {c.cell_id} (cohort {c.cache_cohort_id} idx={idx_in_cohort}): "
                f"got {c.cache_role!r}, expected {expected_role!r}"
            )
        cohort_seen_count[c.cache_cohort_id] = idx_in_cohort + 1

    # Validate all edge IDs & endpoints
    seen_edges: set[str] = set()
    for e in edges:
        if e.edge_id in seen_edges:
            raise ValueError(f"Duplicate edge_id: {e.edge_id}")
        seen_edges.add(e.edge_id)
        if e.cell_a not in by_id:
            raise ValueError(f"Edge {e.edge_id}: dangling cell_a {e.cell_a}")
        if e.cell_b is not None and e.cell_b not in by_id:
            raise ValueError(f"Edge {e.edge_id}: dangling cell_b {e.cell_b}")
        if e.stratum == "within_stack_baseline_drift_screen":
            ca = by_id[e.cell_a]
            assert e.cell_b is not None
            cb = by_id[e.cell_b]
            if cb.repeat != "r2_drift" or cb.execution_order <= max(p1b):
                raise ValueError(f"Drift edge {e.edge_id} does not point to post-intervention r2_drift")
            if ca.execution_order >= min(p1b):
                raise ValueError(f"Drift edge {e.edge_id} baseline cell_a is not in phase1a")


def limits_for_host(host: HostId) -> HostVramLimits:
    return HOST_VRAM_LIMITS[host]
