"""Hardened Stage 3B Phase 1 runtime helpers (V3-3): telemetry, cache isolation, ladder, VRAM, inputs."""

from __future__ import annotations

import datetime
import hashlib
import math
import pathlib
import subprocess
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_schema import Phase1VramGuardProfile
from navprobe_stage3b.phase1_types import (
    SCENE_FIELD_DIMS,
    ExecutionLadderStage,
    Phase1GpuTelemetrySnapshot,
    SceneId,
    SlurmRestartCountSource,
    StrictPhase1Model,
    VramGuardPhase,
)

ALLOWED_FREE_PARTITIONS: frozenset[str] = frozenset({"free-gpu", "free-gpu32"})

LADDER_ORDER: tuple[ExecutionLadderStage, ...] = (
    "ladder_n1",
    "ladder_n9",
    "ladder_n64",
    "ladder_large",
    "ladder_timing",
)

SCENE_NU: dict[SceneId, int] = {
    "sharpa_wave": 28,
    "unitree_g1_with_hands": 43,
}

# Documented tolerance for nvidia-smi memory.used + memory.free vs memory.total (ECC/reserved MiB)
VRAM_SUM_TOLERANCE_MIN_MIB: float = 256.0
VRAM_SUM_TOLERANCE_REL: float = 0.05


class Phase1VramCheckVerdict(StrictPhase1Model):
    passed: bool
    profile_id: str
    phase: VramGuardPhase
    free_mib: float
    pool_highwater_mib: float
    pool_highwater_source: str
    reasons: tuple[str, ...]


class FrozenInputBundle(StrictPhase1Model):
    bundle_path: str
    bundle_sha256: str
    scene: SceneId
    nworld: int
    steps: int
    logical_env_ids: tuple[int, ...]
    qpos0_sha256: str
    qvel0_sha256: str
    ctrl_seq_sha256: str


def _parse_opt_int(raw: str) -> tuple[int | None, bool]:
    """Parse optional integer telemetry; returns (value_or_None, malformed_flag)."""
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
    """Parse optional float telemetry; returns (value_or_None, malformed_flag)."""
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


def parse_nvidia_smi_telemetry_csv(
    csv_line: str,
    expected_gpu_uuid: str,
    captured_utc_iso: str,
) -> Phase1GpuTelemetrySnapshot:
    """Parse and strictly range-validate one nvidia-smi CSV row (V3-3)."""
    if not expected_gpu_uuid.strip():
        return Phase1GpuTelemetrySnapshot(
            captured_utc_iso=captured_utc_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_total_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error="empty_expected_gpu_uuid",
        )

    parts = [p.strip() for p in csv_line.strip().split(",")]
    if len(parts) != 9:
        return Phase1GpuTelemetrySnapshot(
            captured_utc_iso=captured_utc_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_total_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"expected_9_csv_fields_got_{len(parts)}",
        )

    gpu_uuid = parts[0]
    sm_clk, sm_bad = _parse_opt_int(parts[1])
    mem_clk, mc_bad = _parse_opt_int(parts[2])
    temp_c, t_bad = _parse_opt_int(parts[3])
    power_w, p_bad = _parse_opt_float(parts[4])
    util_pct, u_bad = _parse_opt_int(parts[5])
    mem_used, mu_bad = _parse_opt_float(parts[6])
    mem_free, mf_bad = _parse_opt_float(parts[7])
    mem_total, mt_bad = _parse_opt_float(parts[8])

    unavailable: list[str] = []
    for fname, fval in (
        ("sm_clock_mhz", sm_clk),
        ("mem_clock_mhz", mem_clk),
        ("temp_c", temp_c),
        ("power_w", power_w),
        ("gpu_util_pct", util_pct),
        ("mem_used_mib", mem_used),
        ("mem_free_mib", mem_free),
        ("mem_total_mib", mem_total),
    ):
        if fval is None:
            unavailable.append(fname)

    errs: list[str] = []
    if not gpu_uuid or gpu_uuid != expected_gpu_uuid:
        errs.append(f"gpu_uuid_mismatch:{gpu_uuid}!={expected_gpu_uuid}")
    if any((sm_bad, mc_bad, t_bad, p_bad, u_bad, mu_bad, mf_bad, mt_bad)):
        errs.append("malformed_or_nonfinite_telemetry_field")
    if mem_used is None or mem_free is None or mem_total is None:
        errs.append("required_vram_fields_unavailable")
    else:
        if mem_total <= 0.0 or mem_used < 0.0 or mem_free < 0.0:
            errs.append(f"negative_or_nonpositive_vram:used={mem_used},free={mem_free},total={mem_total}")
        elif mem_used > mem_total or mem_free > mem_total:
            errs.append(f"vram_exceeds_total:used={mem_used},free={mem_free},total={mem_total}")
        else:
            tol = max(VRAM_SUM_TOLERANCE_MIN_MIB, VRAM_SUM_TOLERANCE_REL * mem_total)
            if abs((mem_used + mem_free) - mem_total) > tol:
                errs.append(f"vram_sum_inconsistent:used+free={mem_used + mem_free:.1f},total={mem_total:.1f}")

    if sm_clk is not None and sm_clk < 0:
        errs.append(f"negative_sm_clock:{sm_clk}")
    if mem_clk is not None and mem_clk < 0:
        errs.append(f"negative_mem_clock:{mem_clk}")
    if temp_c is not None and not (0 <= temp_c <= 130):
        errs.append(f"out_of_range_temp_c:{temp_c}")
    if power_w is not None and power_w < 0.0:
        errs.append(f"negative_power_w:{power_w}")
    if util_pct is not None and not (0 <= util_pct <= 100):
        errs.append(f"out_of_range_util_pct:{util_pct}")

    return Phase1GpuTelemetrySnapshot(
        captured_utc_iso=captured_utc_iso,
        gpu_uuid=gpu_uuid,
        sm_clock_mhz=sm_clk,
        mem_clock_mhz=mem_clk,
        temp_c=temp_c,
        power_w=power_w,
        gpu_util_pct=util_pct,
        mem_used_mib=mem_used,
        mem_free_mib=mem_free,
        mem_total_mib=mem_total,
        telemetry_ok=(len(errs) == 0),
        unavailable_fields=tuple(unavailable),
        error=";".join(errs),
    )


def capture_gpu_telemetry_snapshot(expected_gpu_uuid: str) -> Phase1GpuTelemetrySnapshot:
    """Query nvidia-smi for point-in-time clocks, temperature, power, utilization, and VRAM."""
    now_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    cmd = [
        "nvidia-smi",
        f"--id={expected_gpu_uuid}",
        "--query-gpu=uuid,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return Phase1GpuTelemetrySnapshot(
            captured_utc_iso=now_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_total_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"nvidia_smi_exec_failed:{type(exc).__name__}:{exc}",
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        return Phase1GpuTelemetrySnapshot(
            captured_utc_iso=now_iso,
            gpu_uuid="",
            sm_clock_mhz=None,
            mem_clock_mhz=None,
            temp_c=None,
            power_w=None,
            gpu_util_pct=None,
            mem_used_mib=None,
            mem_free_mib=None,
            mem_total_mib=None,
            telemetry_ok=False,
            unavailable_fields=("all",),
            error=f"nvidia_smi_rc_{proc.returncode}:{proc.stderr.strip()}",
        )
    first_line = proc.stdout.strip().splitlines()[0]
    return parse_nvidia_smi_telemetry_csv(first_line, expected_gpu_uuid, now_iso)


def verify_job_local_cache_isolation(
    *,
    tmpdir: pathlib.Path,
    xdg_cache_home: pathlib.Path,
    cuda_cache_path: pathlib.Path,
    require_initial_empty: bool = True,
) -> tuple[int, int]:
    """Verify BOTH XDG_CACHE_HOME and CUDA_CACHE_PATH exist under TMPDIR (and start empty at job start) (V3-3)."""
    if not tmpdir.is_dir():
        raise ValueError(f"TMPDIR does not exist as a directory: {tmpdir}")
    tmp_res = tmpdir.resolve()
    xdg_res = xdg_cache_home.resolve()
    cuda_res = cuda_cache_path.resolve()
    if not xdg_res.is_relative_to(tmp_res):
        raise ValueError(f"XDG_CACHE_HOME ({xdg_res}) must reside under TMPDIR ({tmp_res})")
    if not cuda_res.is_relative_to(tmp_res):
        raise ValueError(f"CUDA_CACHE_PATH ({cuda_res}) must reside under TMPDIR ({tmp_res})")
    if not xdg_res.is_dir():
        raise ValueError(f"XDG_CACHE_HOME does not exist as a directory: {xdg_res}")
    if not cuda_res.is_dir():
        raise ValueError(f"CUDA_CACHE_PATH does not exist as a directory: {cuda_res}")
    xdg_entries = list(xdg_res.iterdir())
    cuda_entries = list(cuda_res.iterdir())
    if require_initial_empty:
        if len(xdg_entries) != 0:
            raise ValueError(f"XDG_CACHE_HOME must start empty at job start, found {len(xdg_entries)} entries")
        if len(cuda_entries) != 0:
            raise ValueError(f"CUDA_CACHE_PATH must start empty at job start, found {len(cuda_entries)} entries")
    return len(xdg_entries), len(cuda_entries)


def verify_effective_env_cache_isolation(
    *,
    env: Mapping[str, str],
    expected_xdg_cache_home: pathlib.Path | None = None,
    expected_cuda_cache_path: pathlib.Path | None = None,
    require_initial_empty: bool = True,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, int, int]:
    """Bind effective process environment TMPDIR/XDG_CACHE_HOME/CUDA_CACHE_PATH to verified job-local dirs (V4-2)."""
    raw_tmp = env.get("TMPDIR", "").strip()
    raw_xdg = env.get("XDG_CACHE_HOME", "").strip()
    raw_cuda = env.get("CUDA_CACHE_PATH", "").strip()
    if not raw_tmp or not raw_xdg or not raw_cuda:
        raise ValueError(
            f"Missing required job-local cache env vars: TMPDIR={raw_tmp!r}, "
            f"XDG_CACHE_HOME={raw_xdg!r}, CUDA_CACHE_PATH={raw_cuda!r}"
        )
    tmp_p = pathlib.Path(raw_tmp).resolve()
    xdg_p = pathlib.Path(raw_xdg).resolve()
    cuda_p = pathlib.Path(raw_cuda).resolve()
    if expected_xdg_cache_home is not None and xdg_p != expected_xdg_cache_home.resolve():
        raise ValueError(f"Effective XDG_CACHE_HOME ({xdg_p}) != requested ({expected_xdg_cache_home.resolve()})")
    if expected_cuda_cache_path is not None and cuda_p != expected_cuda_cache_path.resolve():
        raise ValueError(f"Effective CUDA_CACHE_PATH ({cuda_p}) != requested ({expected_cuda_cache_path.resolve()})")
    xdg_n, cuda_n = verify_job_local_cache_isolation(
        tmpdir=tmp_p, xdg_cache_home=xdg_p, cuda_cache_path=cuda_p, require_initial_empty=require_initial_empty
    )
    return tmp_p, xdg_p, cuda_p, xdg_n, cuda_n


def inventory_directory(root: pathlib.Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) under root without mutating anything."""
    if not root.is_dir():
        return 0, 0
    file_count = 0
    total_bytes = 0
    for p in root.rglob("*"):
        if p.is_file():
            file_count += 1
            total_bytes += int(p.stat().st_size)
    return file_count, total_bytes


def enforce_execution_ladder(
    completed_stages: set[ExecutionLadderStage],
    target_stage: ExecutionLadderStage,
) -> None:
    """Refuse to advance to target_stage unless all earlier execution ladder stages have passed."""
    idx = LADDER_ORDER.index(target_stage)
    missing = [s for s in LADDER_ORDER[:idx] if s not in completed_stages]
    if missing:
        raise RuntimeError(f"Execution ladder violation: cannot run {target_stage} before passing {missing}")


def select_vram_profile_for_node(
    gpu_model: Hpc3GpuModel,
    total_vram_mib: float,
    profiles: tuple[Phase1VramGuardProfile, ...],
) -> Phase1VramGuardProfile:
    """Select matching Phase 1 VRAM guard profile (separating A100 40 vs 80 GiB; preserves clearance_status)."""
    if not math.isfinite(total_vram_mib) or total_vram_mib <= 0.0:
        raise ValueError(f"total_vram_mib must be finite and positive, got {total_vram_mib}")
    matches = [p for p in profiles if p.gpu_model == gpu_model]
    if not matches:
        raise ValueError(f"No Phase 1 VRAM guard profile defined for {gpu_model}")
    if len(matches) == 1:
        return matches[0]
    target_class = 80 if total_vram_mib >= 60000.0 else 40
    for p in matches:
        if p.vram_class_gib == target_class:
            return p
    raise ValueError(f"No {gpu_model} profile matching {total_vram_mib:.1f} MiB VRAM class ({target_class} GiB)")


def evaluate_phase1_vram_guard(
    *,
    profile: Phase1VramGuardProfile,
    phase: str,
    free_mib: float,
    pool_highwater_mib: float,
    pool_highwater_source: str = "wp.get_mempool_used_mem_high",
) -> Phase1VramCheckVerdict:
    """Evaluate discrete pre/post sampled VRAM and Warp pool stop-guards; fail closed on unavailable pool (V6-1)."""
    if phase == "prelaunch":
        phase_lit: VramGuardPhase = "prelaunch"
    elif phase == "post_cell":
        phase_lit = "post_cell"
    else:
        raise ValueError(f"Unknown VRAM guard phase {phase!r}; expected 'prelaunch' or 'post_cell'")
    reasons: list[str] = []
    if not math.isfinite(free_mib) or free_mib < 0.0:
        reasons.append(f"invalid_free_mib:{free_mib}")
    src_clean = pool_highwater_source.strip()
    if not src_clean or src_clean == "unavailable":
        reasons.append(f"wp_pool_highwater_unavailable:{src_clean or 'empty'}")
    if not math.isfinite(pool_highwater_mib) or pool_highwater_mib < 0.0:
        reasons.append(f"invalid_pool_highwater_mib:{pool_highwater_mib}")
    if math.isfinite(free_mib) and free_mib >= 0.0:
        if phase_lit == "prelaunch" and free_mib < profile.preflight_min_free_mib:
            reasons.append(f"preflight_free_{free_mib:.1f}<{profile.preflight_min_free_mib:.1f}")
        elif phase_lit == "post_cell" and free_mib < profile.post_cell_min_free_mib:
            reasons.append(f"post_free_{free_mib:.1f}<{profile.post_cell_min_free_mib:.1f}")
    if math.isfinite(pool_highwater_mib) and pool_highwater_mib > profile.pool_stop_limit_mib:
        reasons.append(f"pool_highwater_{pool_highwater_mib:.1f}>{profile.pool_stop_limit_mib:.1f}")
    return Phase1VramCheckVerdict(
        passed=(len(reasons) == 0),
        profile_id=profile.profile_id,
        phase=phase_lit,
        free_mib=free_mib,
        pool_highwater_mib=pool_highwater_mib,
        pool_highwater_source=src_clean or "unavailable",
        reasons=tuple(reasons),
    )


def verify_frozen_input_bundle(
    bundle_path: pathlib.Path,
    expected_bundle_sha256: str,
    *,
    scene: SceneId,
    nworld: int,
    steps: int,
    expected_logical_env_ids: tuple[int, ...],
) -> FrozenInputBundle:
    """Strictly verify frozen raw float32 input bundle (qpos0, qvel0, ctrl_seq, logical_env_ids)."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Frozen input bundle missing: {bundle_path}")
    actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if actual_sha != expected_bundle_sha256:
        raise ValueError(f"Input bundle SHA-256 mismatch: {actual_sha} != {expected_bundle_sha256}")

    nq = SCENE_FIELD_DIMS[scene]["qpos"]
    nv = SCENE_FIELD_DIMS[scene]["qvel"]
    nu = SCENE_NU[scene]

    with np.load(str(bundle_path), allow_pickle=False) as z:
        required = {"qpos0", "qvel0", "ctrl_seq", "logical_env_ids"}
        got = set(z.files)
        if got != required:
            raise ValueError(f"Frozen input bundle keys mismatch: got {sorted(got)}, expected {sorted(required)}")
        qpos0: NDArray[np.float32] = np.ascontiguousarray(z["qpos0"])
        qvel0: NDArray[np.float32] = np.ascontiguousarray(z["qvel0"])
        ctrl_seq: NDArray[np.float32] = np.ascontiguousarray(z["ctrl_seq"])
        logical_ids: NDArray[np.int32] = np.ascontiguousarray(z["logical_env_ids"])

    if qpos0.dtype != np.dtype("<f4") or qpos0.shape != (nworld, nq):
        raise ValueError(f"qpos0 invalid: shape={qpos0.shape} dtype={qpos0.dtype}")
    if qvel0.dtype != np.dtype("<f4") or qvel0.shape != (nworld, nv):
        raise ValueError(f"qvel0 invalid: shape={qvel0.shape} dtype={qvel0.dtype}")
    if ctrl_seq.dtype != np.dtype("<f4") or ctrl_seq.shape != (steps, nworld, nu):
        raise ValueError(f"ctrl_seq invalid: shape={ctrl_seq.shape} dtype={ctrl_seq.dtype}")
    if logical_ids.dtype != np.dtype("<i4") or tuple(int(x) for x in logical_ids.tolist()) != expected_logical_env_ids:
        raise ValueError(f"logical_env_ids mismatch: got {logical_ids.tolist()} vs {list(expected_logical_env_ids)}")
    if not (bool(np.all(np.isfinite(qpos0))) and bool(np.all(np.isfinite(qvel0))) and bool(np.all(np.isfinite(ctrl_seq)))):
        raise ValueError("Non-finite values in frozen input bundle")

    return FrozenInputBundle(
        bundle_path=str(bundle_path),
        bundle_sha256=actual_sha,
        scene=scene,
        nworld=nworld,
        steps=steps,
        logical_env_ids=expected_logical_env_ids,
        qpos0_sha256=hashlib.sha256(qpos0.tobytes()).hexdigest(),
        qvel0_sha256=hashlib.sha256(qvel0.tobytes()).hexdigest(),
        ctrl_seq_sha256=hashlib.sha256(ctrl_seq.tobytes()).hexdigest(),
    )


def parse_strict_slurm_restart_count(
    env: Mapping[str, str], *, require_slurm: bool
) -> tuple[int, str | None, SlurmRestartCountSource]:
    """Parse SLURM_RESTART_COUNT strictly; accept absent ONLY with validated Slurm job context (Option B)."""
    if "SLURM_RESTART_COUNT" not in env:
        if not require_slurm:
            return 0, None, "non_slurm_local_default"
        jid = env.get("SLURM_JOB_ID", "").strip()
        part = env.get("SLURM_JOB_PARTITION", "").strip()
        nodes = env.get("SLURM_NODELIST", "").strip()
        if not (jid.isdigit() and part in ALLOWED_FREE_PARTITIONS and nodes and nodes != "local"):
            raise RuntimeError(f"Absent SLURM_RESTART_COUNT without validated Slurm context (id={jid!r},part={part!r},nodes={nodes!r})")
        return 0, None, "absent_in_slurm_env_verify_via_sacct"
    raw = env["SLURM_RESTART_COUNT"]
    if not raw.strip():
        raise RuntimeError(f"Empty or whitespace SLURM_RESTART_COUNT={raw!r}")
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"Malformed SLURM_RESTART_COUNT={raw!r}") from exc
    if val != 0:
        raise RuntimeError(f"Refusing nonzero SLURM_RESTART_COUNT={val}")
    return val, raw, "env_explicit"
