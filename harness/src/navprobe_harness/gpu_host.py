"""The measurement GPU as the host sees it: nvidia-smi field parsing, resident compute processes, and the one-run lock."""

from __future__ import annotations

import contextlib
import fcntl
import math
import pathlib
import subprocess
from collections.abc import Iterator, Mapping

from pydantic import BaseModel, ConfigDict, Field

# Largest gap allowed between nvidia-smi's used + free + reserved MiB and its total.
VRAM_ACCOUNTING_TOLERANCE_MIB: float = 16.0

# NixOS NVIDIA driver library directory providing libcuda.so.1 to non-FHS Python interpreters.
DEFAULT_OPENGL_DRIVER_LIB_DIR: pathlib.Path = pathlib.Path("/run/opengl-driver/lib")

_UNAVAILABLE = ("N/A", "[N/A]", "[NOT SUPPORTED]")


def append_opengl_driver_lib_dir(
    env: Mapping[str, str],
    *,
    opengl_driver_lib_dir: pathlib.Path = DEFAULT_OPENGL_DRIVER_LIB_DIR,
) -> dict[str, str]:
    """Return a copy of env with opengl_driver_lib_dir appended to LD_LIBRARY_PATH iff libcuda.so.1 exists there."""
    out = dict(env)
    if (opengl_driver_lib_dir / "libcuda.so.1").is_file():
        driver_dir_str = str(opengl_driver_lib_dir)
        existing = [p for p in out.get("LD_LIBRARY_PATH", "").split(":") if p]
        if driver_dir_str not in existing:
            existing.append(driver_dir_str)
            out["LD_LIBRARY_PATH"] = ":".join(existing)
    return out


def parse_optional_int(raw: str) -> tuple[int | None, bool]:
    """An nvidia-smi integer field: (value, malformed); an unavailable field is (None, False)."""
    s = raw.strip()
    if not s or s.upper() in _UNAVAILABLE:
        return None, False
    try:
        val = float(s)
        if not math.isfinite(val):
            return None, True
        return round(val), False
    except (ValueError, OverflowError):
        return None, True


def parse_optional_float(raw: str) -> tuple[float | None, bool]:
    """An nvidia-smi float field: (value, malformed); an unavailable field is (None, False)."""
    s = raw.strip()
    if not s or s.upper() in _UNAVAILABLE:
        return None, False
    try:
        val = float(s)
        if not math.isfinite(val):
            return None, True
        return val, False
    except (ValueError, OverflowError):
        return None, True


class ResidentComputeProcess(BaseModel):
    """One live GPU compute process reported by nvidia-smi --query-compute-apps."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    pid: int = Field(ge=0)
    process_name: str
    used_memory_mib: float | None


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
        pid_v, pid_bad = parse_optional_int(parts[0])
        mem_v, _ = parse_optional_float(parts[2])
        if pid_v is not None and not pid_bad:
            rows.append(ResidentComputeProcess(pid=pid_v, process_name=parts[1], used_memory_mib=mem_v))
    return tuple(rows)


@contextlib.contextmanager
def exclusive_gpu_lock(lock_dir: pathlib.Path, gpu_uuid: str) -> Iterator[pathlib.Path]:
    """Enforce at most one measurement process per physical GPU via a non-blocking fcntl.flock."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{gpu_uuid}.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"GPU {gpu_uuid} already locked by another measurement process ({lock_path})") from exc
        yield lock_path
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()
