"""Host GPU telemetry, explicit fail-closed libcudart cudaMemGetInfo, and provenance hash helpers."""

from __future__ import annotations

import ctypes
import hashlib
import os
import pathlib
import subprocess

import numpy as np
import warp as wp

from stage2_pkg.protocols import MjDataProto
from stage2_pkg.schema import NvidiaSmiSnapshot
from stage2_pkg.sim_fixtures import SIX_FIELDS


def query_nvidia_smi() -> NvidiaSmiSnapshot:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,uuid,driver_version,memory.total,memory.used,memory.free,clocks.sm,clocks.mem,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    line = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    pid = os.getpid()
    proc_mib: int | None = None
    p_out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    for pl in p_out.splitlines():
        pp = [x.strip() for x in pl.split(",")]
        if len(pp) >= 2 and pp[0].isdigit() and int(pp[0]) == pid and pp[1].isdigit():
            proc_mib = int(pp[1])
    pw = None if parts[9] in ("", "[N/A]", "N/A") else float(parts[9])
    return NvidiaSmiSnapshot(
        gpu_name=parts[0],
        gpu_uuid=parts[1],
        driver_version=parts[2],
        mem_total_mib=int(parts[3]),
        mem_used_mib=int(parts[4]),
        mem_free_mib=int(parts[5]),
        clock_sm_mhz=int(parts[6]),
        clock_mem_mhz=int(parts[7]),
        temp_c=int(parts[8]),
        power_w=pw,
        process_vram_mib=proc_mib,
    )


def load_libcudart() -> ctypes.CDLL:
    """Explicitly load libcudart.so; fail closed if absent (no silent nvidia-smi fallback)."""
    for cand in (
        pathlib.Path("/usr/lib/libcudart.so"),
        *sorted(pathlib.Path("/nix/store").glob("*cuda_cudart-13.2.51/lib/libcudart.so")),
    ):
        if cand.exists():
            return ctypes.CDLL(str(cand))
    raise RuntimeError("libcudart.so not found; cannot query cudaMemGetInfo (fail-closed, no fallback)")


def cuda_mem_info_mib(cudart: ctypes.CDLL | None = None) -> tuple[float, float]:
    lib = cudart if cudart is not None else load_libcudart()
    free_b = ctypes.c_size_t(0)
    tot_b = ctypes.c_size_t(0)
    lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    lib.cudaMemGetInfo.restype = ctypes.c_int
    rc = int(lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b)))
    if rc != 0 or tot_b.value == 0:
        raise RuntimeError(f"cudaMemGetInfo failed rc={rc} total={tot_b.value} (fail-closed)")
    return free_b.value / (1024.0 * 1024.0), tot_b.value / (1024.0 * 1024.0)


def active_warp_gpu_uuid() -> str:
    dev = wp.get_device("cuda:0")
    raw_uuid: object = getattr(dev, "uuid", "")
    s = str(raw_uuid).strip()
    if not s:
        raise RuntimeError("Warp cuda:0 device returned empty GPU UUID (fail-closed)")
    if not s.startswith("GPU-"):
        return f"GPU-{s}"
    return s


def gpu_uuids_match(active_uuid: str, smi_uuid: str) -> bool:
    """Fail-closed GPU UUID match: empty active or smi UUID always returns False."""
    a = active_uuid.strip()
    b = smi_uuid.strip()
    return bool(a) and bool(b) and (a.lower() == b.lower())


def installed_package_version(dist_name: str) -> str:
    """Resolve installed distribution version strictly from package metadata (no fabricated fallback)."""
    import importlib.metadata

    ver = importlib.metadata.version(dist_name).strip()
    if not ver:
        raise RuntimeError(f"Empty package metadata version for {dist_name!r}")
    return ver


def final_six_field_sha256(d: MjDataProto) -> str:
    h = hashlib.sha256()
    for f in SIX_FIELDS:
        arr = np.ascontiguousarray(getattr(d, f).numpy(), dtype=np.float32)
        h.update(arr.tobytes())
    return h.hexdigest()


def collect_harness_hashes() -> dict[str, str]:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pkg_dir.glob("*.py"))}
