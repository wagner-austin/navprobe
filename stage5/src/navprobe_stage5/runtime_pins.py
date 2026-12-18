"""Fail-closed live GPU runtime pin validation (CPU and explicit CUDA modes) and loaded-library hashing."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import pathlib
import sys

from navprobe_harness.runtime_probe import PROC_SELF_MAPS

from navprobe_stage5.cuda_extension_schema import LearnerDeviceMode
from navprobe_stage5.schema import RuntimePins, VariantId

_RUNTIME_LIBRARY_HASH_TOKENS = (
    "libcuda",
    "libnvrtc",
    "libcudart",
    "cublas",
    "cudnn",
    "warp.so",
    "libwarp_det_overlay",
    "torch",
    "nvidia",
)


def collect_loaded_runtime_library_hashes(
    maps_path: pathlib.Path = PROC_SELF_MAPS,
) -> dict[str, str]:
    """Hash every mapped Warp, overlay, CUDA, cuBLAS, cuDNN, NVRTC, and PyTorch shared library."""
    if not maps_path.is_file():
        return {}
    found_paths: set[pathlib.Path] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        raw_path = parts[-1]
        if not raw_path.startswith("/"):
            continue
        low = raw_path.lower()
        if ".so" not in pathlib.Path(raw_path).name:
            continue
        if any(tok in low for tok in _RUNTIME_LIBRARY_HASH_TOKENS):
            p = pathlib.Path(raw_path)
            if p.is_file():
                found_paths.add(p)
    out: dict[str, str] = {}
    for p in sorted(found_paths, key=str):
        with p.open("rb") as stream:
            out[str(p)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return out


def verify_live_gpu_runtime_pins(
    *,
    pins: RuntimePins,
    variant: VariantId,
    expected_driver_version: str,
    live_driver: str,
    live_tk: int,
    live_nvrtc: str,
    loaded_maps: tuple[str, ...],
    venv_root: pathlib.Path,
    learner_device: LearnerDeviceMode = "cpu",
    expected_torch_version: str | None = None,
    expected_torch_cuda_version: str | None = None,
    expected_cublas_workspace_config: str | None = None,
    torch_version_override: str | None = None,
    torch_cuda_available_override: bool | None = None,
    torch_cuda_version_override: str | None = None,
    cublas_workspace_env_override: str | None = None,
) -> None:
    """Fail-closed live assertion of Python, package, Torch mode, Warp CUDA/NVRTC, and loaded shared-library pins."""
    py_ver = sys.version.splitlines()[0]
    if not py_ver.startswith(pins.python_version_prefix):
        raise RuntimeError(
            f"Python version {py_ver!r} != expected prefix {pins.python_version_prefix!r}"
        )
    if live_driver != expected_driver_version:
        raise RuntimeError(f"Live driver {live_driver!r} != expected {expected_driver_version!r}")
    for pkg, exp_v in (
        ("mujoco", pins.mujoco_version),
        ("mujoco-warp", pins.mujoco_warp_version),
        ("warp-lang", pins.warp_version),
        ("numpy", pins.numpy_version),
    ):
        got_v = importlib.metadata.version(pkg)
        if got_v != exp_v:
            raise RuntimeError(f"Installed {pkg}=={got_v} != pinned {exp_v}")

    if (
        torch_version_override is not None
        and torch_cuda_available_override is not None
    ):
        actual_torch_ver = torch_version_override
        actual_cuda_avail = torch_cuda_available_override
        actual_torch_cuda_ver = torch_cuda_version_override
    else:
        import torch

        actual_torch_ver = str(torch.__version__)
        actual_cuda_avail = bool(torch.cuda.is_available())
        actual_torch_cuda_ver = None if torch.version.cuda is None else str(torch.version.cuda)

    if learner_device == "cpu":
        target_torch_ver = expected_torch_version if expected_torch_version is not None else pins.torch_version
        if actual_torch_ver != target_torch_ver:
            raise RuntimeError(f"torch.__version__={actual_torch_ver!r} != pinned {target_torch_ver!r}")
        if actual_cuda_avail:
            raise RuntimeError(
                "Live GPU worker requires CPU-only PyTorch (torch.cuda.is_available() must be False)"
            )
    else:
        if not expected_torch_version or not expected_torch_cuda_version:
            raise RuntimeError(
                "Explicit CUDA learner mode requires expected_torch_version and expected_torch_cuda_version"
            )
        if actual_torch_ver != expected_torch_version:
            raise RuntimeError(
                f"CUDA learner torch.__version__={actual_torch_ver!r} != pinned {expected_torch_version!r}"
            )
        if not actual_cuda_avail:
            raise RuntimeError(
                "Explicit CUDA learner mode requires torch.cuda.is_available() == True"
            )
        if actual_torch_cuda_ver != expected_torch_cuda_version:
            raise RuntimeError(
                f"CUDA learner torch.version.cuda={actual_torch_cuda_ver!r} "
                f"!= pinned {expected_torch_cuda_version!r}"
            )
        if expected_cublas_workspace_config is not None:
            got_cublas = (
                cublas_workspace_env_override
                if cublas_workspace_env_override is not None
                else os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            )
            if got_cublas != expected_cublas_workspace_config:
                raise RuntimeError(
                    f"CUBLAS_WORKSPACE_CONFIG={got_cublas!r} "
                    f"!= required {expected_cublas_workspace_config!r}"
                )

    if live_tk != pins.warp_cuda_toolkit_version:
        raise RuntimeError(
            f"Live Warp CUDA toolkit {live_tk} != pinned {pins.warp_cuda_toolkit_version}"
        )
    if not live_nvrtc or live_nvrtc != pins.warp_nvrtc_version:
        raise RuntimeError(f"Live NVRTC {live_nvrtc!r} != pinned {pins.warp_nvrtc_version!r}")
    if not loaded_maps:
        raise RuntimeError("Empty loaded_cuda_nvrtc_maps in live GPU worker")
    if not any(f"libcuda.so.{expected_driver_version}" in m for m in loaded_maps):
        raise RuntimeError(
            f"Expected libcuda.so.{expected_driver_version} not found in loaded maps: {loaded_maps}"
        )
    if not any(m.startswith(str(venv_root)) and m.endswith("warp.so") for m in loaded_maps):
        raise RuntimeError(
            f"Expected venv warp.so under {venv_root} not found in loaded maps: {loaded_maps}"
        )
    has_overlay = any("libwarp_det_overlay" in m for m in loaded_maps)
    if variant == "ALL_PR" and not has_overlay:
        raise RuntimeError("ALL_PR missing libwarp_det_overlay in loaded maps")
    if variant != "ALL_PR" and has_overlay:
        raise RuntimeError(f"Non-PR variant {variant} unexpectedly loaded libwarp_det_overlay")
