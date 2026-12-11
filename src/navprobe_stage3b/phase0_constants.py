"""Pinned constants, type aliases, and exact scene shape helpers for Stage 3B Phase 0."""

from __future__ import annotations

import re
from typing import Literal

from stage3_pkg.schema import SCENE_EXPECTED_SCHEMAS

CohortId = Literal["cu128"]
ArchSm = Literal["sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"]
Hpc3GpuModel = Literal["V100", "A30", "A100", "L40S", "RTX6000", "RTX_A2000_LOCAL"]
ProbeStageId = Literal["prelaunch", "synthetic", "witness_injection", "sharpa_wave", "unitree_g1_with_hands", "cupti"]

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ARCH_TO_INT: dict[ArchSm, int] = {
    "sm_70": 70,
    "sm_75": 75,
    "sm_80": 80,
    "sm_86": 86,
    "sm_89": 89,
    "sm_120": 120,
}

GPU_MODEL_EXPECTED_ARCH: dict[Hpc3GpuModel, ArchSm] = {
    "V100": "sm_70",
    "A30": "sm_80",
    "A100": "sm_80",
    "L40S": "sm_89",
    "RTX6000": "sm_120",
    "RTX_A2000_LOCAL": "sm_86",
}

GPU_MODEL_NAME_MARKERS: dict[Hpc3GpuModel, tuple[str, ...]] = {
    "V100": ("V100",),
    "A30": ("A30",),
    "A100": ("A100",),
    "L40S": ("L40S",),
    "RTX6000": ("RTX PRO 6000", "RTX 6000"),
    "RTX_A2000_LOCAL": ("RTX A2000",),
}

# Sampled measured VRAM and Warp pool guards (explicitly NOT an allocator cap).
GPU_MODEL_MIN_FREE_MIB: dict[Hpc3GpuModel, float] = {
    "V100": 12000.0,
    "A30": 18000.0,
    "A100": 60000.0,
    "L40S": 36000.0,
    "RTX6000": 72000.0,
    "RTX_A2000_LOCAL": 9000.0,
}
PHASE0_MAX_WARP_POOL_HIGHWATER_MIB: float = 4096.0

COHORT_PACKAGE_PINS: dict[CohortId, dict[str, str]] = {
    "cu128": {
        "warp-lang": "1.20.0+cu12",
        "mujoco-warp": "4.1.0",
        "mujoco": "4.1.0",
        "numpy": "2.5.5",
        "scipy": "1.18.1",
        "pydantic": "2.14.4",
        "cupti-python": "12.8.0",
        "navprobe-stage3b": "0.1.0",
    },
}

COHORT_EXPECTED_CUDART_MAJOR_MINOR: dict[CohortId, tuple[int, int]] = {
    "cu128": (12, 8),
}

PINNED_UPSTREAM_WHEEL_SHA256: dict[str, str] = {
    "warp_lang-1.20.0+cu12-py3-none-manylinux_2_28_x86_64.whl": (
        "85bca209cfc45db06ecbcc0cdb84cd5bf15da3db4a837de5fb78fdbc5be464fa"
    ),
    "mujoco_warp-4.1.0-py3-none-any.whl": (
        "246c9268f3fb35a2ab470ea7c7ed42a38260bb92a00ac23abdd07b3db5bec2b4"
    ),
}

PINNED_OVERLAY_UPSTREAM_HEADERS_SHA256: dict[str, str] = {
    "upstream_deterministic_cu": "e092c78963d32491dbb11c54e2730867c6e7bc33223a24076822960174719aa4",
    "upstream_deterministic_h": "ba1cb2d3b01217b5ce281688ee3f1619a1f42ad5ced9a141e4471b4c5c30245c",
    "upstream_warp_h": "0a0a671f671ad10f3ffb397e72a8ad67114ca52d15c4ac105a4a24e37ca1c1cc",
    "upstream_cuda_util_h": "d282ad70bd4433002a727fb1dcbb079c55756321e08875eadd04c4e20d839b65",
    "cccl_cub_version_cuh": "1b1f67ed96c35da0eaa5e548f323c6c0ebe51cdd425dee68deffed1dc96f68fb",
    "det_overlay_kernels_cuh": "e97e273cab6751c71ef4a99ff58933100c9060d3c67c186dcc8b2ce0d95448eb",
}

PINNED_STAGE3A_SCENE_CLOSURE_SHA256 = "b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4"
PINNED_STAGE3A_SCENE_CLOSURE_FILES = 194
EXPECTED_PROBE_SCENES: tuple[Literal["sharpa_wave", "unitree_g1_with_hands"], ...] = (
    "sharpa_wave",
    "unitree_g1_with_hands",
)


def is_hex64(value: str) -> bool:
    return bool(HEX64_RE.match(value))


def gpu_name_matches_model(gpu_model: Hpc3GpuModel, detected_gpu_name: str) -> bool:
    upper = detected_gpu_name.upper()
    return any(marker.upper() in upper for marker in GPU_MODEL_NAME_MARKERS[gpu_model])


def expected_trace_shapes(
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"], nworld: int, steps: int
) -> dict[str, tuple[int, int, int]]:
    spec = SCENE_EXPECTED_SCHEMAS[scene]
    n_frames = steps + 1
    return {
        "qpos": (n_frames, nworld, spec.nq),
        "qvel": (n_frames, nworld, spec.nv),
        "qacc": (n_frames, nworld, spec.nv),
        "qfrc_smooth": (n_frames, nworld, spec.nv),
        "qfrc_constraint": (n_frames, nworld, spec.nv),
        "qacc_warmstart": (n_frames, nworld, spec.nv),
        "sensordata": (n_frames, nworld, spec.nsensordata),
    }


def expected_trace_word_count(
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"], nworld: int, steps: int
) -> int:
    spec = SCENE_EXPECTED_SCHEMAS[scene]
    return (steps + 1) * nworld * (spec.nq + 5 * spec.nv + spec.nsensordata)


def parse_driver_major(driver_version: str) -> int:
    head = driver_version.strip().split(".", 1)[0]
    if not head.isdigit():
        raise ValueError(f"Invalid NVIDIA driver version string: {driver_version!r}")
    return int(head)
