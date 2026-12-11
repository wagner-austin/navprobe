"""Strict Pydantic v2 schemas and pinned constants for Stage 3B Phase 0 builds and capability probes."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CohortId = Literal["cu128", "cu134"]
ArchSm = Literal["sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"]
Hpc3GpuModel = Literal["V100", "A30", "A100", "L40S", "RTX6000", "RTX_A2000_LOCAL"]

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

COHORT_PACKAGE_PINS: dict[CohortId, dict[str, str]] = {
    "cu128": {
        "warp-lang": "1.20.0+cu12",
        "mujoco-warp": "4.1.0",
        "mujoco": "4.1.0",
        "numpy": "2.5.5",
        "scipy": "1.18.1",
        "pydantic": "2.14.4",
        "cupti-python": "12.8.0",
    },
    "cu134": {
        "warp-lang": "1.20.0",
        "mujoco-warp": "4.1.0",
        "mujoco": "4.1.0",
        "numpy": "2.5.5",
        "pydantic": "2.14.4",
        "cupti-python": "13.5.0",
    },
}

COHORT_EXPECTED_CUDART_MAJOR_MINOR: dict[CohortId, tuple[int, int]] = {
    "cu128": (12, 8),
    "cu134": (13, 2),
}

PINNED_UPSTREAM_WHEEL_SHA256: dict[str, str] = {
    "warp_lang-1.20.0+cu12-py3-none-manylinux_2_28_x86_64.whl": (
        "85bca209cfc45db06ecbcc0cdb84cd5bf15da3db4a837de5fb78fdbc5be464fa"
    ),
    "warp_lang-1.20.0-py3-none-manylinux_2_28_x86_64.whl": (
        "18ac0c593fbb9f2686639daf7919f5fbbdb267800799193a279b760c3cba2ef0"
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
PINNED_STAGE3A_T350_CKPT_SHA256 = "ac59348e4e7d7441f95a4eb9ee76798529780d550892472842f61e32e131c6b6"
PINNED_STAGE3A_T350_AUDIT_SHA256 = "62e0f30c2beda90ac986b29bb44e6ac328b5a5b2f035508c01149941ce26e3e3"


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class VramReading(StrictModel):
    telemetry_ok: bool
    source: str
    expected_gpu_uuid: str
    gpu_uuid: str
    gpu_name: str
    driver_version: str
    total_mib: float
    used_mib: float
    free_mib: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> VramReading:
        if not self.telemetry_ok:
            return self
        if not (
            self.gpu_uuid.startswith("GPU-")
            and self.gpu_uuid == self.expected_gpu_uuid
            and bool(self.gpu_name.strip())
            and bool(self.driver_version.strip())
        ):
            raise ValueError("telemetry_ok=True requires matching GPU UUID, gpu_name, and driver_version")
        if not (
            math.isfinite(self.total_mib)
            and math.isfinite(self.used_mib)
            and math.isfinite(self.free_mib)
            and self.total_mib > 0.0
            and 0.0 <= self.used_mib <= self.total_mib
            and 0.0 <= self.free_mib <= self.total_mib
        ):
            raise ValueError("telemetry_ok=True requires finite, bounded VRAM readings")
        return self


class SlurmNodeContext(StrictModel):
    hostname: str
    slurm_job_id: str
    slurm_partition: str
    slurm_nodelist: str
    slurm_job_qos: str
    cuda_visible_devices: str
    tmpdir: str
    container_image_path: str
    container_image_sha256: str


class OverlayBuildReceipt(StrictModel):
    schema_version: Literal[1] = 1
    cohort: CohortId
    target_arch: ArchSm
    target_arch_int: int
    abi_version: Literal[2] = 2
    compiled_arch_symbol: int
    cudart_version_symbol: int
    warp_commit: str
    cccl_commit: str
    nvcc_path: str
    nvcc_version: str
    gxx_version: str
    command: list[str]
    dep_command: list[str]
    inputs_sha256: dict[str, str]
    included_header_count: int = Field(gt=0)
    included_closure_digest_sha256: str
    output_so_name: str
    output_so_sha256: str
    output_so_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_arch_symbols(self) -> OverlayBuildReceipt:
        expected_int = ARCH_TO_INT[self.target_arch]
        if self.target_arch_int != expected_int or self.compiled_arch_symbol != expected_int:
            raise ValueError(
                f"Overlay compiled arch mismatch: target={self.target_arch} ({expected_int}), "
                f"symbol={self.compiled_arch_symbol}"
            )
        exp_maj, exp_min = COHORT_EXPECTED_CUDART_MAJOR_MINOR[self.cohort]
        got_maj = self.cudart_version_symbol // 1000
        got_min = (self.cudart_version_symbol % 1000) // 10
        if (got_maj, got_min) != (exp_maj, exp_min):
            raise ValueError(
                f"Overlay CUDART version mismatch for cohort {self.cohort}: "
                f"expected {exp_maj}.{exp_min}, got {got_maj}.{got_min} ({self.cudart_version_symbol})"
            )
        return self


class SceneProbeParityResult(StrictModel):
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"]
    nworld: int = Field(ge=1)
    steps: int = Field(ge=1)
    w_eager_ok: bool
    w_graph_ok: bool
    u_graph_ok: bool
    pr_graph_ok: bool
    w_eager_vs_w_graph_bit_diffs: int = Field(ge=0)
    w_graph_vs_u_graph_bit_diffs: int = Field(ge=0)
    w_graph_vs_pr_graph_bit_diffs: int = Field(ge=0)
    w_graph_final_seven_field_sha256: str
    u_graph_final_seven_field_sha256: str
    pr_graph_final_seven_field_sha256: str
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)


class CuptiProbeResult(StrictModel):
    attempted: bool
    passed: bool
    record_count: int = Field(ge=0)
    dropped_total: int = Field(ge=0)
    invalid_timestamp_count: int = Field(ge=0)
    mapped_context_count: int = Field(ge=0)
    error: str


class WitnessInjectionResult(StrictModel):
    passed: bool
    step0_mj_or: int
    step0_wp_err: int
    step1_mj_or: int
    step1_wp_err: int
    cursor: int
    error: str


class CapabilityProbeRecord(StrictModel):
    schema_version: Literal[1] = 1
    cohort: CohortId
    gpu_model_requested: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm
    detected_sm_count: int = Field(gt=0)
    detected_gpu_name: str
    detected_gpu_uuid: str
    detected_driver_version: str
    driver_supports_cu134_r580_plus: bool
    warp_toolkit_version: str
    python_version: str
    installed_packages: dict[str, str]
    slurm_context: SlurmNodeContext
    vram_pre: VramReading
    vram_post: VramReading
    overlay_so_path: str
    overlay_so_sha256: str
    overlay_abi_version: int
    overlay_compiled_arch: int
    overlay_cudart_version: int
    scene_closure_sha256: str
    scene_closure_file_count: int
    synthetic_counterexamples_passed: bool
    synthetic_raw_bits_sha256: str
    witness_injection: WitnessInjectionResult
    scene_probes: list[SceneProbeParityResult]
    cupti_probe: CuptiProbeResult
    overall_passed: bool
    errors: list[str]

    @model_validator(mode="after")
    def _validate_runtime_binding(self) -> CapabilityProbeRecord:
        if self.expected_arch != GPU_MODEL_EXPECTED_ARCH[self.gpu_model_requested]:
            raise ValueError("expected_arch disagrees with GPU_MODEL_EXPECTED_ARCH")
        if self.overall_passed:
            if self.detected_arch != self.expected_arch:
                raise ValueError("overall_passed=True requires detected_arch == expected_arch")
            if self.overlay_compiled_arch != ARCH_TO_INT[self.detected_arch]:
                raise ValueError("overall_passed=True requires overlay_compiled_arch == detected_arch")
            if not (self.vram_pre.telemetry_ok and self.vram_post.telemetry_ok):
                raise ValueError("overall_passed=True requires valid pre and post VRAM telemetry")
            if self.errors:
                raise ValueError("overall_passed=True requires empty errors list")
        return self


def parse_driver_major(driver_version: str) -> int:
    head = driver_version.strip().split(".", 1)[0]
    if not head.isdigit():
        raise ValueError(f"Invalid NVIDIA driver version string: {driver_version!r}")
    return int(head)
