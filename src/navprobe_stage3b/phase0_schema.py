"""Strict Pydantic v2 schemas and verified conjunctions for Stage 3B Phase 0."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stage2_pkg.schema import CuptiProfileReport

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


class StageResourceCheck(StrictModel):
    stage: ProbeStageId
    vram: VramReading
    wp_pool_highwater_mib: float
    min_free_guard_mib: float = Field(gt=0.0)
    max_pool_guard_mib: float = Field(gt=0.0)
    guard_passed: bool
    guard_reason: str
    guard_nature: str = "sampled_measured_guard_not_allocator_cap"

    @model_validator(mode="after")
    def _validate_guard(self) -> StageResourceCheck:
        if not math.isfinite(self.wp_pool_highwater_mib) or self.wp_pool_highwater_mib < 0.0:
            raise ValueError("wp_pool_highwater_mib must be finite and non-negative")
        expected_ok = (
            self.vram.telemetry_ok
            and self.vram.free_mib >= self.min_free_guard_mib
            and self.wp_pool_highwater_mib <= self.max_pool_guard_mib
        )
        if self.guard_passed != expected_ok:
            raise ValueError(
                f"StageResourceCheck guard_passed={self.guard_passed} disagrees with measured values "
                f"(telemetry_ok={self.vram.telemetry_ok}, free={self.vram.free_mib}, "
                f"min_free={self.min_free_guard_mib}, pool={self.wp_pool_highwater_mib}, max_pool={self.max_pool_guard_mib})"
            )
        return self


class SlurmNodeContext(StrictModel):
    hostname: str
    slurm_job_id: str
    slurm_partition: str
    slurm_nodelist: str
    slurm_job_qos: str
    cuda_visible_devices: str
    tmpdir: str
    warp_cache_dir: str
    container_image_path: str
    container_image_sha256: str
    container_image_sha256_verified: bool


class WarpRuntimeProvenance(StrictModel):
    warp_package_version: str
    warp_toolkit_version: str
    warp_driver_version: str
    cuda_driver_api_version: int
    nvrtc_version: str
    overlay_cudart_version: int


class OverlayBuildReceipt(StrictModel):
    schema_version: Literal[2] = 2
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
    dep_raw_file: str
    dep_raw_sha256: str
    included_header_count: int = Field(gt=0)
    included_closure_digest_sha256: str
    header_closure_tar_file: str
    header_closure_tar_sha256: str
    cuobjdump_elf_sections: list[str]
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
                f"Overlay CUDART mismatch for cohort {self.cohort}: "
                f"expected {exp_maj}.{exp_min}, got {got_maj}.{got_min}"
            )
        expected_sm_token = f".sm_{expected_int}."
        has_target = any(expected_sm_token in sec or sec.endswith(f"sm_{expected_int}") for sec in self.cuobjdump_elf_sections)
        if not has_target:
            raise ValueError(
                f"cuobjdump ELF sections missing target sm_{expected_int}: {self.cuobjdump_elf_sections}"
            )
        for sec in self.cuobjdump_elf_sections:
            m = re.search(r"sm_(\d+)", sec)
            if m is not None and int(m.group(1)) != expected_int:
                raise ValueError(f"Unexpected foreign SM target {sec!r} in {self.target_arch} overlay")
        for digest_name, digest_val in (
            ("dep_raw_sha256", self.dep_raw_sha256),
            ("included_closure_digest_sha256", self.included_closure_digest_sha256),
            ("header_closure_tar_sha256", self.header_closure_tar_sha256),
            ("output_so_sha256", self.output_so_sha256),
        ):
            if not is_hex64(digest_val):
                raise ValueError(f"{digest_name} must be 64 lowercase hex characters")
        return self


class SceneProbeParityResult(StrictModel):
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"]
    nworld: int = Field(ge=1)
    steps: int = Field(ge=1)
    capability_scope_note: str
    trace_npz_rel_by_variant: dict[str, str]
    trace_npz_sha256_by_variant: dict[str, str]
    t0_pre_capture_sha256: str
    t0_post_restore_sha256_by_variant: dict[str, str]
    t0_restore_matched: bool
    step_cursor_by_variant: dict[str, int]
    all_finite: bool
    physical_witness_passed: bool
    min_moving_coll_geom_z_m: float
    min_body_com_z_m: float
    compared_float32_words_per_pair: int = Field(ge=0)
    w_eager_vs_w_graph_unequal_words: int = Field(ge=0)
    w_graph_vs_u_graph_unequal_words: int = Field(ge=0)
    w_graph_vs_pr_graph_unequal_words: int = Field(ge=0)
    w_graph_final_seven_field_sha256: str
    u_graph_final_seven_field_sha256: str
    pr_graph_final_seven_field_sha256: str
    mj_overflow_union: int = Field(ge=0)
    warp_error_union: int = Field(ge=0)
    passed: bool
    errors: list[str]

    @model_validator(mode="after")
    def _validate_scene_conjunction(self) -> SceneProbeParityResult:
        req_variants = {"W_eager", "W_graph", "U_graph", "PR_graph"}
        if self.passed:
            if self.errors:
                raise ValueError("SceneProbeParityResult passed=True requires empty errors")
            if set(self.trace_npz_sha256_by_variant.keys()) != req_variants:
                raise ValueError("SceneProbeParityResult passed=True requires all four variant traces")
            if not all(is_hex64(v) for v in self.trace_npz_sha256_by_variant.values()):
                raise ValueError("SceneProbeParityResult passed=True requires valid 64-hex trace digests")
            if not is_hex64(self.t0_pre_capture_sha256) or not self.t0_restore_matched:
                raise ValueError("SceneProbeParityResult passed=True requires exact t0 restore fingerprint")
            if set(self.t0_post_restore_sha256_by_variant.keys()) != req_variants or any(
                v != self.t0_pre_capture_sha256 for v in self.t0_post_restore_sha256_by_variant.values()
            ):
                raise ValueError("t0_post_restore_sha256 mismatch across variants")
            if set(self.step_cursor_by_variant.keys()) != req_variants or any(
                c != self.steps for c in self.step_cursor_by_variant.values()
            ):
                raise ValueError("SceneProbeParityResult passed=True requires step_cursor == steps for every variant")
            if not (self.all_finite and self.physical_witness_passed):
                raise ValueError("SceneProbeParityResult passed=True requires all_finite and physical_witness_passed")
            if self.compared_float32_words_per_pair <= 0:
                raise ValueError("compared_float32_words_per_pair must be positive")
            if (
                self.w_eager_vs_w_graph_unequal_words != 0
                or self.w_graph_vs_u_graph_unequal_words != 0
                or self.w_graph_vs_pr_graph_unequal_words != 0
            ):
                raise ValueError("SceneProbeParityResult passed=True requires zero unequal float32 words")
            if self.mj_overflow_union != 0 or self.warp_error_union != 0:
                raise ValueError("SceneProbeParityResult passed=True requires zero MJ/Warp error unions")
            if not (
                is_hex64(self.w_graph_final_seven_field_sha256)
                and self.w_graph_final_seven_field_sha256
                == self.u_graph_final_seven_field_sha256
                == self.pr_graph_final_seven_field_sha256
            ):
                raise ValueError("Final seven-field SHA-256 mismatch across W/U/PR graph runs")
        return self


class CuptiProbeResult(StrictModel):
    attempted: bool
    passed: bool
    measured_wall_ms: float | None
    t0_restore_matched: bool
    report: CuptiProfileReport | None
    error: str

    @model_validator(mode="after")
    def _validate_cupti_conjunction(self) -> CuptiProbeResult:
        if self.passed:
            if not self.attempted or self.report is None or self.error != "":
                raise ValueError("CuptiProbeResult passed=True requires attempted=True, report present, empty error")
            if self.measured_wall_ms is None or not math.isfinite(self.measured_wall_ms) or self.measured_wall_ms <= 0.0:
                raise ValueError("CuptiProbeResult passed=True requires positive finite measured_wall_ms")
            if not self.t0_restore_matched:
                raise ValueError("CuptiProbeResult passed=True requires t0_restore_matched=True")
            r = self.report
            if not (
                r.health_ok
                and r.record_count > 0
                and r.warmup_dropped_total == 0
                and r.measured_dropped_total == 0
                and r.warmup_invalid_timestamp_count == 0
                and r.invalid_timestamp_count == 0
                and len(r.mapped_context_handles) > 0
                and is_hex64(r.raw_events_sha256)
            ):
                raise ValueError("CuptiProbeResult passed=True disagrees with CuptiProfileReport health fields")
        return self


class WitnessInjectionResult(StrictModel):
    attempted: bool
    passed: bool
    step0_mj_or: int
    step0_wp_err: int
    step1_mj_or: int
    step1_wp_err: int
    cursor: int
    error: str

    @model_validator(mode="after")
    def _validate_witness_conjunction(self) -> WitnessInjectionResult:
        if self.passed:
            expected_ok = (
                self.attempted
                and self.step0_mj_or == 6
                and self.step0_wp_err == 5
                and self.step1_mj_or == 0
                and self.step1_wp_err == 0
                and self.cursor == 2
                and self.error == ""
            )
            if not expected_ok:
                raise ValueError("WitnessInjectionResult passed=True requires exact injected values (6,5,0,0,cursor=2)")
        return self


class CapabilityProbeRecord(StrictModel):
    schema_version: Literal[2] = 2
    cohort: CohortId
    gpu_model_requested: Hpc3GpuModel
    expected_arch: ArchSm
    detected_arch: ArchSm | None
    detected_sm_count: int = Field(ge=0)
    detected_gpu_name: str
    detected_gpu_uuid: str
    detected_driver_version: str
    driver_major_ge_580_necessary_not_sufficient: bool
    warp_runtime: WarpRuntimeProvenance | None
    python_version: str
    installed_packages: dict[str, str]
    installed_package_record_sha256: dict[str, str]
    slurm_context: SlurmNodeContext
    vram_pre: VramReading
    vram_post: VramReading
    stage_resource_guards: list[StageResourceCheck]
    overlay_so_path: str
    overlay_so_sha256: str
    overlay_build_receipt_path: str
    overlay_build_receipt_sha256: str
    overlay_build_receipt_so_sha256: str
    overlay_abi_version: int
    overlay_compiled_arch: int
    overlay_cudart_version: int
    scene_closure_sha256: str
    scene_closure_file_count: int
    synthetic_counterexamples_attempted: bool
    synthetic_counterexamples_passed: bool
    synthetic_raw_bits_sha256: str
    witness_injection: WitnessInjectionResult
    scene_probes: list[SceneProbeParityResult]
    cupti_probe: CuptiProbeResult
    failed_stage: ProbeStageId | None
    overall_passed: bool
    errors: list[str]

    @model_validator(mode="after")
    def _validate_runtime_binding(self) -> CapabilityProbeRecord:
        if self.expected_arch != GPU_MODEL_EXPECTED_ARCH[self.gpu_model_requested]:
            raise ValueError("expected_arch disagrees with GPU_MODEL_EXPECTED_ARCH")
        if not self.overall_passed:
            return self
        if self.failed_stage is not None or self.errors:
            raise ValueError("overall_passed=True requires failed_stage=None and empty errors")
        if self.detected_arch != self.expected_arch or self.detected_sm_count <= 0:
            raise ValueError("overall_passed=True requires detected_arch == expected_arch and sm_count > 0")
        if not gpu_name_matches_model(self.gpu_model_requested, self.detected_gpu_name):
            raise ValueError(
                f"detected_gpu_name {self.detected_gpu_name!r} does not match requested {self.gpu_model_requested!r}"
            )
        if not self.detected_gpu_uuid.startswith("GPU-"):
            raise ValueError("overall_passed=True requires valid GPU UUID")
        if not (
            self.vram_pre.telemetry_ok
            and self.vram_post.telemetry_ok
            and self.vram_pre.gpu_uuid == self.detected_gpu_uuid
            and self.vram_post.gpu_uuid == self.detected_gpu_uuid
        ):
            raise ValueError("overall_passed=True requires valid pre/post VRAM telemetry bound to detected_gpu_uuid")
        req_guard_stages = {"prelaunch", "synthetic", "sharpa_wave", "unitree_g1_with_hands", "cupti"}
        got_guard_stages = {g.stage for g in self.stage_resource_guards}
        if not req_guard_stages.issubset(got_guard_stages) or any(
            (not g.guard_passed) or (g.vram.gpu_uuid != self.detected_gpu_uuid) for g in self.stage_resource_guards
        ):
            raise ValueError("overall_passed=True requires passing stage resource guards across all stages")
        if self.warp_runtime is None or any(
            not str(v).strip() or str(v).strip().lower() == "unknown"
            for v in (
                self.warp_runtime.warp_package_version,
                self.warp_runtime.warp_toolkit_version,
                self.warp_runtime.warp_driver_version,
                self.warp_runtime.nvrtc_version,
            )
        ):
            raise ValueError("overall_passed=True requires concrete non-unknown Warp runtime provenance")
        if self.installed_packages != COHORT_PACKAGE_PINS[self.cohort]:
            raise ValueError("overall_passed=True requires exact COHORT_PACKAGE_PINS match")
        if set(self.installed_package_record_sha256.keys()) != set(COHORT_PACKAGE_PINS[self.cohort].keys()) or any(
            not is_hex64(v) for v in self.installed_package_record_sha256.values()
        ):
            raise ValueError("overall_passed=True requires 64-hex dist-info RECORD digests for every pinned package")
        if not (self.slurm_context.container_image_sha256_verified and is_hex64(self.slurm_context.container_image_sha256)):
            raise ValueError("overall_passed=True requires on-disk verified 64-hex container_image_sha256")
        exp_maj, exp_min = COHORT_EXPECTED_CUDART_MAJOR_MINOR[self.cohort]
        got_maj, got_min = self.overlay_cudart_version // 1000, (self.overlay_cudart_version % 1000) // 10
        if not (
            self.overlay_abi_version == 2
            and self.overlay_compiled_arch == ARCH_TO_INT[self.expected_arch]
            and (got_maj, got_min) == (exp_maj, exp_min)
            and is_hex64(self.overlay_so_sha256)
            and is_hex64(self.overlay_build_receipt_sha256)
            and self.overlay_so_sha256 == self.overlay_build_receipt_so_sha256
        ):
            raise ValueError("overall_passed=True requires verified overlay ABI/arch/CUDART/build-receipt binding")
        if (
            self.scene_closure_sha256 != PINNED_STAGE3A_SCENE_CLOSURE_SHA256
            or self.scene_closure_file_count != PINNED_STAGE3A_SCENE_CLOSURE_FILES
        ):
            raise ValueError("overall_passed=True requires pinned 194-file Stage 3A scene closure")
        if not (
            self.synthetic_counterexamples_attempted
            and self.synthetic_counterexamples_passed
            and is_hex64(self.synthetic_raw_bits_sha256)
        ):
            raise ValueError("overall_passed=True requires passing synthetic counterexamples with 64-hex bits digest")
        if not self.witness_injection.passed:
            raise ValueError("overall_passed=True requires passing witness injection")
        if [p.scene for p in self.scene_probes] != list(EXPECTED_PROBE_SCENES) or any(
            not p.passed for p in self.scene_probes
        ):
            raise ValueError("overall_passed=True requires passing probes for both sharpa_wave and unitree_g1_with_hands")
        if not self.cupti_probe.passed:
            raise ValueError("overall_passed=True requires passing CUPTI probe")
        return self


def parse_driver_major(driver_version: str) -> int:
    head = driver_version.strip().split(".", 1)[0]
    if not head.isdigit():
        raise ValueError(f"Invalid NVIDIA driver version string: {driver_version!r}")
    return int(head)
