"""Strict Pydantic v2 schemas and verified conjunctions for Stage 3B Phase 0."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import Field, model_validator

from navprobe_stage3b.phase0_constants import (
    ARCH_TO_INT,
    COHORT_EXPECTED_CUDART_MAJOR_MINOR,
    COHORT_PACKAGE_PINS,
    EXPECTED_PROBE_SCENES,
    GPU_MODEL_EXPECTED_ARCH,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ArchSm,
    CohortId,
    Hpc3GpuModel,
    ProbeStageId,
    expected_trace_word_count,
    gpu_name_matches_model,
    is_hex64,
)
from navprobe_stage3b.phase0_host_schema import (
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
)
from stage2_pkg.schema import CuptiProfileReport
from stage3_pkg.schema import SIGNED_FLOOR_THRESHOLD_M, StrictModel

__all__ = [
    "CapabilityProbeRecord",
    "CuptiProbeResult",
    "OverlayBuildReceipt",
    "SceneProbeParityResult",
    "WitnessInjectionResult",
]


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
    contact_count_semantics_note: str = (
        "nacon_hist is descriptive per-step active contact count only, not contact-multiset parity"
    )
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
        if not self.passed:
            return self
        if self.errors:
            raise ValueError("SceneProbeParityResult passed=True requires empty errors")
        if set(self.trace_npz_rel_by_variant.keys()) != req_variants or any(
            not p.endswith(".npz") for p in self.trace_npz_rel_by_variant.values()
        ):
            raise ValueError("SceneProbeParityResult passed=True requires all four variant .npz relative paths")
        if set(self.trace_npz_sha256_by_variant.keys()) != req_variants or not all(
            is_hex64(v) for v in self.trace_npz_sha256_by_variant.values()
        ):
            raise ValueError("SceneProbeParityResult passed=True requires valid 64-hex digests for all four variants")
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
        if not (
            self.all_finite
            and self.physical_witness_passed
            and math.isfinite(self.min_moving_coll_geom_z_m)
            and math.isfinite(self.min_body_com_z_m)
            and self.min_moving_coll_geom_z_m >= SIGNED_FLOOR_THRESHOLD_M
            and self.min_body_com_z_m >= 0.0
        ):
            raise ValueError(
                f"SceneProbeParityResult passed=True requires finite geom_z >= {SIGNED_FLOOR_THRESHOLD_M} m "
                f"and body COM >= 0.0 m (got geom_z={self.min_moving_coll_geom_z_m}, com_z={self.min_body_com_z_m})"
            )
        exp_words = expected_trace_word_count(self.scene, self.nworld, self.steps)
        if self.compared_float32_words_per_pair != exp_words:
            raise ValueError(
                f"compared_float32_words_per_pair={self.compared_float32_words_per_pair} != expected {exp_words}"
            )
        if (
            self.w_eager_vs_w_graph_unequal_words != 0
            or self.w_graph_vs_u_graph_unequal_words != 0
            or self.w_graph_vs_pr_graph_unequal_words != 0
            or self.mj_overflow_union != 0
            or self.warp_error_union != 0
        ):
            raise ValueError("SceneProbeParityResult passed=True requires zero unequal words and zero MJ/Warp errors")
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
    steps: int = Field(ge=0)
    measured_wall_ms: float | None
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    t0_restore_matched: bool
    step_cursor: int
    mj_overflow_union: int
    warp_error_union: int
    final_state_all_finite: bool
    final_state_npz_rel: str
    final_state_npz_sha256: str
    cupti_vs_pr_step_parity_checked: bool
    cupti_vs_pr_step_unequal_words: int
    capability_timing_scope_note: str = (
        "Bounded 5-step CUPTI capability probe only; separate from Track 3.3 timing claims"
    )
    report: CuptiProfileReport | None
    error: str

    @model_validator(mode="after")
    def _validate_cupti_conjunction(self) -> CuptiProbeResult:
        if not self.passed:
            return self
        if not self.attempted or self.report is None or self.error != "":
            raise ValueError("CuptiProbeResult passed=True requires attempted=True, report present, empty error")
        if self.measured_wall_ms is None or not math.isfinite(self.measured_wall_ms) or self.measured_wall_ms <= 0.0:
            raise ValueError("CuptiProbeResult passed=True requires positive finite measured_wall_ms")
        if not (
            self.steps > 0
            and self.step_cursor == self.steps
            and self.t0_restore_matched
            and is_hex64(self.t0_pre_capture_sha256)
            and self.t0_post_restore_sha256 == self.t0_pre_capture_sha256
            and self.mj_overflow_union == 0
            and self.warp_error_union == 0
            and self.final_state_all_finite
            and self.final_state_npz_rel.endswith(".npz")
            and is_hex64(self.final_state_npz_sha256)
            and self.cupti_vs_pr_step_parity_checked
            and self.cupti_vs_pr_step_unequal_words == 0
        ):
            raise ValueError("CuptiProbeResult passed=True requires verified CUPTI physics witnesses, parity, and restore match")
        r = self.report
        if not (
            r.health_ok
            and len(r.health_errors) == 0
            and r.all_drop_queries_ok
            and len(r.warmup_drop_queries) > 0
            and all(q.ok and q.dropped == 0 for q in r.warmup_drop_queries)
            and len(r.measured_drop_queries) > 0
            and all(q.ok and q.dropped == 0 for q in r.measured_drop_queries)
            and r.kernel_record_count > 0
            and r.record_count >= r.kernel_record_count
            and r.warmup_dropped_total == 0
            and r.measured_dropped_total == 0
            and r.warmup_invalid_timestamp_count == 0
            and r.invalid_timestamp_count == 0
            and len(r.mapped_context_handles) > 0
            and bool(r.raw_events_jsonl_gz.strip())
            and is_hex64(r.raw_events_sha256)
        ):
            raise ValueError("CuptiProbeResult passed=True disagrees with CuptiProfileReport health/kernel/drop fields")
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
        if (
            self.warp_runtime is None
            or self.warp_runtime.nvrtc_source != "warp_runtime_wp_nvrtc_version"
            or self.warp_runtime.cuda_driver_api_version <= 0
            or len(self.warp_runtime.nvrtc_supported_archs) == 0
            or any(
                not str(v).strip() or str(v).strip().lower() == "unknown"
                for v in (
                    self.warp_runtime.warp_package_version,
                    self.warp_runtime.warp_toolkit_version,
                    self.warp_runtime.warp_driver_version,
                    self.warp_runtime.nvrtc_version,
                )
            )
        ):
            raise ValueError("overall_passed=True requires verified non-unknown Warp runtime/NVRTC provenance")
        if self.installed_packages != COHORT_PACKAGE_PINS[self.cohort]:
            raise ValueError("overall_passed=True requires exact COHORT_PACKAGE_PINS match")
        if set(self.installed_package_record_sha256.keys()) != set(COHORT_PACKAGE_PINS[self.cohort].keys()) or any(
            not is_hex64(v) for v in self.installed_package_record_sha256.values()
        ):
            raise ValueError("overall_passed=True requires 64-hex dist-info RECORD digests for every pinned package")
        sc = self.slurm_context
        if not (
            sc.slurm_restart_count == 0
            and sc.container_image_sha256_verified
            and is_hex64(sc.container_image_sha256)
            and is_hex64(sc.image_record_sha256)
            and is_hex64(sc.image_record_image_sha256)
            and sc.image_record_image_sha256 == sc.container_image_sha256
            and sc.image_record_image_path.startswith("/")
            and sc.image_record_image_path.endswith(".sif")
            and sc.image_record_build_job_id.strip().isdigit()
            and bool(re.match(r"^[0-9a-f]{40}$", sc.image_record_git_commit))
            and sc.container_env_git_commit == sc.image_record_git_commit
        ):
            raise ValueError(
                "overall_passed=True requires zero restarts, verified image SHA-256, and strict ImageRecord binding"
            )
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
