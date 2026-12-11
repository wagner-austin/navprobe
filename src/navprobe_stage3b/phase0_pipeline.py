"""Pure-CPU fail-closed stage pipeline for Stage 3B Phase 0 (zero GPU/Warp imports)."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from navprobe_stage3b.phase0_compare import verify_prelaunch_prerequisites
from navprobe_stage3b.phase0_schema import (
    EXPECTED_PROBE_SCENES,
    GPU_MODEL_EXPECTED_ARCH,
    ArchSm,
    CapabilityProbeRecord,
    CohortId,
    CuptiProbeResult,
    Hpc3GpuModel,
    OverlayBuildReceipt,
    ProbeStageId,
    SceneProbeParityResult,
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
    WitnessInjectionResult,
    parse_driver_major,
)


@dataclass(frozen=True)
class ProbeLaunchHooks:
    """Dependency-injection seam enabling pure-CPU fail-closed stage-order tests."""

    run_synthetic: Callable[[pathlib.Path, pathlib.Path], tuple[bool, str]]
    run_witness: Callable[[], WitnessInjectionResult]
    run_scene: Callable[[Literal["sharpa_wave", "unitree_g1_with_hands"]], SceneProbeParityResult]
    run_cupti: Callable[[], CuptiProbeResult]
    sample_stage_guard: Callable[[ProbeStageId], StageResourceCheck]


def execute_probe_pipeline(
    *,
    cohort: CohortId,
    gpu_model: Hpc3GpuModel,
    detected_arch: ArchSm | None,
    detected_sm_count: int,
    detected_gpu_name: str,
    detected_gpu_uuid: str,
    warp_runtime: WarpRuntimeProvenance | None,
    python_version: str,
    installed_packages: dict[str, str],
    installed_package_record_sha256: dict[str, str],
    slurm_ctx: SlurmNodeContext,
    require_slurm: bool,
    vram_pre: VramReading,
    pre_guard: StageResourceCheck,
    overlay_so_path: pathlib.Path,
    overlay_so_sha256: str,
    overlay_receipt_path: pathlib.Path,
    overlay_receipt_sha256: str,
    overlay_receipt: OverlayBuildReceipt | None,
    overlay_abi_version: int,
    overlay_compiled_arch: int,
    overlay_cudart_version: int,
    scene_closure_sha256: str,
    scene_closure_file_count: int,
    out_dir: pathlib.Path,
    hooks: ProbeLaunchHooks,
) -> CapabilityProbeRecord:
    """Fail-closed stage executor; stops immediately on first failing stage without launching later GPU stages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"phase0_probe_{cohort}_{gpu_model}.json"
    if out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing probe output: {out_json}")

    stage_guards: list[StageResourceCheck] = [pre_guard]
    errors = verify_prelaunch_prerequisites(
        cohort=cohort,
        gpu_model=gpu_model,
        detected_arch=detected_arch,
        detected_gpu_name=detected_gpu_name,
        detected_gpu_uuid=detected_gpu_uuid,
        warp_runtime=warp_runtime,
        slurm_ctx=slurm_ctx,
        require_slurm=require_slurm,
        installed_packages=installed_packages,
        installed_package_record_sha256=installed_package_record_sha256,
        scene_closure_sha256=scene_closure_sha256,
        scene_closure_file_count=scene_closure_file_count,
        pre_guard=pre_guard,
        overlay_so_sha256=overlay_so_sha256,
        overlay_abi_version=overlay_abi_version,
        overlay_compiled_arch=overlay_compiled_arch,
        overlay_cudart_version=overlay_cudart_version,
        overlay_receipt=overlay_receipt,
        overlay_receipt_sha256=overlay_receipt_sha256,
    )

    failed_stage: ProbeStageId | None = "prelaunch" if errors else None
    synth_attempted = False
    synth_passed = False
    synth_bits_sha = ""
    wit_res = WitnessInjectionResult(
        attempted=False,
        passed=False,
        step0_mj_or=-1,
        step0_wp_err=-1,
        step1_mj_or=-1,
        step1_wp_err=-1,
        cursor=-1,
        error="not_run",
    )
    scene_results: list[SceneProbeParityResult] = []
    cupti_res = CuptiProbeResult(
        attempted=False,
        passed=False,
        steps=0,
        measured_wall_ms=None,
        t0_pre_capture_sha256="",
        t0_post_restore_sha256="",
        t0_restore_matched=False,
        step_cursor=-1,
        mj_overflow_union=-1,
        warp_error_union=-1,
        final_state_all_finite=False,
        final_state_npz_rel="",
        final_state_npz_sha256="",
        cupti_vs_pr_step_parity_checked=False,
        cupti_vs_pr_step_unequal_words=-1,
        report=None,
        error="not_run",
    )
    vram_post = vram_pre

    if failed_stage is None:
        synth_attempted = True
        try:
            synth_passed, synth_bits_sha = hooks.run_synthetic(overlay_so_path, out_dir / f"synth_{cohort}_{gpu_model}")
        except Exception as exc:
            synth_passed = False
            errors.append(f"synthetic_exception: {type(exc).__name__}: {exc}")
        g_syn = hooks.sample_stage_guard("synthetic")
        stage_guards.append(g_syn)
        vram_post = g_syn.vram
        if not synth_passed or not g_syn.guard_passed:
            failed_stage = "synthetic"
            if not synth_passed and not any(e.startswith("synthetic_exception:") for e in errors):
                errors.append("Synthetic counterexample suite failed")
            if not g_syn.guard_passed:
                errors.append(f"Post-synthetic resource guard failed: {g_syn.guard_reason}")

    if failed_stage is None:
        try:
            wit_res = hooks.run_witness()
        except Exception as exc:
            wit_res = WitnessInjectionResult(
                attempted=True,
                passed=False,
                step0_mj_or=-1,
                step0_wp_err=-1,
                step1_mj_or=-1,
                step1_wp_err=-1,
                cursor=-1,
                error=f"{type(exc).__name__}: {exc}",
            )
        if not wit_res.passed:
            failed_stage = "witness_injection"
            errors.append(f"Witness injection probe failed: {wit_res.error}")

    if failed_stage is None:
        for sc in EXPECTED_PROBE_SCENES:
            try:
                s_res = hooks.run_scene(sc)
                scene_results.append(s_res)
            except Exception as exc:
                failed_stage = sc
                errors.append(f"{sc}_exception: {type(exc).__name__}: {exc}")
                g_sc = hooks.sample_stage_guard(sc)
                stage_guards.append(g_sc)
                vram_post = g_sc.vram
                break
            g_sc = hooks.sample_stage_guard(sc)
            stage_guards.append(g_sc)
            vram_post = g_sc.vram
            if not s_res.passed or not g_sc.guard_passed:
                failed_stage = sc
                errors.extend(s_res.errors)
                if not g_sc.guard_passed:
                    errors.append(f"Post-{sc} resource guard failed: {g_sc.guard_reason}")
                break

    if failed_stage is None:
        try:
            cupti_res = hooks.run_cupti()
        except Exception as exc:
            cupti_res = CuptiProbeResult(
                attempted=True,
                passed=False,
                steps=0,
                measured_wall_ms=None,
                t0_pre_capture_sha256="",
                t0_post_restore_sha256="",
                t0_restore_matched=False,
                step_cursor=-1,
                mj_overflow_union=-1,
                warp_error_union=-1,
                final_state_all_finite=False,
                final_state_npz_rel="",
                final_state_npz_sha256="",
                cupti_vs_pr_step_parity_checked=False,
                cupti_vs_pr_step_unequal_words=-1,
                report=None,
                error=f"{type(exc).__name__}: {exc}",
            )
        g_cu = hooks.sample_stage_guard("cupti")
        stage_guards.append(g_cu)
        vram_post = g_cu.vram
        if not cupti_res.passed or not g_cu.guard_passed:
            failed_stage = "cupti"
            if not cupti_res.passed:
                errors.append(f"CUPTI probe failed: {cupti_res.error}")
            if not g_cu.guard_passed:
                errors.append(f"Post-CUPTI resource guard failed: {g_cu.guard_reason}")

    drv = vram_pre.driver_version or vram_post.driver_version
    drv_ge_580 = parse_driver_major(drv) >= 580 if drv else False
    rec = CapabilityProbeRecord(
        cohort=cohort,
        gpu_model_requested=gpu_model,
        expected_arch=GPU_MODEL_EXPECTED_ARCH[gpu_model],
        detected_arch=detected_arch,
        detected_sm_count=detected_sm_count,
        detected_gpu_name=detected_gpu_name,
        detected_gpu_uuid=detected_gpu_uuid,
        detected_driver_version=drv,
        driver_major_ge_580_necessary_not_sufficient=drv_ge_580,
        warp_runtime=warp_runtime,
        python_version=python_version,
        installed_packages=installed_packages,
        installed_package_record_sha256=installed_package_record_sha256,
        slurm_context=slurm_ctx,
        vram_pre=vram_pre,
        vram_post=vram_post,
        stage_resource_guards=stage_guards,
        overlay_so_path=str(overlay_so_path),
        overlay_so_sha256=overlay_so_sha256,
        overlay_build_receipt_path=str(overlay_receipt_path),
        overlay_build_receipt_sha256=overlay_receipt_sha256,
        overlay_build_receipt_so_sha256=overlay_receipt.output_so_sha256 if overlay_receipt is not None else "",
        overlay_abi_version=overlay_abi_version,
        overlay_compiled_arch=overlay_compiled_arch,
        overlay_cudart_version=overlay_cudart_version,
        scene_closure_sha256=scene_closure_sha256,
        scene_closure_file_count=scene_closure_file_count,
        synthetic_counterexamples_attempted=synth_attempted,
        synthetic_counterexamples_passed=synth_passed,
        synthetic_raw_bits_sha256=synth_bits_sha,
        witness_injection=wit_res,
        scene_probes=scene_results,
        cupti_probe=cupti_res,
        failed_stage=failed_stage,
        overall_passed=(failed_stage is None and len(errors) == 0),
        errors=errors,
    )
    out_json.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return rec
