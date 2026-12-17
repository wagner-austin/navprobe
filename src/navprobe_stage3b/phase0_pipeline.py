"""Pure-CPU fail-closed stage pipeline for Stage 3B Phase 0 (zero GPU/Warp imports)."""

from __future__ import annotations

import logging
import math
import pathlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from navprobe_stage3b.phase0_compare import (
    compare_scene_trajectories,
    evaluate_stage_resource_guard,
    verify_prelaunch_prerequisites,
)
from navprobe_stage3b.phase0_constants import (
    EXPECTED_PROBE_SCENES,
    GPU_MODEL_EXPECTED_ARCH,
    ArchSm,
    CohortId,
    Hpc3GpuModel,
    ProbeStageId,
    parse_driver_major,
)
from navprobe_stage3b.phase0_host_schema import (
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
)
from navprobe_stage3b.phase0_schema import (
    CapabilityProbeRecord,
    CuptiProbeResult,
    OverlayBuildReceipt,
    SceneProbeParityResult,
    WitnessInjectionResult,
)
from stage3_pkg.schema import SIGNED_FLOOR_THRESHOLD_M

logger = logging.getLogger(__name__)

CAPABILITY_SCOPE_NOTE = (
    "Bounded s0..10 n=1 capability probe only; verifies finite 11-state trajectories, t0 restore, "
    "per-step masks, moving collision geom z >= -0.025 m, body COM z >= 0.0 m (witnesses.py:178), and W/U/PR parity. "
    "Does NOT establish t350..400 grasp timing or a fresh +0.040 m lift / 200-taxel witness."
)

SceneVariantLabel = Literal["W_eager", "W_graph", "U_graph", "PR_graph"]


@dataclass(frozen=True)
class SceneVariantOutput:
    trace_fields: dict[str, npt.NDArray[np.generic]]
    final_fields: Mapping[str, npt.NDArray[np.generic]]
    final_seven_field_sha256: str
    t0_pre_capture_sha256: str
    t0_post_restore_sha256: str
    mj_overflow_hist: npt.NDArray[np.int32]
    warp_error_hist: npt.NDArray[np.int32]
    step_cursor: int
    trace_npz_rel: str
    trace_npz_sha256: str


@dataclass(frozen=True)
class PhysicalWitnessReading:
    all_envs_passed: bool
    min_moving_coll_geom_z_m: float
    min_body_com_z_m: float


def execute_scene_probe_sequence(
    *,
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
    steps: int,
    run_variant: Callable[[SceneVariantLabel], SceneVariantOutput],
    eval_physical_witness: Callable[[npt.NDArray[np.float32]], PhysicalWitnessReading],
) -> SceneProbeParityResult:
    """Delivered variant-sequence engine: validate W_eager shapes & physical witness BEFORE launching W_graph/U_graph/PR_graph."""
    variants: tuple[SceneVariantLabel, ...] = ("W_eager", "W_graph", "U_graph", "PR_graph")
    outputs: dict[str, SceneVariantOutput] = {}
    errs: list[str] = []
    t0_pre = ""
    all_fin = True
    compared_words = 0
    ew_words = 0
    wu_words = 0
    wp_words = 0
    min_geom_z = float("nan")
    min_com_z = float("nan")
    phys_ok = False

    for vl in variants:
        v_out = run_variant(vl)
        outputs[vl] = v_out
        if not t0_pre:
            t0_pre = v_out.t0_pre_capture_sha256
        p_self = compare_scene_trajectories(
            scene=scene, nworld=1, steps=steps, lhs=v_out.trace_fields, rhs=v_out.trace_fields
        )
        if not p_self.lhs_all_finite:
            all_fin = False
            errs.append(f"{vl}: nonfinite trajectory values detected")
        if not p_self.exact_keys or not p_self.exact_shapes_and_dtypes:
            errs.append(f"{vl}: invalid trace keys/shapes/dtypes: {p_self.error}")
        if v_out.t0_post_restore_sha256 != v_out.t0_pre_capture_sha256 or v_out.t0_pre_capture_sha256 != t0_pre:
            errs.append(f"{vl}: t0 continuation restore SHA-256 mismatch")
        if v_out.step_cursor != steps:
            errs.append(f"{vl}: witness cursor {v_out.step_cursor} != expected {steps}")
        if int(np.bitwise_or.reduce(v_out.mj_overflow_hist)) != 0:
            errs.append(f"{vl}: nonzero MJ overflow mask")
        if int(np.bitwise_or.reduce(v_out.warp_error_hist)) != 0:
            errs.append(f"{vl}: nonzero Warp error mask")

        if vl == "W_eager" and not errs:
            qpos_arr = np.asarray(v_out.trace_fields["qpos"], dtype=np.float32)
            phys = eval_physical_witness(qpos_arr)
            min_geom_z = float(phys.min_moving_coll_geom_z_m)
            min_com_z = float(phys.min_body_com_z_m)
            phys_ok = (
                bool(phys.all_envs_passed)
                and math.isfinite(min_geom_z)
                and math.isfinite(min_com_z)
                and min_geom_z >= SIGNED_FLOOR_THRESHOLD_M
                and min_com_z >= 0.0
            )
            if not phys_ok:
                errs.append(
                    f"W_eager physical witness failed before launching W_graph/U/PR: "
                    f"min_geom_z={min_geom_z} (need >= {SIGNED_FLOOR_THRESHOLD_M}), min_com_z={min_com_z} (need >= 0.0)"
                )
        elif vl == "W_graph" and not errs:
            p_ew = compare_scene_trajectories(
                scene=scene, nworld=1, steps=steps, lhs=outputs["W_eager"].trace_fields, rhs=v_out.trace_fields
            )
            compared_words = p_ew.total_compared_float32_words
            ew_words = p_ew.unequal_float32_words
            if not p_ew.passed:
                errs.append(f"W_eager vs W_graph failed: {p_ew.error}")
        elif vl == "U_graph" and not errs:
            p_wu = compare_scene_trajectories(
                scene=scene, nworld=1, steps=steps, lhs=outputs["W_graph"].trace_fields, rhs=v_out.trace_fields
            )
            wu_words = p_wu.unequal_float32_words
            if not p_wu.passed:
                errs.append(f"W_graph vs U_graph failed: {p_wu.error}")
        elif vl == "PR_graph" and not errs:
            p_wp = compare_scene_trajectories(
                scene=scene, nworld=1, steps=steps, lhs=outputs["W_graph"].trace_fields, rhs=v_out.trace_fields
            )
            compared_words = p_wp.total_compared_float32_words
            wp_words = p_wp.unequal_float32_words
            if not p_wp.passed:
                errs.append(f"W_graph vs PR_graph failed: {p_wp.error}")
        if errs:
            break

    t0_posts = {k: v.t0_post_restore_sha256 for k, v in outputs.items()}
    t0_ok = len(outputs) == 4 and all(v == t0_pre for v in t0_posts.values())
    cursors = {k: v.step_cursor for k, v in outputs.items()}
    mj_u = int(np.bitwise_or.reduce(np.concatenate([v.mj_overflow_hist for v in outputs.values()]))) if outputs else 0
    wp_u = int(np.bitwise_or.reduce(np.concatenate([v.warp_error_hist for v in outputs.values()]))) if outputs else 0

    return SceneProbeParityResult(
        scene=scene,
        nworld=1,
        steps=steps,
        capability_scope_note=CAPABILITY_SCOPE_NOTE,
        trace_npz_rel_by_variant={k: v.trace_npz_rel for k, v in outputs.items()},
        trace_npz_sha256_by_variant={k: v.trace_npz_sha256 for k, v in outputs.items()},
        t0_pre_capture_sha256=t0_pre,
        t0_post_restore_sha256_by_variant=t0_posts,
        t0_restore_matched=t0_ok,
        step_cursor_by_variant=cursors,
        all_finite=all_fin,
        physical_witness_passed=phys_ok,
        min_moving_coll_geom_z_m=min_geom_z if math.isfinite(min_geom_z) else -999.0,
        min_body_com_z_m=min_com_z if math.isfinite(min_com_z) else -999.0,
        compared_float32_words_per_pair=compared_words,
        w_eager_vs_w_graph_unequal_words=ew_words,
        w_graph_vs_u_graph_unequal_words=wu_words,
        w_graph_vs_pr_graph_unequal_words=wp_words,
        w_graph_final_seven_field_sha256=outputs["W_graph"].final_seven_field_sha256 if "W_graph" in outputs else "",
        u_graph_final_seven_field_sha256=outputs["U_graph"].final_seven_field_sha256 if "U_graph" in outputs else "",
        pr_graph_final_seven_field_sha256=outputs["PR_graph"].final_seven_field_sha256 if "PR_graph" in outputs else "",
        mj_overflow_union=mj_u,
        warp_error_union=wp_u,
        passed=(len(errs) == 0 and len(outputs) == 4 and phys_ok),
        errors=errs,
    )


def _safe_sample_guard(
    hooks: ProbeLaunchHooks,
    stage: ProbeStageId,
    gpu_model: Hpc3GpuModel,
    errors: list[str],
) -> StageResourceCheck:
    try:
        return hooks.sample_stage_guard(stage)
    except Exception as exc:
        logger.exception("_safe_sample_guard: recording the exception as a failed result")
        msg = f"{stage}_resource_sampler_exception: {type(exc).__name__}: {exc}"
        errors.append(msg)
        failed_vram = VramReading(
            telemetry_ok=False,
            source=msg,
            expected_gpu_uuid="",
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )
        return evaluate_stage_resource_guard(
            stage=stage,
            gpu_model=gpu_model,
            vram=failed_vram,
            wp_pool_highwater_mib=0.0,
            wp_pool_metric_source="unavailable",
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
    prelaunch_adapter_errors: list[str] | None = None,
) -> CapabilityProbeRecord:
    """Fail-closed stage executor; stops immediately on first failing stage without launching later GPU stages."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"phase0_probe_{cohort}_{gpu_model}.json"
    if out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing probe output: {out_json}")

    stage_guards: list[StageResourceCheck] = [pre_guard]
    errors: list[str] = list(prelaunch_adapter_errors or [])
    errors.extend(
        verify_prelaunch_prerequisites(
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
            logger.exception("execute_probe_pipeline: recording the exception as a failed result")
            synth_passed = False
            errors.append(f"synthetic_exception: {type(exc).__name__}: {exc}")
        g_syn = _safe_sample_guard(hooks, "synthetic", gpu_model, errors)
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
            logger.exception("execute_probe_pipeline: recording the exception as a failed result")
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
                logger.exception("execute_probe_pipeline: recording the exception as a failed result")
                failed_stage = sc
                errors.append(f"{sc}_exception: {type(exc).__name__}: {exc}")
                g_sc = _safe_sample_guard(hooks, sc, gpu_model, errors)
                stage_guards.append(g_sc)
                vram_post = g_sc.vram
                break
            g_sc = _safe_sample_guard(hooks, sc, gpu_model, errors)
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
            logger.exception("execute_probe_pipeline: recording the exception as a failed result")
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
        g_cu = _safe_sample_guard(hooks, "cupti", gpu_model, errors)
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
