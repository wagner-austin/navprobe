"""The Phase 0 probe pipeline fails closed: a failed prelaunch or stage stops every later GPU call."""

from __future__ import annotations

import pathlib
from typing import Literal

import numpy as np
import numpy.typing as npt
from phase0_record_fixtures import (
    HEX_A,
    HEX_B,
    HEX_C,
    HEX_D,
    make_guard,
    make_receipt,
    make_slurm_ctx,
    make_vram,
    make_warp_rt,
)

from navprobe_stage3b.phase0_constants import (
    COHORT_PACKAGE_PINS,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ProbeStageId,
    expected_trace_shapes,
)
from navprobe_stage3b.phase0_host_schema import StageResourceCheck
from navprobe_stage3b.phase0_pipeline import (
    PhysicalWitnessReading,
    ProbeLaunchHooks,
    SceneVariantLabel,
    SceneVariantOutput,
    execute_probe_pipeline,
    execute_scene_probe_sequence,
)
from navprobe_stage3b.phase0_schema import (
    CuptiProbeResult,
    SceneProbeParityResult,
    WitnessInjectionResult,
)


def test_fail_closed_prelaunch_never_calls_gpu_seam(tmp_path: pathlib.Path) -> None:
    """R1: bad arch/ABI/telemetry must stop at prelaunch without invoking ANY GPU launch hook."""
    called: list[str] = []

    def _boom_syn(_p: pathlib.Path, _d: pathlib.Path) -> tuple[bool, str]:
        called.append("synthetic")
        raise AssertionError("synthetic must not be called")

    def _boom_wit() -> WitnessInjectionResult:
        called.append("witness")
        raise AssertionError("witness must not be called")

    def _boom_sc(_s: str) -> SceneProbeParityResult:
        called.append("scene")
        raise AssertionError("scene must not be called")

    def _boom_cu() -> CuptiProbeResult:
        called.append("cupti")
        raise AssertionError("cupti must not be called")

    hooks = ProbeLaunchHooks(
        run_synthetic=_boom_syn,
        run_witness=_boom_wit,
        run_scene=_boom_sc,
        run_cupti=_boom_cu,
        sample_stage_guard=lambda st: make_guard(st),
    )
    vram = make_vram()
    rec = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_86",  # mismatch!
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=None,
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_pre",
        hooks=hooks,
    )
    assert rec.overall_passed is False
    assert rec.failed_stage == "prelaunch"
    assert called == []
    assert (tmp_path / "out_pre" / "phase0_probe_cu128_V100.json").is_file()

    # V2-1 residual: matching arch but warp_runtime=None MUST also fail at prelaunch without calling synthetic!
    rec_no_rt = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=None,
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_no_rt",
        hooks=hooks,
    )
    assert rec_no_rt.overall_passed is False
    assert rec_no_rt.failed_stage == "prelaunch"
    assert called == []


def test_fail_closed_stage_stops_next_stage_and_catches_scene_exception(tmp_path: pathlib.Path) -> None:
    """R1 & V2-3: failing synthetic or throwing scene stops later stages and writes structured JSON receipt."""
    called: list[str] = []

    def _fail_syn(_p: pathlib.Path, _d: pathlib.Path) -> tuple[bool, str]:
        called.append("synthetic")
        return False, ""

    def _never_wit() -> WitnessInjectionResult:
        called.append("witness")
        raise AssertionError("must not run after failed synthetic")

    def _never_sc(_s: str) -> SceneProbeParityResult:
        called.append("scene")
        raise AssertionError("must not run after failed synthetic")

    def _never_cu() -> CuptiProbeResult:
        called.append("cupti")
        raise AssertionError("must not run after failed synthetic")

    vram = make_vram()
    rec = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_syn",
        hooks=ProbeLaunchHooks(
            run_synthetic=_fail_syn,
            run_witness=_never_wit,
            run_scene=_never_sc,
            run_cupti=_never_cu,
            sample_stage_guard=lambda st: make_guard(st, vram),
        ),
    )
    assert rec.overall_passed is False
    assert rec.failed_stage == "synthetic"
    assert called == ["synthetic"]

    # V2-3: scene exception is caught cleanly and writes structured JSON without calling unitree or cupti
    scene_calls: list[str] = []

    def _boom_scene(sc: Literal["sharpa_wave", "unitree_g1_with_hands"]) -> SceneProbeParityResult:
        scene_calls.append(sc)
        raise RuntimeError("cudaErrorNoKernelImageForDevice")

    rec_exc = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_exc",
        hooks=ProbeLaunchHooks(
            run_synthetic=lambda _p, _d: (True, HEX_C),
            run_witness=lambda: WitnessInjectionResult(
                attempted=True, passed=True, step0_mj_or=6, step0_wp_err=5, step1_mj_or=0, step1_wp_err=0, cursor=2, error=""
            ),
            run_scene=_boom_scene,
            run_cupti=_never_cu,
            sample_stage_guard=lambda st: make_guard(st, vram),
        ),
    )
    assert rec_exc.overall_passed is False
    assert rec_exc.failed_stage == "sharpa_wave"
    assert scene_calls == ["sharpa_wave"]
    assert (tmp_path / "out_exc" / "phase0_probe_cu128_V100.json").is_file()

    # V3-3: raising resource sampler must NOT escape, must write structured JSON, and stop subsequent stages
    post_sampler_calls: list[str] = []

    def _boom_sampler(_st: ProbeStageId) -> StageResourceCheck:
        raise RuntimeError("injected telemetry adapter failure")

    def _rec_wit() -> WitnessInjectionResult:
        post_sampler_calls.append("witness")
        return WitnessInjectionResult(
            attempted=True, passed=False, step0_mj_or=0, step0_wp_err=0, step1_mj_or=0, step1_wp_err=0, cursor=0, error=""
        )

    rec_samp = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_samp",
        hooks=ProbeLaunchHooks(
            run_synthetic=lambda _p, _d: (True, HEX_C),
            run_witness=_rec_wit,
            run_scene=_never_sc,
            run_cupti=_never_cu,
            sample_stage_guard=_boom_sampler,
        ),
    )
    assert rec_samp.overall_passed is False
    assert rec_samp.failed_stage == "synthetic"
    assert post_sampler_calls == []
    assert any("injected telemetry adapter failure" in e for e in rec_samp.errors)
    assert rec_samp.stage_resource_guards[-1].vram.telemetry_ok is False
    assert rec_samp.stage_resource_guards[-1].wp_pool_metric_source == "unavailable"
    assert (tmp_path / "out_samp" / "phase0_probe_cu128_V100.json").is_file()

    # V3-3 + V3-2: prelaunch adapter failure & missing image_record path/hash stop at prelaunch with structured JSON
    rec_adapt = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=make_slurm_ctx(image_record_image_path="", image_record_image_sha256=""),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=make_receipt(),
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        out_dir=tmp_path / "out_adapt",
        hooks=ProbeLaunchHooks(
            run_synthetic=lambda _p, _d: (_ for _ in ()).throw(AssertionError("must not call synthetic")),
            run_witness=_never_wit,
            run_scene=_never_sc,
            run_cupti=_never_cu,
            sample_stage_guard=lambda st: make_guard(st, vram),
        ),
        prelaunch_adapter_errors=["overlay_inspect_adapter_failed:OSError:bad.so"],
    )
    assert rec_adapt.overall_passed is False
    assert rec_adapt.failed_stage == "prelaunch"
    assert any("overlay_inspect_adapter_failed" in e for e in rec_adapt.errors)
    assert (tmp_path / "out_adapt" / "phase0_probe_cu128_V100.json").is_file()


def test_scene_variant_sequence_stops_at_first_physical_failure() -> None:
    """V3-1 delivered-sequence CPU test: finite below-floor/negative-COM W_eager stops BEFORE W_graph/U/PR."""
    shapes = expected_trace_shapes("sharpa_wave", 1, 10)
    trace: dict[str, npt.NDArray[np.generic]] = {k: np.zeros(sh, dtype=np.float32) for k, sh in shapes.items()}
    final: dict[str, npt.NDArray[np.generic]] = {k: arr[-1] for k, arr in trace.items()}

    def _make_out(vl: SceneVariantLabel) -> SceneVariantOutput:
        return SceneVariantOutput(
            trace_fields=trace,
            final_fields=final,
            final_seven_field_sha256=HEX_C,
            t0_pre_capture_sha256=HEX_B,
            t0_post_restore_sha256=HEX_B,
            mj_overflow_hist=np.zeros((10,), dtype=np.int32),
            warp_error_hist=np.zeros((10,), dtype=np.int32),
            step_cursor=10,
            trace_npz_rel=f"probe_trace_sharpa_wave_{vl}.npz",
            trace_npz_sha256=HEX_A,
        )

    called_fail: list[SceneVariantLabel] = []

    def _run_fail(vl: SceneVariantLabel) -> SceneVariantOutput:
        called_fail.append(vl)
        return _make_out(vl)

    res_fail = execute_scene_probe_sequence(
        scene="sharpa_wave",
        steps=10,
        run_variant=_run_fail,
        eval_physical_witness=lambda _q: PhysicalWitnessReading(
            all_envs_passed=False, min_moving_coll_geom_z_m=-0.010, min_body_com_z_m=-0.010
        ),
    )
    assert res_fail.passed is False
    assert called_fail == ["W_eager"]
    assert res_fail.min_body_com_z_m == -0.010
    assert list(res_fail.trace_npz_sha256_by_variant.keys()) == ["W_eager"]

    # Positive full 4-variant sequence reuses validated W_eager physical witness once exact qpos parity holds
    called_ok: list[SceneVariantLabel] = []
    phys_calls = 0

    def _run_ok(vl: SceneVariantLabel) -> SceneVariantOutput:
        called_ok.append(vl)
        return _make_out(vl)

    def _ok_phys(_q: npt.NDArray[np.float32]) -> PhysicalWitnessReading:
        nonlocal phys_calls
        phys_calls += 1
        return PhysicalWitnessReading(all_envs_passed=True, min_moving_coll_geom_z_m=-0.010, min_body_com_z_m=0.050)

    res_ok = execute_scene_probe_sequence(
        scene="sharpa_wave",
        steps=10,
        run_variant=_run_ok,
        eval_physical_witness=_ok_phys,
    )
    assert res_ok.passed is True
    assert called_ok == ["W_eager", "W_graph", "U_graph", "PR_graph"]
    assert phys_calls == 1
