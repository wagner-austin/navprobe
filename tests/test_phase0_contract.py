"""Comprehensive positive and negative CPU tests for Stage 3B Phase 0 (closing R1-R6)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from navprobe_stage3b.build_overlay import (
    build_nvcc_commands,
    parse_cuobjdump_elf_sections,
    parse_make_deps,
)
from navprobe_stage3b.phase0_compare import (
    TRACKED_SEVEN_FIELDS,
    compare_native_trajectories,
    compare_scene_trajectories,
    evaluate_stage_resource_guard,
    verify_scene_closure_manifest,
)
from navprobe_stage3b.phase0_constants import (
    ARCH_TO_INT,
    COHORT_PACKAGE_PINS,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ProbeStageId,
    expected_trace_shapes,
    expected_trace_word_count,
    parse_driver_major,
)
from navprobe_stage3b.phase0_pipeline import (
    PhysicalWitnessReading,
    ProbeLaunchHooks,
    SceneVariantLabel,
    SceneVariantOutput,
    execute_probe_pipeline,
    execute_scene_probe_sequence,
)
from navprobe_stage3b.phase0_schema import (
    CapabilityProbeRecord,
    CuptiProbeResult,
    ImageRecord,
    OverlayBuildReceipt,
    SceneProbeParityResult,
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
    WitnessInjectionResult,
)
from stage2_pkg.schema import CuptiDropQueryResult, CuptiProfileReport, CuptiTopKernel

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HPC3_SRC = pathlib.Path("/home/corvis/PROJECTS/API/tools/hpc3/src")
PLATFORM_CORE_SRC = pathlib.Path("/home/corvis/PROJECTS/API/libs/platform_core/src")
HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64


def _make_vram(gpu_uuid: str = "GPU-111", gpu_name: str = "Tesla V100-PCIE-16GB", free_mib: float = 15500.0) -> VramReading:
    return VramReading(
        telemetry_ok=True,
        source="nvidia-smi:uuid_matched",
        expected_gpu_uuid=gpu_uuid,
        gpu_uuid=gpu_uuid,
        gpu_name=gpu_name,
        driver_version="570.124.06",
        total_mib=16384.0,
        used_mib=200.0,
        free_mib=free_mib,
    )


def _make_guard(stage: ProbeStageId, vram: VramReading | None = None, pool_mib: float = 64.0) -> StageResourceCheck:
    return evaluate_stage_resource_guard(
        stage=stage, gpu_model="V100", vram=vram or _make_vram(), wp_pool_highwater_mib=pool_mib
    )


def _make_receipt(
    compiled_arch_symbol: int = 70,
    cudart_version_symbol: int = 12080,
    elf_sections: list[str] | None = None,
) -> OverlayBuildReceipt:
    return OverlayBuildReceipt(
        cohort="cu128",
        target_arch="sm_70",
        target_arch_int=70,
        compiled_arch_symbol=compiled_arch_symbol,
        cudart_version_symbol=cudart_version_symbol,
        warp_commit="40c0224dcff24eddfdccfc0dd74eaa04ef69c8e9",
        cccl_commit="5fb1013e3c6f72877a2ebd30f54fe5158d64eec4",
        nvcc_path="/usr/local/cuda/bin/nvcc",
        nvcc_version="release 12.8",
        gxx_version="g++ 13.3.0",
        command=["nvcc"],
        dep_command=["nvcc", "-M"],
        inputs_sha256={"det_overlay_cu": HEX_A},
        dep_raw_file="overlay_dep_raw_cu128_sm_70.txt",
        dep_raw_sha256=HEX_A,
        included_header_count=100,
        included_closure_digest_sha256=HEX_B,
        header_closure_tar_file="overlay_header_closure_cu128_sm_70.tar.gz",
        header_closure_tar_sha256=HEX_C,
        cuobjdump_elf_sections=elf_sections if elf_sections is not None else ["det_overlay.1.sm_70.cubin"],
        output_so_name="libwarp_det_overlay_cu128_sm_70.so",
        output_so_sha256=HEX_D,
        output_so_bytes=1024,
    )


def _make_scene_probe(
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
    *,
    passed: bool = True,
    t0_restore_matched: bool = True,
    step_cursor: int = 10,
    all_finite: bool = True,
    physical_witness_passed: bool = True,
) -> SceneProbeParityResult:
    sc_lit: Literal["sharpa_wave", "unitree_g1_with_hands"] = scene
    variants = ("W_eager", "W_graph", "U_graph", "PR_graph")
    return SceneProbeParityResult(
        scene=sc_lit,
        nworld=1,
        steps=10,
        capability_scope_note="s0..10 capability probe only",
        trace_npz_rel_by_variant={v: f"probe_trace_{sc_lit}_{v}.npz" for v in variants},
        trace_npz_sha256_by_variant={v: HEX_A for v in variants},
        t0_pre_capture_sha256=HEX_B,
        t0_post_restore_sha256_by_variant={v: (HEX_B if t0_restore_matched else HEX_C) for v in variants},
        t0_restore_matched=t0_restore_matched,
        step_cursor_by_variant={v: step_cursor for v in variants},
        all_finite=all_finite,
        physical_witness_passed=physical_witness_passed,
        min_moving_coll_geom_z_m=-0.010,
        min_body_com_z_m=0.100,
        compared_float32_words_per_pair=expected_trace_word_count(sc_lit, 1, 10),
        w_eager_vs_w_graph_unequal_words=0,
        w_graph_vs_u_graph_unequal_words=0,
        w_graph_vs_pr_graph_unequal_words=0,
        w_graph_final_seven_field_sha256=HEX_C,
        u_graph_final_seven_field_sha256=HEX_C,
        pr_graph_final_seven_field_sha256=HEX_C,
        mj_overflow_union=0,
        warp_error_union=0,
        passed=passed,
        errors=[] if passed else ["injected"],
    )


def _make_cupti_report(health_ok: bool = True, dropped: int = 0) -> CuptiProfileReport:
    q = CuptiDropQueryResult(
        phase="measured", context_id=0, context_handle_hex="0x0", stream_id=0, ok=True, dropped=dropped, error=None
    )
    return CuptiProfileReport(
        raw_events_jsonl_gz="cupti_probe.jsonl.gz",
        raw_events_sha256=HEX_A,
        record_count=500,
        kernel_record_count=400,
        memset_record_count=90,
        memcpy_record_count=10,
        warmup_invalid_timestamp_count=0,
        invalid_timestamp_count=0,
        mapped_context_handles={"1": "0x1234"},
        drop_query_semantics_note="global zero-drop witness",
        warmup_drop_queries=[q],
        measured_drop_queries=[q],
        all_drop_queries_ok=health_ok,
        warmup_dropped_total=0,
        measured_dropped_total=dropped,
        health_ok=health_ok,
        health_errors=[] if health_ok else ["drop"],
        gpu_union_ms_per_step=1.2,
        gpu_sum_ms_per_step=1.3,
        gpu_overlap_ms_per_step=0.1,
        unattributed_wall_gap_ms_per_step=0.2,
        buckets_ms_per_step={"cub_radix_sort": 0.4},
        buckets_pct_of_gpu_union={"cub_radix_sort": 33.3},
        buckets_pct_of_gpu_sum={"cub_radix_sort": 30.8},
        top_kernels=[CuptiTopKernel(event="k", bucket="cub_radix_sort", count=10, total_ms=2.0, ms_per_step=0.4)],
    )


def _make_cupti_probe_ok() -> CuptiProbeResult:
    return CuptiProbeResult(
        attempted=True,
        passed=True,
        steps=5,
        measured_wall_ms=14.2,
        t0_pre_capture_sha256=HEX_B,
        t0_post_restore_sha256=HEX_B,
        t0_restore_matched=True,
        step_cursor=5,
        mj_overflow_union=0,
        warp_error_union=0,
        final_state_all_finite=True,
        final_state_npz_rel="cupti_probe_cu128_V100.final_state.npz",
        final_state_npz_sha256=HEX_C,
        cupti_vs_pr_step_parity_checked=True,
        cupti_vs_pr_step_unequal_words=0,
        report=_make_cupti_report(),
        error="",
    )


COMMIT_40 = "1" * 40


def _make_slurm_ctx(
    *,
    restart_count: int = 0,
    env_git_commit: str = COMMIT_40,
    image_record_image_path: str = "/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
    image_record_image_sha256: str = HEX_A,
    image_record_build_job_id: str = "60488190",
) -> SlurmNodeContext:
    return SlurmNodeContext(
        hostname="hpc3-gpu-16-00",
        slurm_job_id="99999",
        slurm_restart_count=restart_count,
        slurm_partition="free-gpu",
        slurm_nodelist="hpc3-gpu-16-00",
        slurm_job_qos="low",
        slurm_job_qos_source="env",
        cuda_visible_devices="0",
        tmpdir="/tmp/99999",
        warp_cache_dir="/tmp/99999/warp_cache",
        image_record_path="/pub/wagnera3/navprobe-stage3b/pinned_refs/image_record.json",
        image_record_sha256=HEX_B,
        image_record_image_path=image_record_image_path,
        image_record_image_sha256=image_record_image_sha256,
        image_record_git_commit=COMMIT_40,
        image_record_build_job_id=image_record_build_job_id,
        container_env_git_commit=env_git_commit,
        apptainer_container_env="/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
        apptainer_container_source="APPTAINER_CONTAINER",
        container_image_path="/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
        container_image_sha256=HEX_A,
        container_image_sha256_verified=True,
    )


def _make_warp_rt() -> WarpRuntimeProvenance:
    return WarpRuntimeProvenance(
        warp_package_version="1.20.0+cu12",
        warp_toolkit_version="12.8",
        warp_driver_version="12.8",
        cuda_driver_api_version=12080,
        nvrtc_version="12.8",
        nvrtc_source="warp_runtime_wp_nvrtc_version",
        nvrtc_supported_archs=[70, 75, 80, 86, 89, 120],
        overlay_cudart_version=12080,
    )


def _make_complete_positive_record() -> CapabilityProbeRecord:
    vram = _make_vram()
    guards = [
        _make_guard("prelaunch", vram),
        _make_guard("synthetic", vram),
        _make_guard("sharpa_wave", vram),
        _make_guard("unitree_g1_with_hands", vram),
        _make_guard("cupti", vram),
    ]
    return CapabilityProbeRecord(
        cohort="cu128",
        gpu_model_requested="V100",
        expected_arch="sm_70",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        detected_driver_version="570.124.06",
        driver_major_ge_580_necessary_not_sufficient=False,
        warp_runtime=_make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_context=_make_slurm_ctx(),
        vram_pre=vram,
        vram_post=vram,
        stage_resource_guards=guards,
        overlay_so_path="/pub/wagnera3/navprobe-stage3b/libwarp_det_overlay_cu128_sm_70.so",
        overlay_so_sha256=HEX_D,
        overlay_build_receipt_path="/pub/wagnera3/navprobe-stage3b/overlay_build_manifest_cu128_sm_70.json",
        overlay_build_receipt_sha256=HEX_B,
        overlay_build_receipt_so_sha256=HEX_D,
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        synthetic_counterexamples_attempted=True,
        synthetic_counterexamples_passed=True,
        synthetic_raw_bits_sha256=HEX_C,
        witness_injection=WitnessInjectionResult(
            attempted=True, passed=True, step0_mj_or=6, step0_wp_err=5, step1_mj_or=0, step1_wp_err=0, cursor=2, error=""
        ),
        scene_probes=[_make_scene_probe("sharpa_wave"), _make_scene_probe("unitree_g1_with_hands")],
        cupti_probe=_make_cupti_probe_ok(),
        failed_stage=None,
        overall_passed=True,
        errors=[],
    )


def test_image_spec_and_all_hpc3_run_docs_decode_cleanly() -> None:
    """Validate ImageSpec, Workspace template, and all 6 concrete RunSpec docs under tools/hpc3."""
    for p in (str(HPC3_SRC), str(PLATFORM_CORE_SRC)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from hpc3.contracts.image_spec import decode_image_spec
    from hpc3.contracts.run import resolve_run
    from hpc3.contracts.workspace import decode_workspace

    img_raw = json.loads((REPO_ROOT / "contracts" / "navprobe-cu128-image-spec.json").read_text(encoding="utf-8"))
    img_spec = decode_image_spec(img_raw)
    assert img_spec["project"] == "navprobe-stage3b"
    assert "warp-lang" not in [r.split("==")[0] for r in img_spec["requirements"]]
    assert "mujoco-warp" not in [r.split("==")[0] for r in img_spec["requirements"]]

    jobs_dir = REPO_ROOT / "contracts" / "hpc3_jobs"
    ws_raw = json.loads((jobs_dir / "workspace_template_navprobe_stage3b.json").read_text(encoding="utf-8"))
    ws = decode_workspace(ws_raw, config_dir=jobs_dir, ledger_dir=jobs_dir)

    for run_name in (
        "phase0a_overlay_build_run.json",
        "phase0b_probe_V100_run.json",
        "phase0b_probe_A30_run.json",
        "phase0b_probe_A100_run.json",
        "phase0b_probe_L40S_run.json",
        "phase0b_probe_RTX6000_run.json",
    ):
        run_raw = json.loads((jobs_dir / run_name).read_text(encoding="utf-8"))
        job = resolve_run(ws, run_raw)
        assert job["project"] == "navprobe-stage3b"


def test_parse_make_deps_rejects_missing_dependency() -> None:
    """Codex counterexample #4: missing dependency path must raise FileNotFoundError, never be omitted."""
    existing = str(REPO_ROOT / "pyproject.toml")
    with pytest.raises(FileNotFoundError):
        parse_make_deps(f"det_overlay.o: /definitely/missing/navprobe-header.h {existing}")
    ok = parse_make_deps(f"det_overlay.o: {existing}")
    assert ok == [pathlib.Path(existing).resolve()]


def test_cuobjdump_elf_parser_and_foreign_sm_rejection() -> None:
    sample = "ELF file    1: det_overlay.1.sm_70.cubin\nELF file    2: det_overlay.2.sm_70.cubin\n"
    assert parse_cuobjdump_elf_sections(sample) == ["det_overlay.1.sm_70.cubin", "det_overlay.2.sm_70.cubin"]
    assert _make_receipt().compiled_arch_symbol == 70
    with pytest.raises(ValidationError):
        _make_receipt(elf_sections=[])
    with pytest.raises(ValidationError):
        _make_receipt(elf_sections=["det_overlay.1.sm_70.cubin", "det_overlay.2.sm_86.cubin"])
    with pytest.raises(ValidationError):
        _make_receipt(compiled_arch_symbol=86)
    with pytest.raises(ValidationError):
        _make_receipt(cudart_version_symbol=13020)


def test_compare_native_trajectories_rejects_nan_extra_missing_and_counts_words() -> None:
    """Codex counterexamples #2 & #3: identical NaNs/Infs and missing/extra keys must be rejected."""
    base: dict[str, npt.NDArray[np.generic]] = {
        k: np.zeros((11, 1, 2), dtype=np.float32) for k in TRACKED_SEVEN_FIELDS
    }
    copy_ok = {k: v.copy() for k, v in base.items()}
    res_ok = compare_native_trajectories(base, copy_ok)
    assert res_ok.passed is True
    assert res_ok.unequal_float32_words == 0
    assert res_ok.total_compared_float32_words == 7 * 11 * 2

    # Identical NaNs must fail
    nan_lhs = {k: v.copy() for k, v in base.items()}
    nan_lhs["qpos"] = np.full((11, 1, 2), np.nan, dtype=np.float32)
    nan_rhs = {k: v.copy() for k, v in nan_lhs.items()}
    res_nan = compare_native_trajectories(nan_lhs, nan_rhs)
    assert res_nan.passed is False
    assert res_nan.lhs_all_finite is False

    # Extra RHS key must fail
    extra_rhs = dict(copy_ok)
    extra_rhs["unexpected"] = np.ones((1,), dtype=np.float32)
    res_extra = compare_native_trajectories(base, extra_rhs)
    assert res_extra.passed is False
    assert res_extra.exact_keys is False

    # Missing RHS key must fail
    missing_rhs = {k: v for k, v in copy_ok.items() if k != "sensordata"}
    res_miss = compare_native_trajectories(base, missing_rhs)
    assert res_miss.passed is False

    # -0.0 vs +0.0 counts exactly 1 unequal float32 word
    neg_zero = {k: v.copy() for k, v in base.items()}
    neg_zero["qpos"][0, 0, 0] = np.float32(-0.0)
    res_nz = compare_native_trajectories(base, neg_zero)
    assert res_nz.passed is False
    assert res_nz.unequal_float32_words == 1

    # V2-2 residual: arbitrary (1,) shapes MUST be rejected by compare_scene_trajectories
    wrong_shape: dict[str, npt.NDArray[np.generic]] = {k: np.zeros((1,), dtype=np.float32) for k in TRACKED_SEVEN_FIELDS}
    res_ws = compare_scene_trajectories(scene="sharpa_wave", nworld=1, steps=10, lhs=wrong_shape, rhs=wrong_shape)
    assert res_ws.passed is False
    assert res_ws.exact_shapes_and_dtypes is False
    exact_shapes = expected_trace_shapes("sharpa_wave", 1, 10)
    good_scene: dict[str, npt.NDArray[np.generic]] = {
        k: np.zeros(sh, dtype=np.float32) for k, sh in exact_shapes.items()
    }
    res_exact = compare_scene_trajectories(scene="sharpa_wave", nworld=1, steps=10, lhs=good_scene, rhs=good_scene)
    assert res_exact.passed is True
    assert res_exact.total_compared_float32_words == expected_trace_word_count("sharpa_wave", 1, 10)


def test_complete_positive_record_and_rejection_boundaries() -> None:
    """Verify complete positive fixture passes AND every Codex R3 rejection boundary fails."""
    good = _make_complete_positive_record()
    assert good.overall_passed is True

    # Impossible-success record (Codex counterexample #1): empty scenes, bad ABI, bad CUDART, failed subchecks
    with pytest.raises(ValidationError):
        good.model_copy(update={"overlay_abi_version": 999}).model_validate(
            {**good.model_dump(), "overlay_abi_version": 999}
        )
    bad_patches: list[dict[str, object]] = [
        {"overlay_cudart_version": 0},
        {"detected_gpu_name": "NVIDIA A100-PCIE-80GB"},
        {"installed_packages": {}},
        {"installed_package_record_sha256": {}},
        {"slurm_context": {**good.slurm_context.model_dump(), "container_image_sha256_verified": False}},
        {"scene_probes": []},
        {"synthetic_counterexamples_passed": False},
        {"scene_closure_file_count": 0},
        {"warp_runtime": None},
    ]
    for bad_patch in bad_patches:
        with pytest.raises(ValidationError):
            CapabilityProbeRecord.model_validate({**good.model_dump(), **bad_patch})

    # Zero witness cursor, bad t0 restore, and V3-1 canonical COM>=0.0 / geom>=-0.025 boundaries
    with pytest.raises(ValidationError):
        _make_scene_probe("sharpa_wave", passed=True, step_cursor=0)
    with pytest.raises(ValidationError):
        _make_scene_probe("sharpa_wave", passed=True, t0_restore_matched=False)
    bad_geom = good.scene_probes[0].model_dump()
    bad_geom["min_moving_coll_geom_z_m"] = -99.0
    bad_geom["min_body_com_z_m"] = -99.0
    with pytest.raises(ValidationError):
        SceneProbeParityResult.model_validate(bad_geom)
    # V3-1 counterexample: COM=-0.010 m MUST be rejected (canonical witnesses.py:178 requires COM>=0.0)
    bad_com = good.scene_probes[0].model_dump()
    bad_com["min_body_com_z_m"] = -0.010
    with pytest.raises(ValidationError):
        SceneProbeParityResult.model_validate(bad_com)
    # Exact boundary geom=-0.025 m, COM=0.0 m MUST pass
    exact_boundary = good.scene_probes[0].model_dump()
    exact_boundary["min_moving_coll_geom_z_m"] = -0.025
    exact_boundary["min_body_com_z_m"] = 0.0
    assert SceneProbeParityResult.model_validate(exact_boundary).passed is True
    # V3-2 strict ImageRecord fixture + malformed/missing-path/missing-hash/git-commit-only rejections
    good_img_rec = ImageRecord(
        project="navprobe-stage3b",
        image_name="navprobe-cu128.sif",
        image_path="/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
        image_sha256=HEX_A,
        git_commit=COMMIT_40,
        build_job_id="60488190",
        build_partition="free",
        build_qos="low",
    )
    assert ImageRecord.model_validate_json(good_img_rec.model_dump_json()).build_job_id == "60488190"
    for bad_rec_json in (
        json.dumps({"git_commit": COMMIT_40}),
        json.dumps({**good_img_rec.model_dump(), "image_path": ""}),
        json.dumps({**good_img_rec.model_dump(), "image_sha256": ""}),
        json.dumps({**good_img_rec.model_dump(), "git_commit": "short"}),
        json.dumps({**good_img_rec.model_dump(), "build_job_id": ""}),
    ):
        with pytest.raises(ValidationError):
            ImageRecord.model_validate_json(bad_rec_json)
    # V2-2 CUPTI residual: all_drop_queries_ok=False, kernel_record_count=0, health_errors nonempty rejected even if health_ok=True
    bad_cupti = good.cupti_probe.model_dump()
    bad_cupti["report"]["all_drop_queries_ok"] = False
    bad_cupti["report"]["kernel_record_count"] = 0
    bad_cupti["report"]["health_errors"] = ["injected query error"]
    with pytest.raises(ValidationError):
        CuptiProbeResult.model_validate(bad_cupti)
    # V2-3 CUPTI residual: nonzero MJ overflow or nonzero step-5 parity drift rejected
    bad_cupti_phys = good.cupti_probe.model_dump()
    bad_cupti_phys["mj_overflow_union"] = 2
    with pytest.raises(ValidationError):
        CuptiProbeResult.model_validate(bad_cupti_phys)
    bad_cupti_parity = good.cupti_probe.model_dump()
    bad_cupti_parity["cupti_vs_pr_step_unequal_words"] = 1
    with pytest.raises(ValidationError):
        CuptiProbeResult.model_validate(bad_cupti_parity)
    # V2-1 pool metric unavailable rejected
    g_unavail = evaluate_stage_resource_guard(
        stage="prelaunch", gpu_model="V100", vram=_make_vram(), wp_pool_highwater_mib=0.0, wp_pool_metric_source="unavailable"
    )
    assert g_unavail.guard_passed is False
    # V2-4 restart count and GIT_COMMIT mismatch rejected
    with pytest.raises(ValidationError):
        CapabilityProbeRecord.model_validate({**good.model_dump(), "slurm_context": _make_slurm_ctx(restart_count=1).model_dump()})
    with pytest.raises(ValidationError):
        CapabilityProbeRecord.model_validate({**good.model_dump(), "slurm_context": _make_slurm_ctx(env_git_commit="deadbeef").model_dump()})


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
        sample_stage_guard=lambda st: _make_guard(st),
    )
    vram = _make_vram()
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
        slurm_ctx=_make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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
        slurm_ctx=_make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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

    vram = _make_vram()
    rec = execute_probe_pipeline(
        cohort="cu128",
        gpu_model="V100",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        warp_runtime=_make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=_make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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
            sample_stage_guard=lambda st: _make_guard(st, vram),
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
        warp_runtime=_make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=_make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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
            sample_stage_guard=lambda st: _make_guard(st, vram),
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
        warp_runtime=_make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=_make_slurm_ctx(),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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
        warp_runtime=_make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_ctx=_make_slurm_ctx(image_record_image_path="", image_record_image_sha256=""),
        require_slurm=True,
        vram_pre=vram,
        pre_guard=_make_guard("prelaunch", vram),
        overlay_so_path=tmp_path / "x.so",
        overlay_so_sha256=HEX_D,
        overlay_receipt_path=tmp_path / "r.json",
        overlay_receipt_sha256=HEX_B,
        overlay_receipt=_make_receipt(),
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
            sample_stage_guard=lambda st: _make_guard(st, vram),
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


def test_verify_scene_closure_manifest_canonical_files_sha256_layout(tmp_path: pathlib.Path) -> None:
    """Verify canonical Stage 3A scene_closure_manifest.json (`files_sha256` under `root_dir/scenes/`)."""
    scene_file = tmp_path / "scenes" / "menagerie_370c4396" / "sharpa_wave" / "scene.xml"
    scene_file.parent.mkdir(parents=True, exist_ok=True)
    payload = b"<mujoco/>"
    scene_file.write_bytes(payload)
    file_sha = hashlib.sha256(payload).hexdigest()
    manifest_path = tmp_path / "scene_closure_manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "file_count": 1, "files_sha256": {"menagerie_370c4396/sharpa_wave/scene.xml": file_sha}}),
        encoding="utf-8",
    )
    m_sha, count = verify_scene_closure_manifest(tmp_path, manifest_path)
    assert m_sha == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert count == 1

    # Tampered file digest must fail
    scene_file.write_bytes(b"<mujoco model='tampered'/>")
    with pytest.raises(ValueError):
        verify_scene_closure_manifest(tmp_path, manifest_path)

    # Wrong key ('files' instead of 'files_sha256') must fail
    bad_man = tmp_path / "bad_manifest.json"
    bad_man.write_text(json.dumps({"file_count": 1, "files": {"a": file_sha}}), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_scene_closure_manifest(tmp_path, bad_man)


def test_det_overlay_cu_uses_cuda128_versioned_graph_wrappers() -> None:
    """Prevent bare CUDA 13 graph capture API calls outside the CUDART_VERSION>=13000 wrappers."""
    src = (REPO_ROOT / "src" / "navprobe_stage3b" / "overlay_src" / "det_overlay.cu").read_text(encoding="utf-8")
    lines = src.splitlines()
    for api in ("cudaStreamGetCaptureInfo(", "cudaGraphAddNode(", "cudaStreamUpdateCaptureDependencies("):
        bare_hits = [i + 1 for i, ln in enumerate(lines) if api in ln]
        assert len(bare_hits) == 1, f"Expected exactly 1 wrapper-guarded {api} occurrence, got lines {bare_hits}"


def test_build_nvcc_commands_and_driver_major() -> None:
    for sm, val in ARCH_TO_INT.items():
        dep_cmd, comp_cmd = build_nvcc_commands(
            nvcc=pathlib.Path("/usr/local/cuda/bin/nvcc"),
            target_arch=sm,
            headers_root=pathlib.Path("/tmp/hdrs"),
            src_cu=pathlib.Path("/tmp/det_overlay.cu"),
            out_so=pathlib.Path(f"/tmp/out_{sm}.so"),
            extra_include_dirs=[],
            extra_lib_dirs=[],
        )
        assert f"-arch={sm}" in dep_cmd and f"-arch={sm}" in comp_cmd
        assert f"-DWP_OVERLAY_COMPILED_ARCH={val}" in dep_cmd and f"-DWP_OVERLAY_COMPILED_ARCH={val}" in comp_cmd
    assert parse_driver_major("580.65.06") == 580
    with pytest.raises(ValueError):
        parse_driver_major("unknown")
