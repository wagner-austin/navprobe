"""Comprehensive positive and negative CPU tests for Stage 3B Phase 0 (closing R1-R6)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import numpy.typing as npt
import pytest
from phase0_record_fixtures import (
    COMMIT_40,
    HEX_A,
    make_complete_positive_record,
    make_receipt,
    make_scene_probe,
    make_slurm_ctx,
    make_vram,
)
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
)
from navprobe_stage3b.phase0_constants import (
    ARCH_TO_INT,
    expected_trace_shapes,
    expected_trace_word_count,
    parse_driver_major,
)
from navprobe_stage3b.phase0_host_schema import ImageRecord
from navprobe_stage3b.phase0_schema import (
    CapabilityProbeRecord,
    CuptiProbeResult,
    SceneProbeParityResult,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PHASE0_HPC3_RUN_DOCS: tuple[str, ...] = (
    "phase0a_overlay_build_run.json",
    "phase0b_probe_V100_run.json",
    "phase0b_probe_A30_run.json",
    "phase0b_probe_A100_run.json",
    "phase0b_probe_L40S_run.json",
    "phase0b_probe_RTX6000_run.json",
)
_WHEEL_ONLY_PKGS = frozenset({"warp-lang", "mujoco-warp", "warp_lang", "mujoco_warp"})


def test_image_spec_installs_warp_and_mujoco_warp_only_from_its_pinned_wheels() -> None:
    """Warp and MuJoCo-Warp must come from the listed wheel files, never resolved from the requirement list.

    The HPC3 tool decodes this spec and the job documents beside it when a job is submitted; this
    test holds the navprobe side of the contract without importing that tool.
    """
    img_raw = json.loads((REPO_ROOT / "contracts" / "navprobe-cu128-image-spec.json").read_text(encoding="utf-8"))
    requirement_names = {r.split("==")[0] for r in img_raw["requirements"]}

    assert img_raw["project"] == "navprobe-stage3b"
    assert _WHEEL_ONLY_PKGS.isdisjoint(requirement_names)
    assert "warp_lang-1.20.0+cu12-py3-none-manylinux_2_28_x86_64.whl" in img_raw["wheels"]
    assert "mujoco_warp-4.1.0-py3-none-any.whl" in img_raw["wheels"]


def test_image_spec_and_all_hpc3_run_docs_decode_cleanly() -> None:
    """Decode ImageSpec, Workspace template, and all 6 RunSpec docs when optional hpc3 is importable."""
    sys_path_before = list(sys.path)
    if importlib.util.find_spec("hpc3") is None:
        pytest.skip(
            "optional hpc3 package is not importable in this environment; "
            "install or expose hpc3 on PYTHONPATH to run canonical HPC3 spec/run decode checks"
        )
    from hpc3.contracts.image_spec import decode_image_spec
    from hpc3.contracts.run import resolve_run
    from hpc3.contracts.workspace import decode_workspace

    img_raw = json.loads((REPO_ROOT / "contracts" / "navprobe-cu128-image-spec.json").read_text(encoding="utf-8"))
    img_spec = decode_image_spec(img_raw)
    assert img_spec["project"] == "navprobe-stage3b"
    requirement_names = {r.split("==")[0] for r in img_spec["requirements"]}
    assert _WHEEL_ONLY_PKGS.isdisjoint(requirement_names)

    jobs_dir = REPO_ROOT / "contracts" / "hpc3_jobs"
    ws_raw = json.loads((jobs_dir / "workspace_template_navprobe_stage3b.json").read_text(encoding="utf-8"))
    ws = decode_workspace(ws_raw, config_dir=jobs_dir, ledger_dir=jobs_dir)

    for run_name in PHASE0_HPC3_RUN_DOCS:
        run_raw = json.loads((jobs_dir / run_name).read_text(encoding="utf-8"))
        job = resolve_run(ws, run_raw)
        assert job["project"] == "navprobe-stage3b"

    assert list(sys.path) == sys_path_before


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
    assert make_receipt().compiled_arch_symbol == 70
    with pytest.raises(ValidationError):
        make_receipt(elf_sections=[])
    with pytest.raises(ValidationError):
        make_receipt(elf_sections=["det_overlay.1.sm_70.cubin", "det_overlay.2.sm_86.cubin"])
    with pytest.raises(ValidationError):
        make_receipt(compiled_arch_symbol=86)
    with pytest.raises(ValidationError):
        make_receipt(cudart_version_symbol=13020)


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
    good = make_complete_positive_record()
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
        make_scene_probe("sharpa_wave", passed=True, step_cursor=0)
    with pytest.raises(ValidationError):
        make_scene_probe("sharpa_wave", passed=True, t0_restore_matched=False)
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
        stage="prelaunch", gpu_model="V100", vram=make_vram(), wp_pool_highwater_mib=0.0, wp_pool_metric_source="unavailable"
    )
    assert g_unavail.guard_passed is False
    # V2-4 restart count and GIT_COMMIT mismatch rejected
    with pytest.raises(ValidationError):
        CapabilityProbeRecord.model_validate({**good.model_dump(), "slurm_context": make_slurm_ctx(restart_count=1).model_dump()})
    with pytest.raises(ValidationError):
        CapabilityProbeRecord.model_validate({**good.model_dump(), "slurm_context": make_slurm_ctx(env_git_commit="deadbeef").model_dump()})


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
