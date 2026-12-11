"""Unit tests for Stage 3B Phase 0 schemas, ImageSpec contract, and overlay builder."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest
from pydantic import ValidationError

from navprobe_stage3b.build_overlay import build_nvcc_commands
from navprobe_stage3b.phase0_schema import (
    ARCH_TO_INT,
    CapabilityProbeRecord,
    CuptiProbeResult,
    OverlayBuildReceipt,
    SlurmNodeContext,
    VramReading,
    WitnessInjectionResult,
    parse_driver_major,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HPC3_SRC = pathlib.Path("/home/corvis/PROJECTS/API/tools/hpc3/src")
PLATFORM_CORE_SRC = pathlib.Path("/home/corvis/PROJECTS/API/libs/platform_core/src")


def test_image_spec_decodes_cleanly_under_hpc3_contract() -> None:
    """Verify navprobe-cu128-image-spec.json passes tools/hpc3's own ImageSpec decoder."""
    for p in (str(HPC3_SRC), str(PLATFORM_CORE_SRC)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from hpc3.contracts.image_spec import decode_image_spec

    spec_path = REPO_ROOT / "contracts" / "navprobe-cu128-image-spec.json"
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = decode_image_spec(raw)
    assert spec["project"] == "navprobe-stage3b"
    assert "@sha256:" in spec["base_image"]
    assert "warp-lang" not in [r.split("==")[0] for r in spec["requirements"]]
    assert "mujoco-warp" not in [r.split("==")[0] for r in spec["requirements"]]
    assert "warp_lang-1.20.0+cu12-py3-none-manylinux_2_28_x86_64.whl" in spec["wheels"]
    assert "mujoco_warp-4.1.0-py3-none-any.whl" in spec["wheels"]


def test_det_overlay_cu_carries_cuda12_guards_and_identity_symbols() -> None:
    src = (REPO_ROOT / "src" / "navprobe_stage3b" / "overlay_src" / "det_overlay.cu").read_text(encoding="utf-8")
    assert "WP_OVERLAY_COMPILED_ARCH" in src
    assert "wp_overlay_compiled_arch()" in src
    assert "wp_overlay_cudart_version()" in src
    assert "cudaStreamGetCaptureInfo_v3" in src
    assert "cudaGraphAddNode_v2" in src
    assert "cudaStreamUpdateCaptureDependencies_v2" in src
    assert "#if CUDART_VERSION >= 13000" in src


def test_build_nvcc_commands_pins_exact_arch_macro_and_target() -> None:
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
        assert f"-arch={sm}" in dep_cmd
        assert f"-arch={sm}" in comp_cmd
        assert f"-DWP_OVERLAY_COMPILED_ARCH={val}" in dep_cmd
        assert f"-DWP_OVERLAY_COMPILED_ARCH={val}" in comp_cmd


def test_vram_reading_rejects_malformed_telemetry_with_ok_true() -> None:
    with pytest.raises(ValidationError):
        VramReading(
            telemetry_ok=True,
            source="nvidia-smi:uuid_matched",
            expected_gpu_uuid="GPU-aaa",
            gpu_uuid="GPU-bbb",
            gpu_name="A100",
            driver_version="580.65.06",
            total_mib=81920.0,
            used_mib=100.0,
            free_mib=81000.0,
        )
    with pytest.raises(ValidationError):
        VramReading(
            telemetry_ok=True,
            source="nvidia-smi:uuid_matched",
            expected_gpu_uuid="GPU-aaa",
            gpu_uuid="GPU-aaa",
            gpu_name="A100",
            driver_version="580.65.06",
            total_mib=float("nan"),
            used_mib=100.0,
            free_mib=81000.0,
        )
    with pytest.raises(ValidationError):
        VramReading(
            telemetry_ok=True,
            source="nvidia-smi:uuid_matched",
            expected_gpu_uuid="GPU-aaa",
            gpu_uuid="GPU-aaa",
            gpu_name="A100",
            driver_version="580.65.06",
            total_mib=81920.0,
            used_mib=-1.0,
            free_mib=81000.0,
        )
    # Legitimate reserved-memory headroom (used + free < total) must pass
    ok = VramReading(
        telemetry_ok=True,
        source="nvidia-smi:uuid_matched",
        expected_gpu_uuid="GPU-aaa",
        gpu_uuid="GPU-aaa",
        gpu_name="A100",
        driver_version="580.65.06",
        total_mib=81920.0,
        used_mib=100.0,
        free_mib=80500.0,
    )
    assert ok.telemetry_ok is True


def _make_receipt(compiled_arch_symbol: int = 70, cudart_version_symbol: int = 12080) -> OverlayBuildReceipt:
    return OverlayBuildReceipt(
        cohort="cu128",
        target_arch="sm_70",
        target_arch_int=70,
        compiled_arch_symbol=compiled_arch_symbol,
        cudart_version_symbol=cudart_version_symbol,
        warp_commit="40c0224d",
        cccl_commit="5fb1013e",
        nvcc_path="/usr/local/cuda/bin/nvcc",
        nvcc_version="12.8",
        gxx_version="13.3",
        command=["nvcc"],
        dep_command=["nvcc", "-M"],
        inputs_sha256={"det_overlay_cu": "a" * 64},
        included_header_count=100,
        included_closure_digest_sha256="b" * 64,
        output_so_name="libwarp_det_overlay_cu128_sm_70.so",
        output_so_sha256="c" * 64,
        output_so_bytes=1024,
    )


def test_overlay_build_receipt_rejects_arch_and_cudart_mismatch() -> None:
    ok = _make_receipt()
    assert ok.compiled_arch_symbol == 70

    with pytest.raises(ValidationError):
        _make_receipt(compiled_arch_symbol=86)

    with pytest.raises(ValidationError):
        _make_receipt(cudart_version_symbol=13020)


def test_capability_probe_rejects_cross_arch_pass() -> None:
    vram = VramReading(
        telemetry_ok=True,
        source="nvidia-smi:uuid_matched",
        expected_gpu_uuid="GPU-111",
        gpu_uuid="GPU-111",
        gpu_name="V100",
        driver_version="570.124.06",
        total_mib=16384.0,
        used_mib=100.0,
        free_mib=16000.0,
    )
    ctx = SlurmNodeContext(
        hostname="hpc3-gpu-16-00",
        slurm_job_id="12345",
        slurm_partition="free-gpu",
        slurm_nodelist="hpc3-gpu-16-00",
        slurm_job_qos="low",
        cuda_visible_devices="0",
        tmpdir="/tmp/12345",
        container_image_path="/pub/wagnera3/images/navprobe-cu128-v1/navprobe-cu128.sif",
        container_image_sha256="d" * 64,
    )
    with pytest.raises(ValidationError):
        CapabilityProbeRecord(
            cohort="cu128",
            gpu_model_requested="V100",
            expected_arch="sm_70",
            detected_arch="sm_70",
            detected_sm_count=80,
            detected_gpu_name="Tesla V100",
            detected_gpu_uuid="GPU-111",
            detected_driver_version="570.124.06",
            driver_supports_cu134_r580_plus=False,
            warp_toolkit_version="12.8",
            python_version="3.12.3",
            installed_packages={},
            slurm_context=ctx,
            vram_pre=vram,
            vram_post=vram,
            overlay_so_path="/tmp/sm86.so",
            overlay_so_sha256="e" * 64,
            overlay_abi_version=2,
            overlay_compiled_arch=86,
            overlay_cudart_version=12080,
            scene_closure_sha256="b" * 64,
            scene_closure_file_count=194,
            synthetic_counterexamples_passed=True,
            synthetic_raw_bits_sha256="f" * 64,
            witness_injection=WitnessInjectionResult(
                passed=True, step0_mj_or=6, step0_wp_err=5, step1_mj_or=0, step1_wp_err=0, cursor=2, error=""
            ),
            scene_probes=[],
            cupti_probe=CuptiProbeResult(
                attempted=True,
                passed=True,
                record_count=100,
                dropped_total=0,
                invalid_timestamp_count=0,
                mapped_context_count=1,
                error="",
            ),
            overall_passed=True,
            errors=[],
        )


def test_parse_driver_major() -> None:
    assert parse_driver_major("580.65.06") == 580
    assert parse_driver_major("615.78.08") == 615
    assert parse_driver_major("550.90.07") == 550
    with pytest.raises(ValueError):
        parse_driver_major("unknown")
