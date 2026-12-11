"""Allocated-node Stage 3B Phase 0 GPU capability probe CLI and live telemetry adapter."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import sys

import warp as wp
from pydantic import ValidationError
from warp._src import context as wp_ctx

from navprobe_stage3b.build_overlay import inspect_built_overlay_symbols, sha256_file
from navprobe_stage3b.phase0_compare import evaluate_stage_resource_guard
from navprobe_stage3b.phase0_gpu_runners import (
    run_cupti_probe_live,
    run_scene_probe_live,
    run_witness_injection_live,
)
from navprobe_stage3b.phase0_pipeline import ProbeLaunchHooks, execute_probe_pipeline
from navprobe_stage3b.phase0_schema import (
    ARCH_TO_INT,
    COHORT_PACKAGE_PINS,
    GPU_MODEL_EXPECTED_ARCH,
    ArchSm,
    CapabilityProbeRecord,
    CohortId,
    Hpc3GpuModel,
    OverlayBuildReceipt,
    ProbeStageId,
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
)
from stage2_pkg.counterexamples import run_synthetic_suite
from stage3_pkg.provenance import query_vram_telemetry_strict


def _query_vram_reading(expected_gpu_uuid: str) -> VramReading:
    s = query_vram_telemetry_strict(expected_gpu_uuid)
    return VramReading(
        telemetry_ok=s.telemetry_ok,
        source=s.source,
        expected_gpu_uuid=s.expected_gpu_uuid,
        gpu_uuid=s.gpu_uuid,
        gpu_name=s.gpu_name,
        driver_version=s.driver_version,
        total_mib=s.total_mib,
        used_mib=s.used_mib,
        free_mib=s.free_mib,
    )


def _query_wp_pool_highwater_mib() -> float:
    dev = wp.get_device("cuda:0")
    if hasattr(wp, "get_mempool_used_mem_high"):
        raw_bytes = int(wp.get_mempool_used_mem_high(dev))
    else:
        raw_bytes = int(wp.get_mempool_used_mem_current(dev))
    return float(raw_bytes) / (1024.0 * 1024.0)


def _query_warp_runtime_provenance(overlay_cudart_version: int) -> WarpRuntimeProvenance:
    pkg_ver = importlib.metadata.version("warp-lang")
    rt = getattr(wp_ctx, "runtime", None)
    tk_obj = getattr(rt, "toolkit_version", None) if rt is not None else None
    drv_obj = getattr(rt, "driver_version", None) if rt is not None else None
    tk_str = ".".join(str(x) for x in tk_obj) if isinstance(tk_obj, tuple) else str(tk_obj or "")
    drv_str = ".".join(str(x) for x in drv_obj) if isinstance(drv_obj, tuple) else str(drv_obj or "")

    cu_drv_ver = 0
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        v_c = ctypes.c_int(0)
        if int(libcuda.cuDriverGetVersion(ctypes.byref(v_c))) == 0:
            cu_drv_ver = int(v_c.value)
    except (OSError, AttributeError):
        cu_drv_ver = 0

    nvrtc_str = ""
    for cand in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"):
        try:
            libnvrtc = ctypes.CDLL(cand)
            maj = ctypes.c_int(0)
            min_ = ctypes.c_int(0)
            if int(libnvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))) == 0:
                nvrtc_str = f"{maj.value}.{min_.value}"
                break
        except OSError:
            continue

    if not nvrtc_str and tk_str:
        nvrtc_str = f"warp_bundled_{tk_str}"
    if not drv_str and cu_drv_ver > 0:
        drv_str = f"{cu_drv_ver // 1000}.{(cu_drv_ver % 1000) // 10}"
    return WarpRuntimeProvenance(
        warp_package_version=pkg_ver,
        warp_toolkit_version=tk_str,
        warp_driver_version=drv_str,
        cuda_driver_api_version=cu_drv_ver,
        nvrtc_version=nvrtc_str,
        overlay_cudart_version=overlay_cudart_version,
    )


def _arch_int_to_sm(arch_int: int) -> ArchSm | None:
    for sm, val in ARCH_TO_INT.items():
        if val == arch_int:
            return sm
    return None


def _verify_scene_closure(root_dir: pathlib.Path, manifest_path: pathlib.Path) -> tuple[str, int]:
    manifest_sha = sha256_file(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_obj = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files_obj, dict):
        return manifest_sha, 0
    for rel, expected_sha in files_obj.items():
        fp = root_dir / str(rel)
        if not fp.is_file() or sha256_file(fp) != str(expected_sha):
            return "file_mismatch", len(files_obj)
    return manifest_sha, len(files_obj)


def _read_installed_packages(cohort: CohortId) -> tuple[dict[str, str], dict[str, str]]:
    versions: dict[str, str] = {}
    record_digests: dict[str, str] = {}
    for name in COHORT_PACKAGE_PINS[cohort]:
        try:
            dist = importlib.metadata.distribution(name)
            versions[name] = dist.version
            rec_text = dist.read_text("RECORD")
            record_digests[name] = (
                hashlib.sha256(rec_text.encode("utf-8")).hexdigest() if rec_text is not None else ""
            )
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
            record_digests[name] = ""
    return versions, record_digests


def run_phase0_probe(
    *,
    cohort: CohortId,
    gpu_model: Hpc3GpuModel,
    root_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    so_path: pathlib.Path,
    overlay_receipt_path: pathlib.Path,
    out_dir: pathlib.Path,
    container_image_path: str,
    container_image_sha256: str,
    require_slurm: bool,
    steps: int,
) -> CapabilityProbeRecord:
    wp.init()
    dev = wp.get_device("cuda:0")
    dev_uuid = str(getattr(dev, "uuid", ""))
    detected_arch = _arch_int_to_sm(int(getattr(dev, "arch", 0)))
    sm_count = int(getattr(dev, "sm_count", 0))
    dev_name = str(getattr(dev, "name", ""))

    vram_pre = _query_vram_reading(dev_uuid)
    pre_guard = evaluate_stage_resource_guard(
        stage="prelaunch",
        gpu_model=gpu_model,
        vram=vram_pre,
        wp_pool_highwater_mib=_query_wp_pool_highwater_mib(),
    )
    installed, installed_record_sha = _read_installed_packages(cohort)
    closure_sha, closure_count = _verify_scene_closure(root_dir, scene_manifest)

    overlay_so_sha = sha256_file(so_path) if so_path.is_file() else ""
    abi_ver, compiled_arch, cudart_ver = inspect_built_overlay_symbols(so_path) if so_path.is_file() else (-1, -1, -1)
    receipt_sha = sha256_file(overlay_receipt_path) if overlay_receipt_path.is_file() else ""
    receipt_obj: OverlayBuildReceipt | None = None
    if overlay_receipt_path.is_file():
        try:
            receipt_obj = OverlayBuildReceipt.model_validate_json(overlay_receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            receipt_obj = None

    img_path = pathlib.Path(container_image_path)
    img_verified = img_path.is_file() and sha256_file(img_path) == container_image_sha256

    warp_rt = _query_warp_runtime_provenance(cudart_ver)
    slurm_ctx = SlurmNodeContext(
        hostname=platform.node(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", ""),
        slurm_partition=os.environ.get("SLURM_JOB_PARTITION", ""),
        slurm_nodelist=os.environ.get("SLURM_NODELIST", ""),
        slurm_job_qos=os.environ.get("SLURM_JOB_QOS", ""),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        tmpdir=os.environ.get("TMPDIR", ""),
        warp_cache_dir=os.environ.get("WARP_CACHE_DIR", ""),
        container_image_path=container_image_path,
        container_image_sha256=container_image_sha256,
        container_image_sha256_verified=img_verified,
    )

    def _run_syn(sp: pathlib.Path, sd: pathlib.Path) -> tuple[bool, str]:
        res = run_synthetic_suite(so_path=sp, out_dir=sd)
        return bool(res.get("all_passed", False)), str(res.get("raw_bits_sha256", ""))

    def _sample(stage: ProbeStageId) -> StageResourceCheck:
        return evaluate_stage_resource_guard(
            stage=stage,
            gpu_model=gpu_model,
            vram=_query_vram_reading(dev_uuid),
            wp_pool_highwater_mib=_query_wp_pool_highwater_mib(),
        )

    hooks = ProbeLaunchHooks(
        run_synthetic=_run_syn,
        run_witness=run_witness_injection_live,
        run_scene=lambda sc: run_scene_probe_live(
            root_dir=root_dir, out_dir=out_dir, scene=sc, steps=steps, so_path=so_path
        ),
        run_cupti=lambda: run_cupti_probe_live(
            root_dir=root_dir, out_dir=out_dir, cohort=cohort, gpu_model=gpu_model, so_path=so_path, steps=5
        ),
        sample_stage_guard=_sample,
    )
    return execute_probe_pipeline(
        cohort=cohort,
        gpu_model=gpu_model,
        detected_arch=detected_arch,
        detected_sm_count=sm_count,
        detected_gpu_name=dev_name,
        detected_gpu_uuid=dev_uuid,
        warp_runtime=warp_rt,
        python_version=platform.python_version(),
        installed_packages=installed,
        installed_package_record_sha256=installed_record_sha,
        slurm_ctx=slurm_ctx,
        require_slurm=require_slurm,
        vram_pre=vram_pre,
        pre_guard=pre_guard,
        overlay_so_path=so_path,
        overlay_so_sha256=overlay_so_sha,
        overlay_receipt_path=overlay_receipt_path,
        overlay_receipt_sha256=receipt_sha,
        overlay_receipt=receipt_obj,
        overlay_abi_version=abi_ver,
        overlay_compiled_arch=compiled_arch,
        overlay_cudart_version=cudart_ver,
        scene_closure_sha256=closure_sha,
        scene_closure_file_count=closure_count,
        out_dir=out_dir,
        hooks=hooks,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3B Phase 0 allocated-node GPU capability probe")
    ap.add_argument("--cohort", required=True, choices=["cu128"])
    ap.add_argument("--gpu-model", required=True, choices=list(GPU_MODEL_EXPECTED_ARCH.keys()))
    ap.add_argument("--root-dir", type=pathlib.Path, required=True)
    ap.add_argument("--scene-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--so-path", type=pathlib.Path, required=True)
    ap.add_argument("--overlay-receipt", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--container-image-path", required=True)
    ap.add_argument("--container-image-sha256", required=True)
    ap.add_argument("--allow-local-non-slurm", action="store_true")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args(argv)
    rec = run_phase0_probe(
        cohort=args.cohort,
        gpu_model=args.gpu_model,
        root_dir=args.root_dir,
        scene_manifest=args.scene_manifest,
        so_path=args.so_path,
        overlay_receipt_path=args.overlay_receipt,
        out_dir=args.out_dir,
        container_image_path=args.container_image_path,
        container_image_sha256=args.container_image_sha256,
        require_slurm=(not args.allow_local_non_slurm),
        steps=args.steps,
    )
    print(
        f"PROBE {rec.gpu_model_requested} ({rec.detected_arch}) driver={rec.detected_driver_version} "
        f"r580+={rec.driver_major_ge_580_necessary_not_sufficient} overall_passed={rec.overall_passed} "
        f"failed_stage={rec.failed_stage} errors={len(rec.errors)}"
    )
    return 0 if rec.overall_passed else 2


if __name__ == "__main__":
    sys.exit(main())
