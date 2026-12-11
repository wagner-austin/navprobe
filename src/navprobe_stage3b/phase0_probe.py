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
import re
import subprocess
import sys
from typing import Literal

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
    ImageRecord,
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


def _query_wp_pool_highwater_mib() -> tuple[float, Literal["wp.get_mempool_used_mem_high", "unavailable"]]:
    if not hasattr(wp, "get_mempool_used_mem_high"):
        return 0.0, "unavailable"
    try:
        dev = wp.get_device("cuda:0")
        raw_bytes = int(wp.get_mempool_used_mem_high(dev))
        return float(raw_bytes) / (1024.0 * 1024.0), "wp.get_mempool_used_mem_high"
    except Exception:
        return 0.0, "unavailable"


def _fmt_ver_tuple(ver: object) -> str:
    if isinstance(ver, tuple) and len(ver) >= 2:
        return ".".join(str(x) for x in ver)
    return ""


def _query_warp_runtime_provenance(overlay_cudart_version: int) -> WarpRuntimeProvenance:
    pkg_ver = importlib.metadata.version("warp-lang")
    tk_obj = wp_ctx.get_cuda_toolkit_version() if hasattr(wp_ctx, "get_cuda_toolkit_version") else None
    drv_obj = wp_ctx.get_cuda_driver_version() if hasattr(wp_ctx, "get_cuda_driver_version") else None
    nvrtc_obj = wp_ctx.get_nvrtc_version() if hasattr(wp_ctx, "get_nvrtc_version") else None
    rt = getattr(wp_ctx, "runtime", None)
    raw_archs = getattr(rt, "nvrtc_supported_archs", None) if rt is not None else None
    supported_archs = sorted(int(a) for a in raw_archs) if raw_archs is not None else []

    cu_drv_ver = 0
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        v_c = ctypes.c_int(0)
        if int(libcuda.cuDriverGetVersion(ctypes.byref(v_c))) == 0:
            cu_drv_ver = int(v_c.value)
    except (OSError, AttributeError):
        cu_drv_ver = 0

    nvrtc_str = _fmt_ver_tuple(nvrtc_obj)
    nvrtc_src: Literal["warp_runtime_wp_nvrtc_version", "unavailable"] = (
        "warp_runtime_wp_nvrtc_version" if nvrtc_str else "unavailable"
    )
    return WarpRuntimeProvenance(
        warp_package_version=pkg_ver,
        warp_toolkit_version=_fmt_ver_tuple(tk_obj),
        warp_driver_version=_fmt_ver_tuple(drv_obj),
        cuda_driver_api_version=cu_drv_ver,
        nvrtc_version=nvrtc_str,
        nvrtc_source=nvrtc_src,
        nvrtc_supported_archs=supported_archs,
        overlay_cudart_version=overlay_cudart_version,
    )


def _query_slurm_qos(slurm_job_id: str) -> tuple[str, Literal["env", "scontrol", "unavailable_verify_via_sacct"]]:
    env_qos = os.environ.get("SLURM_JOB_QOS", "").strip()
    if env_qos:
        return env_qos, "env"
    if slurm_job_id.strip():
        try:
            proc = subprocess.run(
                ["scontrol", "show", "job", slurm_job_id.strip()],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                m = re.search(r"\bQOS=([^\s]+)", proc.stdout)
                if m is not None and m.group(1).strip():
                    return m.group(1).strip(), "scontrol"
        except (OSError, subprocess.SubprocessError):
            pass
    return "", "unavailable_verify_via_sacct"


def read_image_record_strict(image_record_path: pathlib.Path | None) -> tuple[str, ImageRecord | None, str]:
    """Parse and strictly validate pinned_refs/image_record.json at the boundary (V3-2)."""
    if image_record_path is None or not image_record_path.is_file():
        return "", None, f"image_record_missing:{image_record_path}"
    try:
        rec_sha = sha256_file(image_record_path)
        rec = ImageRecord.model_validate_json(image_record_path.read_text(encoding="utf-8"))
        return rec_sha, rec, ""
    except (OSError, ValidationError, ValueError) as exc:
        return "", None, f"image_record_invalid:{type(exc).__name__}:{exc}"


def _read_apptainer_container_identity() -> tuple[str, Literal["APPTAINER_CONTAINER", "SINGULARITY_CONTAINER", "unavailable"]]:
    ap_val = os.environ.get("APPTAINER_CONTAINER", "").strip()
    if ap_val:
        return ap_val, "APPTAINER_CONTAINER"
    sg_val = os.environ.get("SINGULARITY_CONTAINER", "").strip()
    if sg_val:
        return sg_val, "SINGULARITY_CONTAINER"
    return "", "unavailable"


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
    image_record_path: pathlib.Path | None,
    container_image_path: str,
    container_image_sha256: str,
    require_slurm: bool,
    steps: int,
) -> CapabilityProbeRecord:
    adapter_errors: list[str] = []
    dev_uuid = ""
    detected_arch: ArchSm | None = None
    sm_count = 0
    dev_name = ""
    init_ok = False
    try:
        wp.init()
        dev = wp.get_device("cuda:0")
        dev_uuid = str(getattr(dev, "uuid", ""))
        detected_arch = _arch_int_to_sm(int(getattr(dev, "arch", 0)))
        sm_count = int(getattr(dev, "sm_count", 0))
        dev_name = str(getattr(dev, "name", ""))
        init_ok = True
    except Exception as exc:
        adapter_errors.append(f"warp_init_failed:{type(exc).__name__}:{exc}")

    def _failed_vram(reason: str) -> VramReading:
        return VramReading(
            telemetry_ok=False,
            source=reason,
            expected_gpu_uuid=dev_uuid,
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )

    if init_ok:
        try:
            vram_pre = _query_vram_reading(dev_uuid)
        except Exception as exc:
            msg = f"vram_pre_adapter_failed:{type(exc).__name__}:{exc}"
            adapter_errors.append(msg)
            vram_pre = _failed_vram(msg)
        pool_mib, pool_src = _query_wp_pool_highwater_mib()
    else:
        vram_pre = _failed_vram(adapter_errors[0])
        pool_mib, pool_src = 0.0, "unavailable"

    pre_guard = evaluate_stage_resource_guard(
        stage="prelaunch",
        gpu_model=gpu_model,
        vram=vram_pre,
        wp_pool_highwater_mib=pool_mib,
        wp_pool_metric_source=pool_src,
    )
    installed, installed_record_sha = _read_installed_packages(cohort)

    closure_sha, closure_count = "", 0
    try:
        closure_sha, closure_count = _verify_scene_closure(root_dir, scene_manifest)
    except Exception as exc:
        adapter_errors.append(f"scene_closure_adapter_failed:{type(exc).__name__}:{exc}")

    overlay_so_sha = ""
    abi_ver, compiled_arch, cudart_ver = -1, -1, -1
    if so_path.is_file():
        try:
            overlay_so_sha = sha256_file(so_path)
            abi_ver, compiled_arch, cudart_ver = inspect_built_overlay_symbols(so_path)
        except Exception as exc:
            adapter_errors.append(f"overlay_inspect_adapter_failed:{type(exc).__name__}:{exc}")
    else:
        adapter_errors.append(f"overlay_so_missing:{so_path}")

    receipt_sha = ""
    receipt_obj: OverlayBuildReceipt | None = None
    if overlay_receipt_path.is_file():
        try:
            receipt_sha = sha256_file(overlay_receipt_path)
            receipt_obj = OverlayBuildReceipt.model_validate_json(overlay_receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            adapter_errors.append(f"overlay_receipt_adapter_failed:{type(exc).__name__}:{exc}")
    else:
        adapter_errors.append(f"overlay_receipt_missing:{overlay_receipt_path}")

    rec_sha, img_record, rec_err = read_image_record_strict(image_record_path)
    if rec_err:
        adapter_errors.append(rec_err)
    img_path = pathlib.Path(container_image_path)
    actual_img_sha = ""
    if img_path.is_file():
        try:
            actual_img_sha = sha256_file(img_path)
        except OSError as exc:
            adapter_errors.append(f"container_image_hash_failed:{type(exc).__name__}:{exc}")
    else:
        adapter_errors.append(f"container_image_missing:{container_image_path}")

    img_verified = (
        img_record is not None
        and bool(actual_img_sha)
        and actual_img_sha == container_image_sha256
        and actual_img_sha == img_record.image_sha256
        and str(img_path.resolve()) == str(pathlib.Path(img_record.image_path).resolve())
    )
    env_git_commit_path = pathlib.Path("/opt/env/GIT_COMMIT")
    env_git_commit = env_git_commit_path.read_text(encoding="utf-8").strip() if env_git_commit_path.is_file() else ""
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "")
    qos_val, qos_src = _query_slurm_qos(slurm_job_id)
    restart_raw = os.environ.get("SLURM_RESTART_COUNT", "0").strip()
    restart_count = int(restart_raw) if restart_raw.isdigit() else 999
    ap_env, ap_src = _read_apptainer_container_identity()

    warp_rt: WarpRuntimeProvenance | None = None
    if init_ok:
        try:
            warp_rt = _query_warp_runtime_provenance(cudart_ver)
        except Exception as exc:
            adapter_errors.append(f"warp_runtime_adapter_failed:{type(exc).__name__}:{exc}")

    slurm_ctx = SlurmNodeContext(
        hostname=platform.node(),
        slurm_job_id=slurm_job_id,
        slurm_restart_count=restart_count,
        slurm_partition=os.environ.get("SLURM_JOB_PARTITION", ""),
        slurm_nodelist=os.environ.get("SLURM_NODELIST", ""),
        slurm_job_qos=qos_val,
        slurm_job_qos_source=qos_src,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        tmpdir=os.environ.get("TMPDIR", ""),
        warp_cache_dir=os.environ.get("WARP_CACHE_DIR", ""),
        image_record_path=str(image_record_path) if image_record_path is not None else "",
        image_record_sha256=rec_sha,
        image_record_image_path=img_record.image_path if img_record is not None else "",
        image_record_image_sha256=img_record.image_sha256 if img_record is not None else "",
        image_record_git_commit=img_record.git_commit if img_record is not None else "",
        image_record_build_job_id=img_record.build_job_id if img_record is not None else "",
        container_env_git_commit=env_git_commit,
        apptainer_container_env=ap_env,
        apptainer_container_source=ap_src,
        container_image_path=container_image_path,
        container_image_sha256=container_image_sha256,
        container_image_sha256_verified=img_verified,
    )

    def _run_syn(sp: pathlib.Path, sd: pathlib.Path) -> tuple[bool, str]:
        res = run_synthetic_suite(so_path=sp, out_dir=sd)
        return bool(res.get("all_passed", False)), str(res.get("raw_bits_sha256", ""))

    def _sample(stage: ProbeStageId) -> StageResourceCheck:
        pmib, psrc = _query_wp_pool_highwater_mib()
        return evaluate_stage_resource_guard(
            stage=stage,
            gpu_model=gpu_model,
            vram=_query_vram_reading(dev_uuid),
            wp_pool_highwater_mib=pmib,
            wp_pool_metric_source=psrc,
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
        prelaunch_adapter_errors=adapter_errors,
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
    ap.add_argument("--image-record", type=pathlib.Path, required=True)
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
        image_record_path=args.image_record,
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
