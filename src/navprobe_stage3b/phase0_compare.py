"""Pure-CPU trajectory comparison, sampled resource guard evaluation, and pre-launch validation."""

from __future__ import annotations

import hashlib
import math
import pathlib
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from navprobe_stage3b.phase0_constants import (
    ARCH_TO_INT,
    COHORT_EXPECTED_CUDART_MAJOR_MINOR,
    COHORT_PACKAGE_PINS,
    GPU_MODEL_EXPECTED_ARCH,
    GPU_MODEL_MIN_FREE_MIB,
    PHASE0_MAX_WARP_POOL_HIGHWATER_MIB,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ArchSm,
    CohortId,
    Hpc3GpuModel,
    ProbeStageId,
    expected_trace_shapes,
    gpu_name_matches_model,
    is_hex64,
)
from navprobe_stage3b.phase0_host_schema import (
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
)
from navprobe_stage3b.phase0_schema import OverlayBuildReceipt
from stage3_pkg.schema import StrictModel

TRACKED_SEVEN_FIELDS: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "qfrc_smooth",
    "qfrc_constraint",
    "qacc_warmstart",
    "sensordata",
)


@dataclass(frozen=True)
class TrajectoryParityResult:
    exact_keys: bool
    exact_shapes_and_dtypes: bool
    lhs_all_finite: bool
    rhs_all_finite: bool
    unequal_float32_words: int
    total_compared_float32_words: int
    passed: bool
    error: str


def compare_native_trajectories(
    lhs: dict[str, npt.NDArray[np.generic]],
    rhs: dict[str, npt.NDArray[np.generic]],
    *,
    expected_keys: tuple[str, ...] = TRACKED_SEVEN_FIELDS,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
) -> TrajectoryParityResult:
    """Strictly compare two native float32 trajectory dictionaries; reject missing/extra keys, wrong shapes, and nonfinite values."""
    exp_set = set(expected_keys)
    lhs_set = set(lhs.keys())
    rhs_set = set(rhs.keys())
    if lhs_set != exp_set or rhs_set != exp_set:
        return TrajectoryParityResult(
            exact_keys=False,
            exact_shapes_and_dtypes=False,
            lhs_all_finite=False,
            rhs_all_finite=False,
            unequal_float32_words=0,
            total_compared_float32_words=0,
            passed=False,
            error=f"Key set mismatch: expected={sorted(exp_set)}, lhs={sorted(lhs_set)}, rhs={sorted(rhs_set)}",
        )

    unequal_words = 0
    total_words = 0
    lhs_finite = True
    rhs_finite = True
    for key in sorted(expected_keys):
        a = lhs[key]
        b = rhs[key]
        exp_shape = expected_shapes[key] if expected_shapes is not None else None
        if (
            a.dtype != np.float32
            or b.dtype != np.float32
            or a.shape != b.shape
            or (exp_shape is not None and a.shape != exp_shape)
        ):
            return TrajectoryParityResult(
                exact_keys=True,
                exact_shapes_and_dtypes=False,
                lhs_all_finite=False,
                rhs_all_finite=False,
                unequal_float32_words=0,
                total_compared_float32_words=0,
                passed=False,
                error=(
                    f"Shape/dtype mismatch on {key}: expected_shape={exp_shape}, "
                    f"lhs=({a.shape},{a.dtype}), rhs=({b.shape},{b.dtype})"
                ),
            )
        if not bool(np.all(np.isfinite(a))):
            lhs_finite = False
        if not bool(np.all(np.isfinite(b))):
            rhs_finite = False
        wa = np.ascontiguousarray(a).view(np.uint32)
        wb = np.ascontiguousarray(b).view(np.uint32)
        total_words += int(wa.size)
        unequal_words += int(np.count_nonzero(wa != wb))

    if not (lhs_finite and rhs_finite):
        return TrajectoryParityResult(
            exact_keys=True,
            exact_shapes_and_dtypes=True,
            lhs_all_finite=lhs_finite,
            rhs_all_finite=rhs_finite,
            unequal_float32_words=unequal_words,
            total_compared_float32_words=total_words,
            passed=False,
            error=f"Nonfinite float32 values detected (lhs_finite={lhs_finite}, rhs_finite={rhs_finite})",
        )

    ok = total_words > 0 and unequal_words == 0
    return TrajectoryParityResult(
        exact_keys=True,
        exact_shapes_and_dtypes=True,
        lhs_all_finite=True,
        rhs_all_finite=True,
        unequal_float32_words=unequal_words,
        total_compared_float32_words=total_words,
        passed=ok,
        error="" if ok else f"Detected {unequal_words} unequal float32 words out of {total_words}",
    )


class SceneSourcePin(StrictModel):
    """The upstream repository, commit and subtree one group of scene files was taken from."""

    repo: str
    commit: str
    subtree: str
    tag: str | None = None  # present only where upstream tagged the commit


class SceneClosureManifest(StrictModel):
    """Canonical Stage 3A scene_closure_manifest.json: every scene file's SHA-256, keyed by its path under scenes/."""

    schema_version: Literal[1]
    generated_utc: str
    pins: dict[str, SceneSourcePin]
    file_count: int
    files_sha256: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def _count_matches_files(self) -> SceneClosureManifest:
        if self.file_count != len(self.files_sha256):
            raise ValueError(f"scene closure declares file_count={self.file_count} but lists {len(self.files_sha256)} files")
        return self


def verify_scene_closure_manifest(root_dir: pathlib.Path, manifest_path: pathlib.Path) -> tuple[str, int]:
    """Verify every file the manifest lists under `root_dir/scenes/`; return the manifest's SHA-256 and the file count."""
    manifest_bytes = manifest_path.read_bytes()
    manifest = SceneClosureManifest.model_validate_json(manifest_bytes)
    for rel, expected_sha in manifest.files_sha256.items():
        fp = root_dir / "scenes" / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing scene closure file: {fp}")
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"Scene closure SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
    return hashlib.sha256(manifest_bytes).hexdigest(), manifest.file_count


def compare_scene_trajectories(
    *,
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
    nworld: int,
    steps: int,
    lhs: dict[str, npt.NDArray[np.generic]],
    rhs: dict[str, npt.NDArray[np.generic]],
) -> TrajectoryParityResult:
    """Compare two scene trajectories enforcing exact (steps+1, nworld, dim) native float32 shapes."""
    shapes: dict[str, tuple[int, ...]] = {k: tuple(v) for k, v in expected_trace_shapes(scene, nworld, steps).items()}
    return compare_native_trajectories(lhs, rhs, expected_keys=TRACKED_SEVEN_FIELDS, expected_shapes=shapes)


def evaluate_stage_resource_guard(
    *,
    stage: ProbeStageId,
    gpu_model: Hpc3GpuModel,
    vram: VramReading,
    wp_pool_highwater_mib: float,
    wp_pool_metric_source: Literal["wp.get_mempool_used_mem_high", "unavailable"] = "wp.get_mempool_used_mem_high",
    max_pool_guard_mib: float = PHASE0_MAX_WARP_POOL_HIGHWATER_MIB,
) -> StageResourceCheck:
    min_free = GPU_MODEL_MIN_FREE_MIB[gpu_model]
    reasons: list[str] = []
    if not vram.telemetry_ok:
        reasons.append(f"telemetry_failed:{vram.source}")
    elif vram.free_mib < min_free:
        reasons.append(f"free_mib={vram.free_mib:.1f}<min_free_guard={min_free:.1f}")
    if wp_pool_metric_source != "wp.get_mempool_used_mem_high":
        reasons.append(f"pool_highwater_metric_unavailable:{wp_pool_metric_source}")
    if not math.isfinite(wp_pool_highwater_mib) or wp_pool_highwater_mib < 0.0:
        raise ValueError(f"Invalid wp_pool_highwater_mib: {wp_pool_highwater_mib}")
    if wp_pool_highwater_mib > max_pool_guard_mib:
        reasons.append(f"pool_mib={wp_pool_highwater_mib:.1f}>max_pool_guard={max_pool_guard_mib:.1f}")
    passed = len(reasons) == 0
    return StageResourceCheck(
        stage=stage,
        vram=vram,
        wp_pool_highwater_mib=round(wp_pool_highwater_mib, 4),
        wp_pool_metric_source=wp_pool_metric_source,
        min_free_guard_mib=min_free,
        max_pool_guard_mib=max_pool_guard_mib,
        guard_passed=passed,
        guard_reason="ok" if passed else "; ".join(reasons),
    )


def verify_prelaunch_prerequisites(
    *,
    cohort: CohortId,
    gpu_model: Hpc3GpuModel,
    detected_arch: ArchSm | None,
    detected_gpu_name: str,
    detected_gpu_uuid: str,
    warp_runtime: WarpRuntimeProvenance | None,
    slurm_ctx: SlurmNodeContext,
    require_slurm: bool,
    installed_packages: dict[str, str],
    installed_package_record_sha256: dict[str, str],
    scene_closure_sha256: str,
    scene_closure_file_count: int,
    pre_guard: StageResourceCheck,
    overlay_so_sha256: str,
    overlay_abi_version: int,
    overlay_compiled_arch: int,
    overlay_cudart_version: int,
    overlay_receipt: OverlayBuildReceipt | None,
    overlay_receipt_sha256: str,
) -> list[str]:
    """Fail-closed CPU check run BEFORE any GPU synthetic or simulation launch."""
    errs: list[str] = []
    expected_arch = GPU_MODEL_EXPECTED_ARCH[gpu_model]
    if detected_arch != expected_arch:
        errs.append(f"Detected arch {detected_arch!r} != expected {expected_arch!r} for {gpu_model}")
    if not gpu_name_matches_model(gpu_model, detected_gpu_name):
        errs.append(f"Detected GPU name {detected_gpu_name!r} does not match requested {gpu_model!r}")
    if not detected_gpu_uuid.startswith("GPU-"):
        errs.append(f"Invalid GPU UUID: {detected_gpu_uuid!r}")
    if not pre_guard.guard_passed:
        errs.append(f"Pre-launch VRAM guard failed: {pre_guard.guard_reason}")
    if pre_guard.vram.telemetry_ok and pre_guard.vram.gpu_uuid != detected_gpu_uuid:
        errs.append("Pre-launch VRAM UUID mismatch vs active device")

    if warp_runtime is None:
        errs.append("Missing WarpRuntimeProvenance before GPU launch")
    else:
        if warp_runtime.nvrtc_source != "warp_runtime_wp_nvrtc_version":
            errs.append(f"Unverified NVRTC source: {warp_runtime.nvrtc_source!r}")
        if warp_runtime.cuda_driver_api_version <= 0:
            errs.append(f"Invalid CUDA driver API version: {warp_runtime.cuda_driver_api_version}")
        if len(warp_runtime.nvrtc_supported_archs) == 0:
            errs.append("Warp runtime reported empty nvrtc_supported_archs")
        for rname, rval in (
            ("warp_package_version", warp_runtime.warp_package_version),
            ("warp_toolkit_version", warp_runtime.warp_toolkit_version),
            ("warp_driver_version", warp_runtime.warp_driver_version),
            ("nvrtc_version", warp_runtime.nvrtc_version),
        ):
            if not rval.strip() or rval.strip().lower() == "unknown":
                errs.append(f"Missing or unknown Warp runtime field: {rname}={rval!r}")

    if slurm_ctx.slurm_restart_count != 0:
        errs.append(f"Refusing nonzero SLURM_RESTART_COUNT={slurm_ctx.slurm_restart_count}")
    if not (slurm_ctx.container_image_sha256_verified and is_hex64(slurm_ctx.container_image_sha256)):
        errs.append(
            f"Unverified or invalid container_image_sha256: verified={slurm_ctx.container_image_sha256_verified}, "
            f"sha={slurm_ctx.container_image_sha256!r}"
        )
    if not (
        is_hex64(slurm_ctx.image_record_sha256)
        and is_hex64(slurm_ctx.image_record_image_sha256)
        and slurm_ctx.image_record_image_path.startswith("/")
        and slurm_ctx.image_record_image_path.endswith(".sif")
        and slurm_ctx.image_record_build_job_id.strip().isdigit()
        and bool(re.match(r"^[0-9a-f]{40}$", slurm_ctx.image_record_git_commit))
    ):
        errs.append("Missing or invalid strict ImageRecord fields (path/sha256/git_commit/build_job_id)")
    else:
        if slurm_ctx.image_record_image_sha256 != slurm_ctx.container_image_sha256:
            errs.append(
                f"ImageRecord image_sha256 ({slurm_ctx.image_record_image_sha256}) != "
                f"container_image_sha256 ({slurm_ctx.container_image_sha256})"
            )
        if pathlib.Path(slurm_ctx.image_record_image_path).resolve() != pathlib.Path(slurm_ctx.container_image_path).resolve():
            errs.append(
                f"ImageRecord image_path ({slurm_ctx.image_record_image_path}) != "
                f"container_image_path ({slurm_ctx.container_image_path})"
            )
        if slurm_ctx.container_env_git_commit != slurm_ctx.image_record_git_commit:
            errs.append(
                f"Running container /opt/env/GIT_COMMIT ({slurm_ctx.container_env_git_commit!r}) != "
                f"image record git_commit ({slurm_ctx.image_record_git_commit!r})"
            )
    if require_slurm:
        for field_name, val in (
            ("slurm_job_id", slurm_ctx.slurm_job_id),
            ("slurm_partition", slurm_ctx.slurm_partition),
            ("slurm_nodelist", slurm_ctx.slurm_nodelist),
            ("cuda_visible_devices", slurm_ctx.cuda_visible_devices),
            ("tmpdir", slurm_ctx.tmpdir),
        ):
            if not val.strip() or val.strip() == "local":
                errs.append(f"Missing required Slurm allocation field: {field_name}={val!r}")
        if slurm_ctx.apptainer_container_source != "unavailable" and slurm_ctx.apptainer_container_env.strip():
            ap_p = pathlib.Path(slurm_ctx.apptainer_container_env).resolve()
            im_p = pathlib.Path(slurm_ctx.container_image_path).resolve()
            if ap_p != im_p:
                errs.append(f"APPTAINER_CONTAINER ({ap_p}) != container_image_path ({im_p})")

    if installed_packages != COHORT_PACKAGE_PINS[cohort]:
        errs.append(
            f"Installed packages mismatch for {cohort}: expected {COHORT_PACKAGE_PINS[cohort]}, got {installed_packages}"
        )
    if set(installed_package_record_sha256.keys()) != set(COHORT_PACKAGE_PINS[cohort].keys()) or any(
        not is_hex64(v) for v in installed_package_record_sha256.values()
    ):
        errs.append("Missing or invalid dist-info RECORD SHA-256 digests for pinned packages")
    if (
        scene_closure_sha256 != PINNED_STAGE3A_SCENE_CLOSURE_SHA256
        or scene_closure_file_count != PINNED_STAGE3A_SCENE_CLOSURE_FILES
    ):
        errs.append(
            f"Scene closure mismatch: expected ({PINNED_STAGE3A_SCENE_CLOSURE_SHA256}, "
            f"{PINNED_STAGE3A_SCENE_CLOSURE_FILES}), got ({scene_closure_sha256}, {scene_closure_file_count})"
        )

    if overlay_receipt is None or not is_hex64(overlay_receipt_sha256):
        errs.append("Missing or invalid overlay build receipt")
    else:
        if overlay_receipt.target_arch != expected_arch:
            errs.append(f"Overlay receipt target_arch {overlay_receipt.target_arch} != {expected_arch}")
        if overlay_so_sha256 != overlay_receipt.output_so_sha256:
            errs.append(
                f"Overlay .so SHA-256 {overlay_so_sha256} != build receipt {overlay_receipt.output_so_sha256}"
            )
    if overlay_abi_version != 2:
        errs.append(f"Overlay ABI version {overlay_abi_version} != 2")
    if overlay_compiled_arch != ARCH_TO_INT[expected_arch]:
        errs.append(f"Overlay compiled arch {overlay_compiled_arch} != {ARCH_TO_INT[expected_arch]}")
    exp_maj, exp_min = COHORT_EXPECTED_CUDART_MAJOR_MINOR[cohort]
    got_maj, got_min = overlay_cudart_version // 1000, (overlay_cudart_version % 1000) // 10
    if (got_maj, got_min) != (exp_maj, exp_min):
        errs.append(f"Overlay CUDART {got_maj}.{got_min} != expected {exp_maj}.{exp_min}")

    return errs
