"""Strict GPU UUID telemetry matching, approved package/closure verification, software pins, and CPU kinematics."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
import pathlib
import subprocess

import mujoco
import numpy as np

from stage2_pkg.protocols import NDArrayF32, NDArrayF64
from stage3_pkg.schema import (
    EXPECTED_SCENE_CLOSURE_FILE_COUNT,
    HOST_VRAM_GUARDS,
    PINNED_CUDA_TOOLKIT_VERSION,
    PINNED_HOST_SO_SHA256,
    PINNED_SOFTWARE_STACK,
    REQUIRED_PACKAGES,
    ApprovedPackagePins,
    SceneId,
    VramGuardResult,
    VramTelemetrySample,
)

logger = logging.getLogger(__name__)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_and_validate_installed_packages() -> dict[str, str]:
    pkgs: dict[str, str] = {}
    for name in (*REQUIRED_PACKAGES, "cupti-python"):
        try:
            ver = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            ver = "not-installed"
        pkgs[name] = ver
    for req in REQUIRED_PACKAGES:
        v = pkgs.get(req, "")
        exp_v = PINNED_SOFTWARE_STACK[req]
        if v != exp_v:
            raise RuntimeError(f"Required package {req!r} version mismatch: expected {exp_v!r}, got {v!r}")
    return pkgs


def validate_cuda_toolkit_version(tk: str) -> str:
    s = tk.strip()
    # Warp toolkit_version may be '(13, 4)' or '13.4' or '13.4.0' — normalize and check exact major.minor == 13.4
    norm = s.replace("(", "").replace(")", "").replace(", ", ".").replace(",", ".").strip()
    if norm == PINNED_CUDA_TOOLKIT_VERSION or norm.startswith(f"{PINNED_CUDA_TOOLKIT_VERSION}."):
        return PINNED_CUDA_TOOLKIT_VERSION
    raise RuntimeError(f"CUDA toolkit version mismatch: expected {PINNED_CUDA_TOOLKIT_VERSION!r}, got {tk!r}")


def query_vram_telemetry_strict(expected_gpu_uuid: str) -> VramTelemetrySample:
    """Match active Warp/CUDA device UUID against ALL nvidia-smi rows; fail closed on mismatch/missing/nonfinite."""
    if not expected_gpu_uuid or not expected_gpu_uuid.startswith("GPU-"):
        return VramTelemetrySample(
            telemetry_ok=False,
            source="invalid_expected_gpu_uuid",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        ).strip()
        matched: list[str] | None = None
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 6 and parts[0] == expected_gpu_uuid:
                matched = parts
                break
        if matched is None:
            return VramTelemetrySample(
                telemetry_ok=False,
                source="nvidia-smi:uuid_not_found",
                expected_gpu_uuid=expected_gpu_uuid,
                gpu_uuid="",
                gpu_name="",
                driver_version="",
                total_mib=0.0,
                used_mib=0.0,
                free_mib=0.0,
            )
        tot = float(matched[3])
        used = float(matched[4])
        free = float(matched[5])
        if not (math.isfinite(tot) and math.isfinite(used) and math.isfinite(free) and tot > 0.0 and matched[2]):
            return VramTelemetrySample(
                telemetry_ok=False,
                source="nvidia-smi:nonfinite_or_empty",
                expected_gpu_uuid=expected_gpu_uuid,
                gpu_uuid=matched[0],
                gpu_name=matched[1],
                driver_version=matched[2],
                total_mib=0.0,
                used_mib=0.0,
                free_mib=0.0,
            )
        return VramTelemetrySample(
            telemetry_ok=True,
            source="nvidia-smi:uuid_matched",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid=matched[0],
            gpu_name=matched[1],
            driver_version=matched[2],
            total_mib=tot,
            used_mib=used,
            free_mib=free,
        )
    except Exception as exc:
        logger.exception("query_vram_telemetry_strict: recording the exception as a failed result")
        return VramTelemetrySample(
            telemetry_ok=False,
            source=f"nvidia-smi:error:{type(exc).__name__}",
            expected_gpu_uuid=expected_gpu_uuid,
            gpu_uuid="",
            gpu_name="",
            driver_version="",
            total_mib=0.0,
            used_mib=0.0,
            free_mib=0.0,
        )


def _telemetry_sample_valid(sample: VramTelemetrySample) -> bool:
    """Re-validate finite positive total, finite non-negative used/free, physical bounds, and UUID/metadata consistency."""
    if not sample.telemetry_ok:
        return False
    if not (
        sample.gpu_uuid.startswith("GPU-")
        and sample.gpu_uuid == sample.expected_gpu_uuid
        and bool(sample.gpu_name.strip())
        and bool(sample.driver_version.strip())
    ):
        return False
    if not (
        math.isfinite(sample.total_mib)
        and math.isfinite(sample.used_mib)
        and math.isfinite(sample.free_mib)
        and sample.total_mib > 0.0
        and sample.used_mib >= 0.0
        and sample.free_mib >= 0.0
        and sample.used_mib <= sample.total_mib
        and sample.free_mib <= sample.total_mib
    ):
        return False
    return True


def evaluate_vram_guard(
    host: str,
    pre: VramTelemetrySample,
    post: VramTelemetrySample,
    wp_pool_highwater_mib: float,
) -> VramGuardResult:
    key = host.split(".")[0]
    cfg = HOST_VRAM_GUARDS.get(key)
    pool_fin = math.isfinite(wp_pool_highwater_mib) and wp_pool_highwater_mib >= 0.0
    pre_ok = _telemetry_sample_valid(pre)
    post_ok = _telemetry_sample_valid(post)
    if cfg is None:
        return VramGuardResult(
            telemetry_ok=pre_ok and post_ok,
            host_guard_key=key,
            pre=pre,
            post=post,
            wp_pool_highwater_mib=0.0 if not pool_fin else round(wp_pool_highwater_mib, 4),
            guard_passed=False,
            guard_reason=f"unknown_host_guard:{key}",
        )
    if not pre_ok or not post_ok or not pool_fin:
        return VramGuardResult(
            telemetry_ok=pre_ok and post_ok,
            host_guard_key=key,
            pre=pre,
            post=post,
            wp_pool_highwater_mib=0.0 if not pool_fin else round(wp_pool_highwater_mib, 4),
            guard_passed=False,
            guard_reason="missing_or_nonfinite_or_out_of_bounds_vram_telemetry_fail_closed",
        )
    reasons: list[str] = []
    if pre.gpu_uuid != post.gpu_uuid:
        reasons.append(f"gpu_uuid_changed:{pre.gpu_uuid}!={post.gpu_uuid}")
    if pre.free_mib < float(cfg.preflight_min_free_mib):
        reasons.append(f"pre_free_mib={pre.free_mib:.1f}<{cfg.preflight_min_free_mib}")
    if wp_pool_highwater_mib > cfg.post_max_pool_mib:
        reasons.append(f"pool_highwater_mib={wp_pool_highwater_mib:.2f}>{cfg.post_max_pool_mib:.1f}")
    if post.free_mib < float(cfg.post_min_free_mib):
        reasons.append(f"post_free_mib={post.free_mib:.1f}<{cfg.post_min_free_mib}")
    return VramGuardResult(
        telemetry_ok=True,
        host_guard_key=key,
        pre=pre,
        post=post,
        wp_pool_highwater_mib=round(wp_pool_highwater_mib, 4),
        guard_passed=(len(reasons) == 0),
        guard_reason="ok" if not reasons else ";".join(reasons),
    )


def compute_harness_source_sha256(root_dir: pathlib.Path) -> str:
    h = hashlib.sha256()
    files: list[pathlib.Path] = []
    for sub in ("stage2_pkg", "stage3_pkg"):
        d = root_dir / sub
        if d.exists():
            files.extend(sorted(d.glob("*.py")))
    if not files:
        raise FileNotFoundError(f"No harness source files under {root_dir}")
    for p in files:
        h.update(str(p.relative_to(root_dir)).encode("utf-8"))
        h.update(sha256_file(p).encode("utf-8"))
    return h.hexdigest()


def compute_model_options_sha256(mjm: mujoco.MjModel) -> str:
    payload = {
        "nq": int(mjm.nq),
        "nv": int(mjm.nv),
        "nu": int(mjm.nu),
        "na": int(mjm.na),
        "nbody": int(mjm.nbody),
        "ngeom": int(mjm.ngeom),
        "nsensor": int(mjm.nsensor),
        "nsensordata": int(mjm.nsensordata),
        "timestep": float(mjm.opt.timestep),
        "solver": int(mjm.opt.solver),
        "integrator": int(mjm.opt.integrator),
        "jacobian": int(mjm.opt.jacobian),
        "iterations": int(mjm.opt.iterations),
        "ls_iterations": int(mjm.opt.ls_iterations),
        "disableflags": int(mjm.opt.disableflags),
        "enableflags": int(mjm.opt.enableflags),
        "gravity": [float(x) for x in mjm.opt.gravity],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def verify_approved_package_and_closure(
    root_dir: pathlib.Path,
    host: str,
    so_path: pathlib.Path | None,
    scene: SceneId | None = None,
) -> ApprovedPackagePins:
    """Fail-closed verification of frozen v7_2 package manifest, every source/contract/closure hash on disk, and pinned .so."""
    pkg_manifest_path = root_dir / "stage3a_v7_2_package_manifest.json"
    if not pkg_manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen package manifest: {pkg_manifest_path}")
    pkg_raw = json.loads(pkg_manifest_path.read_text(encoding="utf-8"))
    files_map = pkg_raw.get("files")
    if not isinstance(files_map, dict) or len(files_map) == 0:
        raise ValueError(f"Invalid package manifest structure: {pkg_manifest_path}")
    for rel_k, exp_sha_v in files_map.items():
        fp = root_dir / str(rel_k)
        if not fp.exists():
            raise FileNotFoundError(f"Missing approved package file: {fp}")
        act = sha256_file(fp)
        if act != str(exp_sha_v):
            raise ValueError(f"Package manifest SHA mismatch for {rel_k}: expected {exp_sha_v}, got {act}")

    act_harness_sha = compute_harness_source_sha256(root_dir)
    exp_harness_sha = str(pkg_raw.get("harness_source_sha256", ""))
    if act_harness_sha != exp_harness_sha:
        raise ValueError(f"Harness source SHA mismatch: expected {exp_harness_sha}, got {act_harness_sha}")

    contract_path = root_dir / "stage3a_contract_v7_2.json"
    act_contract_sha = sha256_file(contract_path)
    exp_contract_sha = str(pkg_raw.get("contract_sha256", ""))
    if act_contract_sha != exp_contract_sha:
        raise ValueError(f"Contract SHA mismatch: expected {exp_contract_sha}, got {act_contract_sha}")

    closure_path = root_dir / "scene_closure_manifest.json"
    act_closure_sha = sha256_file(closure_path)
    exp_closure_sha = str(pkg_raw.get("scene_closure_sha256", ""))
    if act_closure_sha != exp_closure_sha:
        raise ValueError(f"Scene closure manifest SHA mismatch: expected {exp_closure_sha}, got {act_closure_sha}")

    raw_closure = json.loads(closure_path.read_text(encoding="utf-8"))
    files_obj = raw_closure.get("files_sha256")
    if not isinstance(files_obj, dict) or len(files_obj) != EXPECTED_SCENE_CLOSURE_FILE_COUNT:
        raise ValueError(
            f"Scene closure must have exactly {EXPECTED_SCENE_CLOSURE_FILE_COUNT} files, got {len(files_obj) if isinstance(files_obj, dict) else 'invalid'}"
        )
    verified = 0
    for rel_key, exp_val in files_obj.items():
        fpath = root_dir / "scenes" / str(rel_key)
        if not fpath.exists():
            raise FileNotFoundError(f"Missing scene closure file: {fpath}")
        if sha256_file(fpath) != str(exp_val):
            raise ValueError(f"Scene closure file SHA mismatch: {rel_key}")
        verified += 1
    if int(raw_closure.get("file_count", -1)) != EXPECTED_SCENE_CLOSURE_FILE_COUNT or verified != EXPECTED_SCENE_CLOSURE_FILE_COUNT:
        raise ValueError(f"Scene closure count mismatch: {verified} != {EXPECTED_SCENE_CLOSURE_FILE_COUNT}")

    host_short = host.split(".")[0]
    if so_path is not None:
        if host_short == "lavender":
            raise ValueError("Overlay .so is forbidden on lavender (sm_75 unmodified wheel W only)")
        if not so_path.exists():
            raise FileNotFoundError(f"Overlay .so missing: {so_path}")
        act_so = sha256_file(so_path)
        exp_so = PINNED_HOST_SO_SHA256.get(host_short)
        if exp_so is None or act_so != exp_so:
            raise ValueError(f"Overlay .so SHA mismatch on {host_short}: expected {exp_so}, got {act_so}")

    _ = scene
    return ApprovedPackagePins(
        schema_version=6,
        harness_source_sha256=act_harness_sha,
        contract_sha256=act_contract_sha,
        scene_closure_sha256=act_closure_sha,
        scene_closure_file_count=verified,
        package_manifest_sha256=sha256_file(pkg_manifest_path),
    )


def replay_isolated_cpu_kinematics(
    mjm: mujoco.MjModel,
    qpos_tw: NDArrayF32,
) -> tuple[NDArrayF64, NDArrayF64, NDArrayF64, NDArrayF64]:
    """Evaluate exact (geom_xpos, geom_xmat, body_com_z, body_xpos_z) for EVERY retained qpos[t, w] state 0..T-1."""
    t_len, nworld, nq = qpos_tw.shape
    if nq != int(mjm.nq):
        raise ValueError(f"qpos_tw nq={nq} != mjm.nq={int(mjm.nq)}")
    ngeom = int(mjm.ngeom)
    nbody = int(mjm.nbody)

    geom_xpos = np.empty((t_len, nworld, ngeom, 3), dtype=np.float64)
    geom_xmat = np.empty((t_len, nworld, ngeom, 3, 3), dtype=np.float64)
    body_com_z = np.empty((t_len, nworld, max(0, nbody - 1)), dtype=np.float64)
    body_xpos_z = np.empty((t_len, nworld, nbody), dtype=np.float64)

    mjd_kin = mujoco.MjData(mjm)
    for t in range(t_len):
        for w in range(nworld):
            q_row = qpos_tw[t, w]
            if not bool(np.all(np.isfinite(q_row))):
                geom_xpos[t, w] = np.nan
                geom_xmat[t, w] = np.nan
                body_com_z[t, w] = np.nan
                body_xpos_z[t, w] = np.nan
                continue
            mjd_kin.qpos[:] = q_row.astype(np.float64)
            mujoco.mj_kinematics(mjm, mjd_kin)
            mujoco.mj_comPos(mjm, mjd_kin)
            geom_xpos[t, w] = mjd_kin.geom_xpos
            geom_xmat[t, w] = mjd_kin.geom_xmat.reshape(ngeom, 3, 3)
            if nbody > 1:
                body_com_z[t, w] = mjd_kin.xipos[1:, 2]
            body_xpos_z[t, w] = mjd_kin.xpos[:, 2]
    return geom_xpos, geom_xmat, body_com_z, body_xpos_z
