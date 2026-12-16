"""Strict pre-init stack/code/contract preflight, live runtime assertions, and strict raw NPZ verifier."""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import re
import sys
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage4.cache_audit import verify_persisted_cache_manifest
from navprobe_stage4.compare import Float32Array, Int32Array, validate_contact_csr
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    EMPTY_CACHE_TREE_SHA256,
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    ExpectedStackPins,
    SceneId,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4PreflightReceipt,
)
from navprobe_stage4.witness import (
    LoadedFrozenInputs,
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)


def sha256_file_bytes(p: pathlib.Path) -> str:
    if not p.is_file():
        raise FileNotFoundError(f"Expected file missing: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_staged_harness_manifest(
    *,
    harness_root: pathlib.Path,
    manifest_path: pathlib.Path,
) -> str:
    """Rehash every staged harness file listed in harness_source_SHA256SUMS.txt before execution."""
    manifest_sha = sha256_file_bytes(manifest_path)
    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty harness source manifest: {manifest_path}")
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed sha256sum line in {manifest_path}: {ln!r}")
        exp_sha, rel = parts[0], parts[1].strip()
        target = harness_root / rel
        actual_sha = sha256_file_bytes(target)
        if actual_sha != exp_sha:
            raise RuntimeError(f"Staged harness file hash mismatch on {rel}: {actual_sha} != {exp_sha}")
    return manifest_sha


def _normalize_dist_name(name: str) -> str:
    """PEP 503 canonical distribution name normalization (hyphens/underscores/dots -> single hyphen, lowercase)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def compute_live_venv_tree_sha256() -> tuple[str, int, dict[str, str]]:
    """Recompute canonical installed_tree_sha256 over all non-pyc RECORD leaves in the active Python environment."""
    file_hashes: dict[str, str] = {}
    dists: dict[str, str] = {}
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = dist.metadata["Name"]
        if not name:
            continue
        dists[_normalize_dist_name(name)] = dist.version
        rec_text = dist.read_text("RECORD") or ""
        for line in rec_text.splitlines():
            if not line.strip():
                continue
            rel = line.split(",")[0]
            if rel.endswith(".pyc") or "__pycache__" in rel:
                continue
            p = pathlib.Path(str(dist.locate_file(rel)))
            if p.is_file():
                file_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    h = hashlib.sha256()
    for rel in sorted(file_hashes):
        h.update(f"{rel}\t{file_hashes[rel]}\n".encode("utf-8"))
    return h.hexdigest(), len(dists), dists


def verify_imported_module_under_root(mod_file: str | None, expected_root: pathlib.Path, label: str) -> pathlib.Path:
    """Reject module-origin hijacking via inherited PYTHONPATH by verifying __file__ sits under expected_root."""
    if not mod_file:
        raise RuntimeError(f"Module {label} has no __file__ attribute")
    resolved = pathlib.Path(mod_file).resolve()
    root_res = expected_root.resolve()
    if not resolved.is_relative_to(root_res):
        raise RuntimeError(f"Module {label} loaded from {resolved}, outside expected root {root_res}")
    return resolved


def verify_expected_stack_preflight(
    *,
    cell_id: str,
    pins: ExpectedStackPins,
    assets_root: pathlib.Path,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    expected_harness_manifest_sha256: str,
) -> Stage4PreflightReceipt:
    """Verify authoritative contract, staged harness, module origin, Python, installed tree SHA-256, warp .so, and overlay BEFORE wp.init()."""
    import navprobe_stage4

    contract_sha = sha256_file_bytes(contract_path)
    if contract_sha != expected_contract_sha256:
        raise RuntimeError(f"Contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}")

    source_manifest_sha = verify_staged_harness_manifest(
        harness_root=harness_root, manifest_path=harness_manifest_path
    )
    if source_manifest_sha != expected_harness_manifest_sha256:
        raise RuntimeError(
            f"Harness manifest SHA-256 mismatch: {source_manifest_sha} != {expected_harness_manifest_sha256}"
        )
    mod_p = verify_imported_module_under_root(
        getattr(navprobe_stage4, "__file__", None), harness_root / "src", "navprobe_stage4"
    )

    py_ver = platform.python_version()
    if py_ver != pins.python_version:
        raise RuntimeError(f"Python version mismatch for {pins.stack_id}: {py_ver} != {pins.python_version}")

    # Recompute exact canonical installed_tree_sha256 over every RECORD leaf + distribution versions (zero GPU import!)
    live_tree_sha, dist_cnt, installed = compute_live_venv_tree_sha256()
    expected_lower = {_normalize_dist_name(k): v for k, v in pins.expected_distributions.items()}
    if installed != expected_lower:
        missing = sorted(set(expected_lower) - set(installed))
        extra = sorted(set(installed) - set(expected_lower))
        mismatched = sorted(
            f"{k}:{installed[k]}!={expected_lower[k]}"
            for k in set(expected_lower) & set(installed)
            if installed[k] != expected_lower[k]
        )
        raise RuntimeError(
            f"Installed distribution mismatch for {pins.stack_id}: missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    if live_tree_sha != pins.expected_installed_tree_sha256:
        raise RuntimeError(
            f"Installed venv tree SHA-256 mismatch for {pins.stack_id}: {live_tree_sha} != {pins.expected_installed_tree_sha256}"
        )

    warp_dist = importlib.metadata.distribution("warp-lang")
    warp_so_p = pathlib.Path(str(warp_dist.locate_file("warp/bin/warp.so")))
    warp_clang_p = pathlib.Path(str(warp_dist.locate_file("warp/bin/warp-clang.so")))
    got_warp_so = sha256_file_bytes(warp_so_p)
    got_clang_so = sha256_file_bytes(warp_clang_p)
    if got_warp_so != pins.warp_so_sha256:
        raise RuntimeError(f"warp.so SHA-256 mismatch for {pins.stack_id}: {got_warp_so} != {pins.warp_so_sha256}")
    if got_clang_so != pins.warp_clang_so_sha256:
        raise RuntimeError(f"warp-clang.so SHA-256 mismatch for {pins.stack_id}: {got_clang_so} != {pins.warp_clang_so_sha256}")

    got_ov: str | None = None
    if pins.overlay_so_staged_rel is not None:
        if pins.overlay_so_sha256 is None:
            raise ValueError(f"{pins.stack_id}: overlay_so_staged_rel set without overlay_so_sha256")
        got_ov = sha256_file_bytes(assets_root / pins.overlay_so_staged_rel)
        if got_ov != pins.overlay_so_sha256:
            raise RuntimeError(f"Overlay .so SHA-256 mismatch for {pins.stack_id}: {got_ov} != {pins.overlay_so_sha256}")

    return Stage4PreflightReceipt(
        cell_id=cell_id,
        stack_id=pins.stack_id,
        host=pins.host,
        contract_sha256=contract_sha,
        harness_source_manifest_sha256=source_manifest_sha,
        navprobe_stage4_module_file=str(mod_p),
        python_version=py_ver,
        python_executable=sys.executable,
        installed_tree_sha256=live_tree_sha,
        installed_distribution_count=dist_cnt,
        warp_so_sha256=got_warp_so,
        warp_clang_so_sha256=got_clang_so,
        overlay_so_sha256=got_ov,
        verified_utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
    )


def verify_live_runtime_assertions(
    *,
    pins: ExpectedStackPins,
    live_gpu_uuid: str,
    live_gpu_arch: str,
    live_driver_version: str,
    live_toolkit_version: int,
    live_nvrtc_version: str,
    loaded_maps: tuple[str, ...],
) -> None:
    """Fail closed immediately after wp.init() (before simulation) if any live runtime pin is missing or wrong."""
    if live_gpu_uuid != pins.gpu_uuid:
        raise RuntimeError(f"Live GPU UUID {live_gpu_uuid!r} != expected {pins.gpu_uuid!r}")
    if live_gpu_arch != pins.gpu_arch:
        raise RuntimeError(f"Live GPU arch {live_gpu_arch!r} != expected {pins.gpu_arch!r}")
    if live_driver_version != pins.driver_version:
        raise RuntimeError(f"Live driver {live_driver_version!r} != expected {pins.driver_version!r}")
    if live_toolkit_version != pins.static_wp_cuda_toolkit_version:
        raise RuntimeError(
            f"Live wp_cuda_toolkit_version {live_toolkit_version} != expected {pins.static_wp_cuda_toolkit_version}"
        )
    if not live_nvrtc_version.strip() or live_nvrtc_version.strip().lower() == "unavailable":
        raise RuntimeError(f"Live NVRTC version unavailable/empty for {pins.stack_id}")
    if not loaded_maps:
        raise RuntimeError(f"Loaded CUDA/NVRTC /proc/self/maps empty for {pins.stack_id}")
    has_warp = any("warp.so" in p for p in loaded_maps)
    has_cuda = any("libcuda" in p.lower() for p in loaded_maps)
    if not (has_warp and has_cuda):
        raise RuntimeError(f"Expected warp.so and libcuda in /proc/self/maps, got {loaded_maps}")


def extract_expected_stack_pins(contract_raw: dict[str, object], stack_id: str) -> ExpectedStackPins:
    """Build strict typed ExpectedStackPins from contract JSON + common/factor wheel lists."""
    stacks_obj = contract_raw.get("stacks")
    if not isinstance(stacks_obj, list):
        raise ValueError("Contract missing stacks list")
    stack_raw = next((s for s in stacks_obj if isinstance(s, dict) and s.get("stack_id") == stack_id), None)
    if stack_raw is None:
        raise ValueError(f"Unknown stack_id {stack_id!r} in contract")

    common_wheels = contract_raw.get("common_transitive_wheels_19")
    if not isinstance(common_wheels, list) or len(common_wheels) != 19:
        raise ValueError("Contract missing 19 common_transitive_wheels_19 entries")
    expected_dists: dict[str, str] = {}
    for w in common_wheels:
        if not isinstance(w, dict):
            raise ValueError("Malformed wheel entry")
        expected_dists[str(w["package"])] = str(w["version"])
    expected_dists["warp-lang"] = str(stack_raw["warp_version"])
    expected_dists["mujoco-warp"] = str(stack_raw["mujoco_warp_version"])

    wpins = stack_raw["warp_pins"]
    if not isinstance(wpins, dict):
        raise ValueError(f"Malformed warp_pins for {stack_id}")

    payload = {
        "stack_id": stack_raw["stack_id"],
        "host": stack_raw["host"],
        "gpu_uuid": stack_raw["gpu_uuid"],
        "gpu_arch": stack_raw["gpu_arch"],
        "driver_version": stack_raw["driver_version"],
        "python_version": stack_raw["python_version"],
        "warp_version": stack_raw["warp_version"],
        "warp_so_sha256": wpins["warp_so_sha256"],
        "warp_clang_so_sha256": wpins["warp_clang_so_sha256"],
        "static_wp_cuda_toolkit_version": wpins["static_wp_cuda_toolkit_version"],
        "mujoco_warp_version": stack_raw["mujoco_warp_version"],
        "mujoco_version": expected_dists["mujoco"],
        "numpy_version": expected_dists["numpy"],
        "overlay_so_staged_rel": stack_raw.get("overlay_so_staged_rel"),
        "overlay_so_sha256": stack_raw.get("overlay_so_sha256"),
        "expected_installed_tree_sha256": stack_raw["venv_installed_tree_sha256"],
        "expected_distributions": expected_dists,
    }
    return ExpectedStackPins.model_validate_json(json.dumps(payload))


@dataclass(frozen=True)
class StrictLoadedTrace:
    fields: dict[str, Float32Array]
    logical_env_ids: tuple[int, ...]
    applied_ctrl_seq: Float32Array
    mj_overflow_per_step: Int32Array
    warp_error_per_step: Int32Array
    contact_offsets: Int32Array
    contact_worldid_flat: Int32Array
    contact_geom_flat: Int32Array
    steps: int


def load_trace_npz_strict(
    trace_path: pathlib.Path,
    *,
    scene: SceneId,
    expected_steps: int,
    expected_nworld: int,
    require_stage4_nefc_nacon: bool = True,
) -> StrictLoadedTrace:
    """Strictly load raw trace NPZ with ZERO silent dtype casting and full shape/CSR/dtype validation."""
    if not trace_path.is_file():
        raise FileNotFoundError(f"Trace NPZ missing: {trace_path}")
    dims = SCENE_DIMS[scene]
    fdims = SCENE_FIELD_DIMS[scene]
    required = set(TRACKED_SEVEN_FIELDS) | {
        "logical_env_ids", "applied_ctrl_seq", "mj_overflow_per_step", "warp_error_per_step",
        "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
        "body_com_z_kin", "min_moving_coll_geom_z_tw",
    }
    if require_stage4_nefc_nacon:
        required |= {"nefc_per_step", "nacon_per_step"}
    if scene == "sharpa_wave":
        required.add("mug_bottom_z_kin")

    with np.load(str(trace_path), allow_pickle=False) as z:
        missing = sorted(required - set(z.files))
        if missing:
            raise ValueError(f"{trace_path.name}: missing required arrays: {missing}")

        lids_arr = np.ascontiguousarray(z["logical_env_ids"])
        if lids_arr.dtype != np.dtype("<i4") or lids_arr.shape != (expected_nworld,):
            raise ValueError(f"{trace_path.name}.logical_env_ids bad dtype/shape: {lids_arr.dtype} {lids_arr.shape}")
        lids = tuple(int(x) for x in lids_arr.tolist())
        if len(set(lids)) != expected_nworld or any(x < 0 for x in lids):
            raise ValueError(f"{trace_path.name}.logical_env_ids invalid: {lids}")

        applied_ctrl = np.ascontiguousarray(z["applied_ctrl_seq"])
        if applied_ctrl.dtype != np.dtype("<f4") or applied_ctrl.shape != (expected_steps, expected_nworld, dims["nu"]):
            raise ValueError(f"{trace_path.name}.applied_ctrl_seq bad dtype/shape: {applied_ctrl.dtype} {applied_ctrl.shape}")

        fields: dict[str, Float32Array] = {}
        for f in TRACKED_SEVEN_FIELDS:
            arr = np.ascontiguousarray(z[f])
            if arr.dtype != np.dtype("<f4") or arr.shape != (expected_steps + 1, expected_nworld, fdims[f]):
                raise ValueError(f"{trace_path.name}.{f} bad dtype/shape: {arr.dtype} {arr.shape}")
            fields[f] = arr

        mj_m = np.ascontiguousarray(z["mj_overflow_per_step"])
        wp_m = np.ascontiguousarray(z["warp_error_per_step"])
        for mk, ma in (("mj_overflow_per_step", mj_m), ("warp_error_per_step", wp_m)):
            if ma.dtype != np.dtype("<i4") or ma.shape != (expected_steps,):
                raise ValueError(f"{trace_path.name}.{mk} bad dtype/shape: {ma.dtype} {ma.shape}")

        offs = np.ascontiguousarray(z["contact_offsets"])
        wflat = np.ascontiguousarray(z["contact_worldid_flat"])
        gflat = np.ascontiguousarray(z["contact_geom_flat"])
        validate_contact_csr(
            label=trace_path.name, scene=scene, offsets=offs, worldid_flat=wflat, geom_flat=gflat,
            steps=expected_steps, nworld=expected_nworld,
        )
        if require_stage4_nefc_nacon:
            nefc = np.ascontiguousarray(z["nefc_per_step"])
            nacon = np.ascontiguousarray(z["nacon_per_step"])
            if nefc.dtype != np.dtype("<i4") or nefc.shape != (expected_steps, expected_nworld):
                raise ValueError(f"{trace_path.name}.nefc_per_step bad dtype/shape: {nefc.dtype} {nefc.shape}")
            if nacon.dtype != np.dtype("<i4") or nacon.shape != (expected_steps,):
                raise ValueError(f"{trace_path.name}.nacon_per_step bad dtype/shape: {nacon.dtype} {nacon.shape}")
            if bool(np.any(nefc < 0)) or bool(np.any(nefc > dims["njmax"])):
                raise ValueError(f"{trace_path.name}.nefc_per_step out of [0, {dims['njmax']}]")
            max_nacon = dims["nconmax"] * expected_nworld
            if bool(np.any(nacon < 0)) or bool(np.any(nacon > max_nacon)):
                raise ValueError(f"{trace_path.name}.nacon_per_step out of [0, {max_nacon}]")
            csr_diffs = np.diff(offs)
            if not bool(np.array_equal(nacon, csr_diffs)):
                raise ValueError(f"{trace_path.name}.nacon_per_step disagrees with np.diff(contact_offsets)")

        bcom = np.ascontiguousarray(z["body_com_z_kin"])
        mgeom = np.ascontiguousarray(z["min_moving_coll_geom_z_tw"])
        if bcom.dtype != np.dtype("<f8") or bcom.shape != (expected_steps + 1, expected_nworld, dims["nbody"] - 1):
            raise ValueError(f"{trace_path.name}.body_com_z_kin bad dtype/shape: {bcom.dtype} {bcom.shape}")
        if mgeom.dtype != np.dtype("<f8") or mgeom.shape != (expected_steps + 1, expected_nworld):
            raise ValueError(f"{trace_path.name}.min_moving_coll_geom_z_tw bad dtype/shape: {mgeom.dtype} {mgeom.shape}")
        if scene == "sharpa_wave":
            mug_z = np.ascontiguousarray(z["mug_bottom_z_kin"])
            if mug_z.dtype != np.dtype("<f8") or mug_z.shape != (expected_steps + 1, expected_nworld):
                raise ValueError(f"{trace_path.name}.mug_bottom_z_kin bad dtype/shape: {mug_z.dtype} {mug_z.shape}")

    return StrictLoadedTrace(
        fields=fields,
        logical_env_ids=lids,
        applied_ctrl_seq=applied_ctrl,
        mj_overflow_per_step=mj_m,
        warp_error_per_step=wp_m,
        contact_offsets=offs,
        contact_worldid_flat=wflat,
        contact_geom_flat=gflat,
        steps=expected_steps,
    )


def verify_live_cell_record_and_artifacts(
    *,
    cell: Stage4CellSpec,
    pins: ExpectedStackPins,
    expected_contract_sha256: str,
    expected_harness_manifest_sha256: str,
    record: Stage4CellRecord,
    cell_dir: pathlib.Path,
    expected_inputs: LoadedFrozenInputs,
) -> StrictLoadedTrace:
    """Strictly verify authoritative contract/source/stack pins, raw file SHA-256s, inputs/frame-0/t0 bindings, masks, and health."""
    if record.cell_id != cell.cell_id or record.stack_id != cell.stack_id or record.host != cell.host:
        raise ValueError(f"Record identity mismatch for {cell.cell_id}: {record.cell_id}/{record.stack_id}/{record.host}")
    if record.scene != cell.scene or record.nworld != cell.nworld or record.steps != cell.steps or record.variant != cell.variant:
        raise ValueError(f"Record dimensions/variant mismatch for {cell.cell_id}")
    if record.input_bundle_sha256 != cell.input_bundle_sha256 or record.input_bundle_sha256 != expected_inputs.bundle_sha256:
        raise ValueError(f"Record input_bundle_sha256 mismatch for {cell.cell_id}")
    if record.scene_closure_sha256 != PINNED_SCENE_CLOSURE_SHA256:
        raise ValueError(f"Record scene_closure_sha256 mismatch for {cell.cell_id}")
    if record.contract_sha256 != expected_contract_sha256:
        raise ValueError(f"Record contract_sha256 mismatch for {cell.cell_id}: {record.contract_sha256} != {expected_contract_sha256}")
    if record.harness_source_manifest_sha256 != expected_harness_manifest_sha256:
        raise ValueError(
            f"Record harness_source_manifest_sha256 mismatch for {cell.cell_id}: "
            f"{record.harness_source_manifest_sha256} != {expected_harness_manifest_sha256}"
        )
    if not record.t0_restore_matched or record.t0_pre_capture_eleven_field_sha256 != record.t0_post_restore_eleven_field_sha256:
        raise ValueError(f"Record t0 restore failed for {cell.cell_id}")
    if record.step_cursor != cell.steps:
        raise ValueError(f"Record step_cursor {record.step_cursor} != {cell.steps} for {cell.cell_id}")
    if record.cache_cohort_id != cell.cache_cohort_id or record.cache_role != cell.cache_role:
        raise ValueError(
            f"Record cache cohort/role mismatch for {cell.cell_id}: "
            f"({record.cache_cohort_id}, {record.cache_role}) != ({cell.cache_cohort_id}, {cell.cache_role})"
        )
    exp_xdg_suffix = f"/{record.cache_run_id}/{cell.host}/{cell.cache_cohort_id}/xdg"
    exp_cuda_suffix = f"/{record.cache_run_id}/{cell.host}/{cell.cache_cohort_id}/cuda"
    if not record.xdg_cache_home.endswith(exp_xdg_suffix) or not record.cuda_cache_path.endswith(exp_cuda_suffix):
        raise ValueError(
            f"Record cache paths violate run+host+cohort isolation for {cell.cell_id}: "
            f"{record.xdg_cache_home}, {record.cuda_cache_path}"
        )
    if cell.cache_role == "cohort_first_empty" and (
        record.xdg_cache_init_entries != 0
        or record.cuda_cache_init_entries != 0
        or record.xdg_cache_pre_sha256 != EMPTY_CACHE_TREE_SHA256
        or record.cuda_cache_pre_sha256 != EMPTY_CACHE_TREE_SHA256
    ):
        raise ValueError(f"cohort_first_empty cell {cell.cell_id} did not start with empty XDG/CUDA caches")
    # Verify all 4 worker-persisted canonical cache leaf manifests AND referenced content-addressed blobs on disk!
    for m_rel, exp_n, exp_sha in (
        (record.xdg_cache_pre_manifest_rel, record.xdg_cache_init_entries, record.xdg_cache_pre_sha256),
        (record.cuda_cache_pre_manifest_rel, record.cuda_cache_init_entries, record.cuda_cache_pre_sha256),
        (record.xdg_cache_post_manifest_rel, record.xdg_cache_post_entries, record.xdg_cache_post_sha256),
        (record.cuda_cache_post_manifest_rel, record.cuda_cache_post_entries, record.cuda_cache_post_sha256),
    ):
        verify_persisted_cache_manifest(out_dir=cell_dir, manifest_rel=m_rel, expected_entries=exp_n, expected_sha256=exp_sha)

    # Verify sealed preflight receipt against authoritative contract/source/ExpectedStackPins!
    pre_p = cell_dir / record.preflight_receipt_rel
    if sha256_file_bytes(pre_p) != record.preflight_receipt_sha256:
        raise ValueError(f"Preflight receipt SHA-256 mismatch on disk for {cell.cell_id}")
    pre_rec = Stage4PreflightReceipt.model_validate_json(pre_p.read_text(encoding="utf-8"))
    if pre_rec.cell_id != cell.cell_id or pre_rec.stack_id != pins.stack_id or pre_rec.host != pins.host:
        raise ValueError(f"Preflight receipt identity mismatch for {cell.cell_id}")
    if pre_rec.contract_sha256 != expected_contract_sha256 or pre_rec.harness_source_manifest_sha256 != expected_harness_manifest_sha256:
        raise ValueError(f"Preflight receipt authoritative contract/source SHA mismatch for {cell.cell_id}")
    if pre_rec.python_version != pins.python_version:
        raise ValueError(f"Preflight python_version {pre_rec.python_version} != {pins.python_version}")
    if pre_rec.installed_tree_sha256 != pins.expected_installed_tree_sha256:
        raise ValueError(f"Preflight installed_tree_sha256 {pre_rec.installed_tree_sha256} != {pins.expected_installed_tree_sha256}")
    if pre_rec.installed_distribution_count != len(pins.expected_distributions):
        raise ValueError(f"Preflight dist count {pre_rec.installed_distribution_count} != {len(pins.expected_distributions)}")
    if pre_rec.warp_so_sha256 != pins.warp_so_sha256 or pre_rec.warp_clang_so_sha256 != pins.warp_clang_so_sha256:
        raise ValueError(f"Preflight warp .so SHA mismatch for {cell.cell_id}")
    if pre_rec.overlay_so_sha256 != pins.overlay_so_sha256:
        raise ValueError(f"Preflight overlay_so_sha256 {pre_rec.overlay_so_sha256} != {pins.overlay_so_sha256}")

    # Verify live RuntimeProvenanceRecord against ExpectedStackPins!
    rt = record.runtime_provenance
    verify_live_runtime_assertions(
        pins=pins,
        live_gpu_uuid=rt.gpu_uuid,
        live_gpu_arch=rt.gpu_arch,
        live_driver_version=rt.driver_version,
        live_toolkit_version=rt.warp_cuda_toolkit_version,
        live_nvrtc_version=rt.warp_nvrtc_version,
        loaded_maps=rt.loaded_cuda_nvrtc_maps,
    )
    if rt.warp_version != pins.warp_version or rt.mujoco_warp_version != pins.mujoco_warp_version:
        raise ValueError(f"Runtime warp/mjw version mismatch for {cell.cell_id}")
    if rt.mujoco_version != pins.mujoco_version or rt.numpy_version != pins.numpy_version:
        raise ValueError(f"Runtime mujoco/numpy version mismatch for {cell.cell_id}")
    if cell.variant == "ALL_PR" and (rt.overlay_so_sha256 != pins.overlay_so_sha256 or rt.overlay_abi_version != 2):
        raise ValueError(f"Runtime PR overlay mismatch for {cell.cell_id}")
    if cell.variant != "ALL_PR" and (rt.overlay_so_sha256 is not None or rt.overlay_abi_version is not None):
        raise ValueError(f"Unexpected overlay loaded on non-PR cell {cell.cell_id}")

    trace_p = cell_dir / record.trace_npz_rel
    t0_p = cell_dir / record.t0_state_npz_rel
    if sha256_file_bytes(trace_p) != record.trace_npz_sha256:
        raise ValueError(f"Trace NPZ SHA-256 mismatch on disk for {cell.cell_id}")
    if sha256_file_bytes(t0_p) != record.t0_state_npz_sha256:
        raise ValueError(f"t0_state NPZ SHA-256 mismatch on disk for {cell.cell_id}")

    loaded = load_trace_npz_strict(
        trace_p, scene=cell.scene, expected_steps=cell.steps, expected_nworld=cell.nworld, require_stage4_nefc_nacon=True
    )
    if compute_final_seven_field_sha256(loaded.fields) != record.final_seven_field_sha256:
        raise ValueError(f"final_seven_field_sha256 mismatch vs raw trace for {cell.cell_id}")

    # Recompute finiteness directly over all 7 raw trace arrays!
    raw_all_finite = all(bool(np.all(np.isfinite(loaded.fields[f]))) for f in TRACKED_SEVEN_FIELDS)
    if not raw_all_finite or not record.all_finite:
        raise ValueError(f"Non-finite values detected in raw trace for {cell.cell_id}")

    mj_u = int(np.bitwise_or.reduce(loaded.mj_overflow_per_step)) if loaded.mj_overflow_per_step.size > 0 else 0
    wp_u = int(np.bitwise_or.reduce(loaded.warp_error_per_step)) if loaded.warp_error_per_step.size > 0 else 0
    if mj_u != record.mj_overflow_union or wp_u != record.warp_error_union:
        raise ValueError(f"Mask union mismatch vs raw trace for {cell.cell_id}: ({mj_u},{wp_u}) != ({record.mj_overflow_union},{record.warp_error_union})")

    # Bind raw logical_env_ids and applied_ctrl_seq to frozen input bundle!
    if loaded.logical_env_ids != expected_inputs.logical_env_ids:
        raise ValueError(f"Trace logical_env_ids {loaded.logical_env_ids} != frozen {expected_inputs.logical_env_ids}")
    if not bool(np.array_equal(loaded.applied_ctrl_seq.view(np.uint32), expected_inputs.ctrl_seq.view(np.uint32))):
        raise ValueError(f"applied_ctrl_seq raw bits mismatch frozen input bundle for {cell.cell_id}")

    # Verify raw t0_state.npz pre_/post_ 11 fields, bind post_qpos/post_qvel to frozen qpos0/qvel0, and bind post_ 7 fields to trace frame 0!
    exp_shapes = expected_eleven_field_shapes(cell.scene, cell.nworld)
    with np.load(str(t0_p), allow_pickle=False) as tz:
        pre_map: dict[str, Float32Array] = {}
        post_map: dict[str, Float32Array] = {}
        for prefix, bucket in (("pre_", pre_map), ("post_", post_map)):
            for fname in CONTINUATION_ELEVEN_FIELDS:
                key = f"{prefix}{fname}"
                if key not in tz.files:
                    raise ValueError(f"{t0_p.name}: missing required continuation array {key}")
                arr = np.ascontiguousarray(tz[key])
                if arr.dtype != np.dtype("<f4") or arr.shape != exp_shapes[fname]:
                    raise ValueError(f"{t0_p.name}.{key}: bad dtype/shape {arr.dtype} {arr.shape}")
                if not bool(np.all(np.isfinite(arr))):
                    raise ValueError(f"{t0_p.name}.{key}: non-finite values in t0 state")
                bucket[fname] = arr
    if compute_eleven_field_state_sha256(pre_map, scene=cell.scene, nworld=cell.nworld) != record.t0_pre_capture_eleven_field_sha256:
        raise ValueError(f"t0_state.npz pre_ SHA-256 mismatch for {cell.cell_id}")
    if compute_eleven_field_state_sha256(post_map, scene=cell.scene, nworld=cell.nworld) != record.t0_post_restore_eleven_field_sha256:
        raise ValueError(f"t0_state.npz post_ SHA-256 mismatch for {cell.cell_id}")
    if not bool(np.array_equal(post_map["qpos"].view(np.uint32), expected_inputs.qpos0.view(np.uint32))):
        raise ValueError(f"t0 post_qpos raw bits mismatch frozen qpos0 for {cell.cell_id}")
    if not bool(np.array_equal(post_map["qvel"].view(np.uint32), expected_inputs.qvel0.view(np.uint32))):
        raise ValueError(f"t0 post_qvel raw bits mismatch frozen qvel0 for {cell.cell_id}")
    for fname in TRACKED_SEVEN_FIELDS:
        if not bool(np.array_equal(loaded.fields[fname][0].view(np.uint32), post_map[fname].view(np.uint32))):
            raise ValueError(f"Trace frame 0 {fname} raw bits mismatch t0_state post_{fname} for {cell.cell_id}")

    # Enforce valid execution health for ALL cells (BOTH ALL and NONE: NONE permits divergence, NEVER corrupt execution!)
    if (
        not record.passed
        or mj_u != 0
        or wp_u != 0
        or not record.vram_pre.passed
        or not record.vram_post.passed
        or not record.physical_witness.passed
    ):
        raise ValueError(f"Cell {cell.cell_id} failed execution health gate: passed={record.passed}, fail={record.failure_reason}")

    return loaded
