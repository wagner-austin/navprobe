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

import numpy as np
from navprobe_harness.cache_store import (
    EMPTY_CACHE_TREE_SHA256,
    verify_persisted_cache_manifest,
)
from navprobe_harness.mujoco_model import MjModelLike, model_option_fields
from navprobe_harness.runtime_probe import loaded_cuda_library_maps
from navprobe_harness.staging import (
    staged_packages,
    verify_staged_harness,
    verify_staged_packages_loaded,
)

from navprobe_stage4.codegen_schema import CudaOutputPathSpec
from navprobe_stage4.compare import Float32Array
from navprobe_stage4.contract import Stage4Contract
from navprobe_stage4.frozen_inputs import LoadedFrozenInputs
from navprobe_stage4.receipts import Stage4PreflightReceipt
from navprobe_stage4.rollout_io import StrictLoadedTrace, load_trace_npz_strict
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    PINNED_SCENE_CLOSURE_SHA256,
    TRACKED_SEVEN_FIELDS,
    ExpectedStackPins,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
)
from navprobe_stage4.witness import (
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
    expected_eleven_field_shapes,
)
from navprobe_stage4.worker_codegen import verify_cell_codegen_evidence

# What a Stage 4 run stages, hashes and loads from <harness_root>/src.
STAGE4_STAGED_PACKAGES = staged_packages("navprobe_stage4")


def sha256_file_bytes(p: pathlib.Path) -> str:
    if not p.is_file():
        raise FileNotFoundError(f"Expected file missing: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
        h.update(f"{rel}\t{file_hashes[rel]}\n".encode())
    return h.hexdigest(), len(dists), dists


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
    contract_sha = sha256_file_bytes(contract_path)
    if contract_sha != expected_contract_sha256:
        raise RuntimeError(f"Contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}")

    source_manifest_sha = verify_staged_harness(
        harness_root=harness_root,
        manifest_path=harness_manifest_path,
        expected_manifest_sha256=expected_harness_manifest_sha256,
        packages=STAGE4_STAGED_PACKAGES,
    )
    mod_p = verify_staged_packages_loaded(harness_root, STAGE4_STAGED_PACKAGES)["navprobe_stage4"]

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
        verified_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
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


def extract_expected_stack_pins(contract: Stage4Contract, stack_id: str) -> ExpectedStackPins:
    """The pins a cell of `stack_id` must find installed: its stack's own, and the 19 common wheels every stack shares."""
    stack = next((s for s in contract.stacks if s.stack_id == stack_id), None)
    if stack is None:
        raise ValueError(f"Unknown stack_id {stack_id!r} in contract")
    expected_dists = {w.package: w.version for w in contract.common_transitive_wheels_19}
    expected_dists["warp-lang"] = stack.warp_version
    expected_dists["mujoco-warp"] = stack.mujoco_warp_version
    return ExpectedStackPins(
        stack_id=stack.stack_id,
        host=stack.host,
        gpu_uuid=stack.gpu_uuid,
        gpu_arch=stack.gpu_arch,
        driver_version=stack.driver_version,
        python_version=stack.python_version,
        warp_version=stack.warp_version,
        warp_so_sha256=stack.warp_pins.warp_so_sha256,
        warp_clang_so_sha256=stack.warp_pins.warp_clang_so_sha256,
        static_wp_cuda_toolkit_version=stack.warp_pins.static_wp_cuda_toolkit_version,
        mujoco_warp_version=stack.mujoco_warp_version,
        mujoco_version=expected_dists["mujoco"],
        numpy_version=expected_dists["numpy"],
        overlay_so_staged_rel=stack.overlay_so_staged_rel,
        overlay_so_sha256=stack.overlay_so_sha256,
        expected_installed_tree_sha256=stack.venv_installed_tree_sha256,
        expected_distributions=expected_dists,
    )


def extract_effective_model_options(
    mjm: MjModelLike, det_mode_str: str, nconmax: int, njmax: int
) -> tuple[dict[str, str | int | float | bool], str]:
    """Snapshot effective MuJoCo model/solver options and compute their canonical SHA-256."""
    info: dict[str, str | int | float | bool] = {
        **model_option_fields(mjm),
        "nsensordata": int(mjm.nsensordata),
        "nconmax": int(nconmax),
        "njmax": int(njmax),
        "deterministic_mode": det_mode_str,
    }
    digest = hashlib.sha256(json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return info, digest


def build_runtime_provenance_record(
    *,
    live_uuid: str,
    gpu_name: str,
    gpu_arch: str,
    live_drv: str,
    tk_int: int,
    nvrtc_ver: str,
    warp_config_mode: str,
    warp_config_enable_backward: bool,
    warp_config_verify_cuda: bool,
    overlay_sha_actual: str | None,
    overlay_abi: int | None,
    eff_opts_sha: str,
    eff_opts: dict[str, str | int | float | bool],
) -> RuntimeProvenanceRecord:
    """Assemble the live process RuntimeProvenanceRecord from verified runtime queries."""
    return RuntimeProvenanceRecord(
        python_executable=sys.executable,
        python_version=sys.version.splitlines()[0],
        hostname=platform.node(),
        gpu_uuid=live_uuid,
        gpu_name=gpu_name,
        gpu_arch=gpu_arch,
        driver_version=live_drv,
        warp_version=importlib.metadata.version("warp-lang"),
        warp_cuda_toolkit_version=tk_int,
        warp_nvrtc_version=nvrtc_ver,
        warp_config_mode=warp_config_mode,
        warp_config_enable_backward=warp_config_enable_backward,
        warp_config_verify_cuda=warp_config_verify_cuda,
        mujoco_version=importlib.metadata.version("mujoco"),
        mujoco_warp_version=importlib.metadata.version("mujoco-warp"),
        numpy_version=importlib.metadata.version("numpy"),
        loaded_cuda_nvrtc_maps=loaded_cuda_library_maps(),
        overlay_so_sha256=overlay_sha_actual,
        overlay_abi_version=overlay_abi,
        effective_model_options_sha256=eff_opts_sha,
        effective_model_options=eff_opts,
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
    codegen_spec: CudaOutputPathSpec | None = None,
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
    xdg_post_entries: list[tuple[str, str]] = []
    for m_rel, exp_n, exp_sha in (
        (record.xdg_cache_pre_manifest_rel, record.xdg_cache_init_entries, record.xdg_cache_pre_sha256),
        (record.cuda_cache_pre_manifest_rel, record.cuda_cache_init_entries, record.cuda_cache_pre_sha256),
        (record.xdg_cache_post_manifest_rel, record.xdg_cache_post_entries, record.xdg_cache_post_sha256),
        (record.cuda_cache_post_manifest_rel, record.cuda_cache_post_entries, record.cuda_cache_post_sha256),
    ):
        entries = verify_persisted_cache_manifest(
            out_dir=cell_dir, manifest_rel=m_rel, expected_entries=exp_n, expected_sha256=exp_sha
        )
        if m_rel == record.xdg_cache_post_manifest_rel:
            xdg_post_entries = entries

    if codegen_spec is not None:
        verify_cell_codegen_evidence(
            cell=cell,
            record=record,
            cell_dir=cell_dir,
            codegen_spec=codegen_spec,
            persisted_xdg_entries=xdg_post_entries,
        )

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

    # Recompute finiteness directly over all 7 raw trace arrays, controls, and CPU geometry arrays!
    raw_all_finite = all(bool(np.all(np.isfinite(loaded.fields[f]))) for f in TRACKED_SEVEN_FIELDS)
    if not raw_all_finite or not record.all_finite:
        raise ValueError(f"Non-finite values detected in raw trace for {cell.cell_id}")
    if not bool(np.all(np.isfinite(loaded.applied_ctrl_seq))):
        raise ValueError(f"Non-finite values detected in applied_ctrl_seq for {cell.cell_id}")
    for geom_name, geom_arr in (
        ("body_com_z_kin", loaded.body_com_z_kin),
        ("min_moving_coll_geom_z_tw", loaded.min_moving_coll_geom_z_tw),
        ("mug_bottom_z_kin", loaded.mug_bottom_z_kin),
    ):
        if geom_arr is not None and not bool(np.all(np.isfinite(geom_arr))):
            raise ValueError(f"Non-finite values detected in {geom_name} for {cell.cell_id}")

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
