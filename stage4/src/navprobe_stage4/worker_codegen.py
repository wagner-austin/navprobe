"""Pre-init CUDA output-path configuration, post-init verification, and artifact evidence for Stage 4."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Mapping, Sequence
from typing import Protocol

from navprobe_harness.cache_store import (
    FORBIDDEN_CUDA_JIT_ENV_VARS,
    refuse_forbidden_cuda_jit_env,
)
from navprobe_harness.cuda_artifact import (
    ConditionalHelperReport,
    CudaOutputFormat,
    observe_loaded_warp_cuda_modules,
    validate_loaded_module_artifact,
)
from navprobe_harness.runtime_probe import (
    LoadedLibraryHash,
    hash_loaded_cuda_libraries,
    verify_loaded_library_hashes,
)

from navprobe_stage4.codegen_schema import (
    CodegenArtifactComparison,
    CudaOutputPathArm,
    CudaOutputPathSpec,
    Stage4CodegenEvidence,
)
from navprobe_stage4.schema import Stage4CellRecord, Stage4CellSpec


def resolve_cell_codegen_arm(cell: Stage4CellSpec, codegen_spec: CudaOutputPathSpec) -> CudaOutputPathArm:
    """Resolve and verify the codegen arm bound to a Stage 4 cell."""
    arm_id = codegen_spec.cell_arms.get(cell.cell_id)
    if arm_id is None:
        raise ValueError(f"Cell {cell.cell_id!r} missing from cuda_output_path_experiment.cell_arms")
    arm = codegen_spec.arms[arm_id]
    if cell.variant != "ALL_W":
        raise ValueError(f"Cell {cell.cell_id!r} uses variant={cell.variant!r}; output-path experiment requires ALL_W")
    if cell.cache_role != "cohort_first_empty":
        raise ValueError(
            f"Cell {cell.cell_id!r} uses cache_role={cell.cache_role!r}; output-path experiment requires cohort_first_empty"
        )
    if cell.cuda_output != arm.cuda_output or cell.ptx_target_arch != arm.ptx_target_arch:
        raise ValueError(
            f"Cell {cell.cell_id!r} output/target ({cell.cuda_output!r}, {cell.ptx_target_arch}) "
            f"!= arm {arm_id!r} ({arm.cuda_output!r}, {arm.ptx_target_arch})"
        )
    return arm


class WarpCodegenConfigLike(Protocol):
    """Minimal Warp config surface mutated before wp.init() for CUDA output-path selection."""

    cuda_output: str | None
    ptx_target_arch: int | None


class WarpCudaDeviceLike(Protocol):
    """Minimal live Warp CUDA device surface queried immediately after wp.init()."""

    def get_cuda_output_format(self) -> str: ...
    def get_cuda_compile_arch(self) -> int: ...


def apply_codegen_config_before_init(
    wp_config: WarpCodegenConfigLike,
    arm: CudaOutputPathArm,
    env: Mapping[str, str],
) -> tuple[tuple[str, ...], tuple[LoadedLibraryHash, ...], bool]:
    """Refuse forbidden CUDA JIT env vars, enforce C++ WARP_DEBUG presence semantics, hash pre-init libs, and set Warp config BEFORE wp.init()."""
    forbidden_absent = refuse_forbidden_cuda_jit_env(env)
    if arm.warp_debug:
        if env.get("WARP_DEBUG") != "1":
            raise ValueError(
                f"Codegen arm {arm.arm_id!r} requires WARP_DEBUG='1' in worker environment, got {env.get('WARP_DEBUG')!r}"
            )
        warp_debug_enabled = True
    else:
        if "WARP_DEBUG" in env:
            raise ValueError(
                f"Codegen arm {arm.arm_id!r} sets warp_debug=False; WARP_DEBUG must be unset (Warp C++ checks getenv != nullptr)"
            )
        warp_debug_enabled = False

    libs_pre = hash_loaded_cuda_libraries()
    wp_config.cuda_output = arm.cuda_output
    wp_config.ptx_target_arch = arm.ptx_target_arch
    got_output = wp_config.cuda_output
    got_arch = wp_config.ptx_target_arch
    if got_output != arm.cuda_output or got_arch != arm.ptx_target_arch:
        raise RuntimeError(
            f"Failed to apply Warp pre-init config for {arm.arm_id!r}: "
            f"got ({got_output!r}, {got_arch!r}), expected ({arm.cuda_output!r}, {arm.ptx_target_arch!r})"
        )
    return forbidden_absent, libs_pre, warp_debug_enabled


def verify_live_codegen_device_selection(dev: WarpCudaDeviceLike, arm: CudaOutputPathArm) -> tuple[CudaOutputFormat, int]:
    """Fail closed immediately after wp.init() if Warp's live device selected a different output format or arch."""
    raw_fmt = dev.get_cuda_output_format()
    raw_arch = dev.get_cuda_compile_arch()
    if raw_fmt == "ptx":
        eff_fmt: CudaOutputFormat = "ptx"
    elif raw_fmt == "cubin":
        eff_fmt = "cubin"
    else:
        raise RuntimeError(f"Unexpected live Warp get_cuda_output_format(): {raw_fmt!r}")
    if isinstance(raw_arch, bool):
        raise TypeError(f"Unexpected bool from live Warp get_cuda_compile_arch(): {raw_arch!r}")
    if eff_fmt != arm.cuda_output:
        raise RuntimeError(
            f"Live Warp device selected cuda_output={eff_fmt!r} != requested {arm.cuda_output!r} for {arm.arm_id!r}"
        )
    if raw_arch != arm.ptx_target_arch:
        raise RuntimeError(
            f"Live Warp device selected compile_arch={raw_arch} != requested {arm.ptx_target_arch} for {arm.arm_id!r}"
        )
    return eff_fmt, raw_arch


def capture_and_write_codegen_evidence(
    *,
    cell: Stage4CellSpec,
    arm: CudaOutputPathArm,
    codegen_spec: CudaOutputPathSpec,
    user_modules: Mapping[str, object],
    cache_root: pathlib.Path,
    out_dir: pathlib.Path,
    effective_cuda_output: CudaOutputFormat,
    effective_compile_arch: int,
    warp_debug_enabled: bool,
    forbidden_env_absent: tuple[str, ...],
    loaded_libraries_pre: tuple[LoadedLibraryHash, ...],
) -> tuple[str, str]:
    """Observe loaded CUDA ModuleExecs + post-run library hashes and write <cell_id>_codegen_evidence.json."""
    loaded_modules = observe_loaded_warp_cuda_modules(
        user_modules,
        expected_output=arm.cuda_output,
        expected_arch=arm.ptx_target_arch,
        cache_root=cache_root,
        require_verified_compile_evidence=True,
    )
    for art in loaded_modules:
        if art.binary_rel is None:
            raise RuntimeError(
                f"Loaded CUDA module {art.module_name!r} binary {art.binary_path!r} resides outside isolated cache {cache_root}"
            )
        if art.source_rel is None:
            raise RuntimeError(
                f"Loaded CUDA module {art.module_name!r} generated source {art.source_path!r} resides outside isolated cache {cache_root}"
            )
    loaded_libraries_post = hash_loaded_cuda_libraries()
    verify_loaded_library_hashes(loaded_libraries_post, codegen_spec.expected_loaded_library_sha256)

    stdout_cand = f"logs/{cell.cell_id}.stdout.log"
    stderr_cand = f"logs/{cell.cell_id}.stderr.log"
    evidence = Stage4CodegenEvidence(
        cell_id=cell.cell_id,
        arm_id=arm.arm_id,
        requested_cuda_output=arm.cuda_output,
        requested_ptx_target_arch=arm.ptx_target_arch,
        warp_config_cuda_output_before_init=arm.cuda_output,
        warp_config_ptx_target_arch_before_init=arm.ptx_target_arch,
        effective_cuda_output=effective_cuda_output,
        effective_compile_arch=effective_compile_arch,
        warp_debug_enabled=warp_debug_enabled,
        forbidden_env_absent=forbidden_env_absent,
        loaded_libraries_pre=loaded_libraries_pre,
        loaded_libraries_post=loaded_libraries_post,
        loaded_modules=loaded_modules,
        conditional_helpers=ConditionalHelperReport(warp_debug_enabled=warp_debug_enabled),
        stdout_log_rel=stdout_cand if (out_dir / stdout_cand).is_file() else None,
        stderr_log_rel=stderr_cand if (out_dir / stderr_cand).is_file() else None,
    )
    ev_path = out_dir / f"{cell.cell_id}_codegen_evidence.json"
    ev_bytes = (evidence.model_dump_json(indent=2) + "\n").encode("utf-8")
    ev_path.write_bytes(ev_bytes)
    return ev_path.name, hashlib.sha256(ev_bytes).hexdigest()


def verify_cell_codegen_evidence(
    *,
    cell: Stage4CellSpec,
    record: Stage4CellRecord,
    cell_dir: pathlib.Path,
    codegen_spec: CudaOutputPathSpec,
    persisted_xdg_entries: Sequence[tuple[str, str]],
) -> Stage4CodegenEvidence:
    """Strictly verify a cell's codegen evidence against its arm, persisted XDG cache blobs, and library hashes."""
    arm = resolve_cell_codegen_arm(cell, codegen_spec)
    if record.codegen_evidence_rel is None or record.codegen_evidence_sha256 is None:
        raise ValueError(f"Cell {cell.cell_id!r} missing required codegen_evidence_rel/sha256")
    cell_root = cell_dir.resolve()
    ev_path = (cell_root / record.codegen_evidence_rel).resolve()
    if not ev_path.is_relative_to(cell_root):
        raise ValueError(f"Codegen evidence path escapes cell_dir: {record.codegen_evidence_rel!r}")
    if not ev_path.is_file():
        raise FileNotFoundError(f"Missing codegen evidence file for {cell.cell_id!r}: {ev_path}")
    actual_sha = hashlib.sha256(ev_path.read_bytes()).hexdigest()
    if actual_sha != record.codegen_evidence_sha256:
        raise ValueError(
            f"Codegen evidence SHA-256 mismatch for {cell.cell_id!r}: {actual_sha} != {record.codegen_evidence_sha256}"
        )

    ev = Stage4CodegenEvidence.model_validate_json(ev_path.read_text(encoding="utf-8"))
    if ev.cell_id != cell.cell_id or ev.arm_id != arm.arm_id:
        raise ValueError(
            f"Codegen evidence identity mismatch for {cell.cell_id!r}: ({ev.cell_id!r}, {ev.arm_id!r}) != ({cell.cell_id!r}, {arm.arm_id!r})"
        )
    if ev.requested_cuda_output != arm.cuda_output or ev.requested_ptx_target_arch != arm.ptx_target_arch:
        raise ValueError(f"Codegen evidence requested output/arch mismatch for {cell.cell_id!r}")
    if (
        ev.warp_config_cuda_output_before_init != arm.cuda_output
        or ev.warp_config_ptx_target_arch_before_init != arm.ptx_target_arch
    ):
        raise ValueError(f"Codegen evidence pre-init Warp config mismatch for {cell.cell_id!r}")
    if ev.effective_cuda_output != arm.cuda_output or ev.effective_compile_arch != arm.ptx_target_arch:
        raise ValueError(
            f"Codegen evidence effective output/arch ({ev.effective_cuda_output!r}, {ev.effective_compile_arch}) "
            f"!= arm ({arm.cuda_output!r}, {arm.ptx_target_arch}) for {cell.cell_id!r}"
        )
    if set(ev.forbidden_env_absent) != set(FORBIDDEN_CUDA_JIT_ENV_VARS):
        raise ValueError(
            f"Codegen evidence forbidden_env_absent incomplete for {cell.cell_id!r}: {ev.forbidden_env_absent}"
        )
    if ev.warp_debug_enabled != arm.warp_debug or ev.conditional_helpers.warp_debug_enabled != arm.warp_debug:
        raise ValueError(
            f"Cell {cell.cell_id!r} warp_debug_enabled ({ev.warp_debug_enabled}/{ev.conditional_helpers.warp_debug_enabled}) "
            f"!= arm.warp_debug ({arm.warp_debug})"
        )
    if arm.warp_debug:
        for label, log_rel in (("stdout", ev.stdout_log_rel), ("stderr", ev.stderr_log_rel)):
            if log_rel is None:
                raise FileNotFoundError(f"Cell {cell.cell_id!r} missing preserved WARP_DEBUG {label} log relpath")
            log_p = (cell_root / log_rel).resolve()
            if not log_p.is_relative_to(cell_root) or not log_p.is_file():
                raise FileNotFoundError(f"Cell {cell.cell_id!r} missing preserved WARP_DEBUG {label} log: {log_rel}")

    verify_loaded_library_hashes(ev.loaded_libraries_post, codegen_spec.expected_loaded_library_sha256)

    xdg_by_rel = dict(persisted_xdg_entries)
    blobs_dir = cell_dir / "cache_blobs"
    for art in ev.loaded_modules:
        if art.binary_rel is None or art.binary_rel not in xdg_by_rel:
            raise ValueError(
                f"Loaded module {art.module_name!r} binary_rel {art.binary_rel!r} absent from persisted XDG cache manifest for {cell.cell_id!r}"
            )
        manifest_sha = xdg_by_rel[art.binary_rel]
        if manifest_sha != art.binary_sha256:
            raise ValueError(
                f"Loaded module {art.module_name!r} SHA-256 {art.binary_sha256} != persisted XDG manifest {manifest_sha}"
            )
        blob_p = blobs_dir / art.binary_sha256[:2] / art.binary_sha256
        if not blob_p.is_file():
            raise FileNotFoundError(
                f"Missing content-addressed cache blob {art.binary_sha256} for loaded module {art.module_name!r}"
            )
        if art.source_rel is None or art.source_sha256 is None or art.source_rel not in xdg_by_rel:
            raise ValueError(
                f"Loaded module {art.module_name!r} generated source {art.source_rel!r} absent from persisted XDG cache manifest for {cell.cell_id!r}"
            )
        src_manifest_sha = xdg_by_rel[art.source_rel]
        if src_manifest_sha != art.source_sha256:
            raise ValueError(
                f"Loaded module {art.module_name!r} source SHA-256 {art.source_sha256} != persisted XDG manifest {src_manifest_sha}"
            )
        src_blob_p = blobs_dir / art.source_sha256[:2] / art.source_sha256
        if not src_blob_p.is_file():
            raise FileNotFoundError(
                f"Missing content-addressed source cache blob {art.source_sha256} for loaded module {art.module_name!r}"
            )
        validate_loaded_module_artifact(
            art,
            expected_output=arm.cuda_output,
            expected_arch=arm.ptx_target_arch,
            expected_bytes=blob_p.read_bytes(),
            require_verified_compile_evidence=True,
            expected_source_bytes=src_blob_p.read_bytes(),
        )
    return ev


def verify_codegen_compile_recipe_invariance(
    ev_a: Stage4CodegenEvidence,
    ev_b: Stage4CodegenEvidence,
    *,
    same_arm: bool,
) -> None:
    """Fail closed if corresponding loaded CUDA modules changed compile math/optimization options across repeats or arms."""
    map_a = {(m.module_name, m.block_dim): m for m in ev_a.loaded_modules}
    map_b = {(m.module_name, m.block_dim): m for m in ev_b.loaded_modules}
    if same_arm and set(map_a) != set(map_b):
        raise ValueError(
            f"Same-arm repeat loaded module set mismatch between {ev_a.cell_id!r} and {ev_b.cell_id!r}: "
            f"{sorted(map_a)} != {sorted(map_b)}"
        )
    shared = sorted(set(map_a) & set(map_b))
    if not shared:
        raise ValueError(f"No corresponding loaded CUDA modules shared between {ev_a.cell_id!r} and {ev_b.cell_id!r}")
    for key in shared:
        ma, mb = map_a[key], map_b[key]
        if ma.fallback_reason != "available" or mb.fallback_reason != "available":
            raise ValueError(
                f"Unverified compile fallback_reason on {key[0]}[bd={key[1]}]: {ma.fallback_reason!r} vs {mb.fallback_reason!r}"
            )
        if ma.recipe is None or mb.recipe is None:
            raise ValueError(f"Missing compile recipe on {key[0]}[bd={key[1]}] between {ev_a.cell_id!r} and {ev_b.cell_id!r}")
        if ma.recipe != mb.recipe:
            raise ValueError(
                f"Compile recipe changed for {key[0]}[bd={key[1]}] between {ev_a.cell_id!r} and {ev_b.cell_id!r}: "
                f"{ma.recipe} != {mb.recipe}"
            )


def compare_codegen_artifacts(
    edge_id: str,
    ev_a: Stage4CodegenEvidence,
    ev_b: Stage4CodegenEvidence,
) -> CodegenArtifactComparison:
    """Compare loaded module binary hashes across two cells separately from physics pass/fail verdicts."""
    map_a = {(m.module_name, m.block_dim): m.binary_sha256 for m in ev_a.loaded_modules}
    map_b = {(m.module_name, m.block_dim): m.binary_sha256 for m in ev_b.loaded_modules}
    shared = sorted(set(map_a) & set(map_b))
    differing: list[str] = []
    matching = 0
    for key in shared:
        if map_a[key] == map_b[key]:
            matching += 1
        else:
            differing.append(f"{key[0]}[bd={key[1]}]")
    return CodegenArtifactComparison(
        edge_id=edge_id,
        cell_a=ev_a.cell_id,
        cell_b=ev_b.cell_id,
        shared_module_count=len(shared),
        matching_binary_sha256_count=matching,
        differing_binary_sha256_count=len(differing),
        differing_modules=tuple(differing),
    )
