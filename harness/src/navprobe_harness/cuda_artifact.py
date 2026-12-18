"""Typed observation and header validation for loaded Warp CUDA PTX and CUBIN artifacts.

Reads loaded Warp ModuleExec metadata (binary_path, compile_arch, cuda_compile_artifact) without
modifying Warp runtime behavior, validates PTX (.version/.target) or CUBIN (ELF64 EM_CUDA e_flags)
headers against the requested output format and target architecture, and hashes each artifact.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import struct
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CudaOutputFormat = Literal["ptx", "cubin"]

ELF_MAGIC: bytes = b"\x7fELF"
ELFCLASS64: int = 2
ELFDATA2LSB: int = 1
EM_CUDA: int = 190

_PTX_VERSION_RE = re.compile(r"^\s*\.version\s+([0-9]+\.[0-9]+)\b")
_PTX_TARGET_RE = re.compile(r"^\s*\.target\s+([A-Za-z0-9_]+)\b")
_PTX_ADDR_SIZE_RE = re.compile(r"^\s*\.address_size\s+([0-9]+)\b")


class _StrictArtifactModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class CudaCompileRecipe(_StrictArtifactModel):
    """Frozen Warp CUDA compile recipe snapshotted onto ModuleExec.cuda_compile_artifact."""

    debug: bool
    optimization_level: int = Field(ge=0)
    verify_fp: bool
    fast_math: bool
    fuse_fp: bool
    lineinfo: bool


class PtxArtifactMetadata(_StrictArtifactModel):
    """Header directives parsed from a loaded PTX artifact."""

    ptx_version: str = Field(min_length=1)
    ptx_target: str = Field(min_length=1)
    address_size: int | None = None


class CubinElfMetadata(_StrictArtifactModel):
    """ELF64 CUDA header identity and target architecture parsed from a loaded CUBIN artifact."""

    elf_class: int
    elf_data: int
    osabi: int
    abi_version: int
    e_type: int
    e_machine: int
    e_flags: int
    sm_arch: int = Field(gt=0)
    virtual_sm_arch: int = Field(ge=0)


class LoadedModuleArtifact(_StrictArtifactModel):
    """One loaded CUDA Warp ModuleExec bound to its verified binary artifact on disk."""

    module_name: str = Field(min_length=1)
    module_hash_hex: str = Field(min_length=1)
    block_dim: int = Field(gt=0)
    binary_path: str = Field(min_length=1)
    binary_rel: str | None = None
    binary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    binary_bytes: int = Field(gt=0)
    output_format: CudaOutputFormat
    compile_arch: int = Field(gt=0)
    arch_suffix: str = ""
    source_path: str | None = None
    source_filename: str | None = None
    source_rel: str | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    source_bytes: int | None = Field(default=None, gt=0)
    fallback_reason: str = ""
    recipe: CudaCompileRecipe | None = None
    ptx_meta: PtxArtifactMetadata | None = None
    cubin_meta: CubinElfMetadata | None = None


class ConditionalHelperReport(_StrictArtifactModel):
    """Explicit disclosure for Warp's in-memory conditional helper module (no on-disk binary hash claimed)."""

    reported_separately: Literal[True] = True
    runtime_path_note: str = (
        "Warp conditional helper kernels compile in-memory via pinned native warp.so according to "
        "active output path and WARP_DEBUG; no unseen helper binary hash is claimed."
    )
    warp_debug_enabled: bool
    binary_hash_claimed: Literal[False] = False


def parse_ptx_header(raw: bytes) -> PtxArtifactMetadata:
    """Parse .version, .target, and optional .address_size from UTF-8 PTX bytes; refuse ELF or malformed headers."""
    if raw.startswith(ELF_MAGIC):
        raise ValueError("Expected PTX text artifact but received ELF binary payload")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"PTX artifact is not valid UTF-8: {exc}") from exc

    version: str | None = None
    target: str | None = None
    address_size: int | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if version is None:
            m_ver = _PTX_VERSION_RE.match(line)
            if m_ver is not None:
                version = m_ver.group(1)
                continue
        if target is None:
            m_tgt = _PTX_TARGET_RE.match(line)
            if m_tgt is not None:
                target = m_tgt.group(1)
                continue
        if address_size is None:
            m_addr = _PTX_ADDR_SIZE_RE.match(line)
            if m_addr is not None:
                address_size = int(m_addr.group(1))
                continue
        if version is not None and target is not None and address_size is not None:
            break
    if version is None or target is None:
        raise ValueError(f"PTX artifact missing required header directives: version={version!r}, target={target!r}")
    return PtxArtifactMetadata(ptx_version=version, ptx_target=target, address_size=address_size)


def parse_cubin_elf_header(raw: bytes) -> CubinElfMetadata:
    """Validate an ELF64 little-endian EM_CUDA CUBIN header and extract its target SM architecture."""
    if len(raw) < 64:
        raise ValueError(f"CUBIN artifact too short for ELF64 header: {len(raw)} bytes")
    if raw[:4] != ELF_MAGIC:
        raise ValueError(f"CUBIN artifact lacks ELF magic: got {raw[:4]!r}")
    ei_class, ei_data, _ei_ver, ei_osabi, ei_abiver = struct.unpack("<BBBBB", raw[4:9])
    if ei_class != ELFCLASS64 or ei_data != ELFDATA2LSB:
        raise ValueError(f"Expected 64-bit little-endian ELF CUBIN, got class={ei_class}, data={ei_data}")
    e_type, e_machine, _e_version = struct.unpack("<HHI", raw[16:24])
    if e_machine != EM_CUDA:
        raise ValueError(f"Expected EM_CUDA ({EM_CUDA}) ELF CUBIN, got e_machine={e_machine}")
    (e_flags,) = struct.unpack("<I", raw[48:52])
    sm_arch = e_flags & 0xFF
    virtual_sm_arch = (e_flags >> 16) & 0xFF
    if sm_arch <= 0:
        raise ValueError(f"CUBIN ELF header has zero SM architecture in e_flags=0x{e_flags:08x}")
    return CubinElfMetadata(
        elf_class=ei_class,
        elf_data=ei_data,
        osabi=ei_osabi,
        abi_version=ei_abiver,
        e_type=e_type,
        e_machine=e_machine,
        e_flags=e_flags,
        sm_arch=sm_arch,
        virtual_sm_arch=virtual_sm_arch,
    )


def validate_loaded_module_artifact(
    artifact: LoadedModuleArtifact,
    *,
    expected_output: CudaOutputFormat,
    expected_arch: int,
    expected_bytes: bytes | None = None,
    require_verified_compile_evidence: bool = False,
    expected_source_bytes: bytes | None = None,
) -> None:
    """Validate one loaded CUDA module artifact's suffix, compile arch, PTX/CUBIN header target, source/recipe, and bytes."""
    if artifact.output_format != expected_output:
        raise ValueError(
            f"Module {artifact.module_name}: output_format {artifact.output_format!r} != expected {expected_output!r}"
        )
    if not artifact.binary_path.endswith(f".{expected_output}"):
        raise ValueError(
            f"Module {artifact.module_name}: binary_path {artifact.binary_path!r} lacks expected .{expected_output} suffix"
        )
    if artifact.compile_arch != expected_arch:
        raise ValueError(
            f"Module {artifact.module_name}: compile_arch {artifact.compile_arch} != expected {expected_arch}"
        )
    if require_verified_compile_evidence:
        if artifact.fallback_reason != "available":
            raise ValueError(
                f"Module {artifact.module_name}: unverified compile fallback_reason {artifact.fallback_reason!r} != 'available'"
            )
        if artifact.recipe is None:
            raise ValueError(f"Module {artifact.module_name}: missing required CUDA compile recipe")
        if (
            not artifact.source_path
            or not artifact.source_filename
            or not artifact.source_rel
            or artifact.source_sha256 is None
            or artifact.source_bytes is None
        ):
            raise ValueError(f"Module {artifact.module_name}: missing required verified generated .cu source metadata")
    if expected_output == "ptx":
        if artifact.ptx_meta is None or artifact.cubin_meta is not None:
            raise ValueError(f"Module {artifact.module_name}: PTX artifact must carry ptx_meta only")
        exp_target = f"sm_{expected_arch}{artifact.arch_suffix}"
        if artifact.ptx_meta.ptx_target != exp_target:
            raise ValueError(
                f"Module {artifact.module_name}: PTX .target {artifact.ptx_meta.ptx_target!r} != expected {exp_target!r}"
            )
    else:
        if artifact.cubin_meta is None or artifact.ptx_meta is not None:
            raise ValueError(f"Module {artifact.module_name}: CUBIN artifact must carry cubin_meta only")
        if artifact.cubin_meta.e_machine != EM_CUDA:
            raise ValueError(f"Module {artifact.module_name}: CUBIN e_machine {artifact.cubin_meta.e_machine} != {EM_CUDA}")
        if artifact.cubin_meta.sm_arch != expected_arch:
            raise ValueError(
                f"Module {artifact.module_name}: CUBIN ELF sm_arch {artifact.cubin_meta.sm_arch} != expected {expected_arch}"
            )

    if expected_bytes is not None:
        if len(expected_bytes) != artifact.binary_bytes:
            raise ValueError(
                f"Module {artifact.module_name}: binary byte length {len(expected_bytes)} != recorded {artifact.binary_bytes}"
            )
        actual_sha = hashlib.sha256(expected_bytes).hexdigest()
        if actual_sha != artifact.binary_sha256:
            raise ValueError(
                f"Module {artifact.module_name}: binary SHA-256 mismatch {actual_sha} != {artifact.binary_sha256}"
            )
        if expected_output == "ptx":
            if parse_ptx_header(expected_bytes) != artifact.ptx_meta:
                raise ValueError(f"Module {artifact.module_name}: PTX header metadata mismatch vs bytes")
        elif parse_cubin_elf_header(expected_bytes) != artifact.cubin_meta:
            raise ValueError(f"Module {artifact.module_name}: CUBIN ELF metadata mismatch vs bytes")

    if expected_source_bytes is not None:
        if artifact.source_bytes is None or artifact.source_sha256 is None:
            raise ValueError(f"Module {artifact.module_name}: source bytes provided without recorded source digest/size")
        if len(expected_source_bytes) != artifact.source_bytes:
            raise ValueError(
                f"Module {artifact.module_name}: source byte length {len(expected_source_bytes)} != recorded {artifact.source_bytes}"
            )
        actual_src_sha = hashlib.sha256(expected_source_bytes).hexdigest()
        if actual_src_sha != artifact.source_sha256:
            raise ValueError(
                f"Module {artifact.module_name}: source SHA-256 mismatch {actual_src_sha} != {artifact.source_sha256}"
            )


def _extract_recipe(
    raw_artifact: object,
    *,
    mod_name: str,
    require_verified: bool,
) -> tuple[str | None, str | None, str, str, CudaCompileRecipe | None]:
    if not isinstance(raw_artifact, Mapping):
        if require_verified:
            raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} missing required cuda_compile_artifact metadata")
        return None, None, "", "", None
    source_path = raw_artifact.get("source_path")
    source_filename = raw_artifact.get("source_filename")
    arch_suffix = raw_artifact.get("arch_suffix")
    fallback_reason = raw_artifact.get("fallback_reason")
    raw_recipe = raw_artifact.get("recipe")
    recipe: CudaCompileRecipe | None = None
    if isinstance(raw_recipe, Mapping):
        recipe = CudaCompileRecipe.model_validate(dict(raw_recipe))
    elif require_verified:
        raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} missing required compile recipe")
    src_path_str = source_path if isinstance(source_path, str) and source_path else None
    src_name_str = source_filename if isinstance(source_filename, str) and source_filename else None
    fb_str = fallback_reason if isinstance(fallback_reason, str) else ""
    if require_verified:
        if fb_str != "available":
            raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} has unverified fallback_reason={fb_str!r}")
        if src_path_str is None or src_name_str is None:
            raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} missing required source_path/source_filename")
    return (
        src_path_str,
        src_name_str,
        arch_suffix if isinstance(arch_suffix, str) else "",
        fb_str,
        recipe,
    )


def observe_loaded_warp_cuda_modules(
    user_modules: Mapping[str, object],
    *,
    expected_output: CudaOutputFormat,
    expected_arch: int,
    cache_root: pathlib.Path | None = None,
    require_verified_compile_evidence: bool = False,
) -> tuple[LoadedModuleArtifact, ...]:
    """Inspect loaded CUDA ModuleExecs in Warp's user_modules registry and validate every binary on disk."""
    cache_res = cache_root.resolve() if cache_root is not None else None
    artifacts: list[LoadedModuleArtifact] = []

    for mod_key, mod_obj in sorted(user_modules.items()):
        mod_name_attr = getattr(mod_obj, "name", mod_key)
        mod_name = mod_name_attr if isinstance(mod_name_attr, str) and mod_name_attr else mod_key
        execs = getattr(mod_obj, "execs", None)
        if not isinstance(execs, Mapping):
            continue
        for exec_obj in execs.values():
            dev = getattr(exec_obj, "device", None)
            if not bool(getattr(dev, "is_cuda", False)):
                continue
            binary_path = getattr(exec_obj, "binary_path", None)
            if not isinstance(binary_path, str) or not binary_path:
                raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} has missing binary_path")
            bin_p = pathlib.Path(binary_path)
            if not bin_p.is_file():
                raise FileNotFoundError(f"Loaded CUDA ModuleExec binary missing on disk for {mod_name!r}: {bin_p}")
            compile_arch = getattr(exec_obj, "compile_arch", None)
            if not isinstance(compile_arch, int) or isinstance(compile_arch, bool):
                raise TypeError(f"Loaded CUDA ModuleExec for {mod_name!r} has invalid compile_arch: {compile_arch!r}")
            block_dim = getattr(exec_obj, "block_dim", None)
            if not isinstance(block_dim, int) or isinstance(block_dim, bool) or block_dim <= 0:
                raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} has invalid block_dim: {block_dim!r}")

            raw_hash = getattr(exec_obj, "module_hash", None)
            if isinstance(raw_hash, bytes):
                mod_hash_hex = raw_hash.hex()
            elif isinstance(raw_hash, str) and raw_hash:
                mod_hash_hex = raw_hash
            else:
                raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} has invalid module_hash: {raw_hash!r}")

            suffix = bin_p.suffix.lower()
            if suffix == ".ptx":
                out_fmt: CudaOutputFormat = "ptx"
            elif suffix == ".cubin":
                out_fmt = "cubin"
            else:
                raise ValueError(f"Loaded CUDA ModuleExec for {mod_name!r} has unsupported binary suffix: {bin_p.name!r}")

            raw_bytes = bin_p.read_bytes()
            ptx_meta = parse_ptx_header(raw_bytes) if out_fmt == "ptx" else None
            cubin_meta = parse_cubin_elf_header(raw_bytes) if out_fmt == "cubin" else None
            src_path, src_filename, arch_suffix, fallback_reason, recipe = _extract_recipe(
                getattr(exec_obj, "cuda_compile_artifact", None),
                mod_name=mod_name,
                require_verified=require_verified_compile_evidence,
            )
            bin_rel: str | None = None
            if cache_res is not None:
                resolved = bin_p.resolve()
                if resolved.is_relative_to(cache_res):
                    bin_rel = resolved.relative_to(cache_res).as_posix()

            src_rel: str | None = None
            src_sha: str | None = None
            src_bytes_len: int | None = None
            src_raw: bytes | None = None
            if src_path is not None:
                src_p = pathlib.Path(src_path)
                if src_p.is_file():
                    src_raw = src_p.read_bytes()
                    src_sha = hashlib.sha256(src_raw).hexdigest()
                    src_bytes_len = len(src_raw)
                    if cache_res is not None:
                        src_resolved = src_p.resolve()
                        if src_resolved.is_relative_to(cache_res):
                            src_rel = src_resolved.relative_to(cache_res).as_posix()
                elif require_verified_compile_evidence:
                    raise FileNotFoundError(
                        f"Loaded CUDA ModuleExec generated source missing on disk for {mod_name!r}: {src_p}"
                    )

            art = LoadedModuleArtifact(
                module_name=mod_name,
                module_hash_hex=mod_hash_hex,
                block_dim=block_dim,
                binary_path=str(bin_p),
                binary_rel=bin_rel,
                binary_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                binary_bytes=len(raw_bytes),
                output_format=out_fmt,
                compile_arch=compile_arch,
                arch_suffix=arch_suffix,
                source_path=src_path,
                source_filename=src_filename,
                source_rel=src_rel,
                source_sha256=src_sha,
                source_bytes=src_bytes_len,
                fallback_reason=fallback_reason,
                recipe=recipe,
                ptx_meta=ptx_meta,
                cubin_meta=cubin_meta,
            )
            validate_loaded_module_artifact(
                art,
                expected_output=expected_output,
                expected_arch=expected_arch,
                expected_bytes=raw_bytes,
                require_verified_compile_evidence=require_verified_compile_evidence,
                expected_source_bytes=src_raw,
            )
            artifacts.append(art)

    if not artifacts:
        raise ValueError("No loaded CUDA ModuleExec artifacts observed in Warp user_modules")
    artifacts.sort(key=lambda a: (a.module_name, a.block_dim, a.binary_path))
    return tuple(artifacts)
