"""Compile one explicit architecture-targeted native deterministic overlay (.so) with complete header-closure archival and cuobjdump verification."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import pathlib
import re
import shlex
import subprocess
import sys
import tarfile

from navprobe_stage3b.phase0_constants import (
    ARCH_TO_INT,
    COHORT_EXPECTED_CUDART_MAJOR_MINOR,
    PINNED_OVERLAY_UPSTREAM_HEADERS_SHA256,
    ArchSm,
    CohortId,
)
from navprobe_stage3b.phase0_schema import OverlayBuildReceipt


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_make_deps(dep_text: str) -> list[pathlib.Path]:
    """Strictly parse nvcc -M Makefile dependency output; raise FileNotFoundError on any missing dependency."""
    joined = dep_text.replace("\\\n", " ").strip()
    if ":" not in joined:
        raise ValueError("Malformed nvcc -M dependency output: missing ':' target separator")
    rhs = joined.split(":", 1)[1].strip()
    if not rhs:
        raise ValueError("Empty nvcc -M dependency output")
    tokens = shlex.split(rhs)
    paths: set[pathlib.Path] = set()
    missing: list[str] = []
    for tok in tokens:
        p = pathlib.Path(tok).resolve()
        if not p.is_file():
            missing.append(tok)
        else:
            paths.add(p)
    if missing:
        raise FileNotFoundError(
            f"nvcc -M declared {len(missing)} missing/non-file dependency path(s): {missing[:5]}"
        )
    return sorted(paths)


def parse_cuobjdump_elf_sections(output: str) -> list[str]:
    """Extract ELF cubin filenames reported by `cuobjdump --list-elf`."""
    sections: list[str] = []
    for line in output.splitlines():
        m = re.search(r"ELF file\s+\d+\s*:\s*(\S+)", line)
        if m is not None:
            sections.append(m.group(1))
    return sections


def resolve_cuda_tool(tool_name: str, explicit_path: pathlib.Path | None) -> pathlib.Path:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Explicit {tool_name} path does not exist: {explicit_path}")
        return explicit_path
    for cand in (pathlib.Path(f"/usr/local/cuda/bin/{tool_name}"), pathlib.Path(f"/run/current-system/sw/bin/{tool_name}")):
        if cand.is_file():
            return cand
    found = subprocess.run(["which", tool_name], capture_output=True, text=True, check=True).stdout.strip()
    return pathlib.Path(found)


def verify_pinned_inputs(headers_root: pathlib.Path, overlay_src_dir: pathlib.Path) -> dict[str, str]:
    file_map: dict[str, pathlib.Path] = {
        "upstream_deterministic_cu": headers_root / "warp_native" / "deterministic.cu",
        "upstream_deterministic_h": headers_root / "warp_native" / "deterministic.h",
        "upstream_warp_h": headers_root / "warp_native" / "warp.h",
        "upstream_cuda_util_h": headers_root / "warp_native" / "cuda_util.h",
        "cccl_cub_version_cuh": headers_root / "cccl" / "cub" / "cub" / "version.cuh",
        "det_overlay_kernels_cuh": overlay_src_dir / "det_overlay_kernels.cuh",
    }
    actual: dict[str, str] = {}
    for key, path in file_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required pinned header/source missing: {key} -> {path}")
        digest = sha256_file(path)
        expected = PINNED_OVERLAY_UPSTREAM_HEADERS_SHA256[key]
        if digest != expected:
            raise RuntimeError(f"Pinned input SHA-256 mismatch for {key}: expected {expected}, got {digest}")
        actual[key] = digest
    src_cu = overlay_src_dir / "det_overlay.cu"
    if not src_cu.is_file():
        raise FileNotFoundError(f"Missing overlay source: {src_cu}")
    actual["det_overlay_cu"] = sha256_file(src_cu)
    return actual


def build_nvcc_commands(
    *,
    nvcc: pathlib.Path,
    target_arch: ArchSm,
    headers_root: pathlib.Path,
    src_cu: pathlib.Path,
    out_so: pathlib.Path,
    extra_include_dirs: list[pathlib.Path],
    extra_lib_dirs: list[pathlib.Path],
) -> tuple[list[str], list[str]]:
    arch_int = ARCH_TO_INT[target_arch]
    inc_flags = [
        f"-I{headers_root / 'cccl' / 'libcudacxx' / 'include'}",
        f"-I{headers_root / 'cccl' / 'cub'}",
        f"-I{headers_root / 'cccl' / 'thrust'}",
        f"-I{headers_root / 'warp_native'}",
        *[f"-I{d}" for d in extra_include_dirs],
    ]
    lib_flags = [f"-L{d}" for d in extra_lib_dirs]
    common_defs = ["-DWP_ENABLE_CUDA=1", f"-DWP_OVERLAY_COMPILED_ARCH={arch_int}"]
    dep_cmd = [
        str(nvcc),
        "-M",
        "-std=c++17",
        f"-arch={target_arch}",
        *common_defs,
        *inc_flags,
        str(src_cu),
    ]
    compile_cmd = [
        str(nvcc),
        "-O3",
        "-std=c++17",
        f"-arch={target_arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        *common_defs,
        *inc_flags,
        str(src_cu),
        *lib_flags,
        "-lcudart_static",
        "-ldl",
        "-lpthread",
        "-lrt",
        "-o",
        str(out_so),
    ]
    return dep_cmd, compile_cmd


def inspect_built_overlay_symbols(so_path: pathlib.Path) -> tuple[int, int, int]:
    """Load the compiled .so on CPU (no GPU call) and read its exported ABI, arch, and CUDART symbols."""
    lib = ctypes.CDLL(str(so_path))
    abi_fn = lib.wp_overlay_abi_version
    abi_fn.restype = ctypes.c_int
    arch_fn = lib.wp_overlay_compiled_arch
    arch_fn.restype = ctypes.c_int
    cudart_fn = lib.wp_overlay_cudart_version
    cudart_fn.restype = ctypes.c_int
    return int(abi_fn()), int(arch_fn()), int(cudart_fn())


def archive_header_closure_tar_gz(paths: list[pathlib.Path], out_tar_gz: pathlib.Path) -> str:
    """Create a deterministic gzipped tar archive containing every included header file byte."""
    if out_tar_gz.exists():
        raise FileExistsError(f"Refusing to overwrite existing header closure archive: {out_tar_gz}")
    with out_tar_gz.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for p in sorted(paths):
                    arcname = str(p).lstrip("/")
                    ti = tf.gettarinfo(str(p), arcname=arcname)
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = "root"
                    ti.gname = "root"
                    ti.mtime = 0
                    with p.open("rb") as src_fh:
                        tf.addfile(ti, src_fh)
    return sha256_file(out_tar_gz)


def build_arch_overlay(
    *,
    cohort: CohortId,
    target_arch: ArchSm,
    headers_root: pathlib.Path,
    overlay_src_dir: pathlib.Path,
    out_dir: pathlib.Path,
    explicit_nvcc: pathlib.Path | None = None,
    explicit_cuobjdump: pathlib.Path | None = None,
) -> OverlayBuildReceipt:
    inputs_sha = verify_pinned_inputs(headers_root, overlay_src_dir)
    nvcc = resolve_cuda_tool("nvcc", explicit_nvcc)
    cuobjdump = resolve_cuda_tool("cuobjdump", explicit_cuobjdump)
    nvcc_ver = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]

    out_dir.mkdir(parents=True, exist_ok=True)
    so_name = f"libwarp_det_overlay_{cohort}_{target_arch}.so"
    out_so = out_dir / so_name
    dep_raw_name = f"overlay_dep_raw_{cohort}_{target_arch}.txt"
    dep_raw_path = out_dir / dep_raw_name
    closure_tar_name = f"overlay_header_closure_{cohort}_{target_arch}.tar.gz"
    closure_tar_path = out_dir / closure_tar_name
    receipt_path = out_dir / f"overlay_build_manifest_{cohort}_{target_arch}.json"
    headers_path = out_dir / f"overlay_included_headers_{cohort}_{target_arch}.json"

    for p in (out_so, dep_raw_path, closure_tar_path, receipt_path, headers_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing build output: {p}")

    src_cu = overlay_src_dir / "det_overlay.cu"
    dep_cmd, compile_cmd = build_nvcc_commands(
        nvcc=nvcc,
        target_arch=target_arch,
        headers_root=headers_root,
        src_cu=src_cu,
        out_so=out_so,
        extra_include_dirs=[],
        extra_lib_dirs=[],
    )
    dep_res = subprocess.run(dep_cmd, capture_output=True, text=True, check=False)
    if dep_res.returncode != 0:
        raise RuntimeError(f"nvcc -M failed (rc={dep_res.returncode}):\n{dep_res.stderr}")
    dep_raw_path.write_text(dep_res.stdout, encoding="utf-8")
    dep_raw_sha = sha256_file(dep_raw_path)

    closure_paths = parse_make_deps(dep_res.stdout)
    closure_hashes = {str(p): sha256_file(p) for p in closure_paths}
    closure_digest = hashlib.sha256(
        "\n".join(f"{h}  {p}" for p, h in sorted(closure_hashes.items())).encode("utf-8")
    ).hexdigest()
    closure_tar_sha = archive_header_closure_tar_gz(closure_paths, closure_tar_path)

    comp_res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if comp_res.returncode != 0:
        raise RuntimeError(f"nvcc compile failed (rc={comp_res.returncode}):\n{comp_res.stderr}")

    dump_res = subprocess.run([str(cuobjdump), "--list-elf", str(out_so)], capture_output=True, text=True, check=True)
    elf_sections = parse_cuobjdump_elf_sections(dump_res.stdout)

    abi_ver, arch_sym, cudart_sym = inspect_built_overlay_symbols(out_so)
    if abi_ver != 2:
        raise RuntimeError(f"Unexpected overlay ABI version: expected 2, got {abi_ver}")
    exp_maj, exp_min = COHORT_EXPECTED_CUDART_MAJOR_MINOR[cohort]
    got_maj = cudart_sym // 1000
    got_min = (cudart_sym % 1000) // 10
    if (got_maj, got_min) != (exp_maj, exp_min):
        raise RuntimeError(f"CUDART mismatch: cohort {cohort} expects {exp_maj}.{exp_min}, built {got_maj}.{got_min}")

    receipt = OverlayBuildReceipt(
        cohort=cohort,
        target_arch=target_arch,
        target_arch_int=ARCH_TO_INT[target_arch],
        abi_version=2,
        compiled_arch_symbol=arch_sym,
        cudart_version_symbol=cudart_sym,
        warp_commit="40c0224dcff24eddfdccfc0dd74eaa04ef69c8e9",
        cccl_commit="5fb1013e3c6f72877a2ebd30f54fe5158d64eec4",
        nvcc_path=str(nvcc),
        nvcc_version=nvcc_ver,
        gxx_version=gxx_ver,
        command=compile_cmd,
        dep_command=dep_cmd,
        inputs_sha256=inputs_sha,
        dep_raw_file=dep_raw_name,
        dep_raw_sha256=dep_raw_sha,
        included_header_count=len(closure_hashes),
        included_closure_digest_sha256=closure_digest,
        header_closure_tar_file=closure_tar_name,
        header_closure_tar_sha256=closure_tar_sha,
        cuobjdump_elf_sections=elf_sections,
        output_so_name=so_name,
        output_so_sha256=sha256_file(out_so),
        output_so_bytes=out_so.stat().st_size,
    )
    receipt_path.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    headers_path.write_text(json.dumps(closure_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build architecture-targeted Stage 3B deterministic overlay .so")
    ap.add_argument("--cohort", required=True, choices=["cu128"])
    ap.add_argument("--arch", required=True, choices=list(ARCH_TO_INT.keys()))
    ap.add_argument("--headers-root", type=pathlib.Path, required=True)
    ap.add_argument(
        "--overlay-src-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "overlay_src",
    )
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--nvcc", type=pathlib.Path, default=None)
    ap.add_argument("--cuobjdump", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    receipt = build_arch_overlay(
        cohort=args.cohort,
        target_arch=args.arch,
        headers_root=args.headers_root,
        overlay_src_dir=args.overlay_src_dir,
        out_dir=args.out_dir,
        explicit_nvcc=args.nvcc,
        explicit_cuobjdump=args.cuobjdump,
    )
    print(
        f"BUILT {receipt.output_so_name} sha256={receipt.output_so_sha256} "
        f"arch={receipt.compiled_arch_symbol} cudart={receipt.cudart_version_symbol} "
        f"elf_sections={len(receipt.cuobjdump_elf_sections)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
