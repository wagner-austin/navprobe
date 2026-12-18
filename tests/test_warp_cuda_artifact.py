"""Real Warp 1.20.0+cu12 NVRTC PTX and CUBIN artifact header verification (CPU-only, zero GPU)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import textwrap


def test_real_nvrtc_ptx_and_cubin_headers_validate_strictly(tmp_path: pathlib.Path) -> None:
    """Compile real sm_86 PTX, sm_86 CUBIN, and sm_75 CUBIN via Warp NVRTC and verify cuda_artifact parsers."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    probe = textwrap.dedent("""\
        import pathlib
        import sys
        import warp as wp
        from warp._src.build import build_cuda
        from navprobe_harness.cuda_artifact import (
            EM_CUDA,
            parse_cubin_elf_header,
            parse_ptx_header,
        )

        td = pathlib.Path(sys.argv[1])
        wp.init()
        cu = td / "probe.cu"
        cu.write_text('extern "C" __global__ void k(float* x) { x[0] = 1.0f; }\\n', encoding="utf-8")

        ptx_p = td / "probe.sm86.ptx"
        build_cuda(str(cu), 86, str(ptx_p), pch_dir="", use_precompiled_headers=False)
        ptx_meta = parse_ptx_header(ptx_p.read_bytes())
        assert ptx_meta.ptx_target == "sm_86"
        assert ptx_meta.address_size == 64

        cubin86_p = td / "probe.sm86.cubin"
        build_cuda(str(cu), 86, str(cubin86_p), pch_dir="", use_precompiled_headers=False)
        c86 = parse_cubin_elf_header(cubin86_p.read_bytes())
        assert c86.e_machine == EM_CUDA and c86.sm_arch == 86 and c86.virtual_sm_arch == 86

        cubin75_p = td / "probe.sm75.cubin"
        build_cuda(str(cu), 75, str(cubin75_p), pch_dir="", use_precompiled_headers=False)
        c75 = parse_cubin_elf_header(cubin75_p.read_bytes())
        assert c75.e_machine == EM_CUDA and c75.sm_arch == 75 and c75.virtual_sm_arch == 75
        print("REAL_NVRTC_ARTIFACTS_OK", ptx_meta.ptx_version, c86.sm_arch, c75.sm_arch)
    """)
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
        "PYTHONPATH": f"{repo_root / 'harness' / 'src'}",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    res = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout!r}\nstderr={res.stderr!r}"
    assert res.stdout.strip().splitlines()[-1].startswith("REAL_NVRTC_ARTIFACTS_OK ")
