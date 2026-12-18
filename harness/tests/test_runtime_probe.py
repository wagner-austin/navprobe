"""The runtime probes both stages record in their provenance, on a written maps file and on this process."""

from __future__ import annotations

import hashlib
import pathlib

import pytest
from navprobe_harness.runtime_probe import (
    format_version,
    hash_loaded_cuda_libraries,
    loaded_cuda_library_maps,
    verify_loaded_library_hashes,
)

MAPS = """\
7f0000000000-7f0000001000 r-xp 00000000 103:02 11 /usr/lib/x86_64-linux-gnu/libcuda.so.615.78.08
7f0000001000-7f0000002000 r--p 00001000 103:02 11 /usr/lib/x86_64-linux-gnu/libcuda.so.615.78.08
7f0000002000-7f0000003000 r-xp 00000000 103:02 12 /venv/lib/python3.12/site-packages/warp/bin/warp.so
7f0000003000-7f0000004000 r-xp 00000000 103:02 13 /venv/lib/python3.12/site-packages/nvidia/LIBNVRTC.so.12
7f0000004000-7f0000005000 r-xp 00000000 103:02 14 /venv/lib/python3.12/site-packages/numpy/core/_multiarray.so
7f0000005000-7f0000006000 rw-p 00000000 00:00 0
7f0000006000-7f0000007000 r-xp 00000000 103:02 15 /staged/libwarp_det_overlay.so
"""


def test_only_the_cuda_warp_and_overlay_libraries_are_kept_once_each_in_order(tmp_path: pathlib.Path) -> None:
    maps = tmp_path / "maps"
    maps.write_text(MAPS, encoding="utf-8")
    # The anonymous mapping has five fields and no path; the token match ignores case.
    assert loaded_cuda_library_maps(maps) == (
        "/staged/libwarp_det_overlay.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.615.78.08",
        "/venv/lib/python3.12/site-packages/nvidia/LIBNVRTC.so.12",
        "/venv/lib/python3.12/site-packages/warp/bin/warp.so",
    )


def test_no_maps_file_means_nothing_recorded(tmp_path: pathlib.Path) -> None:
    assert loaded_cuda_library_maps(tmp_path / "absent") == ()


def test_this_process_has_no_cuda_library_mapped() -> None:
    # The harness environment installs only numpy and pydantic, so the real /proc/self/maps lists none.
    assert loaded_cuda_library_maps() == ()


def test_versions_format_from_a_tuple_or_a_string_and_nothing_else() -> None:
    assert format_version((12, 9)) == "12.9"
    assert format_version((12, 9, 1)) == "12.9.1"
    assert format_version("12.8") == "12.8"
    assert format_version((12,)) == ""
    assert format_version(None) == ""


def test_ptxjit_nvjitlink_hashing_and_library_verification(tmp_path: pathlib.Path) -> None:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    libcuda = lib_dir / "libcuda.so.1"
    ptxjit = lib_dir / "libnvidia-ptxjitcompiler.so.1"
    nvjit = lib_dir / "libnvJitLink.so.12"
    warp_so = lib_dir / "warp.so"
    libcuda.write_bytes(b"cuda-driver-payload")
    ptxjit.write_bytes(b"ptxjit-payload")
    nvjit.write_bytes(b"nvjitlink-payload")
    warp_so.write_bytes(b"warp-so-payload")

    maps = tmp_path / "maps"
    maps.write_text(
        "\n".join(
            f"7f000000{i}000-7f000000{i + 1}000 r-xp 00000000 103:02 {i} {p}"
            for i, p in enumerate((libcuda, ptxjit, nvjit, warp_so), start=1)
        )
        + "\n",
        encoding="utf-8",
    )
    hashed = hash_loaded_cuda_libraries(maps)
    assert [pathlib.Path(h.path).name for h in hashed] == [
        "libcuda.so.1",
        "libnvJitLink.so.12",
        "libnvidia-ptxjitcompiler.so.1",
        "warp.so",
    ]
    exp_warp_sha = hashlib.sha256(b"warp-so-payload").hexdigest()
    exp_ptxjit_sha = hashlib.sha256(b"ptxjit-payload").hexdigest()
    verify_loaded_library_hashes(hashed, {"warp.so": exp_warp_sha, "libnvidia-ptxjitcompiler.so.1": exp_ptxjit_sha})

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_loaded_library_hashes(hashed, {"warp.so": "0" * 64})
    with pytest.raises(ValueError, match="not observed"):
        verify_loaded_library_hashes(hashed, {"libcudart.so.12": "0" * 64})

    warp_so.unlink()
    with pytest.raises(FileNotFoundError, match="missing on disk"):
        hash_loaded_cuda_libraries(maps)
