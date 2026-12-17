"""The runtime probes both stages record in their provenance, on a written maps file and on this process."""

from __future__ import annotations

import pathlib

from navprobe_harness.runtime_probe import format_version, loaded_cuda_library_maps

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
