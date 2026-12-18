"""Typed Warp runtime access and the observer that consumes it, eager and under graph capture.

Each check runs in a child interpreter (tests/warp_process_checks.py) so this process never imports Warp.
"""

from __future__ import annotations

import pathlib

import pytest
from navprobe_harness.gpu_host import DEFAULT_OPENGL_DRIVER_LIB_DIR
from warp_process_checks import assert_child_check_passes, build_child_check_env


@pytest.mark.parametrize(
    "check",
    ["runtime_refusals", "stream_capture_state", "pure_wheel_observer", "wheel_kernel_no_gpu"],
)
def test_warp_runtime_and_its_observer_consumer(check: str) -> None:
    assert_child_check_passes(check)


def test_child_check_env_appends_shared_opengl_driver_lib_dir(tmp_path: pathlib.Path) -> None:
    """Child GPU checks inherit the shared NixOS driver directory only when libcuda.so.1 exists there."""
    assert DEFAULT_OPENGL_DRIVER_LIB_DIR == pathlib.Path("/run/opengl-driver/lib")

    absent = tmp_path / "no_driver"
    env_absent = build_child_check_env(
        {"PATH": "/usr/bin"}, tmp_path, opengl_driver_lib_dir=absent
    )
    assert env_absent["PYTHONPATH"] == f"{tmp_path / 'src'}:{tmp_path / 'tests'}"
    assert "LD_LIBRARY_PATH" not in env_absent

    present = tmp_path / "driver_lib"
    present.mkdir()
    (present / "libcuda.so.1").write_bytes(b"")
    env_added = build_child_check_env(
        {"PATH": "/usr/bin"}, tmp_path, opengl_driver_lib_dir=present
    )
    assert env_added["LD_LIBRARY_PATH"] == str(present)

    env_appended = build_child_check_env(
        {"LD_LIBRARY_PATH": "/custom/a:/custom/b"}, tmp_path, opengl_driver_lib_dir=present
    )
    assert env_appended["LD_LIBRARY_PATH"] == f"/custom/a:/custom/b:{present}"

    env_dedup = build_child_check_env(
        {"LD_LIBRARY_PATH": f"/custom/a:{present}:/custom/b"},
        tmp_path,
        opengl_driver_lib_dir=present,
    )
    assert env_dedup["LD_LIBRARY_PATH"] == f"/custom/a:{present}:/custom/b"
