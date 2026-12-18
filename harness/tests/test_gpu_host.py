"""nvidia-smi field parsing, the resident-process record and the one-run GPU lock."""

from __future__ import annotations

import pathlib

import pytest
from navprobe_harness.gpu_host import (
    DEFAULT_OPENGL_DRIVER_LIB_DIR,
    ResidentComputeProcess,
    append_opengl_driver_lib_dir,
    exclusive_gpu_lock,
    parse_optional_float,
    parse_optional_int,
)
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("raw", "as_int", "as_float"),
    [
        (" 1410 ", (1410, False), (1410.0, False)),
        ("87.6", (88, False), (87.6, False)),
        ("[N/A]", (None, False), (None, False)),
        ("[Not Supported]", (None, False), (None, False)),
        ("", (None, False), (None, False)),
        ("nan", (None, True), (None, True)),
        ("12 MiB", (None, True), (None, True)),
    ],
)
def test_nvidia_smi_fields_parse_to_a_value_an_absence_or_a_malformed_flag(
    raw: str, as_int: tuple[int | None, bool], as_float: tuple[float | None, bool]
) -> None:
    assert parse_optional_int(raw) == as_int
    assert parse_optional_float(raw) == as_float


def test_a_resident_process_record_is_strict_and_refuses_a_negative_pid() -> None:
    rec = ResidentComputeProcess(pid=4242, process_name="python", used_memory_mib=None)
    assert rec.model_dump() == {"pid": 4242, "process_name": "python", "used_memory_mib": None}
    with pytest.raises(ValidationError):
        ResidentComputeProcess(pid=-1, process_name="python", used_memory_mib=1.0)
    with pytest.raises(ValidationError):
        ResidentComputeProcess.model_validate({"pid": "4242", "process_name": "python", "used_memory_mib": 1.0})


def test_a_second_holder_of_one_gpu_lock_is_refused_until_the_first_releases(tmp_path: pathlib.Path) -> None:
    uuid = "GPU-00000000-0000-0000-0000-000000000000"
    with exclusive_gpu_lock(tmp_path, uuid) as held:
        assert held == tmp_path / f"{uuid}.lock"
        with pytest.raises(RuntimeError, match=f"^GPU {uuid} already locked by another measurement process"), exclusive_gpu_lock(tmp_path, uuid):
            pass
    with exclusive_gpu_lock(tmp_path, uuid):
        pass


def test_append_opengl_driver_lib_dir_appends_only_when_libcuda_exists(tmp_path: pathlib.Path) -> None:
    assert DEFAULT_OPENGL_DRIVER_LIB_DIR == pathlib.Path("/run/opengl-driver/lib")

    absent = tmp_path / "no_driver"
    base_empty: dict[str, str] = {"PATH": "/usr/bin"}
    out_empty = append_opengl_driver_lib_dir(base_empty, opengl_driver_lib_dir=absent)
    assert "LD_LIBRARY_PATH" not in out_empty
    out_preset = append_opengl_driver_lib_dir(
        {"LD_LIBRARY_PATH": "/opt/a:/opt/b"}, opengl_driver_lib_dir=absent
    )
    assert out_preset["LD_LIBRARY_PATH"] == "/opt/a:/opt/b"

    present = tmp_path / "opengl_driver_lib"
    present.mkdir()
    (present / "libcuda.so.1").write_bytes(b"")
    out_added = append_opengl_driver_lib_dir(base_empty, opengl_driver_lib_dir=present)
    assert out_added["LD_LIBRARY_PATH"] == str(present)
    assert "LD_LIBRARY_PATH" not in base_empty

    out_appended = append_opengl_driver_lib_dir(
        {"LD_LIBRARY_PATH": "/opt/a:/opt/b"}, opengl_driver_lib_dir=present
    )
    assert out_appended["LD_LIBRARY_PATH"] == f"/opt/a:/opt/b:{present}"

    out_dedup = append_opengl_driver_lib_dir(
        {"LD_LIBRARY_PATH": f"/opt/a:{present}:/opt/b"}, opengl_driver_lib_dir=present
    )
    assert out_dedup["LD_LIBRARY_PATH"] == f"/opt/a:{present}:/opt/b"
