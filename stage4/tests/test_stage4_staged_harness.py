"""A Stage 4 worker, launched the way the orchestrator launches it, runs only a complete staged harness.

Each case stages the real navprobe_stage4 and navprobe_harness with navprobe_harness.staging,
launches ``python -m navprobe_stage4.worker`` in the environment build_worker_subprocess_env
gives a cell, and reads the failure receipt the worker writes. The contract pins Python 0.0.0,
so a worker whose staged harness checks all pass stops at the next preflight check, the Python
version, before any GPU work.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys

from navprobe_harness.staging import MANIFEST_NAME, stage_harness
from navprobe_stage4.orchestrator import build_worker_subprocess_env
from navprobe_stage4.receipts import Stage4FailureReceipt
from navprobe_stage4.schema import Stage4CellSpec

# diphtheria's measurement GPU, as limits_for_host pins it.
GPU_UUID = "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4"
CELL_ID = "S0_BASE__g1_n9_s0_100__ALL_W__r0"


def _write_contract(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    cell = Stage4CellSpec.model_validate_json(json.dumps({
        "execution_order": 0, "execution_phase": "phase1a_diphtheria_baseline",
        "cell_id": CELL_ID, "stack_id": "S0_BASE", "host": "diphtheria",
        "scene_key": "g1_n9_s0_100", "scene": "unitree_g1_with_hands", "window": "s0_100",
        "nworld": 9, "steps": 100, "nconmax": 128, "njmax": 512, "variant": "ALL_W", "repeat": "r0",
        "witness_scope": "floor_com_and_contact", "input_bundle_rel": "frozen_inputs/g1.npz",
        "input_bundle_sha256": "a" * 64, "watchdog_timeout_s": 600,
        "cache_cohort_id": "S0_BASE", "cache_role": "cohort_first_empty",
    }))
    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]
    stack = {
        "stack_id": "S0_BASE", "host": "diphtheria", "gpu_uuid": GPU_UUID,
        "gpu_arch": "sm_86", "driver_version": "615.78.08", "python_version": "0.0.0",
        "warp_version": "1.20.0+cu12", "mujoco_warp_version": "4.1.0",
        "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
        "warp_pins": {"warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090},
    }
    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps({"common_transitive_wheels_19": common_19, "stacks": [stack], "planned_cells": [cell.model_dump()]}),
        encoding="utf-8",
    )
    return contract, hashlib.sha256(contract.read_bytes()).hexdigest()


def _launch_worker(tmp_path: pathlib.Path, harness_root: pathlib.Path, manifest_sha: str, *, staged_path: bool) -> Stage4FailureReceipt:
    """Run one worker cell as the orchestrator would, and return the failure receipt it wrote."""
    contract, contract_sha = _write_contract(tmp_path)
    out_dir = tmp_path / "out"
    env = build_worker_subprocess_env(
        base_env={"PATH": os.environ["PATH"]}, xdg_dir=tmp_path / "xdg", cuda_dir=tmp_path / "cuda",
        gpu_uuid=GPU_UUID, harness_src_dir=harness_root / "src",
    )
    if not staged_path:
        del env["PYTHONPATH"]
    proc = subprocess.run(
        [
            sys.executable, "-m", "navprobe_stage4.worker",
            "--contract", str(contract), "--expected-contract-sha256", contract_sha,
            "--harness-root", str(harness_root), "--harness-manifest", str(harness_root / MANIFEST_NAME),
            "--expected-harness-manifest-sha256", manifest_sha, "--cell-id", CELL_ID,
            "--scratch-root", str(tmp_path / "scratch"), "--assets-root", str(tmp_path / "assets"),
            "--out-dir", str(out_dir),
        ],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode != 0, proc.stdout
    receipt = out_dir / f"{CELL_ID}_failure_receipt.json"
    assert receipt.is_file(), proc.stderr
    return Stage4FailureReceipt.model_validate_json(receipt.read_text(encoding="utf-8"))


def test_worker_passes_every_staged_harness_check_on_a_complete_staged_copy(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "staged"
    manifest_sha = stage_harness(stage_package="navprobe_stage4", out_root=root)
    listed = (root / MANIFEST_NAME).read_text(encoding="utf-8")
    assert "  src/navprobe_harness/overlay.py\n" in listed
    assert "  src/navprobe_stage4/worker.py\n" in listed

    rec = _launch_worker(tmp_path, root, manifest_sha, staged_path=True)

    assert rec.failed_phase == "preflight"
    assert rec.error_type == "RuntimeError"
    assert rec.error_message.startswith("Python version mismatch for S0_BASE:")


def test_worker_refuses_a_staged_copy_missing_shared_code(tmp_path: pathlib.Path) -> None:
    """The wheel kernel is imported only once the pure-wheel observer installs, so preflight is what catches its loss."""
    root = tmp_path / "staged"
    manifest_sha = stage_harness(stage_package="navprobe_stage4", out_root=root)
    (root / "src" / "navprobe_harness" / "wheel_kernel.py").unlink()

    rec = _launch_worker(tmp_path, root, manifest_sha, staged_path=True)

    assert rec.failed_phase == "preflight"
    assert rec.error_type == "StagedHarnessError"
    assert rec.error_message.startswith("Missing staged harness file src/navprobe_harness/wheel_kernel.py")


def test_worker_refuses_shared_code_added_after_staging(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "staged"
    manifest_sha = stage_harness(stage_package="navprobe_stage4", out_root=root)
    (root / "src" / "navprobe_harness" / "late_addition.py").write_text("X = 1\n", encoding="utf-8")

    rec = _launch_worker(tmp_path, root, manifest_sha, staged_path=True)

    assert rec.error_type == "StagedHarnessError"
    assert rec.error_message == (
        "Staged source files missing from the harness manifest: ['src/navprobe_harness/late_addition.py']"
    )


def test_worker_refuses_a_harness_imported_from_outside_the_staged_root(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "staged"
    manifest_sha = stage_harness(stage_package="navprobe_stage4", out_root=root)

    rec = _launch_worker(tmp_path, root, manifest_sha, staged_path=False)

    assert rec.error_type == "StagedHarnessError"
    assert rec.error_message.startswith("Module navprobe_stage4 loaded from ")
    assert rec.error_message.endswith(f"outside expected root {(root / 'src').resolve()}")
