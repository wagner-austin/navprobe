"""Real-CLI boundary tests for Stage 5 CUDA extension seals, explicit device pin validation, and schema invariants."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
from cpu_backend import CpuMujocoBackend
from cuda_extension_fixtures import (
    make_extension,
    setup_isolated_cache_env,
    small_contract_and_u00,
    write_extension_preflight,
)
from navprobe_harness.staging import MANIFEST_NAME, stage_harness
from navprobe_stage5 import orchestrator as orchestrator_mod
from navprobe_stage5 import worker as worker_mod
from navprobe_stage5.compare import load_npz_arrays
from navprobe_stage5.cuda_extension_schema import Stage5CudaLearnerExtension
from navprobe_stage5.io_utils import NpzArray, save_deterministic_npz, sha256_file
from navprobe_stage5.learner_runtime import (
    LearnerRuntimeConfig,
    restore_u00_checkpoint_without_adam,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.provenance_audit import verify_runtime_provenance_pins
from navprobe_stage5.runtime_pins import verify_live_gpu_runtime_pins
from navprobe_stage5.schema import (
    FailureReceipt,
    RuntimePins,
    RuntimeProvenanceRecord,
    Stage5Contract,
)
from pydantic import ValidationError

FROZEN_V6_CONTRACT_SHA256 = "2eddaf9ef29fb7a9019fdaa92c159bafd5721d6505df0544e1a83ad1b548d305"


def test_real_cli_extension_rejections_and_explicit_cuda_fail_loud(
    tmp_path: pathlib.Path,
) -> None:
    """Real worker CLI enforces extension seals, eval refusal, and fail-loud CUDA rejection on CPU hosts."""
    harness_root = tmp_path / "staged"
    h_sha = stage_harness(stage_package="navprobe_stage5", out_root=harness_root)
    _, contract, c_path, c_sha, _, u00_sha = small_contract_and_u00(tmp_path)

    ext_cuda = make_extension(
        contract=contract,
        contract_sha=c_sha,
        harness_sha=h_sha,
        u00_sha=u00_sha,
        learner_device="cuda",
        run_id="ALL_PR_s1001_r0_cuda",
    )
    ext_path = tmp_path / "ext_cuda.json"
    ext_path.write_text(ext_cuda.model_dump_json(indent=2) + "\n", encoding="utf-8")
    ext_sha = sha256_file(ext_path)

    out_dir = tmp_path / "out"
    scratch = tmp_path / "scratch"
    pre_rel, pre_sha = write_extension_preflight(
        out_dir=out_dir, contract=contract, contract_sha=c_sha, ext=ext_cuda
    )
    cache_env = setup_isolated_cache_env(scratch, contract.host_limits.host, ext_cuda.cache_cohort_id)
    base_env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(harness_root / "src"),
        "PYTHONNOUSERSITE": "1",
        **cache_env,
    }

    def _worker_argv(extra_args: list[str], mode: str = "train") -> list[str]:
        return [
            "--mode",
            mode,
            "--contract",
            str(c_path),
            "--expected-contract-sha256",
            c_sha,
            "--harness-root",
            str(harness_root),
            "--harness-manifest",
            str(harness_root / MANIFEST_NAME),
            "--expected-harness-manifest-sha256",
            h_sha,
            "--preflight-receipt-rel",
            pre_rel,
            "--preflight-receipt-sha256",
            pre_sha,
            "--item-id",
            ext_cuda.run_id,
            "--scratch-root",
            str(scratch),
            "--assets-root",
            str(tmp_path / "assets"),
            "--out-dir",
            str(out_dir),
            *extra_args,
        ]

    def _run_cli(
        extra_args: list[str],
        mode: str = "train",
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        run_env = {**base_env, **(extra_env or {})}
        return subprocess.run(
            [sys.executable, "-m", "navprobe_stage5.worker", *_worker_argv(extra_args, mode)],
            env=run_env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    with pytest.raises(ValueError, match="Pass both --cuda-extension"):
        worker_mod.main(_worker_argv(["--cuda-extension", str(ext_path)]))
    with pytest.raises(ValueError, match="--cuda-extension is supported only with --mode train"):
        worker_mod.main(
            _worker_argv(
                ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", ext_sha],
                mode="eval",
            )
        )
    with pytest.raises(ValueError, match="CUDA extension SHA-256 mismatch"):
        worker_mod.main(
            _worker_argv(
                ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", "0" * 64]
            )
        )

    bad_base = ext_cuda.model_copy(update={"base_contract_sha256": "1" * 64})
    bad_base_p = tmp_path / "ext_bad_base.json"
    bad_base_p.write_text(bad_base.model_dump_json(indent=2) + "\n", encoding="utf-8")
    r_bad_base = _run_cli(
        [
            "--cuda-extension",
            str(bad_base_p),
            "--expected-cuda-extension-sha256",
            sha256_file(bad_base_p),
        ]
    )
    assert r_bad_base.returncode != 0 and "Extension base_contract_sha256" in r_bad_base.stderr
    fail_rec_p = out_dir / "failures" / f"{ext_cuda.run_id}_worker_failure_receipt.json"
    assert fail_rec_p.is_file()
    fail_rec = FailureReceipt.model_validate_json(fail_rec_p.read_text(encoding="utf-8"))
    assert fail_rec.failed_phase == "extension_seal"

    bad_u00 = ext_cuda.model_copy(update={"initial_checkpoint_sha256": "2" * 64})
    bad_u00_p = tmp_path / "ext_bad_u00.json"
    bad_u00_p.write_text(bad_u00.model_dump_json(indent=2) + "\n", encoding="utf-8")
    r_bad_u00 = _run_cli(
        [
            "--cuda-extension",
            str(bad_u00_p),
            "--expected-cuda-extension-sha256",
            sha256_file(bad_u00_p),
        ]
    )
    assert r_bad_u00.returncode != 0 and "initial u00 checkpoint SHA-256 mismatch" in r_bad_u00.stderr

    if not torch.cuda.is_available():
        # Missing CUBLAS_WORKSPACE_CONFIG must fail loud at cuda_runtime_check
        r_no_cublas = _run_cli(
            ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", ext_sha]
        )
        assert r_no_cublas.returncode != 0
        assert "CUBLAS_WORKSPACE_CONFIG" in r_no_cublas.stderr
        rec_no_cublas = FailureReceipt.model_validate_json(fail_rec_p.read_text(encoding="utf-8"))
        assert rec_no_cublas.failed_phase == "cuda_runtime_check"
        assert "CUBLAS_WORKSPACE_CONFIG" in rec_no_cublas.reason

        # With CUBLAS_WORKSPACE_CONFIG set on a CPU-only host, must fail specifically on CUDA unavailability
        r_cuda = _run_cli(
            ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", ext_sha],
            extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        )
        assert r_cuda.returncode != 0
        assert (
            "Explicit CUDA learner mode requires torch.cuda.is_available() == True"
            in r_cuda.stderr
        )
        assert not (out_dir / "runs" / ext_cuda.run_id / "cuda_extension_run_record.json").exists()
        rec_cuda = FailureReceipt.model_validate_json(fail_rec_p.read_text(encoding="utf-8"))
        assert rec_cuda.failed_phase == "cuda_runtime_check"
        assert (
            "Explicit CUDA learner mode requires torch.cuda.is_available() == True"
            in rec_cuda.reason
        )

    # Real orchestrator CLI accepts --segment cuda_closed_loop and enforces paired seals & measured venv tree
    def _orch_argv(extra_args: list[str], segment: str = "cuda_closed_loop") -> list[str]:
        return [
            "--segment",
            segment,
            "--contract",
            str(c_path),
            "--expected-contract-sha256",
            c_sha,
            "--harness-root",
            str(harness_root),
            "--harness-manifest",
            str(harness_root / MANIFEST_NAME),
            "--expected-harness-manifest-sha256",
            h_sha,
            "--scratch-root",
            str(scratch),
            "--assets-root",
            str(tmp_path / "assets"),
            "--out-dir",
            str(out_dir),
            *extra_args,
        ]

    with pytest.raises(ValueError, match="--segment cuda_closed_loop requires --cuda-extension"):
        orchestrator_mod.main(_orch_argv([]))
    with pytest.raises(ValueError, match="supported only with --segment cuda_closed_loop"):
        orchestrator_mod.main(
            _orch_argv(
                ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", ext_sha],
                segment="seg1_none_and_pr",
            )
        )
    with pytest.raises(ValueError, match="CUDA extension SHA-256 mismatch"):
        orchestrator_mod.main(
            _orch_argv(
                ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", "0" * 64]
            )
        )
    o_bad_venv = subprocess.run(
        [
            sys.executable,
            "-m",
            "navprobe_stage5.orchestrator",
            *_orch_argv(
                ["--cuda-extension", str(ext_path), "--expected-cuda-extension-sha256", ext_sha]
            ),
        ],
        env=base_env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert (
        o_bad_venv.returncode != 0
        and "Venv installed tree SHA-256 mismatch" in o_bad_venv.stderr
    )


def test_verify_live_gpu_runtime_pins_explicit_cpu_and_cuda_modes(tmp_path: pathlib.Path) -> None:
    """Explicit-mode pin validation rejects CPU/CUDA confusion, NVRTC shadowing, and missing CUBLAS config."""
    venv_root = tmp_path / "venv"
    pins = RuntimePins()
    maps_pr = (
        "/usr/lib/libcuda.so.615.78.08",
        f"{venv_root}/lib/python3.12/site-packages/warp/bin/warp.so",
        "/opt/overlays/diphtheria_libwarp_det_overlay.so",
    )
    maps_w = maps_pr[:2]

    verify_live_gpu_runtime_pins(
        pins=pins,
        variant="ALL_PR",
        expected_driver_version="615.78.08",
        live_driver="615.78.08",
        live_tk=12090,
        live_nvrtc="12.9",
        loaded_maps=maps_pr,
        venv_root=venv_root,
        learner_device="cpu",
        torch_version_override="2.9.1+cpu",
        torch_cuda_available_override=False,
        torch_cuda_version_override=None,
    )
    with pytest.raises(RuntimeError, match="CPU-only PyTorch"):
        verify_live_gpu_runtime_pins(
            pins=pins,
            variant="ALL_PR",
            expected_driver_version="615.78.08",
            live_driver="615.78.08",
            live_tk=12090,
            live_nvrtc="12.9",
            loaded_maps=maps_pr,
            venv_root=venv_root,
            learner_device="cpu",
            torch_version_override="2.9.1+cpu",
            torch_cuda_available_override=True,
            torch_cuda_version_override="12.6",
        )

    verify_live_gpu_runtime_pins(
        pins=pins,
        variant="ALL_PR",
        expected_driver_version="615.78.08",
        live_driver="615.78.08",
        live_tk=12090,
        live_nvrtc="12.9",
        loaded_maps=maps_pr,
        venv_root=venv_root,
        learner_device="cuda",
        expected_torch_version="2.9.1+cu126",
        expected_torch_cuda_version="12.6",
        expected_cublas_workspace_config=":4096:8",
        torch_version_override="2.9.1+cu126",
        torch_cuda_available_override=True,
        torch_cuda_version_override="12.6",
        cublas_workspace_env_override=":4096:8",
    )

    for label_re, overrides in (
        ("torch.cuda.is_available", {"torch_cuda_available_override": False}),
        ("Live NVRTC", {"live_nvrtc": "12.6"}),
        ("CUBLAS_WORKSPACE_CONFIG", {"cublas_workspace_env_override": ""}),
        ("missing libwarp_det_overlay", {"loaded_maps": maps_w}),
    ):
        with pytest.raises(RuntimeError, match=label_re):
            verify_live_gpu_runtime_pins(
                pins=pins,
                variant="ALL_PR",
                expected_driver_version="615.78.08",
                live_driver="615.78.08",
                live_tk=12090,
                live_nvrtc=str(overrides.get("live_nvrtc", "12.9")),
                loaded_maps=maps_w if "loaded_maps" in overrides else maps_pr,
                venv_root=venv_root,
                learner_device="cuda",
                expected_torch_version="2.9.1+cu126",
                expected_torch_cuda_version="12.6",
                expected_cublas_workspace_config=":4096:8",
                torch_version_override="2.9.1+cu126",
                torch_cuda_available_override=bool(
                    overrides.get("torch_cuda_available_override", True)
                ),
                torch_cuda_version_override="12.6",
                cublas_workspace_env_override=str(
                    overrides.get("cublas_workspace_env_override", ":4096:8")
                ),
            )

    _, contract, _, _, _, _ = small_contract_and_u00(tmp_path)
    prov_cuda = RuntimeProvenanceRecord(
        python_executable=sys.executable,
        python_version="3.12.15",
        hostname="diphtheria",
        gpu_uuid=contract.host_limits.gpu_uuid,
        gpu_name=contract.host_limits.gpu_name,
        gpu_arch=contract.host_limits.gpu_arch,
        driver_version=contract.host_limits.driver_version,
        warp_version=pins.warp_version,
        warp_cuda_toolkit_version=pins.warp_cuda_toolkit_version,
        warp_nvrtc_version=pins.warp_nvrtc_version,
        mujoco_version=pins.mujoco_version,
        mujoco_warp_version=pins.mujoco_warp_version,
        torch_version="2.9.1+cu126",
        torch_cuda_available=True,
        torch_num_threads=1,
        torch_num_interop_threads=1,
        torch_deterministic_algorithms=True,
        numpy_version=pins.numpy_version,
        loaded_cuda_nvrtc_maps=maps_pr,
        overlay_so_sha256=contract.overlay_so_sha256,
        overlay_abi_version=contract.overlay_abi_version,
        mj_warn_overflow_mask=contract.env.mj_warn_overflow_mask,
        effective_model_options_sha256="e" * 64,
    )
    verify_runtime_provenance_pins(
        label="cuda_ok",
        prov=prov_cuda,
        variant="ALL_PR",
        contract=contract,
        check_gpu_pins=True,
        learner_device="cuda",
        expected_torch_version="2.9.1+cu126",
    )
    with pytest.raises(ValueError, match="torch_cuda_available must be False"):
        verify_runtime_provenance_pins(
            label="cpu_rejects_cuda",
            prov=prov_cuda.model_copy(update={"torch_version": pins.torch_version}),
            variant="ALL_PR",
            contract=contract,
            check_gpu_pins=True,
            learner_device="cpu",
        )


def test_extension_schema_invariants_and_u00_adam_rejection(tmp_path: pathlib.Path) -> None:
    """Strict extension model rejects malformed configs and u00 restore rejects trained Adam history."""
    xml_p, contract, _, c_sha, _, u00_sha = small_contract_and_u00(tmp_path)
    ext = make_extension(
        contract=contract,
        contract_sha=c_sha,
        harness_sha="a" * 64,
        u00_sha=u00_sha,
        learner_device="cuda",
        run_id="r0",
    )
    with pytest.raises(ValidationError):
        Stage5CudaLearnerExtension.model_validate({**ext.model_dump(), "extra_key": 1})
    with pytest.raises(ValidationError):
        Stage5CudaLearnerExtension.model_validate({**ext.model_dump(), "cublas_workspace_config": None})
    with pytest.raises(ValidationError):
        Stage5CudaLearnerExtension.model_validate({**ext.model_dump(), "cuda_memory_fraction": 1.5})
    with pytest.raises(ValidationError):
        Stage5CudaLearnerExtension.model_validate({**ext.model_dump(), "checkpoint_updates": (0, 5)})

    trained_out = tmp_path / "trained"
    b = CpuMujocoBackend(xml_p, nworld=4)
    res = execute_train_loop(
        backend=b,
        run_id="trained_u01",
        seed=1001,
        env_cfg=contract.env.model_copy(update={"num_updates": 1, "checkpoint_updates": (0, 1)}),
        reward_cfg=contract.reward,
        ppo_cfg=contract.ppo,
        out_dir=trained_out,
    )
    u01_path = trained_out / res.checkpoint_rels["u01"]
    with pytest.raises(ValueError, match="must not contain Adam history"):
        restore_u00_checkpoint_without_adam(
            ppo_cfg=contract.ppo,
            runtime_cfg=LearnerRuntimeConfig(
                device_mode="cpu", seed=1001, torch_version=str(torch.__version__)
            ),
            device=torch.device("cpu"),
            u00_path=u01_path,
        )

    # Reject u00 checkpoint labeled as non-zero update or CUDA explicit RNG
    u00_params: dict[str, NpzArray] = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in load_npz_arrays(str(trained_out / res.checkpoint_rels["u00"])).items()
        if k.startswith("param.")
    }
    bad_u00_idx = tmp_path / "bad_u00_idx.npz"
    save_deterministic_npz(
        bad_u00_idx, {**u00_params, "meta.update_idx": np.asarray([1], dtype=np.int64)}
    )
    with pytest.raises(ValueError, match="meta.update_idx=1"):
        restore_u00_checkpoint_without_adam(
            ppo_cfg=contract.ppo,
            runtime_cfg=LearnerRuntimeConfig(
                device_mode="cpu", seed=1001, torch_version=str(torch.__version__)
            ),
            device=torch.device("cpu"),
            u00_path=bad_u00_idx,
        )
    bad_u00_rng = tmp_path / "bad_u00_rng.npz"
    save_deterministic_npz(
        bad_u00_rng,
        {
            **u00_params,
            "meta.rng_kind_utf8": np.frombuffer(b"cuda_explicit_generator", dtype=np.uint8).copy(),
        },
    )
    with pytest.raises(ValueError, match="unsupported CUDA RNG"):
        restore_u00_checkpoint_without_adam(
            ppo_cfg=contract.ppo,
            runtime_cfg=LearnerRuntimeConfig(
                device_mode="cpu", seed=1001, torch_version=str(torch.__version__)
            ),
            device=torch.device("cpu"),
            u00_path=bad_u00_rng,
        )


def test_frozen_stage5_contract_v6_preserved_byte_for_byte() -> None:
    """When NAVPROBE_STAGE5_V6_CONTRACT is supplied, assert its frozen SHA-256 and strict parse stay intact."""
    raw_path = os.environ.get("NAVPROBE_STAGE5_V6_CONTRACT")
    if not raw_path:
        pytest.skip("set NAVPROBE_STAGE5_V6_CONTRACT to verify the archived Stage 5 v6 contract file")
    contract_path = pathlib.Path(raw_path)
    assert sha256_file(contract_path) == FROZEN_V6_CONTRACT_SHA256
    parsed = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    assert parsed.schema_version == "stage5_rl_repro_contract_v5"
