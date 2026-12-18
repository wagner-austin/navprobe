"""Shared fail-closed preflight-receipt, file-digest, and runtime-provenance pin verifiers."""

from __future__ import annotations

import pathlib

from navprobe_stage5.cuda_extension_schema import ExtensionSegmentId, LearnerDeviceMode
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.receipts import Stage5SegmentPreflight
from navprobe_stage5.schema import (
    RuntimeProvenanceRecord,
    Stage5Contract,
    VariantId,
)


def verify_file_digest(
    out_dir: pathlib.Path, rel: str, expected_sha: str, label: str
) -> pathlib.Path:
    p = (out_dir / rel).resolve()
    if not p.is_relative_to(out_dir.resolve()) or not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {rel} under {out_dir}")
    actual = sha256_file(p)
    if actual != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {label} ({rel}): {actual} != {expected_sha}")
    return p


def verify_preflight_receipt_on_disk(
    *,
    out_dir: pathlib.Path,
    preflight_rel: str,
    expected_preflight_sha256: str,
    contract: Stage5Contract,
    contract_sha256: str,
    expected_segment: ExtensionSegmentId,
    expected_harness_manifest_sha256: str | None = None,
    expected_venv_installed_tree_sha256: str | None = None,
) -> None:
    """Fail-closed verification of orchestrator segment preflight receipt on disk."""
    out_res = out_dir.resolve()
    p = (out_res / preflight_rel).resolve()
    if not p.is_relative_to(out_res) or not p.is_file():
        raise FileNotFoundError(
            f"Missing segment preflight receipt: {preflight_rel} under {out_res}"
        )
    actual_sha = sha256_file(p)
    if actual_sha != expected_preflight_sha256:
        raise ValueError(
            f"Preflight receipt SHA-256 mismatch ({preflight_rel}): "
            f"{actual_sha} != {expected_preflight_sha256}"
        )
    preflight = Stage5SegmentPreflight.model_validate_json(p.read_text(encoding="utf-8"))
    exp_harness_sha = (
        expected_harness_manifest_sha256
        if expected_harness_manifest_sha256 is not None
        else contract.harness_source_manifest_sha256
    )
    exp_venv_sha = (
        expected_venv_installed_tree_sha256
        if expected_venv_installed_tree_sha256 is not None
        else contract.venv_installed_tree_sha256
    )
    checks = (
        ("host", preflight.host, contract.host_limits.host),
        ("gpu_uuid", preflight.gpu_uuid, contract.host_limits.gpu_uuid),
        ("segment", preflight.segment, expected_segment),
        ("contract_sha256", preflight.contract_sha256, contract_sha256),
        ("harness_source_manifest_sha256", preflight.harness_source_manifest_sha256, exp_harness_sha),
        ("venv_installed_tree_sha256", preflight.venv_installed_tree_sha256, exp_venv_sha),
    )
    for k, got, exp in checks:
        if got != exp:
            raise ValueError(f"Preflight receipt field {k!r} mismatch: {got!r} != {exp!r}")


def verify_runtime_provenance_pins(
    *,
    label: str,
    prov: RuntimeProvenanceRecord,
    variant: VariantId,
    contract: Stage5Contract,
    check_gpu_pins: bool,
    learner_device: LearnerDeviceMode = "cpu",
    expected_torch_version: str | None = None,
) -> None:
    """Fail-closed binding of runtime provenance fields against contract.host_limits & contract.runtime_pins."""
    pins = contract.runtime_pins
    lim = contract.host_limits
    if not prov.python_version.startswith(pins.python_version_prefix):
        raise ValueError(
            f"{label}: python_version {prov.python_version!r} != {pins.python_version_prefix!r}"
        )
    if prov.mujoco_version != pins.mujoco_version:
        raise ValueError(
            f"{label}: mujoco_version {prov.mujoco_version!r} != {pins.mujoco_version!r}"
        )
    exp_torch = expected_torch_version if expected_torch_version is not None else pins.torch_version
    if prov.torch_version != exp_torch:
        raise ValueError(f"{label}: torch_version {prov.torch_version!r} != {exp_torch!r}")
    if prov.numpy_version != pins.numpy_version:
        raise ValueError(f"{label}: numpy_version {prov.numpy_version!r} != {pins.numpy_version!r}")
    if learner_device == "cpu":
        if prov.torch_cuda_available:
            raise ValueError(f"{label}: torch_cuda_available must be False (CPU learner contract)")
    else:
        if not prov.torch_cuda_available:
            raise ValueError(f"{label}: torch_cuda_available must be True (CUDA learner contract)")
    if prov.torch_num_threads != contract.ppo.torch_num_threads:
        raise ValueError(
            f"{label}: torch_num_threads {prov.torch_num_threads} != {contract.ppo.torch_num_threads}"
        )
    if prov.torch_num_interop_threads != contract.ppo.torch_num_interop_threads:
        raise ValueError(f"{label}: torch_num_interop_threads mismatch")
    if not prov.torch_deterministic_algorithms:
        raise ValueError(f"{label}: torch_deterministic_algorithms must be True")

    if check_gpu_pins:
        if prov.gpu_uuid != lim.gpu_uuid or prov.gpu_arch != lim.gpu_arch:
            raise ValueError(
                f"{label}: GPU ({prov.gpu_uuid}, {prov.gpu_arch}) != expected ({lim.gpu_uuid}, {lim.gpu_arch})"
            )
        if prov.driver_version != lim.driver_version:
            raise ValueError(
                f"{label}: driver_version {prov.driver_version!r} != {lim.driver_version!r}"
            )
        if (
            prov.warp_version != pins.warp_version
            or prov.mujoco_warp_version != pins.mujoco_warp_version
        ):
            raise ValueError(f"{label}: warp/mujoco_warp version mismatch")
        if prov.warp_cuda_toolkit_version != pins.warp_cuda_toolkit_version:
            raise ValueError(
                f"{label}: warp_cuda_toolkit_version {prov.warp_cuda_toolkit_version} "
                f"!= {pins.warp_cuda_toolkit_version}"
            )
        if prov.warp_nvrtc_version != pins.warp_nvrtc_version:
            raise ValueError(
                f"{label}: warp_nvrtc_version {prov.warp_nvrtc_version!r} != {pins.warp_nvrtc_version!r}"
            )
        if not prov.loaded_cuda_nvrtc_maps:
            raise ValueError(f"{label}: empty loaded_cuda_nvrtc_maps")
        if prov.mj_warn_overflow_mask != contract.env.mj_warn_overflow_mask:
            raise ValueError(
                f"{label}: mj_warn_overflow_mask {prov.mj_warn_overflow_mask} "
                f"!= pinned {contract.env.mj_warn_overflow_mask}"
            )
        if variant == "ALL_PR":
            if (
                prov.overlay_so_sha256 != contract.overlay_so_sha256
                or prov.overlay_abi_version != contract.overlay_abi_version
            ):
                raise ValueError(f"{label}: ALL_PR overlay SHA/ABI mismatch")
        else:
            if prov.overlay_so_sha256 is not None or prov.overlay_abi_version is not None:
                raise ValueError(f"{label}: non-PR variant must not carry overlay SHA/ABI")
