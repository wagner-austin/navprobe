"""Maintained CUDA-extension segment orchestrator: preflight producer, seals, lock, watchdog, and telemetry."""

from __future__ import annotations

import datetime
import hashlib
import os
import pathlib
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Literal

from navprobe_harness.cache_store import persist_cache_snapshot
from navprobe_harness.gpu_host import (
    ResidentComputeProcess,
    exclusive_gpu_lock,
    query_resident_compute_apps,
)
from navprobe_harness.staging import verify_staged_harness

from navprobe_stage5.cuda_extension_schema import (
    CudaExtensionTrainRunRecord,
    Stage5CudaLearnerExtension,
)
from navprobe_stage5.guards import (
    capture_gpu_telemetry,
    evaluate_dual_vram_guard,
    run_monitored_subprocess,
)
from navprobe_stage5.io_utils import STAGE5_STAGED_PACKAGES, sha256_file
from navprobe_stage5.receipts import (
    Stage5CacheChainRow,
    Stage5SegmentPreflight,
    render_segment_preflight,
    write_cache_chain,
)
from navprobe_stage5.schema import FailureReceipt, GpuTelemetrySnapshot, Stage5Contract

ExtensionCmdBuilder = Callable[[pathlib.Path, str, str, str, str], list[str]]


def compute_venv_tree_sha256(venv_root: pathlib.Path) -> tuple[int, str]:
    """Compute full-leaf sorted SHA-256 over all regular files under venv_root/lib (excluding __pycache__/*.pyc)."""
    lib_root = (venv_root / "lib").resolve()
    if not lib_root.is_dir():
        raise FileNotFoundError(f"Missing venv lib directory: {lib_root}")
    leaves: list[tuple[str, str]] = []
    for p in sorted(lib_root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(venv_root.resolve()).as_posix()
        leaves.append((rel, hashlib.sha256(p.read_bytes()).hexdigest()))
    leaves.sort(key=lambda pair: pair[0])
    h = hashlib.sha256()
    for rel, digest in leaves:
        h.update(f"{rel}\t{digest}\n".encode())
    return len(leaves), h.hexdigest()


def build_sanitized_worker_env(
    *,
    base_env: dict[str, str],
    xdg_dir: pathlib.Path,
    cuda_dir: pathlib.Path,
    harness_src: pathlib.Path,
    num_threads: int,
    cublas_workspace_config: str | None = None,
) -> dict[str, str]:
    """Build sanitized worker environment stripping inherited PYTHONPATH and pinning thread/cuBLAS vars."""
    env = dict(base_env)
    env.pop("PYTHONPATH", None)
    env["PYTHONPATH"] = str(harness_src)
    env["PYTHONNOUSERSITE"] = "1"
    env["XDG_CACHE_HOME"] = str(xdg_dir)
    env["CUDA_CACHE_PATH"] = str(cuda_dir)
    env["CUDA_CACHE_DISABLE"] = "0"
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["MKL_NUM_THREADS"] = str(num_threads)
    env["OPENBLAS_NUM_THREADS"] = str(num_threads)
    env["PYTHONHASHSEED"] = "0"
    if cublas_workspace_config is not None:
        env["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace_config
    else:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return env


def persist_orchestrator_failure_receipt(
    *,
    out_dir: pathlib.Path,
    segment: str,
    item_id: str,
    failed_phase: str,
    reason: str,
    returncode: int | None = None,
    killed_reason: str | None = None,
    stdout_log_rel: str | None = None,
    stderr_log_rel: str | None = None,
) -> None:
    fail_dir = out_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    rec = FailureReceipt(
        utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        segment=segment,
        item_id=item_id,
        failed_phase=failed_phase,
        reason=reason,
        returncode=returncode,
        killed_reason=killed_reason,
        stdout_log_rel=stdout_log_rel,
        stderr_log_rel=stderr_log_rel,
    )
    (fail_dir / f"{item_id}_orchestrator_failure_receipt.json").write_text(
        rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def _load_and_verify_extensions(
    *,
    contract_sha: str,
    expected_harness_manifest_sha256: str,
    extension_paths: Sequence[pathlib.Path],
    expected_extension_sha256s: Sequence[str],
) -> list[tuple[pathlib.Path, str, Stage5CudaLearnerExtension]]:
    if not extension_paths or len(extension_paths) > 2:
        raise ValueError(
            f"cuda_closed_loop accepts 1 or 2 bounded extension descriptors, got {len(extension_paths)}"
        )
    if len(extension_paths) != len(expected_extension_sha256s):
        raise ValueError(
            "Pass one --expected-cuda-extension-sha256 for each --cuda-extension descriptor"
        )
    loaded: list[tuple[pathlib.Path, str, Stage5CudaLearnerExtension]] = []
    seen_ids: set[str] = set()
    for ext_path, exp_sha in zip(extension_paths, expected_extension_sha256s, strict=True):
        actual_sha = sha256_file(ext_path)
        if actual_sha != exp_sha:
            raise ValueError(
                f"CUDA extension SHA-256 mismatch ({ext_path}): {actual_sha} != {exp_sha}"
            )
        ext = Stage5CudaLearnerExtension.model_validate_json(ext_path.read_text(encoding="utf-8"))
        if ext.segment != "cuda_closed_loop":
            raise ValueError(
                f"Extension {ext.run_id} segment={ext.segment!r} != 'cuda_closed_loop'"
            )
        if ext.base_contract_sha256 != contract_sha:
            raise ValueError(
                f"Extension {ext.run_id} base_contract_sha256 {ext.base_contract_sha256} "
                f"!= contract SHA-256 {contract_sha}"
            )
        if ext.harness_source_manifest_sha256 != expected_harness_manifest_sha256:
            raise ValueError(
                f"Extension {ext.run_id} harness_source_manifest_sha256 disagrees with supplied digest"
            )
        if ext.run_id in seen_ids:
            raise ValueError(f"Duplicate extension run_id {ext.run_id!r}")
        seen_ids.add(ext.run_id)
        loaded.append((ext_path, actual_sha, ext))
    first = loaded[0][2]
    for _, _, ext in loaded[1:]:
        if ext.venv_installed_tree_sha256 != first.venv_installed_tree_sha256:
            raise ValueError("All extensions in one cuda_closed_loop segment must share venv SHA-256")
        if ext.aggregate_wall_cap_s != first.aggregate_wall_cap_s:
            raise ValueError("All extensions in one cuda_closed_loop segment must share aggregate_wall_cap_s")
        if ext.preflight_max_used_mib != first.preflight_max_used_mib:
            raise ValueError("All extensions in one cuda_closed_loop segment must share preflight_max_used_mib")
    return loaded


def run_cuda_extension_segment(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    extension_paths: Sequence[pathlib.Path],
    expected_extension_sha256s: Sequence[str],
    harness_root: pathlib.Path,
    harness_manifest: pathlib.Path,
    expected_harness_manifest_sha256: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    python_executable: str | None = None,
    telemetry_fn: Callable[[float], GpuTelemetrySnapshot] | None = None,
    apps_fn: Callable[[], tuple[ResidentComputeProcess, ...]] | None = None,
    worker_cmd_override: ExtensionCmdBuilder | None = None,
    verify_venv_tree: bool = True,
) -> pathlib.Path:
    """Produce authoritative cuda_closed_loop preflight and execute up to two fresh worker processes."""
    contract_sha = sha256_file(contract_path)
    if contract_sha != expected_contract_sha256:
        raise ValueError(
            f"Contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}"
        )
    contract = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    loaded = _load_and_verify_extensions(
        contract_sha=contract_sha,
        expected_harness_manifest_sha256=expected_harness_manifest_sha256,
        extension_paths=extension_paths,
        expected_extension_sha256s=expected_extension_sha256s,
    )
    first_ext = loaded[0][2]
    harness_sha = verify_staged_harness(
        harness_root=harness_root,
        manifest_path=harness_manifest,
        expected_manifest_sha256=first_ext.harness_source_manifest_sha256,
        packages=STAGE5_STAGED_PACKAGES,
    )
    limits = contract.host_limits
    out_dir.mkdir(parents=True, exist_ok=True)

    py_exe = python_executable or sys.executable
    venv_root = (
        pathlib.Path(sys.prefix).resolve()
        if python_executable is None
        else pathlib.Path(python_executable).parent.parent.resolve()
    )
    if verify_venv_tree:
        venv_leaf_count, venv_tree_sha = compute_venv_tree_sha256(venv_root)
        if venv_tree_sha != first_ext.venv_installed_tree_sha256:
            raise ValueError(
                f"Venv installed tree SHA-256 mismatch for {venv_root}: "
                f"{venv_tree_sha} != {first_ext.venv_installed_tree_sha256}"
            )
    else:
        venv_leaf_count, venv_tree_sha = 0, first_ext.venv_installed_tree_sha256

    tel_query = telemetry_fn or (
        lambda t_s: capture_gpu_telemetry(
            limits.gpu_uuid, timeout_s=t_s, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
    )
    apps_query = apps_fn or (lambda: query_resident_compute_apps(limits.gpu_uuid))
    agg_cap_s = float(first_ext.aggregate_wall_cap_s)
    t_seg0 = time.monotonic()
    segment: Literal["cuda_closed_loop"] = "cuda_closed_loop"

    with exclusive_gpu_lock(scratch_root / "locks", limits.gpu_uuid):
        apps = apps_query()
        if apps:
            raise RuntimeError(f"Resident GPU compute apps present on {limits.host}: {apps}")
        tel_pre = tel_query(5.0)
        vram_pre = evaluate_dual_vram_guard(
            limits=limits,
            phase="prelaunch",
            telemetry=tel_pre,
            wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="segment_preflight",
        )
        if not vram_pre.passed:
            raise RuntimeError(f"Segment preflight VRAM guard failed: {vram_pre.reasons}")
        if (
            tel_pre.mem_used_mib is None
            or tel_pre.mem_used_mib > first_ext.preflight_max_used_mib
        ):
            raise RuntimeError(
                f"Segment preflight VRAM used {tel_pre.mem_used_mib} MiB "
                f"> extension cap {first_ext.preflight_max_used_mib:.1f} MiB"
            )

        utc_stamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
        cache_run_id = f"{segment}_{utc_stamp}_{uuid.uuid4().hex[:8]}"
        preflight = Stage5SegmentPreflight(
            schema_version="stage5_segment_preflight_v2",
            captured_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            host=limits.host,
            gpu_uuid=limits.gpu_uuid,
            segment=segment,
            cache_run_id=cache_run_id,
            contract_sha256=contract_sha,
            harness_source_manifest_sha256=harness_sha,
            venv_root=str(venv_root),
            venv_leaf_count=venv_leaf_count,
            venv_installed_tree_sha256=venv_tree_sha,
            planned_item_count=len(loaded),
            resident_compute_apps=apps,
            telemetry_pre=tel_pre,
            vram_pre=vram_pre,
        )
        preflight_rel = f"host_preflight_{limits.host}_{segment}.json"
        preflight_path = out_dir / preflight_rel
        preflight_bytes = render_segment_preflight(preflight)
        preflight_path.write_bytes(preflight_bytes)
        preflight_sha = hashlib.sha256(preflight_bytes).hexdigest()

        chain_rows: list[Stage5CacheChainRow] = []
        chain_path = out_dir / f"host_cache_chain_{limits.host}_{segment}.json"

        for order, (ext_path, ext_sha, ext) in enumerate(loaded):
            remaining = agg_cap_s - (time.monotonic() - t_seg0)
            if remaining <= 0.0:
                persist_orchestrator_failure_receipt(
                    out_dir=out_dir,
                    segment=segment,
                    item_id=ext.run_id,
                    failed_phase="segment_deadline",
                    reason=f"aggregate_wall_cap_exceeded:{remaining:.2f}s",
                )
                raise RuntimeError(f"Aggregate wall cap exceeded before {ext.run_id}")

            live_apps = apps_query()
            if live_apps:
                persist_orchestrator_failure_receipt(
                    out_dir=out_dir,
                    segment=segment,
                    item_id=ext.run_id,
                    failed_phase="per_item_app_check",
                    reason=f"resident_apps_detected:{live_apps}",
                )
                raise RuntimeError(
                    f"Resident GPU compute apps detected before {ext.run_id}: {live_apps}"
                )

            cohort_dir = scratch_root / "caches" / cache_run_id / limits.host / ext.cache_cohort_id
            xdg_dir = cohort_dir / "xdg"
            cuda_dir = cohort_dir / "cuda"
            if ext.cache_role == "cohort_first_empty":
                if cohort_dir.exists():
                    raise RuntimeError(f"Fresh cohort dir already exists: {cohort_dir}")
                xdg_dir.mkdir(parents=True, exist_ok=False)
                cuda_dir.mkdir(parents=True, exist_ok=False)
            elif not (xdg_dir.is_dir() and cuda_dir.is_dir()):
                raise RuntimeError(f"Missing reuse cohort dirs for {ext.run_id}: {cohort_dir}")

            if worker_cmd_override is not None:
                cmd = worker_cmd_override(ext_path, ext_sha, ext.run_id, preflight_rel, preflight_sha)
            else:
                cmd = [
                    py_exe,
                    "-m",
                    "navprobe_stage5.worker",
                    "--mode",
                    "train",
                    "--contract",
                    str(contract_path),
                    "--expected-contract-sha256",
                    expected_contract_sha256,
                    "--cuda-extension",
                    str(ext_path),
                    "--expected-cuda-extension-sha256",
                    ext_sha,
                    "--harness-root",
                    str(harness_root),
                    "--harness-manifest",
                    str(harness_manifest),
                    "--expected-harness-manifest-sha256",
                    expected_harness_manifest_sha256,
                    "--preflight-receipt-rel",
                    preflight_rel,
                    "--preflight-receipt-sha256",
                    preflight_sha,
                    "--item-id",
                    ext.run_id,
                    "--scratch-root",
                    str(scratch_root),
                    "--assets-root",
                    str(assets_root),
                    "--out-dir",
                    str(out_dir),
                ]
            env = build_sanitized_worker_env(
                base_env=dict(os.environ),
                xdg_dir=xdg_dir,
                cuda_dir=cuda_dir,
                harness_src=harness_root / "src",
                num_threads=contract.ppo.torch_num_threads,
                cublas_workspace_config=ext.cublas_workspace_config,
            )
            log_dir = out_dir / "logs"
            out_log = log_dir / f"{ext.run_id}.stdout.log"
            err_log = log_dir / f"{ext.run_id}.stderr.log"
            tel_log = log_dir / f"{ext.run_id}.telemetry.jsonl"
            eff_watchdog = min(float(ext.per_run_watchdog_s), remaining)
            res = run_monitored_subprocess(
                cmd,
                env=env,
                watchdog_s=eff_watchdog,
                max_total_device_used_mib=limits.max_total_device_used_mib,
                telemetry_fn=tel_query,
                poll_interval_s=1.0,
                stdout_log_path=out_log,
                stderr_log_path=err_log,
                telemetry_log_path=tel_log,
            )
            post_x = persist_cache_snapshot(
                cache_dir=xdg_dir,
                out_dir=out_dir,
                manifest_rel=f"cache_manifests/{ext.run_id}_post_exit_xdg_leaves.tsv",
            )
            post_c = persist_cache_snapshot(
                cache_dir=cuda_dir,
                out_dir=out_dir,
                manifest_rel=f"cache_manifests/{ext.run_id}_post_exit_cuda_leaves.tsv",
            )
            if res.killed_reason is not None or res.returncode != 0:
                persist_orchestrator_failure_receipt(
                    out_dir=out_dir,
                    segment=segment,
                    item_id=ext.run_id,
                    failed_phase="worker_execution",
                    reason=f"worker_rc={res.returncode};killed={res.killed_reason}",
                    returncode=res.returncode,
                    killed_reason=res.killed_reason,
                    stdout_log_rel=out_log.relative_to(out_dir).as_posix(),
                    stderr_log_rel=err_log.relative_to(out_dir).as_posix(),
                )
                raise RuntimeError(
                    f"CUDA extension worker failed for {ext.run_id} "
                    f"(rc={res.returncode}, killed={res.killed_reason}, "
                    f"peak_vram={res.peak_device_used_mib:.1f} MiB): "
                    f"stderr_tail={res.stderr[-500:]!r}"
                )

            rec = CudaExtensionTrainRunRecord.model_validate_json(
                (out_dir / "runs" / ext.run_id / "cuda_extension_run_record.json").read_text(
                    encoding="utf-8"
                )
            )
            if not rec.passed:
                persist_orchestrator_failure_receipt(
                    out_dir=out_dir,
                    segment=segment,
                    item_id=ext.run_id,
                    failed_phase="record_failed",
                    reason=f"record_passed_false:{rec.failure_reason}",
                    stdout_log_rel=out_log.relative_to(out_dir).as_posix(),
                    stderr_log_rel=err_log.relative_to(out_dir).as_posix(),
                )
                raise RuntimeError(
                    f"CUDA extension run {ext.run_id} reported passed=False: {rec.failure_reason}"
                )

            chain_rows.append(
                Stage5CacheChainRow(
                    order=order,
                    item_id=ext.run_id,
                    cache_run_id=cache_run_id,
                    cache_cohort_id=ext.cache_cohort_id,
                    cache_role=ext.cache_role,
                    pre_xdg_entries=rec.xdg_cache_init_entries,
                    pre_xdg_sha256=rec.xdg_cache_pre_sha256,
                    pre_xdg_manifest_rel=rec.xdg_cache_pre_manifest_rel,
                    pre_cuda_entries=rec.cuda_cache_init_entries,
                    pre_cuda_sha256=rec.cuda_cache_pre_sha256,
                    pre_cuda_manifest_rel=rec.cuda_cache_pre_manifest_rel,
                    post_exit_xdg_entries=post_x.entries,
                    post_exit_xdg_sha256=post_x.tree_sha256,
                    post_exit_xdg_manifest_rel=post_x.manifest_rel,
                    post_exit_cuda_entries=post_c.entries,
                    post_exit_cuda_sha256=post_c.tree_sha256,
                    post_exit_cuda_manifest_rel=post_c.manifest_rel,
                    elapsed_s=round(res.elapsed_s, 3),
                    peak_device_used_mib=res.peak_device_used_mib,
                )
            )
            write_cache_chain(chain_path, chain_rows)
            print(
                f"SEG_ITEM_OK {segment} {ext.run_id} elapsed={res.elapsed_s:.2f}s "
                f"peak_vram={res.peak_device_used_mib:.1f}MiB",
                flush=True,
            )
    return chain_path
