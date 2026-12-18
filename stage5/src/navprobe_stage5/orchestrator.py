"""Segment orchestrator for Stage 5 v2 with stripped PYTHONPATH, per-item app check, hard deadline, and online ALL stop gates."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import pathlib
import sys
import time
import uuid
from collections.abc import Callable

from navprobe_harness.cache_store import CacheRoleId, persist_cache_snapshot
from navprobe_harness.gpu_host import (
    ResidentComputeProcess,
    exclusive_gpu_lock,
    query_resident_compute_apps,
)
from navprobe_harness.staging import verify_staged_harness

from navprobe_stage5.cuda_orchestrator import (
    build_sanitized_worker_env,
    compute_venv_tree_sha256,
    persist_orchestrator_failure_receipt,
    run_cuda_extension_segment,
)
from navprobe_stage5.guards import (
    capture_gpu_telemetry,
    evaluate_dual_vram_guard,
    run_monitored_subprocess,
)
from navprobe_stage5.io_utils import STAGE5_STAGED_PACKAGES, sha256_file
from navprobe_stage5.online_gates import (
    OnlineStopGateError,
    check_online_required_eval_edges,
    check_online_required_train_edges,
)
from navprobe_stage5.receipts import (
    Stage5CacheChainRow,
    Stage5SegmentPreflight,
    render_segment_preflight,
    write_cache_chain,
)
from navprobe_stage5.schema import (
    EvalRunRecord,
    GpuTelemetrySnapshot,
    PlannedEvalRun,
    PlannedTrainRun,
    SegmentId,
    Stage5Contract,
    TrainRunRecord,
)

__all__ = ["compute_venv_tree_sha256", "main", "run_segment"]


def _build_worker_env(
    *,
    base_env: dict[str, str],
    xdg_dir: pathlib.Path,
    cuda_dir: pathlib.Path,
    harness_src: pathlib.Path,
    num_threads: int,
) -> dict[str, str]:
    """Build sanitized worker environment stripping inherited PYTHONPATH to prevent search injection."""
    return build_sanitized_worker_env(
        base_env=base_env,
        xdg_dir=xdg_dir,
        cuda_dir=cuda_dir,
        harness_src=harness_src,
        num_threads=num_threads,
    )


def _persist_orch_failure_receipt(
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
    persist_orchestrator_failure_receipt(
        out_dir=out_dir,
        segment=segment,
        item_id=item_id,
        failed_phase=failed_phase,
        reason=reason,
        returncode=returncode,
        killed_reason=killed_reason,
        stdout_log_rel=stdout_log_rel,
        stderr_log_rel=stderr_log_rel,
    )


def run_segment(
    *,
    segment: SegmentId,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest: pathlib.Path,
    expected_harness_manifest_sha256: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    python_executable: str | None = None,
    telemetry_fn: Callable[[float], GpuTelemetrySnapshot] | None = None,
    apps_fn: Callable[[], tuple[ResidentComputeProcess, ...]] | None = None,
    worker_cmd_override: Callable[[str, str, str, str], list[str]] | None = None,
    verify_venv_tree: bool = True,
) -> pathlib.Path:
    """Execute one Stage 5 v2 segment with fail-closed guards, Option A cache chaining, and online ALL stop gates."""
    contract_sha = sha256_file(contract_path)
    if contract_sha != expected_contract_sha256:
        raise ValueError(
            f"Contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}"
        )
    contract = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    if expected_harness_manifest_sha256 != contract.harness_source_manifest_sha256:
        raise ValueError("Supplied harness manifest SHA disagrees with contract")
    harness_sha = verify_staged_harness(
        harness_root=harness_root,
        manifest_path=harness_manifest,
        expected_manifest_sha256=contract.harness_source_manifest_sha256,
        packages=STAGE5_STAGED_PACKAGES,
    )
    limits = contract.host_limits
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items: list[PlannedTrainRun] = []
    eval_items: list[PlannedEvalRun] = []
    if segment in ("seg1_none_and_pr", "seg2_all_w"):
        train_items = sorted(
            [r for r in contract.planned_train_runs if r.segment == segment],
            key=lambda r: r.run_order,
        )
        planned_count = len(train_items)
    else:
        eval_items = sorted(contract.planned_eval_runs, key=lambda r: r.eval_order)
        planned_count = len(eval_items)
    if planned_count == 0:
        raise ValueError(f"No planned items for segment {segment!r}")

    py_exe = python_executable or sys.executable
    venv_root = (
        pathlib.Path(sys.prefix).resolve()
        if python_executable is None
        else pathlib.Path(python_executable).parent.parent.resolve()
    )
    if verify_venv_tree:
        venv_leaf_count, venv_tree_sha = compute_venv_tree_sha256(venv_root)
        if venv_tree_sha != contract.venv_installed_tree_sha256:
            raise ValueError(
                f"Venv installed tree SHA-256 mismatch for {venv_root}: "
                f"{venv_tree_sha} != {contract.venv_installed_tree_sha256}"
            )
    else:
        venv_leaf_count, venv_tree_sha = 0, contract.venv_installed_tree_sha256

    tel_query = telemetry_fn or (
        lambda t_s: capture_gpu_telemetry(
            limits.gpu_uuid, timeout_s=t_s, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
    )
    apps_query = apps_fn or (lambda: query_resident_compute_apps(limits.gpu_uuid))
    seg_cap_s = float(limits.segment_wall_caps_minutes[segment]) * 60.0
    t_seg0 = time.monotonic()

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
            planned_item_count=planned_count,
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
        completed_ids: list[str] = []

        def _exec_item(
            *,
            mode: str,
            order: int,
            item_id: str,
            cohort_id: str,
            cache_role: CacheRoleId,
            watchdog_s: float,
        ) -> None:
            remaining = seg_cap_s - (time.monotonic() - t_seg0)
            if remaining <= 0.0:
                _persist_orch_failure_receipt(
                    out_dir=out_dir, segment=segment, item_id=item_id,
                    failed_phase="segment_deadline", reason=f"segment_wall_cap_exceeded:{remaining:.2f}s",
                )
                raise RuntimeError(f"Segment {segment} wall cap exceeded before {item_id}")

            live_apps = apps_query()
            if live_apps:
                _persist_orch_failure_receipt(
                    out_dir=out_dir, segment=segment, item_id=item_id,
                    failed_phase="per_item_app_check", reason=f"resident_apps_detected:{live_apps}",
                )
                raise RuntimeError(f"Resident GPU compute apps detected before {item_id}: {live_apps}")

            cohort_dir = scratch_root / "caches" / cache_run_id / limits.host / cohort_id
            xdg_dir = cohort_dir / "xdg"
            cuda_dir = cohort_dir / "cuda"
            if cache_role == "cohort_first_empty":
                if cohort_dir.exists():
                    raise RuntimeError(f"Fresh cohort dir already exists: {cohort_dir}")
                xdg_dir.mkdir(parents=True, exist_ok=False)
                cuda_dir.mkdir(parents=True, exist_ok=False)
            elif not (xdg_dir.is_dir() and cuda_dir.is_dir()):
                raise RuntimeError(f"Missing reuse cohort dirs for {item_id}: {cohort_dir}")

            if worker_cmd_override is not None:
                cmd = worker_cmd_override(mode, item_id, preflight_rel, preflight_sha)
            else:
                cmd = [
                    py_exe, "-m", "navprobe_stage5.worker",
                    "--mode", mode,
                    "--contract", str(contract_path),
                    "--expected-contract-sha256", expected_contract_sha256,
                    "--harness-root", str(harness_root),
                    "--harness-manifest", str(harness_manifest),
                    "--expected-harness-manifest-sha256", expected_harness_manifest_sha256,
                    "--preflight-receipt-rel", preflight_rel,
                    "--preflight-receipt-sha256", preflight_sha,
                    "--item-id", item_id,
                    "--scratch-root", str(scratch_root),
                    "--assets-root", str(assets_root),
                    "--out-dir", str(out_dir),
                ]
            env = _build_worker_env(
                base_env=dict(os.environ),
                xdg_dir=xdg_dir,
                cuda_dir=cuda_dir,
                harness_src=harness_root / "src",
                num_threads=contract.ppo.torch_num_threads,
            )
            log_dir = out_dir / "logs"
            out_log = log_dir / f"{item_id}.stdout.log"
            err_log = log_dir / f"{item_id}.stderr.log"
            eff_watchdog = min(watchdog_s, remaining)
            res = run_monitored_subprocess(
                cmd,
                env=env,
                watchdog_s=eff_watchdog,
                max_total_device_used_mib=limits.max_total_device_used_mib,
                telemetry_fn=tel_query,
                poll_interval_s=1.0,
                stdout_log_path=out_log,
                stderr_log_path=err_log,
            )
            post_x = persist_cache_snapshot(
                cache_dir=xdg_dir, out_dir=out_dir,
                manifest_rel=f"cache_manifests/{item_id}_post_exit_xdg_leaves.tsv",
            )
            post_c = persist_cache_snapshot(
                cache_dir=cuda_dir, out_dir=out_dir,
                manifest_rel=f"cache_manifests/{item_id}_post_exit_cuda_leaves.tsv",
            )
            if res.killed_reason is not None or res.returncode != 0:
                _persist_orch_failure_receipt(
                    out_dir=out_dir, segment=segment, item_id=item_id,
                    failed_phase="worker_execution",
                    reason=f"worker_rc={res.returncode};killed={res.killed_reason}",
                    returncode=res.returncode,
                    killed_reason=res.killed_reason,
                    stdout_log_rel=out_log.relative_to(out_dir).as_posix(),
                    stderr_log_rel=err_log.relative_to(out_dir).as_posix(),
                )
                raise RuntimeError(
                    f"Worker failed for {item_id} (rc={res.returncode}, killed={res.killed_reason}, "
                    f"peak_vram={res.peak_device_used_mib:.1f} MiB): stderr_tail={res.stderr[-500:]!r}"
                )

            if mode == "train":
                rec_t = TrainRunRecord.model_validate_json(
                    (out_dir / "runs" / item_id / "run_record.json").read_text(encoding="utf-8")
                )
                pre_tuple = (
                    rec_t.xdg_cache_init_entries, rec_t.xdg_cache_pre_sha256, rec_t.xdg_cache_pre_manifest_rel,
                    rec_t.cuda_cache_init_entries, rec_t.cuda_cache_pre_sha256, rec_t.cuda_cache_pre_manifest_rel,
                )
            else:
                rec_e = EvalRunRecord.model_validate_json(
                    (out_dir / "evals" / item_id / "eval_record.json").read_text(encoding="utf-8")
                )
                pre_tuple = (
                    rec_e.xdg_cache_init_entries, rec_e.xdg_cache_pre_sha256, rec_e.xdg_cache_pre_manifest_rel,
                    rec_e.cuda_cache_init_entries, rec_e.cuda_cache_pre_sha256, rec_e.cuda_cache_pre_manifest_rel,
                )

            chain_rows.append(
                Stage5CacheChainRow(
                    order=order,
                    item_id=item_id,
                    cache_run_id=cache_run_id,
                    cache_cohort_id=cohort_id,
                    cache_role=cache_role,
                    pre_xdg_entries=pre_tuple[0],
                    pre_xdg_sha256=pre_tuple[1],
                    pre_xdg_manifest_rel=pre_tuple[2],
                    pre_cuda_entries=pre_tuple[3],
                    pre_cuda_sha256=pre_tuple[4],
                    pre_cuda_manifest_rel=pre_tuple[5],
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
            completed_ids.append(item_id)
            print(
                f"SEG_ITEM_OK {segment} {item_id} elapsed={res.elapsed_s:.2f}s "
                f"peak_vram={res.peak_device_used_mib:.1f}MiB",
                flush=True,
            )

        if train_items:
            for idx, item in enumerate(train_items):
                _exec_item(
                    mode="train", order=item.run_order, item_id=item.run_id,
                    cohort_id=item.cache_cohort_id, cache_role=item.cache_role,
                    watchdog_s=float(limits.per_run_watchdog_s),
                )
                rec_t = TrainRunRecord.model_validate_json(
                    (out_dir / "runs" / item.run_id / "run_record.json").read_text(encoding="utf-8")
                )
                rem_ids = [r.run_id for r in train_items[idx + 1 :]]
                stop_v = check_online_required_train_edges(
                    completed_plan=item, completed_rec=rec_t, contract=contract,
                    out_dir=out_dir, segment=segment, completed_items=completed_ids, remaining_items=rem_ids,
                )
                if stop_v is not None:
                    raise OnlineStopGateError(stop_v)
        else:
            for idx, e_item in enumerate(eval_items):
                _exec_item(
                    mode="eval", order=e_item.eval_order, item_id=e_item.eval_id,
                    cohort_id=e_item.cache_cohort_id, cache_role=e_item.cache_role,
                    watchdog_s=float(limits.per_eval_watchdog_s),
                )
                rec_e = EvalRunRecord.model_validate_json(
                    (out_dir / "evals" / e_item.eval_id / "eval_record.json").read_text(encoding="utf-8")
                )
                rem_ids = [e.eval_id for e in eval_items[idx + 1 :]]
                stop_v = check_online_required_eval_edges(
                    completed_plan=e_item, completed_rec=rec_e, contract=contract,
                    assets_root=assets_root, out_dir=out_dir,
                    segment=segment, completed_items=completed_ids, remaining_items=rem_ids,
                )
                if stop_v is not None:
                    raise OnlineStopGateError(stop_v)
    return chain_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Stage 5 v2 segment on diphtheria.")
    ap.add_argument(
        "--segment",
        choices=("seg1_none_and_pr", "seg2_all_w", "seg3_heldout_eval", "cuda_closed_loop"),
        required=True,
    )
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--harness-root", type=pathlib.Path, required=True)
    ap.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--cuda-extension", action="append", type=pathlib.Path, default=None)
    ap.add_argument("--expected-cuda-extension-sha256", action="append", type=str, default=None)
    args = ap.parse_args(argv)

    if args.segment == "cuda_closed_loop":
        if not args.cuda_extension or not args.expected_cuda_extension_sha256:
            raise ValueError(
                "--segment cuda_closed_loop requires --cuda-extension and "
                "--expected-cuda-extension-sha256"
            )
        chain_p = run_cuda_extension_segment(
            contract_path=args.contract,
            expected_contract_sha256=args.expected_contract_sha256,
            extension_paths=args.cuda_extension,
            expected_extension_sha256s=args.expected_cuda_extension_sha256,
            harness_root=args.harness_root,
            harness_manifest=args.harness_manifest,
            expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
            scratch_root=args.scratch_root,
            assets_root=args.assets_root,
            out_dir=args.out_dir,
        )
        print(f"SEGMENT_DONE cuda_closed_loop cache_chain={chain_p}")
        return 0

    if args.cuda_extension is not None or args.expected_cuda_extension_sha256 is not None:
        raise ValueError(
            "--cuda-extension and --expected-cuda-extension-sha256 are supported only "
            "with --segment cuda_closed_loop"
        )

    seg: SegmentId = (
        "seg1_none_and_pr"
        if args.segment == "seg1_none_and_pr"
        else ("seg2_all_w" if args.segment == "seg2_all_w" else "seg3_heldout_eval")
    )
    chain_p = run_segment(
        segment=seg,
        contract_path=args.contract,
        expected_contract_sha256=args.expected_contract_sha256,
        harness_root=args.harness_root,
        harness_manifest=args.harness_manifest,
        expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
        scratch_root=args.scratch_root,
        assets_root=args.assets_root,
        out_dir=args.out_dir,
    )
    print(f"SEGMENT_DONE {seg} cache_chain={chain_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
