"""Segment orchestrator for Stage 5 fresh-process GPU runs with exclusive lock, 1 Hz VRAM monitor, and Option A cache chain."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import sys
import time
import uuid

from navprobe_stage5.cache_audit import persist_cache_snapshot
from navprobe_stage5.guards import (
    capture_gpu_telemetry,
    evaluate_dual_vram_guard,
    exclusive_gpu_lock,
    query_resident_compute_apps,
    run_monitored_subprocess,
)
from navprobe_stage5.schema import (
    EvalRunRecord,
    PlannedEvalRun,
    PlannedTrainRun,
    SegmentId,
    Stage5Contract,
    TrainRunRecord,
)
from navprobe_stage5.loops import sha256_file, verify_harness_source_manifest


def compute_venv_tree_sha256(venv_root: pathlib.Path) -> tuple[int, str]:
    """Compute full-leaf sorted SHA-256 over all regular files under venv_root/lib."""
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
        h.update(f"{rel}\t{digest}\n".encode("utf-8"))
    return len(leaves), h.hexdigest()


def _build_worker_env(
    *,
    base_env: dict[str, str],
    xdg_dir: pathlib.Path,
    cuda_dir: pathlib.Path,
    harness_src: pathlib.Path,
    num_threads: int,
) -> dict[str, str]:
    env = dict(base_env)
    env["XDG_CACHE_HOME"] = str(xdg_dir)
    env["CUDA_CACHE_PATH"] = str(cuda_dir)
    env["CUDA_CACHE_DISABLE"] = "0"
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["MKL_NUM_THREADS"] = str(num_threads)
    env["OPENBLAS_NUM_THREADS"] = str(num_threads)
    env["PYTHONHASHSEED"] = "0"
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{harness_src}:{prev_py}" if prev_py else str(harness_src)
    return env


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
) -> pathlib.Path:
    """Execute one Stage 5 segment on diphtheria with fail-closed guards and Option A cache chaining."""
    contract_sha = sha256_file(contract_path)
    if contract_sha != expected_contract_sha256:
        raise ValueError(
            f"Contract SHA-256 mismatch: {contract_sha} != {expected_contract_sha256}"
        )
    harness_sha = verify_harness_source_manifest(
        harness_root, harness_manifest, expected_harness_manifest_sha256
    )
    contract = Stage5Contract.model_validate_json(contract_path.read_text(encoding="utf-8"))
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
    venv_leaf_count, venv_tree_sha = compute_venv_tree_sha256(venv_root)
    if venv_tree_sha != contract.venv_installed_tree_sha256:
        raise ValueError(
            f"Venv installed tree SHA-256 mismatch for {venv_root}: "
            f"{venv_tree_sha} != {contract.venv_installed_tree_sha256}"
        )
    seg_cap_s = float(limits.segment_wall_caps_minutes[segment]) * 60.0
    t_seg0 = time.monotonic()

    with exclusive_gpu_lock(scratch_root / "locks", limits.gpu_uuid):
        apps = query_resident_compute_apps(limits.gpu_uuid)
        if apps:
            raise RuntimeError(
                f"Refusing to start {segment}: resident GPU compute apps present on {limits.host}: {apps}"
            )
        tel_pre = capture_gpu_telemetry(
            limits.gpu_uuid, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
        vram_pre = evaluate_dual_vram_guard(
            limits=limits,
            phase="prelaunch",
            telemetry=tel_pre,
            wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="segment_preflight",
        )
        if not vram_pre.passed:
            raise RuntimeError(f"Segment preflight VRAM guard failed: {vram_pre.reasons}")

        utc_stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        cache_run_id = f"{segment}_{utc_stamp}_{uuid.uuid4().hex[:8]}"
        preflight_obj = {
            "schema_version": "stage5_segment_preflight_v1",
            "captured_utc_iso": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            "host": limits.host,
            "gpu_uuid": limits.gpu_uuid,
            "segment": segment,
            "cache_run_id": cache_run_id,
            "contract_sha256": contract_sha,
            "harness_source_manifest_sha256": harness_sha,
            "venv_root": str(venv_root),
            "venv_leaf_count": venv_leaf_count,
            "venv_installed_tree_sha256": venv_tree_sha,
            "planned_item_count": planned_count,
            "resident_compute_apps": [a.model_dump() for a in apps],
            "telemetry_pre": tel_pre.model_dump(),
            "vram_pre": vram_pre.model_dump(),
        }
        preflight_rel = f"host_preflight_{limits.host}_{segment}.json"
        preflight_path = out_dir / preflight_rel
        preflight_bytes = (json.dumps(preflight_obj, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        preflight_path.write_bytes(preflight_bytes)
        preflight_sha = hashlib.sha256(preflight_bytes).hexdigest()

        chain_rows: list[dict[str, object]] = []
        chain_path = out_dir / f"host_cache_chain_{limits.host}_{segment}.json"

        def _exec_item(
            *,
            mode: str,
            order: int,
            item_id: str,
            cohort_id: str,
            cache_role: str,
            watchdog_s: float,
        ) -> None:
            elapsed_seg = time.monotonic() - t_seg0
            if elapsed_seg >= seg_cap_s:
                raise RuntimeError(
                    f"Segment {segment} wall cap exceeded before {item_id}: {elapsed_seg:.1f}s >= {seg_cap_s:.1f}s"
                )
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

            cmd = [
                py_exe,
                "-m",
                "navprobe_stage5.worker",
                "--mode",
                mode,
                "--contract",
                str(contract_path),
                "--expected-contract-sha256",
                expected_contract_sha256,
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
                item_id,
                "--scratch-root",
                str(scratch_root),
                "--assets-root",
                str(assets_root),
                "--out-dir",
                str(out_dir),
            ]
            env = _build_worker_env(
                base_env=dict(os.environ),
                xdg_dir=xdg_dir,
                cuda_dir=cuda_dir,
                harness_src=harness_root / "src",
                num_threads=contract.ppo.torch_num_threads,
            )
            eff_watchdog = min(watchdog_s, max(10.0, seg_cap_s - elapsed_seg))
            res = run_monitored_subprocess(
                cmd,
                env=env,
                watchdog_s=eff_watchdog,
                max_total_device_used_mib=limits.max_total_device_used_mib,
                telemetry_fn=lambda t_s: capture_gpu_telemetry(
                    limits.gpu_uuid,
                    timeout_s=t_s,
                    tolerance_mib=limits.mem_accounting_tolerance_mib,
                ),
                poll_interval_s=1.0,
            )
            log_dir = out_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{item_id}.stdout.log").write_text(res.stdout, encoding="utf-8")
            (log_dir / f"{item_id}.stderr.log").write_text(res.stderr, encoding="utf-8")

            if res.killed_reason is not None or res.returncode != 0:
                raise RuntimeError(
                    f"Worker failed for {item_id} (rc={res.returncode}, killed={res.killed_reason}, "
                    f"peak_vram={res.peak_device_used_mib:.1f} MiB): stderr_tail={res.stderr[-600:]!r}"
                )

            post_x = persist_cache_snapshot(
                cache_dir=xdg_dir,
                out_dir=out_dir,
                manifest_rel=f"cache_manifests/{item_id}_post_exit_xdg_leaves.tsv",
            )
            post_c = persist_cache_snapshot(
                cache_dir=cuda_dir,
                out_dir=out_dir,
                manifest_rel=f"cache_manifests/{item_id}_post_exit_cuda_leaves.tsv",
            )
            if mode == "train":
                rec_t = TrainRunRecord.model_validate_json(
                    (out_dir / "runs" / item_id / "run_record.json").read_text(encoding="utf-8")
                )
                pre_x_n, pre_x_sha, pre_x_rel = (
                    rec_t.xdg_cache_init_entries,
                    rec_t.xdg_cache_pre_sha256,
                    rec_t.xdg_cache_pre_manifest_rel,
                )
                pre_c_n, pre_c_sha, pre_c_rel = (
                    rec_t.cuda_cache_init_entries,
                    rec_t.cuda_cache_pre_sha256,
                    rec_t.cuda_cache_pre_manifest_rel,
                )
            else:
                rec_e = EvalRunRecord.model_validate_json(
                    (out_dir / "evals" / item_id / "eval_record.json").read_text(encoding="utf-8")
                )
                pre_x_n, pre_x_sha, pre_x_rel = (
                    rec_e.xdg_cache_init_entries,
                    rec_e.xdg_cache_pre_sha256,
                    rec_e.xdg_cache_pre_manifest_rel,
                )
                pre_c_n, pre_c_sha, pre_c_rel = (
                    rec_e.cuda_cache_init_entries,
                    rec_e.cuda_cache_pre_sha256,
                    rec_e.cuda_cache_pre_manifest_rel,
                )

            chain_rows.append(
                {
                    "order": order,
                    "item_id": item_id,
                    "cache_run_id": cache_run_id,
                    "cache_cohort_id": cohort_id,
                    "cache_role": cache_role,
                    "pre_xdg_entries": pre_x_n,
                    "pre_xdg_sha256": pre_x_sha,
                    "pre_xdg_manifest_rel": pre_x_rel,
                    "pre_cuda_entries": pre_c_n,
                    "pre_cuda_sha256": pre_c_sha,
                    "pre_cuda_manifest_rel": pre_c_rel,
                    "post_exit_xdg_entries": post_x.entries,
                    "post_exit_xdg_sha256": post_x.tree_sha256,
                    "post_exit_xdg_manifest_rel": post_x.manifest_rel,
                    "post_exit_cuda_entries": post_c.entries,
                    "post_exit_cuda_sha256": post_c.tree_sha256,
                    "post_exit_cuda_manifest_rel": post_c.manifest_rel,
                    "elapsed_s": round(res.elapsed_s, 3),
                    "peak_device_used_mib": res.peak_device_used_mib,
                }
            )
            chain_path.write_text(
                json.dumps(chain_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(
                f"SEG_ITEM_OK {segment} {item_id} elapsed={res.elapsed_s:.2f}s "
                f"peak_vram={res.peak_device_used_mib:.1f}MiB",
                flush=True,
            )

        if train_items:
            for item in train_items:
                _exec_item(
                    mode="train",
                    order=item.run_order,
                    item_id=item.run_id,
                    cohort_id=item.cache_cohort_id,
                    cache_role=item.cache_role,
                    watchdog_s=float(limits.per_run_watchdog_s),
                )
        else:
            for e_item in eval_items:
                _exec_item(
                    mode="eval",
                    order=e_item.eval_order,
                    item_id=e_item.eval_id,
                    cohort_id=e_item.cache_cohort_id,
                    cache_role=e_item.cache_role,
                    watchdog_s=float(limits.per_eval_watchdog_s),
                )
    return chain_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Stage 5 segment on diphtheria.")
    ap.add_argument(
        "--segment",
        choices=("seg1_none_and_pr", "seg2_all_w", "seg3_heldout_eval"),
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
    args = ap.parse_args(argv)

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
