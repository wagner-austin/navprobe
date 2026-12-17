"""Fresh-process Stage 5 v2 live GPU worker CLI with strict preflight-receipt & runtime-pin binding."""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import uuid

import numpy as np
from navprobe_harness.cache_store import persist_cache_snapshot, verify_isolated_caches
from navprobe_harness.staging import (
    verify_staged_harness,
    verify_staged_packages_loaded,
)

from navprobe_stage5.eval_loop import execute_eval_loop
from navprobe_stage5.guards import capture_gpu_telemetry, evaluate_dual_vram_guard
from navprobe_stage5.io_utils import (
    STAGE5_STAGED_PACKAGES,
    HealthAbortError,
    sha256_file,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.provenance_audit import verify_preflight_receipt_on_disk
from navprobe_stage5.schema import (
    EvalRunRecord,
    FailureReceipt,
    PlannedEvalRun,
    PlannedTrainRun,
    Stage5Contract,
    TrainRunRecord,
)
from navprobe_stage5.sim_backend import GpuMujocoWarpBackend


def _write_worker_failure_receipt(
    *,
    out_dir: pathlib.Path,
    segment: str,
    item_id: str,
    failed_phase: str,
    exc: Exception,
) -> None:
    fail_dir = out_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    partial_rel = exc.partial_prefix_rel if isinstance(exc, HealthAbortError) else None
    partial_upds = exc.updates_completed if isinstance(exc, HealthAbortError) else 0
    partial_steps = exc.steps_completed if isinstance(exc, HealthAbortError) else 0
    rec = FailureReceipt(
        utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        segment=segment,
        item_id=item_id,
        failed_phase=failed_phase,
        reason=f"{type(exc).__name__}:{exc}",
        partial_prefix_rel=partial_rel,
        partial_updates_completed=partial_upds,
        partial_steps_completed=partial_steps,
    )
    (fail_dir / f"{item_id}_worker_failure_receipt.json").write_text(
        rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def _run_train_live(
    *,
    contract: Stage5Contract,
    contract_sha: str,
    harness_sha: str,
    preflight_rel: str,
    preflight_sha: str,
    plan: PlannedTrainRun,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> TrainRunRecord:
    start_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    limits = contract.host_limits
    phase = "preflight"
    try:
        verify_preflight_receipt_on_disk(
            out_dir=out_dir,
            preflight_rel=preflight_rel,
            expected_preflight_sha256=preflight_sha,
            contract=contract,
            contract_sha256=contract_sha,
            expected_segment=plan.segment,
        )
        xdg_p, cuda_p, xdg_init, cuda_init, xdg_pre_sha, cuda_pre_sha, cache_run_id = (
            verify_isolated_caches(
                os.environ,
                scratch_root=scratch_root,
                expected_host=limits.host,
                expected_cohort_id=plan.cache_cohort_id,
                cache_role=plan.cache_role,
            )
        )
        xdg_pre_rec = persist_cache_snapshot(
            cache_dir=xdg_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.run_id}_worker_pre_xdg_leaves.tsv",
        )
        cuda_pre_rec = persist_cache_snapshot(
            cache_dir=cuda_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.run_id}_worker_pre_cuda_leaves.tsv",
        )
        tel_pre = capture_gpu_telemetry(
            limits.gpu_uuid, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
        vram_pre = evaluate_dual_vram_guard(
            limits=limits,
            phase="prelaunch",
            telemetry=tel_pre,
            wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="prelaunch_zero",
        )
        if not vram_pre.passed:
            raise RuntimeError(f"Prelaunch VRAM guard failed: {vram_pre.reasons}")

        phase = "gpu_init"
        backend = GpuMujocoWarpBackend(
            env_cfg=contract.env,
            runtime_pins=contract.runtime_pins,
            variant=plan.variant,
            nworld=contract.env.nworld,
            expected_gpu_uuid=limits.gpu_uuid,
            expected_gpu_arch=limits.gpu_arch,
            expected_driver_version=limits.driver_version,
            overlay_so_path=(assets_root / contract.overlay_so_rel)
            if plan.variant == "ALL_PR"
            else None,
            overlay_so_sha256=contract.overlay_so_sha256 if plan.variant == "ALL_PR" else None,
        )
        try:
            phase = "train_loop"
            res = execute_train_loop(
                backend=backend,
                run_id=plan.run_id,
                seed=plan.seed,
                env_cfg=contract.env,
                reward_cfg=contract.reward,
                ppo_cfg=contract.ppo,
                out_dir=out_dir,
                fail_fast_on_health=(plan.variant in ("ALL_W", "ALL_PR")),
            )
            pool_mib, pool_src = backend.wp_pool_highwater_mib()
            prov = backend.runtime_provenance(contract.ppo)
        finally:
            backend.close()

        phase = "post_telemetry"
        tel_post = capture_gpu_telemetry(
            limits.gpu_uuid, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
        vram_post = evaluate_dual_vram_guard(
            limits=limits,
            phase="post_run",
            telemetry=tel_post,
            wp_pool_highwater_mib=pool_mib,
            wp_pool_highwater_source=pool_src,
        )
        xdg_post_rec = persist_cache_snapshot(
            cache_dir=xdg_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.run_id}_worker_post_xdg_leaves.tsv",
        )
        cuda_post_rec = persist_cache_snapshot(
            cache_dir=cuda_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.run_id}_worker_post_cuda_leaves.tsv",
        )
        ov_sum = res.physical_witness.mj_overflow_summary
        mj_bad_u = ov_sum.fatal_known_union | ov_sum.unknown_bits_union
        fails: list[str] = []
        if ov_sum.has_fatal_or_unknown_or_negative:
            fails.append(
                f"mj_fatal_or_unknown_overflow:fatal=0x{ov_sum.fatal_known_union:x},"
                f"unknown=0x{ov_sum.unknown_bits_union:x},neg={ov_sum.negative_entry_count}"
            )
        if res.warp_error_union != 0:
            fails.append(f"warp_error_union={res.warp_error_union}")
        if not res.all_finite:
            fails.append("nonfinite_sim_state")
        if not res.physical_witness.passed:
            fails.append(f"physical_witness_failed:{res.physical_witness.errors}")
        if not vram_post.passed:
            fails.append(f"vram_post_failed:{vram_post.reasons}")

        record = TrainRunRecord(
            run_id=plan.run_id,
            run_order=plan.run_order,
            segment=plan.segment,
            variant=plan.variant,
            seed=plan.seed,
            repeat=plan.repeat,
            process_uuid=str(uuid.uuid4()),
            pid=os.getpid(),
            start_utc_iso=start_iso,
            end_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            contract_sha256=contract_sha,
            harness_source_manifest_sha256=harness_sha,
            preflight_receipt_rel=preflight_rel,
            preflight_receipt_sha256=preflight_sha,
            cache_run_id=cache_run_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            xdg_cache_init_entries=xdg_init,
            cuda_cache_init_entries=cuda_init,
            xdg_cache_pre_sha256=xdg_pre_sha,
            cuda_cache_pre_sha256=cuda_pre_sha,
            xdg_cache_pre_manifest_rel=xdg_pre_rec.manifest_rel,
            cuda_cache_pre_manifest_rel=cuda_pre_rec.manifest_rel,
            xdg_cache_post_entries=xdg_post_rec.entries,
            cuda_cache_post_entries=cuda_post_rec.entries,
            xdg_cache_post_sha256=xdg_post_rec.tree_sha256,
            cuda_cache_post_sha256=cuda_post_rec.tree_sha256,
            xdg_cache_post_manifest_rel=xdg_post_rec.manifest_rel,
            cuda_cache_post_manifest_rel=cuda_post_rec.manifest_rel,
            rollouts_npz_rel=res.rollouts_npz_rel,
            rollouts_npz_sha256=res.rollouts_npz_sha256,
            metrics_npz_rel=res.metrics_npz_rel,
            metrics_npz_sha256=res.metrics_npz_sha256,
            checkpoint_rels=res.checkpoint_rels,
            checkpoint_sha256s=res.checkpoint_sha256s,
            mj_overflow_union=ov_sum.raw_union,
            mj_fatal_or_unknown_overflow_union=mj_bad_u,
            mj_overflow_summary=ov_sum,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            physical_witness=res.physical_witness,
            total_resets=res.total_resets,
            final_episode_indices=res.final_episode_indices,
            timing=res.timing,
            update_summaries=res.update_summaries,
            runtime_provenance=prov,
            telemetry_pre=tel_pre,
            telemetry_post=tel_post,
            vram_guard_post=vram_post,
            wp_pool_highwater_mib=pool_mib,
            passed=(len(fails) == 0),
            failure_reason=";".join(fails) if fails else None,
        )
        rec_path = out_dir / "runs" / plan.run_id / "run_record.json"
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        _write_worker_failure_receipt(
            out_dir=out_dir, segment=plan.segment, item_id=plan.run_id, failed_phase=phase, exc=exc
        )
        raise


def _run_eval_live(
    *,
    contract: Stage5Contract,
    contract_sha: str,
    harness_sha: str,
    preflight_rel: str,
    preflight_sha: str,
    plan: PlannedEvalRun,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> EvalRunRecord:
    start_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    limits = contract.host_limits
    phase = "preflight"
    try:
        verify_preflight_receipt_on_disk(
            out_dir=out_dir,
            preflight_rel=preflight_rel,
            expected_preflight_sha256=preflight_sha,
            contract=contract,
            contract_sha256=contract_sha,
            expected_segment=plan.segment,
        )
        xdg_p, cuda_p, xdg_init, cuda_init, xdg_pre_sha, cuda_pre_sha, cache_run_id = (
            verify_isolated_caches(
                os.environ,
                scratch_root=scratch_root,
                expected_host=limits.host,
                expected_cohort_id=plan.cache_cohort_id,
                cache_role=plan.cache_role,
            )
        )
        xdg_pre_rec = persist_cache_snapshot(
            cache_dir=xdg_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.eval_id}_worker_pre_xdg_leaves.tsv",
        )
        cuda_pre_rec = persist_cache_snapshot(
            cache_dir=cuda_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.eval_id}_worker_pre_cuda_leaves.tsv",
        )
        init_path = assets_root / contract.env.eval_frozen_init_rel
        init_sha = sha256_file(init_path)
        if init_sha != contract.env.eval_frozen_init_sha256:
            raise ValueError(
                f"Eval frozen init SHA-256 mismatch: {init_sha} != {contract.env.eval_frozen_init_sha256}"
            )
        with np.load(init_path, allow_pickle=False) as zf:
            init_qpos = np.ascontiguousarray(zf["qpos"], dtype=np.float32)
            init_qvel = np.ascontiguousarray(zf["qvel"], dtype=np.float32)

        ckpt_tag = f"u{plan.checkpoint_update:02d}"
        ckpt_path = out_dir / "runs" / plan.source_run_id / f"ckpt_{ckpt_tag}.npz"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for eval {plan.eval_id}: {ckpt_path}")
        ckpt_sha = sha256_file(ckpt_path)

        tel_pre = capture_gpu_telemetry(
            limits.gpu_uuid, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
        vram_pre = evaluate_dual_vram_guard(
            limits=limits,
            phase="prelaunch",
            telemetry=tel_pre,
            wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="prelaunch_zero",
        )
        if not vram_pre.passed:
            raise RuntimeError(f"Prelaunch VRAM guard failed for eval: {vram_pre.reasons}")

        phase = "gpu_init"
        backend = GpuMujocoWarpBackend(
            env_cfg=contract.env,
            runtime_pins=contract.runtime_pins,
            variant="ALL_W",
            nworld=contract.env.eval_nworld,
            expected_gpu_uuid=limits.gpu_uuid,
            expected_gpu_arch=limits.gpu_arch,
            expected_driver_version=limits.driver_version,
            overlay_so_path=None,
            overlay_so_sha256=None,
        )
        try:
            phase = "eval_loop"
            res = execute_eval_loop(
                backend=backend,
                eval_id=plan.eval_id,
                checkpoint_path=ckpt_path,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                env_cfg=contract.env,
                reward_cfg=contract.reward,
                ppo_cfg=contract.ppo,
                out_dir=out_dir,
                fail_fast_on_health=True,
            )
            pool_mib, pool_src = backend.wp_pool_highwater_mib()
            prov = backend.runtime_provenance(contract.ppo)
        finally:
            backend.close()

        phase = "post_telemetry"
        tel_post = capture_gpu_telemetry(
            limits.gpu_uuid, tolerance_mib=limits.mem_accounting_tolerance_mib
        )
        vram_post = evaluate_dual_vram_guard(
            limits=limits,
            phase="post_run",
            telemetry=tel_post,
            wp_pool_highwater_mib=pool_mib,
            wp_pool_highwater_source=pool_src,
        )
        xdg_post_rec = persist_cache_snapshot(
            cache_dir=xdg_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.eval_id}_worker_post_xdg_leaves.tsv",
        )
        cuda_post_rec = persist_cache_snapshot(
            cache_dir=cuda_p,
            out_dir=out_dir,
            manifest_rel=f"cache_manifests/{plan.eval_id}_worker_post_cuda_leaves.tsv",
        )
        ov_sum = res.physical_witness.mj_overflow_summary
        mj_bad_u = ov_sum.fatal_known_union | ov_sum.unknown_bits_union
        fails: list[str] = []
        if ov_sum.has_fatal_or_unknown_or_negative:
            fails.append(
                f"mj_fatal_or_unknown_overflow:fatal=0x{ov_sum.fatal_known_union:x},"
                f"unknown=0x{ov_sum.unknown_bits_union:x},neg={ov_sum.negative_entry_count}"
            )
        if res.warp_error_union != 0:
            fails.append(f"warp_error_union={res.warp_error_union}")
        if not res.all_finite:
            fails.append("nonfinite_eval_state")
        if not res.physical_witness.passed:
            fails.append(f"physical_witness_failed:{res.physical_witness.errors}")
        if not vram_post.passed:
            fails.append(f"vram_post_failed:{vram_post.reasons}")

        record = EvalRunRecord(
            eval_id=plan.eval_id,
            eval_order=plan.eval_order,
            source_run_id=plan.source_run_id,
            source_variant=plan.source_variant,
            source_seed=plan.source_seed,
            source_repeat=plan.source_repeat,
            checkpoint_update=plan.checkpoint_update,
            checkpoint_sha256=ckpt_sha,
            process_uuid=str(uuid.uuid4()),
            pid=os.getpid(),
            start_utc_iso=start_iso,
            end_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            contract_sha256=contract_sha,
            harness_source_manifest_sha256=harness_sha,
            preflight_receipt_rel=preflight_rel,
            preflight_receipt_sha256=preflight_sha,
            eval_frozen_init_sha256=init_sha,
            cache_run_id=cache_run_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            xdg_cache_init_entries=xdg_init,
            cuda_cache_init_entries=cuda_init,
            xdg_cache_pre_sha256=xdg_pre_sha,
            cuda_cache_pre_sha256=cuda_pre_sha,
            xdg_cache_pre_manifest_rel=xdg_pre_rec.manifest_rel,
            cuda_cache_pre_manifest_rel=cuda_pre_rec.manifest_rel,
            xdg_cache_post_entries=xdg_post_rec.entries,
            cuda_cache_post_entries=cuda_post_rec.entries,
            xdg_cache_post_sha256=xdg_post_rec.tree_sha256,
            cuda_cache_post_sha256=cuda_post_rec.tree_sha256,
            xdg_cache_post_manifest_rel=xdg_post_rec.manifest_rel,
            cuda_cache_post_manifest_rel=cuda_post_rec.manifest_rel,
            eval_trace_npz_rel=res.eval_trace_npz_rel,
            eval_trace_npz_sha256=res.eval_trace_npz_sha256,
            mj_overflow_union=ov_sum.raw_union,
            mj_fatal_or_unknown_overflow_union=mj_bad_u,
            mj_overflow_summary=ov_sum,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            physical_witness=res.physical_witness,
            mean_return=res.mean_return,
            median_return=res.median_return,
            std_return=res.std_return,
            mean_episode_length=res.mean_episode_length,
            terminated_fraction=res.terminated_fraction,
            eval_wall_s=res.eval_wall_s,
            runtime_provenance=prov,
            telemetry_pre=tel_pre,
            telemetry_post=tel_post,
            vram_guard_post=vram_post,
            wp_pool_highwater_mib=pool_mib,
            passed=(len(fails) == 0),
            failure_reason=";".join(fails) if fails else None,
        )
        rec_path = out_dir / "evals" / plan.eval_id / "eval_record.json"
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        _write_worker_failure_receipt(
            out_dir=out_dir, segment=plan.segment, item_id=plan.eval_id, failed_phase=phase, exc=exc
        )
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Stage 5 v2 fresh-process train or eval run.")
    ap.add_argument("--mode", choices=("train", "eval"), required=True)
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--harness-root", type=pathlib.Path, required=True)
    ap.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    ap.add_argument("--preflight-receipt-rel", type=str, required=True)
    ap.add_argument("--preflight-receipt-sha256", type=str, required=True)
    ap.add_argument("--item-id", type=str, required=True)
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    contract_sha = sha256_file(args.contract)
    if contract_sha != args.expected_contract_sha256:
        raise ValueError(
            f"Contract SHA-256 mismatch: {contract_sha} != {args.expected_contract_sha256}"
        )
    contract = Stage5Contract.model_validate_json(args.contract.read_text(encoding="utf-8"))
    if args.expected_harness_manifest_sha256 != contract.harness_source_manifest_sha256:
        raise ValueError(
            "Supplied --expected-harness-manifest-sha256 disagrees with contract.harness_source_manifest_sha256"
        )
    harness_sha = verify_staged_harness(
        harness_root=args.harness_root,
        manifest_path=args.harness_manifest,
        expected_manifest_sha256=contract.harness_source_manifest_sha256,
        packages=STAGE5_STAGED_PACKAGES,
    )
    verify_staged_packages_loaded(args.harness_root, STAGE5_STAGED_PACKAGES)

    if args.mode == "train":
        plan_t = next((r for r in contract.planned_train_runs if r.run_id == args.item_id), None)
        if plan_t is None:
            raise ValueError(f"Unknown train run_id {args.item_id!r}")
        rec_t = _run_train_live(
            contract=contract,
            contract_sha=contract_sha,
            harness_sha=harness_sha,
            preflight_rel=args.preflight_receipt_rel,
            preflight_sha=args.preflight_receipt_sha256,
            plan=plan_t,
            scratch_root=args.scratch_root,
            assets_root=args.assets_root,
            out_dir=args.out_dir,
        )
        print(
            f"TRAIN_DONE {rec_t.run_id} passed={rec_t.passed} loop={rec_t.timing.loop_total_wall_s:.2f}s "
            f"sim={rec_t.timing.sim_step_wall_s:.2f}s ppo={rec_t.timing.ppo_update_wall_s:.2f}s "
            f"fail={rec_t.failure_reason or 'none'}"
        )
        return 0 if rec_t.passed else 2

    plan_e = next((r for r in contract.planned_eval_runs if r.eval_id == args.item_id), None)
    if plan_e is None:
        raise ValueError(f"Unknown eval_id {args.item_id!r}")
    rec_e = _run_eval_live(
        contract=contract,
        contract_sha=contract_sha,
        harness_sha=harness_sha,
        preflight_rel=args.preflight_receipt_rel,
        preflight_sha=args.preflight_receipt_sha256,
        plan=plan_e,
        scratch_root=args.scratch_root,
        assets_root=args.assets_root,
        out_dir=args.out_dir,
    )
    print(
        f"EVAL_DONE {rec_e.eval_id} passed={rec_e.passed} mean_ret={rec_e.mean_return:.3f} "
        f"wall={rec_e.eval_wall_s:.2f}s fail={rec_e.failure_reason or 'none'}"
    )
    return 0 if rec_e.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
