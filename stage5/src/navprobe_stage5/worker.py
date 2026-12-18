"""Fresh-process Stage 5 v2 live GPU worker CLI with strict preflight-receipt, runtime-pin, and CUDA extension binding."""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import uuid

import numpy as np
from navprobe_harness.staging import (
    verify_staged_harness,
    verify_staged_packages_loaded,
)

from navprobe_stage5.cuda_extension_schema import Stage5CudaLearnerExtension
from navprobe_stage5.cuda_worker import BackendFactory, run_cuda_extension_train_live
from navprobe_stage5.eval_loop import execute_eval_loop
from navprobe_stage5.io_utils import STAGE5_STAGED_PACKAGES, sha256_file
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.schema import (
    EvalRunRecord,
    PlannedEvalRun,
    PlannedTrainRun,
    Stage5Contract,
    TrainRunRecord,
)
from navprobe_stage5.sim_backend import GpuMujocoWarpBackend
from navprobe_stage5.worker_lifecycle import (
    TelemetryProvider,
    default_telemetry_provider,
    finalize_worker_run,
    prepare_worker_run,
    write_worker_failure_receipt,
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
        pre_ctx = prepare_worker_run(
            contract=contract,
            contract_sha=contract_sha,
            preflight_rel=preflight_rel,
            preflight_sha=preflight_sha,
            segment=plan.segment,
            item_id=plan.run_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            scratch_root=scratch_root,
            out_dir=out_dir,
        )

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
        post_ctx = finalize_worker_run(
            limits=limits,
            pre_ctx=pre_ctx,
            item_id=plan.run_id,
            out_dir=out_dir,
            pool_mib=pool_mib,
            pool_src=pool_src,
            physical_witness=res.physical_witness,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            nonfinite_label="nonfinite_sim_state",
        )
        ov_sum = res.physical_witness.mj_overflow_summary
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
            cache_run_id=pre_ctx.cache_run_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            xdg_cache_init_entries=pre_ctx.xdg_init_entries,
            cuda_cache_init_entries=pre_ctx.cuda_init_entries,
            xdg_cache_pre_sha256=pre_ctx.xdg_pre_sha256,
            cuda_cache_pre_sha256=pre_ctx.cuda_pre_sha256,
            xdg_cache_pre_manifest_rel=pre_ctx.xdg_pre_rec.manifest_rel,
            cuda_cache_pre_manifest_rel=pre_ctx.cuda_pre_rec.manifest_rel,
            xdg_cache_post_entries=post_ctx.xdg_post_rec.entries,
            cuda_cache_post_entries=post_ctx.cuda_post_rec.entries,
            xdg_cache_post_sha256=post_ctx.xdg_post_rec.tree_sha256,
            cuda_cache_post_sha256=post_ctx.cuda_post_rec.tree_sha256,
            xdg_cache_post_manifest_rel=post_ctx.xdg_post_rec.manifest_rel,
            cuda_cache_post_manifest_rel=post_ctx.cuda_post_rec.manifest_rel,
            rollouts_npz_rel=res.rollouts_npz_rel,
            rollouts_npz_sha256=res.rollouts_npz_sha256,
            metrics_npz_rel=res.metrics_npz_rel,
            metrics_npz_sha256=res.metrics_npz_sha256,
            checkpoint_rels=res.checkpoint_rels,
            checkpoint_sha256s=res.checkpoint_sha256s,
            mj_overflow_union=ov_sum.raw_union,
            mj_fatal_or_unknown_overflow_union=post_ctx.mj_fatal_or_unknown_union,
            mj_overflow_summary=ov_sum,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            physical_witness=res.physical_witness,
            total_resets=res.total_resets,
            final_episode_indices=res.final_episode_indices,
            timing=res.timing,
            update_summaries=res.update_summaries,
            runtime_provenance=prov,
            telemetry_pre=pre_ctx.telemetry_pre,
            telemetry_post=post_ctx.telemetry_post,
            vram_guard_post=post_ctx.vram_guard_post,
            wp_pool_highwater_mib=pool_mib,
            passed=(len(post_ctx.failure_reasons) == 0),
            failure_reason=";".join(post_ctx.failure_reasons) if post_ctx.failure_reasons else None,
        )
        rec_path = out_dir / "runs" / plan.run_id / "run_record.json"
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        write_worker_failure_receipt(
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
        pre_ctx = prepare_worker_run(
            contract=contract,
            contract_sha=contract_sha,
            preflight_rel=preflight_rel,
            preflight_sha=preflight_sha,
            segment=plan.segment,
            item_id=plan.eval_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            scratch_root=scratch_root,
            out_dir=out_dir,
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
        post_ctx = finalize_worker_run(
            limits=limits,
            pre_ctx=pre_ctx,
            item_id=plan.eval_id,
            out_dir=out_dir,
            pool_mib=pool_mib,
            pool_src=pool_src,
            physical_witness=res.physical_witness,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            nonfinite_label="nonfinite_eval_state",
        )
        ov_sum = res.physical_witness.mj_overflow_summary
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
            cache_run_id=pre_ctx.cache_run_id,
            cache_cohort_id=plan.cache_cohort_id,
            cache_role=plan.cache_role,
            xdg_cache_init_entries=pre_ctx.xdg_init_entries,
            cuda_cache_init_entries=pre_ctx.cuda_init_entries,
            xdg_cache_pre_sha256=pre_ctx.xdg_pre_sha256,
            cuda_cache_pre_sha256=pre_ctx.cuda_pre_sha256,
            xdg_cache_pre_manifest_rel=pre_ctx.xdg_pre_rec.manifest_rel,
            cuda_cache_pre_manifest_rel=pre_ctx.cuda_pre_rec.manifest_rel,
            xdg_cache_post_entries=post_ctx.xdg_post_rec.entries,
            cuda_cache_post_entries=post_ctx.cuda_post_rec.entries,
            xdg_cache_post_sha256=post_ctx.xdg_post_rec.tree_sha256,
            cuda_cache_post_sha256=post_ctx.cuda_post_rec.tree_sha256,
            xdg_cache_post_manifest_rel=post_ctx.xdg_post_rec.manifest_rel,
            cuda_cache_post_manifest_rel=post_ctx.cuda_post_rec.manifest_rel,
            eval_trace_npz_rel=res.eval_trace_npz_rel,
            eval_trace_npz_sha256=res.eval_trace_npz_sha256,
            mj_overflow_union=ov_sum.raw_union,
            mj_fatal_or_unknown_overflow_union=post_ctx.mj_fatal_or_unknown_union,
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
            telemetry_pre=pre_ctx.telemetry_pre,
            telemetry_post=post_ctx.telemetry_post,
            vram_guard_post=post_ctx.vram_guard_post,
            wp_pool_highwater_mib=pool_mib,
            passed=(len(post_ctx.failure_reasons) == 0),
            failure_reason=";".join(post_ctx.failure_reasons) if post_ctx.failure_reasons else None,
        )
        rec_path = out_dir / "evals" / plan.eval_id / "eval_record.json"
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        write_worker_failure_receipt(
            out_dir=out_dir, segment=plan.segment, item_id=plan.eval_id, failed_phase=phase, exc=exc
        )
        raise


def main(
    argv: list[str] | None = None,
    *,
    backend_factory: BackendFactory | None = None,
    telemetry_fn: TelemetryProvider = default_telemetry_provider,
) -> int:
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
    ap.add_argument("--cuda-extension", type=pathlib.Path, default=None)
    ap.add_argument("--expected-cuda-extension-sha256", type=str, default=None)
    args = ap.parse_args(argv)

    if (args.cuda_extension is None) != (args.expected_cuda_extension_sha256 is None):
        raise ValueError(
            "Pass both --cuda-extension and --expected-cuda-extension-sha256 together, or neither"
        )
    if args.cuda_extension is not None and args.mode != "train":
        raise ValueError("--cuda-extension is supported only with --mode train")

    contract_sha = sha256_file(args.contract)
    if contract_sha != args.expected_contract_sha256:
        raise ValueError(
            f"Contract SHA-256 mismatch: {contract_sha} != {args.expected_contract_sha256}"
        )
    contract = Stage5Contract.model_validate_json(args.contract.read_text(encoding="utf-8"))

    if args.cuda_extension is not None:
        ext_sha = sha256_file(args.cuda_extension)
        if ext_sha != args.expected_cuda_extension_sha256:
            raise ValueError(
                f"CUDA extension SHA-256 mismatch: {ext_sha} != {args.expected_cuda_extension_sha256}"
            )
        ext = Stage5CudaLearnerExtension.model_validate_json(
            args.cuda_extension.read_text(encoding="utf-8")
        )
        if args.item_id != ext.run_id:
            raise ValueError(f"--item-id {args.item_id!r} != extension.run_id {ext.run_id!r}")
        if args.expected_harness_manifest_sha256 != ext.harness_source_manifest_sha256:
            raise ValueError(
                "Supplied --expected-harness-manifest-sha256 disagrees with extension.harness_source_manifest_sha256"
            )
        harness_sha = verify_staged_harness(
            harness_root=args.harness_root,
            manifest_path=args.harness_manifest,
            expected_manifest_sha256=ext.harness_source_manifest_sha256,
            packages=STAGE5_STAGED_PACKAGES,
        )
        verify_staged_packages_loaded(args.harness_root, STAGE5_STAGED_PACKAGES)
        rec_ext = run_cuda_extension_train_live(
            contract=contract,
            contract_sha=contract_sha,
            extension=ext,
            extension_sha=ext_sha,
            harness_sha=harness_sha,
            preflight_rel=args.preflight_receipt_rel,
            preflight_sha=args.preflight_receipt_sha256,
            scratch_root=args.scratch_root,
            assets_root=args.assets_root,
            out_dir=args.out_dir,
            backend_factory=backend_factory,
            telemetry_fn=telemetry_fn,
        )
        print(
            f"CUDA_EXT_TRAIN_DONE {rec_ext.run_id} dev={rec_ext.actual_learner_device} "
            f"passed={rec_ext.passed} opt_steps={rec_ext.learner_optimizer_step_count} "
            f"fail={rec_ext.failure_reason or 'none'}"
        )
        return 0 if rec_ext.passed else 2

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
