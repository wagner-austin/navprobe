"""Fresh-process Stage 5 explicit CUDA learner extension runner wired from worker.py."""

from __future__ import annotations

import datetime
import os
import pathlib
import uuid
from collections.abc import Callable

import torch

from navprobe_stage5.cuda_extension_schema import (
    CudaExtensionTrainRunRecord,
    Stage5CudaLearnerExtension,
)
from navprobe_stage5.io_utils import sha256_file
from navprobe_stage5.learner_observer import DiskLearnerStateObserver
from navprobe_stage5.learner_runtime import (
    LearnerRuntimeConfig,
    optimizer_flags_record,
    verify_explicit_cuda_runtime_available,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.runtime_pins import collect_loaded_runtime_library_hashes
from navprobe_stage5.schema import EnvConfig, Stage5Contract
from navprobe_stage5.sim_backend import GpuMujocoWarpBackend, VectorSimBackend
from navprobe_stage5.worker_lifecycle import (
    TelemetryProvider,
    default_telemetry_provider,
    finalize_worker_run,
    prepare_worker_run,
    write_worker_failure_receipt,
)

BackendFactory = Callable[[EnvConfig], VectorSimBackend]


def _resolve_verified_asset(
    *, assets_root: pathlib.Path, rel: str, expected_sha256: str, label: str
) -> pathlib.Path:
    root_res = assets_root.resolve()
    target = (root_res / rel).resolve()
    if not target.is_relative_to(root_res) or not target.is_file():
        raise FileNotFoundError(f"Missing {label}: {rel} under {root_res}")
    actual_sha = sha256_file(target)
    if actual_sha != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch ({rel}): {actual_sha} != {expected_sha256}")
    return target


def run_cuda_extension_train_live(
    *,
    contract: Stage5Contract,
    contract_sha: str,
    extension: Stage5CudaLearnerExtension,
    extension_sha: str,
    harness_sha: str,
    preflight_rel: str,
    preflight_sha: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
    backend_factory: BackendFactory | None = None,
    telemetry_fn: TelemetryProvider = default_telemetry_provider,
) -> CudaExtensionTrainRunRecord:
    """Execute one sealed explicit-mode closed-loop Stage 5 learner run and write its strict receipt."""
    start_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    limits = contract.host_limits
    phase = "extension_seal"
    try:
        if extension.base_contract_sha256 != contract_sha:
            raise ValueError(
                f"Extension base_contract_sha256 {extension.base_contract_sha256} "
                f"!= contract SHA-256 {contract_sha}"
            )
        if extension.harness_source_manifest_sha256 != harness_sha:
            raise ValueError(
                f"Extension harness_source_manifest_sha256 {extension.harness_source_manifest_sha256} "
                f"!= verified harness manifest SHA-256 {harness_sha}"
            )
        if extension.expected_scene_xml_sha256 != contract.env.scene_xml_sha256:
            raise ValueError(
                f"Extension expected_scene_xml_sha256 {extension.expected_scene_xml_sha256} "
                f"!= contract.env.scene_xml_sha256 {contract.env.scene_xml_sha256}"
            )
        if extension.variant == "ALL_PR" and extension.expected_overlay_so_sha256 != contract.overlay_so_sha256:
            raise ValueError(
                f"Extension expected_overlay_so_sha256 {extension.expected_overlay_so_sha256} "
                f"!= contract.overlay_so_sha256 {contract.overlay_so_sha256}"
            )
        init_ckpt_path = _resolve_verified_asset(
            assets_root=assets_root,
            rel=extension.initial_checkpoint_rel,
            expected_sha256=extension.initial_checkpoint_sha256,
            label="initial u00 checkpoint",
        )
        runtime_cfg = LearnerRuntimeConfig(
            device_mode=extension.learner_device,
            seed=extension.seed,
            torch_version=extension.torch_version,
            torch_cuda_version=extension.torch_cuda_version,
            cublas_workspace_config=extension.cublas_workspace_config,
            cuda_memory_fraction=extension.cuda_memory_fraction,
        )
        if extension.learner_device == "cuda":
            phase = "cuda_runtime_check"
            verify_explicit_cuda_runtime_available(runtime_cfg)

        phase = "preflight"
        pre_ctx = prepare_worker_run(
            contract=contract,
            contract_sha=contract_sha,
            preflight_rel=preflight_rel,
            preflight_sha=preflight_sha,
            segment=extension.segment,
            item_id=extension.run_id,
            cache_cohort_id=extension.cache_cohort_id,
            cache_role=extension.cache_role,
            scratch_root=scratch_root,
            out_dir=out_dir,
            expected_harness_manifest_sha256=extension.harness_source_manifest_sha256,
            expected_venv_installed_tree_sha256=extension.venv_installed_tree_sha256,
            telemetry_fn=telemetry_fn,
        )
        if (
            pre_ctx.telemetry_pre.mem_used_mib is None
            or pre_ctx.telemetry_pre.mem_used_mib > extension.preflight_max_used_mib
        ):
            raise RuntimeError(
                f"Prelaunch VRAM used {pre_ctx.telemetry_pre.mem_used_mib} MiB "
                f"> extension preflight_max_used_mib {extension.preflight_max_used_mib:.1f} MiB"
            )

        ext_env_cfg = contract.env.model_copy(
            update={
                "num_updates": extension.num_updates,
                "checkpoint_updates": extension.checkpoint_updates,
            }
        )

        phase = "gpu_init"
        if backend_factory is not None:
            backend = backend_factory(ext_env_cfg)
        else:
            backend = GpuMujocoWarpBackend(
                env_cfg=ext_env_cfg,
                runtime_pins=contract.runtime_pins,
                variant=extension.variant,
                nworld=ext_env_cfg.nworld,
                expected_gpu_uuid=limits.gpu_uuid,
                expected_gpu_arch=limits.gpu_arch,
                expected_driver_version=limits.driver_version,
                overlay_so_path=(
                    (assets_root / contract.overlay_so_rel)
                    if extension.variant == "ALL_PR"
                    else None
                ),
                overlay_so_sha256=(
                    extension.expected_overlay_so_sha256 if extension.variant == "ALL_PR" else None
                ),
                learner_device=extension.learner_device,
                expected_torch_version=extension.torch_version,
                expected_torch_cuda_version=extension.torch_cuda_version,
                expected_cublas_workspace_config=extension.cublas_workspace_config,
            )

        run_dir = out_dir / "runs" / extension.run_id
        observer = DiskLearnerStateObserver(
            out_dir=out_dir,
            run_dir=run_dir,
            device_mode=extension.learner_device,
            expected_device=torch.device(runtime_cfg.device_str),
        )

        try:
            phase = "train_loop"
            res = execute_train_loop(
                backend=backend,
                run_id=extension.run_id,
                seed=extension.seed,
                env_cfg=ext_env_cfg,
                reward_cfg=contract.reward,
                ppo_cfg=contract.ppo,
                out_dir=out_dir,
                fail_fast_on_health=(extension.variant in ("ALL_W", "ALL_PR")),
                learner_runtime=runtime_cfg,
                initial_u00_checkpoint=init_ckpt_path,
                learner_observer=observer,
            )
            pool_mib, pool_src = backend.wp_pool_highwater_mib()
            prov = backend.runtime_provenance(contract.ppo)
        finally:
            backend.close()

        loaded_libs_post = collect_loaded_runtime_library_hashes()
        phase = "post_telemetry"
        post_ctx = finalize_worker_run(
            limits=limits,
            pre_ctx=pre_ctx,
            item_id=extension.run_id,
            out_dir=out_dir,
            pool_mib=pool_mib,
            pool_src=pool_src,
            physical_witness=res.physical_witness,
            warp_error_union=res.warp_error_union,
            all_finite=res.all_finite,
            nonfinite_label="nonfinite_sim_state",
            telemetry_fn=telemetry_fn,
        )
        obs_sum = res.learner_observation
        if obs_sum is None:
            raise RuntimeError("Learner observation summary missing after explicit extension run")

        peak_cuda_bytes: int | None = (
            int(torch.cuda.max_memory_allocated())
            if extension.learner_device == "cuda" and torch.cuda.is_available()
            else None
        )
        actual_dev = (
            res.parameter_devices[0] if res.parameter_devices else runtime_cfg.device_str
        )
        torch_cuda_ver = None if torch.version.cuda is None else str(torch.version.cuda)

        record = CudaExtensionTrainRunRecord(
            run_id=extension.run_id,
            segment=extension.segment,
            variant=extension.variant,
            seed=extension.seed,
            repeat=extension.repeat,
            process_uuid=str(uuid.uuid4()),
            pid=os.getpid(),
            start_utc_iso=start_iso,
            end_utc_iso=datetime.datetime.now(tz=datetime.UTC).isoformat(),
            base_contract_sha256=contract_sha,
            extension_sha256=extension_sha,
            harness_source_manifest_sha256=harness_sha,
            initial_checkpoint_rel=extension.initial_checkpoint_rel,
            initial_checkpoint_sha256=extension.initial_checkpoint_sha256,
            preflight_receipt_rel=preflight_rel,
            preflight_receipt_sha256=preflight_sha,
            cache_run_id=pre_ctx.cache_run_id,
            cache_cohort_id=extension.cache_cohort_id,
            cache_role=extension.cache_role,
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
            requested_learner_device=extension.learner_device,
            actual_learner_device=actual_dev,
            parameter_devices=res.parameter_devices,
            optimizer_step_devices=res.optimizer_step_devices,
            optimizer_flags=optimizer_flags_record(contract.ppo),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            torch_cuda_version=torch_cuda_ver,
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
            cuda_memory_fraction=extension.cuda_memory_fraction,
            peak_cuda_allocated_bytes=peak_cuda_bytes,
            loaded_library_sha256_pre=obs_sum.loaded_library_sha256_pre,
            loaded_library_sha256_post=loaded_libs_post,
            learner_initial_npz_rel=obs_sum.initial_npz_rel,
            learner_initial_npz_sha256=obs_sum.initial_npz_sha256,
            learner_update_rels=obs_sum.update_rels,
            learner_update_sha256s=obs_sum.update_sha256s,
            learner_optimizer_step_count=len(obs_sum.optimizer_step_rels),
            learner_optimizer_step_rels=obs_sum.optimizer_step_rels,
            learner_optimizer_step_sha256s=obs_sum.optimizer_step_sha256s,
            rollouts_npz_rel=res.rollouts_npz_rel,
            rollouts_npz_sha256=res.rollouts_npz_sha256,
            metrics_npz_rel=res.metrics_npz_rel,
            metrics_npz_sha256=res.metrics_npz_sha256,
            checkpoint_rels=res.checkpoint_rels,
            checkpoint_sha256s=res.checkpoint_sha256s,
            mj_overflow_union=res.physical_witness.mj_overflow_summary.raw_union,
            mj_fatal_or_unknown_overflow_union=post_ctx.mj_fatal_or_unknown_union,
            mj_overflow_summary=res.physical_witness.mj_overflow_summary,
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
        rec_path = run_dir / "cuda_extension_run_record.json"
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        write_worker_failure_receipt(
            out_dir=out_dir,
            segment=extension.segment,
            item_id=extension.run_id,
            failed_phase=phase,
            exc=exc,
        )
        raise
