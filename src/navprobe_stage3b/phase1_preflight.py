"""Fail-closed Phase 1 allocated-node preflight, strict child provenance binding, and job-once anchor certification (V6-4, V6-5)."""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
from collections.abc import Mapping

from navprobe_stage3b.phase0_compare import (
    evaluate_stage_resource_guard,
    verify_prelaunch_prerequisites,
    verify_scene_closure_manifest,
)
from navprobe_stage3b.phase0_schema import (
    GPU_MODEL_EXPECTED_ARCH,
    ArchSm,
    Hpc3GpuModel,
    ImageRecord,
    OverlayBuildReceipt,
    SlurmNodeContext,
    VramReading,
    WarpRuntimeProvenance,
    is_hex64,
)
from navprobe_stage3b.phase1_audit import (
    audit_rollout_artifact_from_disk,
    resolve_cell_endpoint_pins,
)
from navprobe_stage3b.phase1_audit_csr import (
    BaseHardwarePins,
    EndpointProvenancePins,
    KinematicRecomputeFn,
)
from navprobe_stage3b.phase1_audit_edges import (
    certify_completed_ladder_stages_from_disk,
)
from navprobe_stage3b.phase1_capacity import MODEL_SLURM_PARTITION
from navprobe_stage3b.phase1_inputs import (
    load_verified_input_manifest,
    resolve_approved_input_entry,
)
from navprobe_stage3b.phase1_prior_cert import (
    PriorCertBridgeOptions,
    VerifiedPriorSnapshot,
    verify_and_materialize_prior_cert_receipt,
)
from navprobe_stage3b.phase1_runner import (
    ALLOWED_FREE_PARTITIONS,
    enforce_execution_ladder,
    evaluate_phase1_vram_guard,
    parse_strict_slurm_restart_count,
    select_vram_profile_for_node,
    verify_effective_env_cache_isolation,
    verify_frozen_input_bundle,
)
from navprobe_stage3b.phase1_schema import (
    Phase1FrozenContract,
    Phase1NodeRunProvenance,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CertifiedAnchorEntry,
    Phase1CertifiedJobAnchorsReceipt,
)
from navprobe_stage3b.phase1_stats import ApprovedCellTimingPins
from navprobe_stage3b.phase1_types import (
    PHASE1_CONTROLLED_DRIVER_VERSION,
    PHASE1_TIMING_STEPS,
    SCENE_TAR_SHA256,
    ExecutionLadderStage,
    Phase1GpuTelemetrySnapshot,
    SceneId,
    StrictPhase1Model,
    WindowId,
)


class VerifiedNodePreflightReceipt(StrictPhase1Model):
    """Typed receipt produced by verify_allocated_node_preflight_strict."""

    contract_sha256: str
    input_manifest_sha256: str
    image_record_sha256: str
    image_sha256: str
    overlay_receipt_sha256: str
    overlay_so_sha256: str
    scene_closure_sha256: str
    scene_closure_file_count: int
    local_scenes_tar_sha256_verified: bool
    gpu_model: Hpc3GpuModel
    detected_arch: ArchSm
    detected_sm_count: int
    detected_gpu_uuid: str
    detected_driver_version: str
    vram_profile_id: str
    xdg_cache_home: str
    cuda_cache_path: str
    xdg_cache_init_entries: int
    cuda_cache_init_entries: int
    certified_ladder_stages: tuple[ExecutionLadderStage, ...]
    target_ladder_stage: ExecutionLadderStage


def sha256_file_bytes(path: pathlib.Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_verify_frozen_contract(
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
) -> tuple[Phase1FrozenContract, str]:
    """Load Phase1FrozenContract from disk and verify its exact approved SHA-256 digest."""
    if not is_hex64(expected_contract_sha256):
        raise ValueError(f"expected_contract_sha256 must be 64 lowercase hex chars, got {expected_contract_sha256!r}")
    actual_sha = sha256_file_bytes(contract_path)
    if actual_sha != expected_contract_sha256:
        raise RuntimeError(
            f"Frozen contract SHA-256 mismatch for {contract_path}: actual={actual_sha} != expected={expected_contract_sha256}"
        )
    contract = Phase1FrozenContract.model_validate_json(contract_path.read_text(encoding="utf-8"))
    return contract, actual_sha


def verify_allocated_node_preflight_strict(
    *, contract_path: pathlib.Path, expected_contract_sha256: str,
    input_manifest_path: pathlib.Path, expected_input_manifest_sha256: str,
    gpu_model: Hpc3GpuModel, detected_arch: ArchSm, detected_sm_count: int,
    detected_gpu_name: str, detected_gpu_uuid: str, detected_driver_version: str,
    telemetry: Phase1GpuTelemetrySnapshot, warp_runtime: WarpRuntimeProvenance,
    installed_packages: dict[str, str], installed_package_record_sha256: dict[str, str],
    env: Mapping[str, str], local_scenes_dir: pathlib.Path, scene_manifest: pathlib.Path,
    image_record_path: pathlib.Path, expected_image_record_sha256: str,
    container_env_git_commit: str, overlay_so_path: pathlib.Path,
    overlay_receipt_path: pathlib.Path, expected_overlay_receipt_sha256: str,
    overlay_abi_version: int, overlay_compiled_arch: int, overlay_cudart_version: int,
    prior_rollouts_dir: pathlib.Path | None, artifacts_root: pathlib.Path,
    target_ladder_stage: ExecutionLadderStage, local_scenes_tar_path: pathlib.Path | None = None,
    pre_init_cache_counts: tuple[int, int] | None = None, require_slurm: bool = True,
    require_initial_empty_cache: bool = True, allow_unprobed_vram_profile: bool = False,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    prior_cert_options: PriorCertBridgeOptions | None = None,
) -> tuple[VerifiedNodePreflightReceipt, Phase1NodeRunProvenance]:
    """Fail-closed allocated-node preflight verifying manifest, tar (if present), SIF once, and canonical staged paths (V6-4)."""
    contract, contract_sha = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    restart_cnt, restart_raw, restart_src = parse_strict_slurm_restart_count(env, require_slurm=require_slurm)

    tmp_p, xdg_p, cuda_p, xdg_now, cuda_now = verify_effective_env_cache_isolation(
        env=env,
        require_initial_empty=(require_initial_empty_cache and pre_init_cache_counts is None),
    )
    if pre_init_cache_counts is not None:
        xdg_init, cuda_init = pre_init_cache_counts
        if require_initial_empty_cache and (xdg_init != 0 or cuda_init != 0):
            raise RuntimeError(f"Pre-init cache directories were not empty: xdg={xdg_init}, cuda={cuda_init}")
    else:
        xdg_init, cuda_init = xdg_now, cuda_now

    slurm_part = env.get("SLURM_JOB_PARTITION", "").strip()
    expected_part = MODEL_SLURM_PARTITION[gpu_model]
    if require_slurm and (slurm_part not in ALLOWED_FREE_PARTITIONS or slurm_part != expected_part):
        raise RuntimeError(
            f"Partition mismatch for {gpu_model}: SLURM_JOB_PARTITION={slurm_part!r}, expected {expected_part!r}"
        )

    img_rec_sha = sha256_file_bytes(image_record_path)
    if img_rec_sha != expected_image_record_sha256:
        raise RuntimeError(f"ImageRecord SHA-256 mismatch: {img_rec_sha} != {expected_image_record_sha256}")
    img_rec = ImageRecord.model_validate_json(image_record_path.read_text(encoding="utf-8"))
    sif_path = pathlib.Path(img_rec.image_path)
    actual_sif_sha = sha256_file_bytes(sif_path)
    if actual_sif_sha != img_rec.image_sha256:
        raise RuntimeError(f"SIF SHA-256 mismatch: {actual_sif_sha} != {img_rec.image_sha256}")

    ap_env = env.get("APPTAINER_CONTAINER", "").strip()
    sg_env = env.get("SINGULARITY_CONTAINER", "").strip()
    if ap_env:
        ap_val, ap_src = ap_env, "APPTAINER_CONTAINER"
    elif sg_env:
        ap_val, ap_src = sg_env, "SINGULARITY_CONTAINER"
    else:
        ap_val, ap_src = "", "unavailable"
        if require_slurm:
            raise RuntimeError("Missing APPTAINER_CONTAINER/SINGULARITY_CONTAINER inside allocated Slurm container")

    ov_rec_sha = sha256_file_bytes(overlay_receipt_path)
    if ov_rec_sha != expected_overlay_receipt_sha256:
        raise RuntimeError(f"OverlayBuildReceipt SHA-256 mismatch: {ov_rec_sha} != {expected_overlay_receipt_sha256}")
    ov_rec = OverlayBuildReceipt.model_validate_json(overlay_receipt_path.read_text(encoding="utf-8"))
    actual_so_sha = sha256_file_bytes(overlay_so_path)
    closure_sha, closure_count = verify_scene_closure_manifest(local_scenes_dir, scene_manifest)

    tar_verified = False
    tar_sha_str: str | None = None
    tar_path_str: str | None = None
    if local_scenes_tar_path is not None:
        tar_path_str = str(local_scenes_tar_path.resolve())
        tar_sha_str = sha256_file_bytes(local_scenes_tar_path)
        if tar_sha_str != SCENE_TAR_SHA256:
            raise RuntimeError(f"Local scenes tar SHA-256 mismatch: {tar_sha_str} != {SCENE_TAR_SHA256}")
        tar_verified = True

    if not telemetry.telemetry_ok or telemetry.mem_total_mib is None or telemetry.mem_free_mib is None or telemetry.mem_used_mib is None:
        raise RuntimeError(f"Prelaunch GPU telemetry invalid: {telemetry.error}")
    if telemetry.gpu_uuid != detected_gpu_uuid:
        raise RuntimeError(f"Telemetry UUID {telemetry.gpu_uuid!r} != detected {detected_gpu_uuid!r}")
    profile = select_vram_profile_for_node(gpu_model, telemetry.mem_total_mib, contract.vram_guard_profiles)
    if profile.clearance_status != "phase0_cleared" and not allow_unprobed_vram_profile:
        raise RuntimeError(f"VRAM profile {profile.profile_id} not phase0_cleared ({profile.clearance_status})")
    vram_verdict = evaluate_phase1_vram_guard(
        profile=profile, phase="prelaunch", free_mib=telemetry.mem_free_mib,
        pool_highwater_mib=0.0, pool_highwater_source="prelaunch_zero",
    )
    if not vram_verdict.passed:
        raise RuntimeError(f"Prelaunch Phase 1 VRAM guard failed: {vram_verdict.reasons}")

    slurm_qos = env.get("SLURM_JOB_QOS", "").strip()
    slurm_ctx = SlurmNodeContext(
        hostname=platform.node(),
        slurm_job_id=env.get("SLURM_JOB_ID", "local").strip() or "local",
        slurm_partition=slurm_part or "local",
        slurm_job_qos=slurm_qos,
        slurm_job_qos_source="env" if slurm_qos else "unavailable_verify_via_sacct",
        slurm_nodelist=env.get("SLURM_NODELIST", "local").strip() or "local",
        slurm_restart_count=restart_cnt,
        cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES", "local").strip() or "local",
        tmpdir=str(tmp_p),
        warp_cache_dir=str(xdg_p / "warp"),
        container_image_path=str(sif_path),
        container_image_sha256=actual_sif_sha,
        container_image_sha256_verified=True,
        apptainer_container_env=ap_val,
        apptainer_container_source="APPTAINER_CONTAINER" if ap_src == "APPTAINER_CONTAINER" else (
            "SINGULARITY_CONTAINER" if ap_src == "SINGULARITY_CONTAINER" else "unavailable"
        ),
        container_env_git_commit=container_env_git_commit,
        image_record_path=str(image_record_path.resolve()),
        image_record_sha256=img_rec_sha,
        image_record_image_path=img_rec.image_path,
        image_record_image_sha256=img_rec.image_sha256,
        image_record_git_commit=img_rec.git_commit,
        image_record_build_job_id=img_rec.build_job_id,
    )
    vram_reading = VramReading(
        telemetry_ok=True, source="nvidia-smi", expected_gpu_uuid=detected_gpu_uuid,
        gpu_uuid=telemetry.gpu_uuid, gpu_name=detected_gpu_name, driver_version=detected_driver_version,
        total_mib=telemetry.mem_total_mib, used_mib=telemetry.mem_used_mib, free_mib=telemetry.mem_free_mib,
    )
    phase0_guard = evaluate_stage_resource_guard(
        stage="prelaunch", gpu_model=gpu_model, vram=vram_reading, wp_pool_highwater_mib=0.0
    )
    p0_errs = verify_prelaunch_prerequisites(
        cohort="cu128", gpu_model=gpu_model, detected_arch=detected_arch, detected_gpu_name=detected_gpu_name,
        detected_gpu_uuid=detected_gpu_uuid, warp_runtime=warp_runtime, slurm_ctx=slurm_ctx,
        require_slurm=require_slurm, installed_packages=installed_packages,
        installed_package_record_sha256=installed_package_record_sha256, scene_closure_sha256=closure_sha,
        scene_closure_file_count=closure_count, pre_guard=phase0_guard, overlay_so_sha256=actual_so_sha,
        overlay_abi_version=overlay_abi_version, overlay_compiled_arch=overlay_compiled_arch,
        overlay_cudart_version=overlay_cudart_version, overlay_receipt=ov_rec, overlay_receipt_sha256=ov_rec_sha,
    )
    if p0_errs:
        raise RuntimeError(f"Phase 0 prelaunch prerequisite failure: {p0_errs}")

    if prior_cert_options is not None:
        in_sha_map = {
            c.cell_id: resolve_approved_input_entry(
                input_manifest, scene=c.scene, window=c.window, nworld=c.nworld, steps=c.steps,
                logical_env_ids=c.logical_env_ids,
            ).sha256
            for c in contract.track3b1_cells if c.gpu_model == gpu_model
        }
        snap = verify_and_materialize_prior_cert_receipt(
            options=prior_cert_options, contract=contract, expected_contract_sha256=contract_sha,
            expected_input_manifest_sha256=expected_input_manifest_sha256, expected_scene_closure_sha256=closure_sha,
            gpu_model=gpu_model, consumer_image_sha256=img_rec.image_sha256,
            live_driver_version=detected_driver_version, live_overlay_so_sha256=actual_so_sha,
            artifacts_root=artifacts_root, input_manifest_bundle_sha_by_cell=in_sha_map,
            default_snapshot_root=tmp_p / "verified_prior_preflight_snapshot",
        )
        certified = snap.certified_stages
    else:
        prior_records = [
            Phase1RolloutRecord.model_validate_json(rp.read_text(encoding="utf-8"))
            for rp in (sorted(prior_rollouts_dir.glob("*_record.json")) if (prior_rollouts_dir and prior_rollouts_dir.is_dir()) else [])
        ]
        base_pins = BaseHardwarePins(
            approved_image_sha256=img_rec.image_sha256,
            approved_overlay_so_sha256=actual_so_sha,
            approved_driver_version=detected_driver_version,
        )
        certified, _, _ = certify_completed_ladder_stages_from_disk(
            rollout_records=tuple(prior_records), planned_cells=contract.track3b1_cells,
            planned_edges=contract.track3b1_edges, artifacts_root=artifacts_root,
            gpu_model=gpu_model, base_pins=base_pins, input_manifest=input_manifest,
            scene_root_dir=local_scenes_dir, scene_manifest_path=scene_manifest, kinematic_recomputer=kinematic_recomputer,
        )
    enforce_execution_ladder(certified, target_ladder_stage)

    receipt = VerifiedNodePreflightReceipt(
        contract_sha256=contract_sha, input_manifest_sha256=expected_input_manifest_sha256,
        image_record_sha256=img_rec_sha, image_sha256=img_rec.image_sha256,
        overlay_receipt_sha256=ov_rec_sha, overlay_so_sha256=actual_so_sha,
        scene_closure_sha256=closure_sha, scene_closure_file_count=closure_count,
        local_scenes_tar_sha256_verified=tar_verified, gpu_model=gpu_model, detected_arch=detected_arch,
        detected_sm_count=detected_sm_count, detected_gpu_uuid=detected_gpu_uuid,
        detected_driver_version=detected_driver_version, vram_profile_id=profile.profile_id,
        xdg_cache_home=str(xdg_p), cuda_cache_path=str(cuda_p), xdg_cache_init_entries=xdg_init,
        cuda_cache_init_entries=cuda_init, certified_ladder_stages=tuple(sorted(certified)),
        target_ladder_stage=target_ladder_stage,
    )
    node_prov = Phase1NodeRunProvenance(
        slurm=slurm_ctx, slurm_restart_count_raw=restart_raw, slurm_restart_count_source=restart_src,
        warp_runtime=warp_runtime, installed_packages=installed_packages,
        installed_package_record_sha256=installed_package_record_sha256,
        contract_path=str(contract_path.resolve()), contract_sha256=contract_sha,
        input_manifest_path=str(input_manifest_path.resolve()), input_manifest_sha256=expected_input_manifest_sha256,
        overlay_so_path=str(overlay_so_path.resolve()), overlay_so_sha256=actual_so_sha,
        overlay_receipt_path=str(overlay_receipt_path.resolve()), overlay_receipt_sha256=ov_rec_sha,
        gpu_model=gpu_model, detected_gpu_name=detected_gpu_name,
        detected_arch=detected_arch, detected_sm_count=detected_sm_count, detected_gpu_uuid=detected_gpu_uuid,
        detected_driver_version=detected_driver_version,
        same_driver_stratum_eligible=(detected_driver_version == PHASE1_CONTROLLED_DRIVER_VERSION),
        vram_profile_id=profile.profile_id, xdg_cache_home=str(xdg_p), cuda_cache_path=str(cuda_p),
        xdg_cache_init_entries=xdg_init, cuda_cache_init_entries=cuda_init,
        local_scenes_dir=str(local_scenes_dir.resolve()), scene_closure_sha256=closure_sha,
        scene_closure_file_count=closure_count, local_scenes_tar_path=tar_path_str,
        local_scenes_tar_sha256=tar_sha_str, local_scenes_tar_sha256_verified=tar_verified,
    )
    return receipt, node_prov


def verify_child_worker_against_job_provenance(
    *,
    job_provenance_path: pathlib.Path,
    expected_job_provenance_sha256: str,
    requested_gpu_model: Hpc3GpuModel,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    env: Mapping[str, str],
    detected_gpu_uuid: str,
    require_slurm: bool = True,
) -> Phase1NodeRunProvenance:
    """Fast fail-closed child binding to exact job-verified contract, manifest, model, scenes & overlay (V6-4)."""
    actual_sha = sha256_file_bytes(job_provenance_path)
    if actual_sha != expected_job_provenance_sha256:
        raise RuntimeError(f"Job provenance SHA-256 mismatch: {actual_sha} != {expected_job_provenance_sha256}")
    prov = Phase1NodeRunProvenance.model_validate_json(job_provenance_path.read_text(encoding="utf-8"))
    _, child_rc_raw, child_rc_src = parse_strict_slurm_restart_count(env, require_slurm=require_slurm)
    if child_rc_raw != prov.slurm_restart_count_raw or child_rc_src != prov.slurm_restart_count_source:
        raise RuntimeError(
            f"Child SLURM_RESTART_COUNT provenance mismatch: ({child_rc_raw!r},{child_rc_src!r})!=({prov.slurm_restart_count_raw!r},{prov.slurm_restart_count_source!r})"
        )
    if require_slurm and env.get("SLURM_JOB_ID", "").strip() != prov.slurm.slurm_job_id:
        raise RuntimeError(f"Child SLURM_JOB_ID mismatch vs job provenance {prov.slurm.slurm_job_id}")
    if requested_gpu_model != prov.gpu_model:
        raise RuntimeError(f"Child requested gpu_model {requested_gpu_model!r} != job provenance {prov.gpu_model!r}")
    if GPU_MODEL_EXPECTED_ARCH[requested_gpu_model] != prov.detected_arch:
        raise RuntimeError(
            f"Child expected arch {GPU_MODEL_EXPECTED_ARCH[requested_gpu_model]} != job provenance {prov.detected_arch}"
        )
    if detected_gpu_uuid != prov.detected_gpu_uuid:
        raise RuntimeError(f"Child GPU UUID {detected_gpu_uuid!r} != job provenance {prov.detected_gpu_uuid!r}")
    if expected_contract_sha256 != prov.contract_sha256 or os.path.realpath(contract_path) != os.path.realpath(prov.contract_path):
        raise RuntimeError(f"Child contract binding mismatch vs job provenance ({contract_path})")
    if sha256_file_bytes(contract_path) != prov.contract_sha256:
        raise RuntimeError("Child contract bytes drifted from job provenance SHA-256")
    if (
        expected_input_manifest_sha256 != prov.input_manifest_sha256
        or os.path.realpath(input_manifest_path) != os.path.realpath(prov.input_manifest_path)
    ):
        raise RuntimeError(f"Child input manifest binding mismatch vs job provenance ({input_manifest_path})")
    if sha256_file_bytes(input_manifest_path) != prov.input_manifest_sha256:
        raise RuntimeError("Child input manifest bytes drifted from job provenance SHA-256")
    if os.path.realpath(local_scenes_dir) != os.path.realpath(prov.local_scenes_dir):
        raise RuntimeError(f"Child local_scenes_dir {local_scenes_dir} != job provenance {prov.local_scenes_dir}")
    if os.path.realpath(overlay_so_path) != os.path.realpath(prov.overlay_so_path):
        raise RuntimeError(f"Child overlay_so_path {overlay_so_path} != job provenance {prov.overlay_so_path}")
    if sha256_file_bytes(overlay_so_path) != prov.overlay_so_sha256:
        raise RuntimeError("Child overlay .so bytes drifted from job provenance SHA-256")
    verify_effective_env_cache_isolation(
        env=env,
        expected_xdg_cache_home=pathlib.Path(prov.xdg_cache_home),
        expected_cuda_cache_path=pathlib.Path(prov.cuda_cache_path),
        require_initial_empty=False,
    )
    return prov


def certify_track3b2_job_anchors_once(
    *, contract: Phase1FrozenContract, contract_sha256: str, job_id_logical: str,
    job_prov: Phase1NodeRunProvenance, input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str, preflight_rollouts_dir: pathlib.Path,
    artifacts_root: pathlib.Path, out_path: pathlib.Path,
    scene_root_dir: pathlib.Path | None = None, scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    verified_prior_snapshot: VerifiedPriorSnapshot | None = None,
) -> tuple[Phase1CertifiedJobAnchorsReceipt, str]:
    """Audit all Track 3B-1 preflight anchors for a Track 3B-2 job ONCE and save immutable receipt (V6-5)."""
    job = next(j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical)
    if job.gpu_model != job_prov.gpu_model:
        raise RuntimeError(f"Job {job_id_logical} model {job.gpu_model} != job provenance {job_prov.gpu_model}")
    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    base_pins = BaseHardwarePins(
        approved_image_sha256=job_prov.slurm.container_image_sha256,
        approved_overlay_so_sha256=job_prov.overlay_so_sha256,
        approved_driver_version=job_prov.detected_driver_version,
    )
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    entries: list[Phase1CertifiedAnchorEntry] = []
    seen_cells: set[str] = set()
    for nw in job.nworlds:
        t_specs = [
            s for s in contract.track3b2_trials
            if s.track == "timing" and s.gpu_model == job.gpu_model and s.scene == job.scene and s.nworld == nw
        ]
        for tv in ("ALL_W", "ALL_U", "ALL_PR"):
            cids = {s.preflight_cell_id for s in t_specs if s.timing_variant == tv and s.preflight_cell_id is not None}
            if len(cids) != 1:
                raise RuntimeError(f"Expected 1 preflight anchor for {job_id_logical} n={nw} {tv}, got {cids}")
            cid = next(iter(cids))
            if cid in seen_cells:
                continue
            seen_cells.add(cid)
            cell = cell_by_id[cid]
            if verified_prior_snapshot is not None:
                if cid not in verified_prior_snapshot.cell_snapshots_by_id:
                    raise RuntimeError(f"Preflight anchor {cid} missing from verified prior certification snapshot")
                cs = verified_prior_snapshot.cell_snapshots_by_id[cid]
                entries.append(
                    Phase1CertifiedAnchorEntry(
                        preflight_cell_id=cid, scene=cell.scene, window=cell.window, nworld=cell.nworld,
                        timing_variant=tv, approved_input_bundle_sha256=cs.input_bundle_sha256,
                        verified_trace_npz_rel=cs.trace_rel, verified_trace_npz_sha256=cs.trace_sha256,
                        verified_final_seven_field_sha256=cs.final_seven_field_sha256,
                        verified_t0_state_npz_sha256=cs.t0_state_sha256,
                        verified_t0_eleven_field_sha256=cs.t0_eleven_field_sha256,
                    )
                )
            else:
                ep_pins = resolve_cell_endpoint_pins(base_pins=base_pins, cell=cell, input_manifest=input_manifest)
                rec = Phase1RolloutRecord.model_validate_json((preflight_rollouts_dir / f"{cid}_record.json").read_text(encoding="utf-8"))
                aud = audit_rollout_artifact_from_disk(
                    record=rec, cell=cell, artifacts_root=artifacts_root, pins=ep_pins,
                    scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
                )
                if not aud.passed:
                    raise RuntimeError(f"Preflight anchor {cid} failed on-disk audit: {aud.audit_errors}")
                rel_trace = str(pathlib.Path(aud.trace_npz_path).resolve().relative_to(artifacts_root.resolve()))
                entries.append(
                    Phase1CertifiedAnchorEntry(
                        preflight_cell_id=cid, scene=cell.scene, window=cell.window, nworld=cell.nworld,
                        timing_variant=tv, approved_input_bundle_sha256=ep_pins.approved_input_bundle_sha256,
                        verified_trace_npz_rel=rel_trace, verified_trace_npz_sha256=aud.verified_trace_npz_sha256,
                        verified_final_seven_field_sha256=aud.verified_final_seven_field_sha256,
                        verified_t0_state_npz_sha256=aud.verified_t0_state_npz_sha256,
                        verified_t0_eleven_field_sha256=aud.verified_t0_eleven_field_sha256,
                    )
                )
    receipt = Phase1CertifiedJobAnchorsReceipt(
        job_id_logical=job_id_logical, gpu_model=job.gpu_model, expected_arch=GPU_MODEL_EXPECTED_ARCH[job.gpu_model],
        scene=job.scene, contract_sha256=contract_sha256, input_manifest_sha256=expected_input_manifest_sha256,
        image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
        driver_version=job_prov.detected_driver_version, anchors=tuple(entries),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(receipt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return receipt, sha256_file_bytes(out_path)


def verify_certified_job_anchors_for_child(
    *,
    anchors_path: pathlib.Path,
    expected_anchors_sha256: str,
    job_prov: Phase1NodeRunProvenance,
) -> tuple[Phase1CertifiedJobAnchorsReceipt, dict[str, Phase1CertifiedAnchorEntry]]:
    """O(1) child verification of immutable job-certified Track 3B-1 anchors receipt (V6-5)."""
    actual_sha = sha256_file_bytes(anchors_path)
    if actual_sha != expected_anchors_sha256:
        raise RuntimeError(f"Certified anchors SHA-256 mismatch: {actual_sha} != {expected_anchors_sha256}")
    rec = Phase1CertifiedJobAnchorsReceipt.model_validate_json(anchors_path.read_text(encoding="utf-8"))
    if (
        rec.gpu_model != job_prov.gpu_model
        or rec.expected_arch != GPU_MODEL_EXPECTED_ARCH[job_prov.gpu_model]
        or rec.contract_sha256 != job_prov.contract_sha256
        or rec.input_manifest_sha256 != job_prov.input_manifest_sha256
        or rec.image_sha256 != job_prov.slurm.container_image_sha256
        or rec.overlay_so_sha256 != job_prov.overlay_so_sha256
        or rec.driver_version != job_prov.detected_driver_version
    ):
        raise RuntimeError("Certified job anchors receipt provenance mismatch against job provenance")
    return rec, {a.preflight_cell_id: a for a in rec.anchors}


def derive_approved_timing_pins_from_receipts(
    *,
    contract: Phase1FrozenContract,
    gpu_model: Hpc3GpuModel,
    scene: SceneId,
    nworld: int,
    image_record_path: pathlib.Path,
    expected_image_record_sha256: str,
    overlay_receipt_path: pathlib.Path,
    expected_overlay_receipt_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    preflight_rollouts_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    approved_driver_version: str | None = None,
    scene_root_dir: pathlib.Path | None = None,
    scene_manifest_path: pathlib.Path | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
) -> ApprovedCellTimingPins:
    """Independently derive ApprovedCellTimingPins strictly from frozen input manifest + audited preflight anchors (V6-2)."""
    if sha256_file_bytes(image_record_path) != expected_image_record_sha256:
        raise RuntimeError("ImageRecord SHA-256 mismatch")
    img_rec = ImageRecord.model_validate_json(image_record_path.read_text(encoding="utf-8"))
    if sha256_file_bytes(overlay_receipt_path) != expected_overlay_receipt_sha256:
        raise RuntimeError("OverlayBuildReceipt SHA-256 mismatch")
    ov_rec = OverlayBuildReceipt.model_validate_json(overlay_receipt_path.read_text(encoding="utf-8"))
    if ov_rec.target_arch != GPU_MODEL_EXPECTED_ARCH[gpu_model]:
        raise RuntimeError(f"Overlay receipt arch {ov_rec.target_arch} != expected for {gpu_model}")

    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    win: WindowId = "t350_400_shared" if scene == "sharpa_wave" else "s0_50"
    in_ent = resolve_approved_input_entry(
        input_manifest, scene=scene, window=win, nworld=nworld,
        steps=PHASE1_TIMING_STEPS, logical_env_ids=tuple(range(nworld)),
    )
    in_bundle_path = (artifacts_root / in_ent.rel_path).resolve()
    verify_frozen_input_bundle(
        in_bundle_path, in_ent.sha256, scene=scene, nworld=nworld,
        steps=PHASE1_TIMING_STEPS, expected_logical_env_ids=tuple(range(nworld)),
    )
    driver = contract.controlled_driver_version if approved_driver_version is None else approved_driver_version
    base_pins = BaseHardwarePins(
        approved_image_sha256=img_rec.image_sha256,
        approved_overlay_so_sha256=ov_rec.output_so_sha256,
        approved_driver_version=driver,
    )
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    specs = [
        s for s in contract.track3b2_trials
        if s.track == "timing" and s.gpu_model == gpu_model and s.scene == scene and s.nworld == nworld
    ]
    preflight_shas: dict[str, str] = {}
    preflight_t0_shas: dict[str, str] = {}
    preflight_trace_shas: dict[str, str] = {}
    vram_profile = next(p for p in contract.vram_guard_profiles if p.gpu_model == gpu_model)
    for tv in ("ALL_W", "ALL_U", "ALL_PR"):
        cids = {s.preflight_cell_id for s in specs if s.timing_variant == tv and s.preflight_cell_id is not None}
        if len(cids) != 1:
            raise RuntimeError(f"Expected exactly 1 preflight cell_id for {tv}, got {cids}")
        cid = next(iter(cids))
        cell = cell_by_id[cid]
        ep_pins: EndpointProvenancePins = resolve_cell_endpoint_pins(
            base_pins=base_pins, cell=cell, input_manifest=input_manifest
        )
        rec = Phase1RolloutRecord.model_validate_json((preflight_rollouts_dir / f"{cid}_record.json").read_text(encoding="utf-8"))
        if rec.telemetry_pre.mem_total_mib is not None:
            vram_profile = select_vram_profile_for_node(gpu_model, rec.telemetry_pre.mem_total_mib, contract.vram_guard_profiles)
        audit = audit_rollout_artifact_from_disk(
            record=rec, cell=cell, artifacts_root=artifacts_root, pins=ep_pins,
            scene_root_dir=scene_root_dir, scene_manifest_path=scene_manifest_path, kinematic_recomputer=kinematic_recomputer,
        )
        if not audit.passed:
            raise RuntimeError(f"Track 3B-1 preflight anchor {cid} failed on-disk audit: {audit.audit_errors}")
        preflight_shas[tv] = audit.verified_final_seven_field_sha256
        preflight_t0_shas[tv] = audit.verified_t0_eleven_field_sha256
        preflight_trace_shas[tv] = audit.verified_trace_npz_sha256

    return ApprovedCellTimingPins(
        approved_gpu_model=gpu_model,
        approved_vram_profile=vram_profile,
        approved_image_sha256=img_rec.image_sha256,
        approved_overlay_so_sha256=ov_rec.output_so_sha256,
        approved_input_bundle_rel=in_ent.rel_path,
        approved_input_bundle_sha256=in_ent.sha256,
        approved_driver_version=driver,
        approved_preflight_final_sha_by_variant={
            "ALL_W": preflight_shas["ALL_W"],
            "ALL_U": preflight_shas["ALL_U"],
            "ALL_PR": preflight_shas["ALL_PR"],
        },
        approved_preflight_t0_eleven_field_sha_by_variant={
            "ALL_W": preflight_t0_shas["ALL_W"],
            "ALL_U": preflight_t0_shas["ALL_U"],
            "ALL_PR": preflight_t0_shas["ALL_PR"],
        },
        approved_preflight_trace_sha_by_variant={
            "ALL_W": preflight_trace_shas["ALL_W"],
            "ALL_U": preflight_trace_shas["ALL_U"],
            "ALL_PR": preflight_trace_shas["ALL_PR"],
        },
        approved_checkpoint_rel=in_ent.checkpoint_rel_path,
        approved_checkpoint_sha256=in_ent.checkpoint_sha256,
    )
