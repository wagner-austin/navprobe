"""Allocated-node Track 3B-2 sim prep, per-unit guarded exiting prewarm worker, and job orchestrator (V6-1..V6-5)."""

from __future__ import annotations

import gc
import os
import pathlib
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from navprobe_stage3b.phase1_audit import KinematicRecomputeFn
from navprobe_stage3b.phase1_audit_trials import audit_track3b2_job_from_disk
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    load_verified_input_manifest,
    resolve_approved_input_entry,
)
from navprobe_stage3b.phase1_preflight import (
    certify_track3b2_job_anchors_once,
    load_and_verify_frozen_contract,
    sha256_file_bytes,
    verify_child_worker_against_job_provenance,
)
from navprobe_stage3b.phase1_prior_cert import (
    PriorCertBridgeOptions,
    VerifiedPriorSnapshot,
    verify_and_materialize_prior_cert_receipt,
)
from navprobe_stage3b.phase1_prior_cert_cpu import build_input_bundle_sha_by_cell
from navprobe_stage3b.phase1_runner import (
    capture_gpu_telemetry_snapshot,
    evaluate_phase1_vram_guard,
    inventory_directory,
    select_vram_profile_for_node,
    verify_frozen_input_bundle,
)
from navprobe_stage3b.phase1_schema import (
    PHASE1_TIMING_STEPS,
    STAGE3A_T350_CKPT_SHA256,
    Phase1CacheWarmupRecord,
    Phase1CertifiedJobAnchorsReceipt,
    Phase1GpuTelemetrySnapshot,
    Phase1NodeRunProvenance,
    Phase1Track3b2JobAuditReceipt,
    Phase1Track3b2JobSpec,
    Phase1VramGuardProfile,
    SceneId,
    TimingVariantId,
    WindowId,
)
from navprobe_stage3b.phase1_stats import ApprovedCellTimingPins, CellTimingAggregateVerdict
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto

SubprocessExecFn = Callable[[list[str]], int]
PrewarmUnitFn = Callable[[SceneId, int, TimingVariantId, pathlib.Path, str], None]


@dataclass(frozen=True)
class Track2PrewarmHooks:
    """Explicit DI seam for Track 3B-2 prewarm so CPU tests verify per-unit stop-guards without GPU (V6-1, V6-5)."""

    init_gpu_uuid: Callable[[], str]
    query_telemetry: Callable[[str], Phase1GpuTelemetrySnapshot]
    query_pool_highwater: Callable[[], tuple[float, str]]
    run_prewarm_unit: PrewarmUnitFn


def prepare_trial_sim(
    *,
    local_scenes_dir: pathlib.Path,
    scene: SceneId,
    nworld: int,
    steps: int,
    timing_variant: TimingVariantId,
    stage3a_t350_ckpt_path: pathlib.Path,
    frozen_input_bundle_path: pathlib.Path,
    expected_input_bundle_sha256: str,
) -> tuple[
    MjModelWarpProto,
    MjDataProto,
    np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    str,
]:
    """Load strictly verified frozen raw float32 per-ID inputs & build GPU MjModel/MjData (zero control overwrite)."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    from stage3_pkg.phase_b_schema import parse_timing_variant
    from stage3_pkg.scenes import capture_continuation_state, load_scene_mjmodel, restore_continuation_state

    verify_frozen_input_bundle(
        frozen_input_bundle_path, expected_input_bundle_sha256,
        scene=scene, nworld=nworld, steps=steps, expected_logical_env_ids=tuple(range(nworld)),
    )
    with np.load(str(frozen_input_bundle_path), allow_pickle=False) as iz:
        qpos0 = np.ascontiguousarray(iz["qpos0"])
        qvel0 = np.ascontiguousarray(iz["qvel0"])
        ctrl_seq = np.ascontiguousarray(iz["ctrl_seq"])

    det_mode, _var = parse_timing_variant(timing_variant)
    mjm, _xml, spec = load_scene_mjmodel(local_scenes_dir, scene)
    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL if det_mode == "ALL" else mjw.DeterminismType.NONE
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=spec.nconmax, njmax=spec.njmax)
    if scene == "sharpa_wave":
        if sha256_file_bytes(stage3a_t350_ckpt_path) != STAGE3A_T350_CKPT_SHA256:
            raise RuntimeError(f"Pinned t350 checkpoint SHA mismatch: {stage3a_t350_ckpt_path}")
        with np.load(str(stage3a_t350_ckpt_path), allow_pickle=False) as cz:
            ckpt_state = {k: np.asarray(cz[k]) for k in cz.files}
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
        mjw.forward(m, d)
        restore_continuation_state(d, ckpt_state, broadcast_nworld=nworld)
    else:
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
    wp.synchronize()
    init_state = capture_continuation_state(d)
    return m, d, ctrl_seq, init_state, expected_input_bundle_sha256


def build_live_prewarm_hooks(
    *,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
) -> Track2PrewarmHooks:
    def _init_gpu() -> str:
        import warp as wp

        wp.init()
        return str(getattr(wp.get_device("cuda:0"), "uuid", ""))

    def _query_pool() -> tuple[float, str]:
        from navprobe_stage3b.phase0_probe import _query_wp_pool_highwater_mib

        return _query_wp_pool_highwater_mib()

    def _run_unit(scene: SceneId, nw: int, tv_lit: TimingVariantId, in_path: pathlib.Path, in_sha: str) -> None:
        import mujoco_warp as mjw
        import warp as wp

        from stage2_pkg.overlay_loader import OverlaySession
        from stage3_pkg.phase_b_schema import parse_timing_variant
        from stage3_pkg.scenes import restore_continuation_state

        _det, var = parse_timing_variant(tv_lit)
        m, d, _ctrl, init_state, _ = prepare_trial_sim(
            local_scenes_dir=local_scenes_dir, scene=scene, nworld=nw, steps=PHASE1_TIMING_STEPS,
            timing_variant=tv_lit, stage3a_t350_ckpt_path=stage3a_t350_ckpt_path,
            frozen_input_bundle_path=in_path, expected_input_bundle_sha256=in_sha,
        )
        sess = OverlaySession(variant=var, so_path=overlay_so_path, observer=None) if var != "W" else None
        if sess is not None:
            sess.install()
        try:
            mjw.step(m, d)
            wp.synchronize()
            restore_continuation_state(d, init_state)
            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
            wp.capture_launch(cap.graph)
            wp.synchronize()
        finally:
            if sess is not None:
                sess.uninstall()
        del m, d
        gc.collect()

    return Track2PrewarmHooks(
        init_gpu_uuid=_init_gpu,
        query_telemetry=capture_gpu_telemetry_snapshot,
        query_pool_highwater=_query_pool,
        run_prewarm_unit=_run_unit,
    )


def run_track3b2_prewarm_subprocess_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    job_id_logical: str,
    job_provenance_path: pathlib.Path,
    expected_job_provenance_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    artifacts_root: pathlib.Path,
    out_path: pathlib.Path,
    require_slurm: bool = True,
    hooks: Track2PrewarmHooks | None = None,
    subprocess_exec: SubprocessExecFn | None = None,
) -> Phase1CacheWarmupRecord:
    """Live prewarm delegates to sequential fresh child processes per unit (v3-a5); hooks keeps unit-test DI."""
    if hooks is None:
        from navprobe_stage3b.phase1_prewarm_isolated import orchestrate_track3b2_prewarm_isolated

        wrec, _manifest = orchestrate_track3b2_prewarm_isolated(
            contract_path=contract_path,
            expected_contract_sha256=expected_contract_sha256,
            job_id_logical=job_id_logical,
            job_provenance_path=job_provenance_path,
            expected_job_provenance_sha256=expected_job_provenance_sha256,
            input_manifest_path=input_manifest_path,
            expected_input_manifest_sha256=expected_input_manifest_sha256,
            local_scenes_dir=local_scenes_dir,
            overlay_so_path=overlay_so_path,
            stage3a_t350_ckpt_path=stage3a_t350_ckpt_path,
            artifacts_root=artifacts_root,
            out_path=out_path,
            require_slurm=require_slurm,
            subprocess_exec=subprocess_exec,
        )
        return wrec
    hk = hooks
    contract, _ = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    job = next(j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical)
    gpu_uuid = hk.init_gpu_uuid()
    job_prov = verify_child_worker_against_job_provenance(
        job_provenance_path=job_provenance_path, expected_job_provenance_sha256=expected_job_provenance_sha256,
        requested_gpu_model=job.gpu_model, contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
        input_manifest_path=input_manifest_path, expected_input_manifest_sha256=expected_input_manifest_sha256,
        local_scenes_dir=local_scenes_dir, overlay_so_path=overlay_so_path,
        env=os.environ, detected_gpu_uuid=gpu_uuid, require_slurm=require_slurm,
    )
    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    win: WindowId = "t350_400_shared" if job.scene == "sharpa_wave" else "s0_50"

    t0 = time.perf_counter()
    completed_units = 0
    max_pool_mib = 0.0
    last_pool_src = "prelaunch_zero"
    failure_reason = ""
    vram_profile = None

    for nw in job.nworlds:
        ent = resolve_approved_input_entry(
            input_manifest, scene=job.scene, window=win, nworld=nw,
            steps=PHASE1_TIMING_STEPS, logical_env_ids=tuple(range(nw)),
        )
        in_path = (artifacts_root / ent.rel_path).resolve()
        for tv in ("NONE_W", "ALL_W", "ALL_U", "ALL_PR"):
            tv_lit: TimingVariantId = tv
            pre_tel = hk.query_telemetry(gpu_uuid)
            if not pre_tel.telemetry_ok or pre_tel.mem_total_mib is None or pre_tel.mem_free_mib is None:
                failure_reason = f"prewarm_pre_telemetry_failed:n{nw}_{tv_lit}:{pre_tel.error}"
                break
            if vram_profile is None:
                vram_profile = select_vram_profile_for_node(job.gpu_model, pre_tel.mem_total_mib, contract.vram_guard_profiles)
            pre_pool_mib, pre_pool_src = hk.query_pool_highwater()
            pre_v = evaluate_phase1_vram_guard(
                profile=vram_profile, phase="prelaunch", free_mib=pre_tel.mem_free_mib,
                pool_highwater_mib=pre_pool_mib, pool_highwater_source=pre_pool_src,
            )
            if not pre_v.passed:
                last_pool_src = pre_v.pool_highwater_source
                failure_reason = f"prewarm_pre_guard_failed:n{nw}_{tv_lit}:{';'.join(pre_v.reasons)}"
                break

            hk.run_prewarm_unit(job.scene, nw, tv_lit, in_path, ent.sha256)
            completed_units += 1

            post_tel = hk.query_telemetry(gpu_uuid)
            post_pool_mib, post_pool_src = hk.query_pool_highwater()
            max_pool_mib = max(max_pool_mib, post_pool_mib)
            last_pool_src = post_pool_src
            post_v = evaluate_phase1_vram_guard(
                profile=vram_profile, phase="post_cell",
                free_mib=(post_tel.mem_free_mib if post_tel.mem_free_mib is not None else -1.0),
                pool_highwater_mib=post_pool_mib, pool_highwater_source=post_pool_src,
            )
            if not post_tel.telemetry_ok or post_tel.mem_free_mib is None or not post_v.passed:
                failure_reason = f"prewarm_post_guard_failed:n{nw}_{tv_lit}:{';'.join(post_v.reasons)}"
                break
        if failure_reason:
            break

    elapsed = time.perf_counter() - t0
    xdg_files, _ = inventory_directory(pathlib.Path(job_prov.xdg_cache_home))
    cuda_files, cuda_bytes = inventory_directory(pathlib.Path(job_prov.cuda_cache_path))
    rec = Phase1CacheWarmupRecord(
        slurm_job_id=job_prov.slurm.slurm_job_id, hostname=platform.node(), gpu_model=job.gpu_model,
        gpu_uuid=gpu_uuid, xdg_cache_home=job_prov.xdg_cache_home, cuda_cache_path=job_prov.cuda_cache_path,
        xdg_cache_init_entries=job_prov.xdg_cache_init_entries, cuda_cache_init_entries=job_prov.cuda_cache_init_entries,
        warmup_elapsed_s=round(elapsed, 4), covered_specs=job.prewarm_specs,
        completed_unit_count=completed_units, post_warmup_xdg_files=xdg_files,
        post_warmup_cuda_cache_files=cuda_files, post_warmup_cuda_cache_bytes=cuda_bytes,
        max_wp_pool_highwater_mib=max_pool_mib, wp_pool_highwater_source=last_pool_src,
        passed=(failure_reason == ""), failure_reason=failure_reason,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return rec


def _default_subprocess_exec(cmd: list[str]) -> int:
    return int(subprocess.run(cmd, check=False).returncode)


def build_approved_cell_timing_pins_from_job_anchors(
    *,
    job: Phase1Track3b2JobSpec,
    vram_profile: Phase1VramGuardProfile,
    anchors_rec: Phase1CertifiedJobAnchorsReceipt,
    input_manifest: FrozenInputManifest,
) -> dict[int, ApprovedCellTimingPins]:
    """Build per-nworld ApprovedCellTimingPins from certified job anchors & verified input manifest (V8-1)."""
    pins_by_nw: dict[int, ApprovedCellTimingPins] = {}
    win_job: WindowId = "t350_400_shared" if job.scene == "sharpa_wave" else "s0_50"
    for nw in job.nworlds:
        nw_ancs = [a for a in anchors_rec.anchors if a.nworld == nw]
        in_ent_nw = resolve_approved_input_entry(
            input_manifest, scene=job.scene, window=win_job, nworld=nw,
            steps=PHASE1_TIMING_STEPS, logical_env_ids=tuple(range(nw)),
        )
        pins_by_nw[nw] = ApprovedCellTimingPins(
            approved_gpu_model=job.gpu_model,
            approved_vram_profile=vram_profile,
            approved_image_sha256=anchors_rec.image_sha256,
            approved_overlay_so_sha256=anchors_rec.overlay_so_sha256,
            approved_input_bundle_rel=in_ent_nw.rel_path,
            approved_input_bundle_sha256=nw_ancs[0].approved_input_bundle_sha256,
            approved_driver_version=anchors_rec.driver_version,
            approved_preflight_final_sha_by_variant={a.timing_variant: a.verified_final_seven_field_sha256 for a in nw_ancs},
            approved_preflight_t0_eleven_field_sha_by_variant={a.timing_variant: a.verified_t0_eleven_field_sha256 for a in nw_ancs},
            approved_preflight_trace_sha_by_variant={a.timing_variant: a.verified_trace_npz_sha256 for a in nw_ancs},
            approved_checkpoint_rel=in_ent_nw.checkpoint_rel_path,
            approved_checkpoint_sha256=in_ent_nw.checkpoint_sha256,
        )
    return pins_by_nw


def execute_track3b2_job_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    job_id_logical: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    image_record_path: pathlib.Path,
    expected_image_record_sha256: str,
    overlay_so_path: pathlib.Path,
    overlay_receipt_path: pathlib.Path,
    expected_overlay_receipt_sha256: str,
    stage3a_t350_ckpt_path: pathlib.Path,
    preflight_rollouts_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    out_dir: pathlib.Path,
    local_scenes_tar_path: pathlib.Path | None = None,
    require_slurm: bool = True,
    allow_unprobed_vram_profile: bool = False,
    subprocess_exec: SubprocessExecFn | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
    prior_cert_options: PriorCertBridgeOptions | None = None,
) -> tuple[bool, Phase1Track3b2JobAuditReceipt | None, tuple[CellTimingAggregateVerdict, ...]]:
    """Parent orchestrator (NEVER calls wp.init!): preflight -> certify anchors ONCE -> prewarm -> isolated trials -> full disk audit."""
    contract, contract_sha = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    j_matches = [j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical]
    if len(j_matches) != 1:
        raise ValueError(f"Unknown job_id_logical: {job_id_logical!r}")
    job = j_matches[0]
    input_manifest, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    runner = _default_subprocess_exec if subprocess_exec is None else subprocess_exec
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Job-start preflight in exiting subprocess
    prov_path = out_dir / f"{job.job_id_logical}_job_provenance.json"
    if not prov_path.is_file():
        pf_cmd = [
            sys.executable, "-m", "navprobe_stage3b.phase1_cli", "--mode", "preflight-node-check",
            "--frozen-contract-json", str(contract_path), "--expected-contract-sha256", expected_contract_sha256,
            "--gpu-model", job.gpu_model, "--target-ladder-stage", "ladder_timing",
            "--local-scenes-dir", str(local_scenes_dir), "--scene-manifest", str(scene_manifest),
            "--image-record", str(image_record_path), "--expected-image-record-sha256", expected_image_record_sha256,
            "--overlay-so", str(overlay_so_path), "--overlay-receipt", str(overlay_receipt_path),
            "--expected-overlay-receipt-sha256", expected_overlay_receipt_sha256,
            "--input-manifest", str(input_manifest_path), "--expected-input-manifest-sha256", expected_input_manifest_sha256,
            "--prior-rollouts-dir", str(preflight_rollouts_dir), "--artifacts-root", str(artifacts_root),
            "--out", str(prov_path),
        ]
        if local_scenes_tar_path is not None:
            pf_cmd.extend(["--local-scenes-tar", str(local_scenes_tar_path)])
        if prior_cert_options is not None:
            pf_cmd.extend([
                "--prior-cert-receipt", str(prior_cert_options.receipt_path),
                "--expected-prior-cert-receipt-sha256", prior_cert_options.expected_receipt_sha256,
            ])
            if prior_cert_options.expected_producer_image_sha256 is not None:
                pf_cmd.extend([
                    "--expected-prior-cert-producer-image-sha256",
                    prior_cert_options.expected_producer_image_sha256,
                ])
            if prior_cert_options.reviewed_image_bridge is not None:
                pf_cmd.extend([
                    "--bridge-source-image-sha256", prior_cert_options.reviewed_image_bridge.source_image_sha256,
                    "--bridge-reason", prior_cert_options.reviewed_image_bridge.bridge_reason,
                ])
                for extra_src in prior_cert_options.reviewed_image_bridge.additional_source_image_sha256s:
                    pf_cmd.extend(["--bridge-additional-source-image-sha256", extra_src])
        if not require_slurm:
            pf_cmd.append("--no-require-slurm")
        if allow_unprobed_vram_profile:
            pf_cmd.append("--allow-unprobed-vram-profile")
        if runner(pf_cmd) != 0 or not prov_path.is_file():
            return False, None, ()
    prov_sha = sha256_file_bytes(prov_path)
    job_prov = Phase1NodeRunProvenance.model_validate_json(prov_path.read_text(encoding="utf-8"))

    verified_snap: VerifiedPriorSnapshot | None = None
    if prior_cert_options is not None:
        in_sha_map = build_input_bundle_sha_by_cell(contract, job.gpu_model, input_manifest)
        verified_snap = verify_and_materialize_prior_cert_receipt(
            options=prior_cert_options, contract=contract, expected_contract_sha256=contract_sha,
            expected_input_manifest_sha256=expected_input_manifest_sha256,
            expected_scene_closure_sha256=job_prov.scene_closure_sha256,
            gpu_model=job.gpu_model, consumer_image_sha256=job_prov.slurm.container_image_sha256,
            live_driver_version=job_prov.detected_driver_version, live_overlay_so_sha256=job_prov.overlay_so_sha256,
            artifacts_root=artifacts_root, input_manifest_bundle_sha_by_cell=in_sha_map,
            default_snapshot_root=out_dir / "_verified_prior_snapshot",
        )

    # 2. V6-5: Certify Track 3B-1 preflight anchors ONCE per job (avoids 576x per-child kinematic re-audits!)
    anchors_path = out_dir / f"{job.job_id_logical}_certified_anchors.json"
    anchors_rec, anchors_sha = certify_track3b2_job_anchors_once(
        contract=contract, contract_sha256=contract_sha, job_id_logical=job.job_id_logical,
        job_prov=job_prov, input_manifest_path=input_manifest_path,
        expected_input_manifest_sha256=expected_input_manifest_sha256,
        preflight_rollouts_dir=preflight_rollouts_dir, artifacts_root=artifacts_root,
        out_path=anchors_path, scene_root_dir=local_scenes_dir, scene_manifest_path=scene_manifest,
        kinematic_recomputer=kinematic_recomputer, verified_prior_snapshot=verified_snap,
    )

    # 3. Prewarm in dedicated exiting child subprocess
    warmup_out = out_dir / f"{job.job_id_logical}_warmup.json"
    warmup_cmd = [
        sys.executable, "-m", "navprobe_stage3b.phase1_cli", "--mode", "run-track3b2-prewarm",
        "--frozen-contract-json", str(contract_path), "--expected-contract-sha256", expected_contract_sha256,
        "--job-id-logical", job.job_id_logical, "--job-provenance-json", str(prov_path),
        "--expected-job-provenance-sha256", prov_sha,
        "--input-manifest", str(input_manifest_path), "--expected-input-manifest-sha256", expected_input_manifest_sha256,
        "--local-scenes-dir", str(local_scenes_dir), "--overlay-so", str(overlay_so_path),
        "--stage3a-t350-ckpt", str(stage3a_t350_ckpt_path), "--artifacts-root", str(artifacts_root),
        "--out", str(warmup_out),
    ]
    if not require_slurm:
        warmup_cmd.append("--no-require-slurm")
    if runner(warmup_cmd) != 0:
        return False, None, ()

    # 4. Fresh-process isolated single-trial children bound to immutable job_provenance + certified_anchors!
    job_trials = tuple(t for t in contract.track3b2_trials if t.job_id_logical == job.job_id_logical)
    trials_flat_dir = out_dir / "trials"
    trials_flat_dir.mkdir(parents=True, exist_ok=True)
    for ts in job_trials:
        trial_out = trials_flat_dir / f"{ts.trial_spec_id}.json"
        cmd = [
            sys.executable, "-m", "navprobe_stage3b.phase1_cli", "--mode", "run-track3b2-single-trial",
            "--frozen-contract-json", str(contract_path), "--expected-contract-sha256", expected_contract_sha256,
            "--trial-spec-id", ts.trial_spec_id, "--job-provenance-json", str(prov_path),
            "--expected-job-provenance-sha256", prov_sha,
            "--certified-anchors-json", str(anchors_path), "--expected-certified-anchors-sha256", anchors_sha,
            "--input-manifest", str(input_manifest_path), "--expected-input-manifest-sha256", expected_input_manifest_sha256,
            "--local-scenes-dir", str(local_scenes_dir), "--overlay-so", str(overlay_so_path),
            "--stage3a-t350-ckpt", str(stage3a_t350_ckpt_path), "--artifacts-root", str(artifacts_root),
            "--out", str(trial_out),
        ]
        if not require_slurm:
            cmd.append("--no-require-slurm")
        if runner(cmd) != 0:
            return False, None, ()

    # 5. V6-3/V7-3/V7-4/V8-1: Full end-of-job on-disk audit across ALL timing, CUPTI, and observe artifacts!
    input_man_job, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    vram_prof = next(p for p in contract.vram_guard_profiles if p.profile_id == job_prov.vram_profile_id)
    anchor_root = verified_snap.snapshot_root if verified_snap is not None else artifacts_root
    anchor_trace_by_cid: dict[str, pathlib.Path] = {
        anc.preflight_cell_id: (anchor_root / anc.verified_trace_npz_rel).resolve()
        for anc in anchors_rec.anchors
    }
    pins_by_nw = build_approved_cell_timing_pins_from_job_anchors(
        job=job, vram_profile=vram_prof, anchors_rec=anchors_rec, input_manifest=input_man_job,
    )
    cell_verdicts, t_auds, c_auds, o_auds, audit_errs = audit_track3b2_job_from_disk(
        job=job, job_trial_specs=job_trials, trials_dir=trials_flat_dir,
        artifacts_root=artifacts_root, pins_by_nworld=pins_by_nw, anchor_trace_by_cell_id=anchor_trace_by_cid,
    )
    for ver in cell_verdicts:
        (out_dir / f"timing_verdict_{job.gpu_model}_{job.scene}_n{ver.nworld}.json").write_text(
            ver.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    job_audit = Phase1Track3b2JobAuditReceipt(
        job_id_logical=job.job_id_logical, gpu_model=job.gpu_model, scene=job.scene,
        timing_trials_audited=len(t_auds), timing_trials_passed=sum(1 for r in t_auds if r.passed),
        cupti_trials_audited=len(c_auds), cupti_trials_passed=sum(1 for r in c_auds if r.passed),
        observe_trials_audited=len(o_auds), observe_trials_passed=sum(1 for r in o_auds if r.passed),
        all_cells_timing_valid=all(v.valid for v in cell_verdicts),
        passed=(len(audit_errs) == 0), errors=tuple(audit_errs),
    )
    (out_dir / f"{job.job_id_logical}_job_audit_receipt.json").write_text(
        job_audit.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return job_audit.passed, job_audit, cell_verdicts
