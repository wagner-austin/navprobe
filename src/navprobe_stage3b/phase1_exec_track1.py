"""Allocated-node Stage 3B Phase 1 preflight and Track 3B-1 fresh-process single-cell worker (V6-1..V6-5)."""

from __future__ import annotations

import datetime
import os
import pathlib
import platform
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_schema import GPU_MODEL_EXPECTED_ARCH, ArchSm, Hpc3GpuModel
from navprobe_stage3b.phase1_audit import (
    EndpointProvenancePins,
    KinematicRecomputeFn,
    VerifiedRolloutArtifactReceipt,
    audit_rollout_artifact_from_disk,
    compute_final_seven_field_sha256,
    resolve_cell_endpoint_pins,
)
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins, compute_per_frame_min_moving_geom_z_tw
from navprobe_stage3b.phase1_inputs import (
    StateArrayMap,
    compute_eleven_field_state_sha256,
    load_verified_input_manifest,
    resolve_approved_input_entry,
    save_t0_continuation_npz,
    verify_and_load_cell_input_bundle,
)
from navprobe_stage3b.phase1_preflight import (
    VerifiedNodePreflightReceipt, load_and_verify_frozen_contract, sha256_file_bytes,
    verify_allocated_node_preflight_strict, verify_child_worker_against_job_provenance,
)
from navprobe_stage3b.phase1_prior_cert import PriorCertBridgeOptions
from navprobe_stage3b.phase1_runner import (
    capture_gpu_telemetry_snapshot,
    evaluate_phase1_vram_guard,
    select_vram_profile_for_node,
    verify_effective_env_cache_isolation,
)
from navprobe_stage3b.phase1_schema import (
    STAGE3A_T350_CKPT_SHA256,
    TRACKED_SEVEN_FIELDS,
    ExecutionLadderStage,
    Phase1GpuTelemetrySnapshot,
    Phase1NodeRunProvenance,
    Phase1RolloutCellSpec,
    Phase1RolloutRecord,
)
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_verdicts import CommonExecutionHealth, evaluate_common_execution_health
from stage3_pkg.schema import Variant3Id


@dataclass(frozen=True)
class Track1SimRunOutput:
    """Raw outputs returned by Track 1 simulation execution seam before auditing/saving."""

    pre_state: StateArrayMap
    post_state: StateArrayMap
    trace_np: dict[str, Float32Array]
    applied_ctrl_seq: Float32Array
    mj_per_step: NDArray[np.int32]
    wp_per_step: NDArray[np.int32]
    step_cursor: int
    contact_offsets: NDArray[np.int32]
    contact_worldid_flat: NDArray[np.int32]
    contact_geom_flat: NDArray[np.int32]
    body_com_z_kin: NDArray[np.float64]
    min_moving_coll_geom_z_tw: NDArray[np.float64]
    mug_bottom_z_kin: NDArray[np.float64] | None


Track1SimRunFn = Callable[
    [
        Phase1RolloutCellSpec,
        pathlib.Path,
        pathlib.Path,
        pathlib.Path | None,
        pathlib.Path,
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ],
    Track1SimRunOutput,
]


@dataclass(frozen=True)
class Track1WorkerHooks:
    """Explicit DI seam for Track 3B-1 worker so CPU tests drive real control flow without GPU (V6-1, V6-5)."""

    init_gpu_uuid: Callable[[], str]
    query_telemetry: Callable[[str], Phase1GpuTelemetrySnapshot]
    query_pool_highwater: Callable[[], tuple[float, str]]
    run_sim: Track1SimRunFn
    kinematic_recomputer: KinematicRecomputeFn | None = None


def _read_container_git_commit() -> str:
    p = pathlib.Path("/opt/env/GIT_COMMIT")
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def _overlay_variant_for_phase1(variant: str) -> Variant3Id:
    if variant in ("W_eager", "W_graph", "NONE_W"):
        return "W"
    if variant == "U_graph":
        return "U"
    if variant == "PR_graph":
        return "PR"
    raise ValueError(f"Unsupported Phase 1 rollout variant: {variant!r}")


def _live_init_gpu_uuid() -> str:
    import warp as wp

    wp.init()
    return str(getattr(wp.get_device("cuda:0"), "uuid", ""))


def _live_query_pool_highwater() -> tuple[float, str]:
    from navprobe_stage3b.phase0_probe import _query_wp_pool_highwater_mib

    return _query_wp_pool_highwater_mib()


def _live_run_track1_sim(
    cell: Phase1RolloutCellSpec,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    ckpt_path: pathlib.Path | None,
    out_dir: pathlib.Path,
    qpos0: NDArray[np.float32],
    qvel0: NDArray[np.float32],
    ctrl_seq: NDArray[np.float32],
) -> Track1SimRunOutput:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    from stage2_pkg.overlay_abi import GraphObserverState
    from stage2_pkg.overlay_loader import OverlaySession
    from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
    from stage3_pkg.provenance import replay_isolated_cpu_kinematics
    from stage3_pkg.scenes import (
        PureWheelDetObserver,
        capture_continuation_state,
        load_scene_mjmodel,
        restore_continuation_state,
        snapshot_tracked_fields,
    )
    from stage3_pkg.witnesses import compute_body_bottom_z_series, resolve_named_contact_groups

    mjm, _xml_path, spec = load_scene_mjmodel(local_scenes_dir, cell.scene)
    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL if cell.det_mode == "ALL" else mjw.DeterminismType.NONE
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=cell.nworld, nconmax=spec.nconmax, njmax=spec.njmax)
    if ckpt_path is not None:
        with np.load(str(ckpt_path), allow_pickle=False) as cz:
            ckpt_state = {k: np.asarray(cz[k]) for k in cz.files}
        restore_continuation_state(d, ckpt_state, broadcast_nworld=cell.nworld)
        mjw.forward(m, d)
        restore_continuation_state(d, ckpt_state, broadcast_nworld=cell.nworld)
    else:
        d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
    wp.synchronize()
    pre_state = capture_continuation_state(d)

    ov_var = _overlay_variant_for_phase1(cell.variant)
    use_graph = cell.variant != "W_eager"
    sess: OverlaySession | None = None
    pure_obs: PureWheelDetObserver | None = None
    d_step_err: WarpArrayProto | None = None
    d_step_cur: WarpArrayProto | None = None
    d_mj_hist: WarpArrayProto | None = None
    d_wp_hist: WarpArrayProto | None = None
    if ov_var != "W":
        d_step_err, d_step_cur = wp.zeros((1,), dtype=wp.int32), wp.zeros((1,), dtype=wp.int32)
        d_mj_hist, d_wp_hist = wp.zeros((cell.steps,), dtype=wp.int32), wp.zeros((cell.steps,), dtype=wp.int32)
        sess = OverlaySession(
            variant=ov_var, so_path=overlay_so_path,
            observer=GraphObserverState(max_entries=16, d_step_error=d_step_err, d_step_cursor=d_step_cur),
        )
        sess.install()
    else:
        pure_obs = PureWheelDetObserver()
        pure_obs.install()

    try:
        restore_continuation_state(d, pre_state)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, pre_state)
        graph = None
        if use_graph:
            if pure_obs is not None:
                pure_obs.reset_capture_tracking()
            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
                if sess is not None and d_mj_hist is not None and d_wp_hist is not None and d_step_cur is not None:
                    sess.record_step_witness(
                        stream_ptr=int(wp.get_stream("cuda:0").cuda_stream), d_mj_overflow_ptr=int(d.overflow.ptr),
                        nworld=cell.nworld, d_mj_hist_ptr=int(d_mj_hist.ptr), d_wp_hist_ptr=int(d_wp_hist.ptr),
                        d_step_cursor_ptr=int(d_step_cur.ptr), max_steps=cell.steps,
                    )
            graph = cap.graph
            wp.synchronize()
            restore_continuation_state(d, pre_state)
            wp.synchronize()

        post_state = capture_continuation_state(d)
        if d_step_err is not None and d_step_cur is not None and d_mj_hist is not None and d_wp_hist is not None:
            d_step_err.zero_()
            d_step_cur.zero_()
            d_mj_hist.zero_()
            d_wp_hist.zero_()

        trace_lists: dict[str, list[Float32Array]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        applied_ctrls: list[Float32Array] = []
        contact_offsets: list[int] = [0]
        contact_wids: list[NDArray[np.int32]] = []
        contact_geoms: list[NDArray[np.int32]] = []
        mj_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
        wp_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
        for f, arr in snapshot_tracked_fields(d).items():
            trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))

        for s_idx in range(cell.steps):
            d.ctrl.assign(wp.array(ctrl_seq[s_idx], dtype=wp.float32))
            applied_ctrls.append(np.ascontiguousarray(d.ctrl.numpy(), dtype=np.dtype("<f4")))
            d.overflow.zero_()
            if pure_obs is not None:
                pure_obs.reset_step_error()
            if graph is not None:
                wp.capture_launch(graph)
            else:
                mjw.step(m, d)
            wp.synchronize()
            if cell.saves_self_t350_ckpt and (s_idx + 1) == 350:
                np.savez(str(out_dir / f"{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"), allow_pickle=False, **capture_continuation_state(d))
            for f, arr in snapshot_tracked_fields(d).items():
                trace_lists[f].append(np.ascontiguousarray(arr, dtype=np.dtype("<f4")))
            nacon = int(d.nacon.numpy()[0])
            contact_wids.append(np.asarray(d.contact.worldid.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
            contact_geoms.append(np.asarray(d.contact.geom.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
            contact_offsets.append(contact_offsets[-1] + nacon)
            mj_host[s_idx] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            if pure_obs is not None:
                wp_host[s_idx] = pure_obs.read_warp_error_union()

        mj_per_step = np.asarray(d_mj_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_mj_hist is not None else mj_host
        wp_per_step = np.asarray(d_wp_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_wp_hist is not None else wp_host
        step_cur = int(d_step_cur.numpy()[0]) if d_step_cur is not None else cell.steps
    finally:
        if sess is not None:
            sess.uninstall()
        if pure_obs is not None:
            pure_obs.uninstall()

    trace_np: dict[str, Float32Array] = {f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    geom_xpos, geom_xmat, body_z, _ = replay_isolated_cpu_kinematics(mjm, trace_np["qpos"])
    min_geom_tw = compute_per_frame_min_moving_geom_z_tw(
        geom_bodyid=np.asarray(mjm.geom_bodyid, dtype=np.int32),
        geom_contype=np.asarray(mjm.geom_contype, dtype=np.int32),
        geom_conaffinity=np.asarray(mjm.geom_conaffinity, dtype=np.int32),
        geom_type=np.asarray(mjm.geom_type, dtype=np.int32),
        geom_size=np.asarray(mjm.geom_size, dtype=np.float64),
        geom_dataid=np.asarray(mjm.geom_dataid, dtype=np.int32),
        mesh_vert=np.asarray(mjm.mesh_vert, dtype=np.float64),
        mesh_vertadr=np.asarray(mjm.mesh_vertadr, dtype=np.int32),
        mesh_vertnum=np.asarray(mjm.mesh_vertnum, dtype=np.int32),
        geom_xpos=np.asarray(geom_xpos, dtype=np.float64),
        geom_xmat=np.asarray(geom_xmat, dtype=np.float64),
    )
    mug_z_arr: NDArray[np.float64] | None = None
    if cell.scene == "sharpa_wave":
        _ga, _gb, mug_bid = resolve_named_contact_groups(mjm, "sharpa_wave")
        if mug_bid is None:
            raise RuntimeError("Could not resolve mug body ID for sharpa_wave")
        mug_z_arr = np.ascontiguousarray(compute_body_bottom_z_series(mjm, geom_xpos, geom_xmat, mug_bid), dtype=np.dtype("<f8"))
    return Track1SimRunOutput(
        pre_state=pre_state, post_state=post_state, trace_np=trace_np,
        applied_ctrl_seq=np.stack(applied_ctrls, axis=0), mj_per_step=mj_per_step, wp_per_step=wp_per_step,
        step_cursor=step_cur, contact_offsets=np.array(contact_offsets, dtype=np.dtype("<i4")),
        contact_worldid_flat=np.concatenate(contact_wids, axis=0) if contact_wids else np.zeros((0,), dtype=np.dtype("<i4")),
        contact_geom_flat=np.concatenate(contact_geoms, axis=0) if contact_geoms else np.zeros((0, 2), dtype=np.dtype("<i4")),
        body_com_z_kin=np.ascontiguousarray(body_z, dtype=np.dtype("<f8")),
        min_moving_coll_geom_z_tw=min_geom_tw, mug_bottom_z_kin=mug_z_arr,
    )


def default_track1_worker_hooks() -> Track1WorkerHooks:
    return Track1WorkerHooks(
        init_gpu_uuid=_live_init_gpu_uuid,
        query_telemetry=capture_gpu_telemetry_snapshot,
        query_pool_highwater=_live_query_pool_highwater,
        run_sim=_live_run_track1_sim,
    )


def collect_live_node_preflight(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    gpu_model: Hpc3GpuModel,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    image_record_path: pathlib.Path,
    expected_image_record_sha256: str,
    overlay_so_path: pathlib.Path,
    overlay_receipt_path: pathlib.Path,
    expected_overlay_receipt_sha256: str,
    prior_rollouts_dir: pathlib.Path | None,
    artifacts_root: pathlib.Path,
    target_ladder_stage: ExecutionLadderStage,
    local_scenes_tar_path: pathlib.Path | None = None,
    require_slurm: bool = True, require_initial_empty_cache: bool = True,
    allow_unprobed_vram_profile: bool = False,
    prior_cert_options: PriorCertBridgeOptions | None = None,
) -> tuple[VerifiedNodePreflightReceipt, Phase1NodeRunProvenance]:
    """Check initial empty caches BEFORE wp.init(), then query live GPU/Warp/overlay/Slurm identity (V5-4, V6-4)."""
    import warp as wp

    from navprobe_stage3b.build_overlay import inspect_built_overlay_symbols
    from navprobe_stage3b.phase0_probe import (
        _arch_int_to_sm,
        _query_warp_runtime_provenance,
        _read_installed_packages,
    )
    from stage3_pkg.provenance import query_vram_telemetry_strict

    _tmp, _xdg, _cuda, xdg_pre, cuda_pre = verify_effective_env_cache_isolation(
        env=os.environ, require_initial_empty=require_initial_empty_cache
    )
    wp.init()
    dev = wp.get_device("cuda:0")
    gpu_uuid = str(getattr(dev, "uuid", ""))
    gpu_name = str(getattr(dev, "name", ""))
    sm_count = int(getattr(dev, "sm_count", 0))
    detected_arch: ArchSm | None = _arch_int_to_sm(int(getattr(dev, "arch", 0)))
    if detected_arch is None or sm_count <= 0:
        raise RuntimeError(f"Unsupported Warp device arch/SM count: arch={getattr(dev, 'arch', 0)}, sm={sm_count}")

    vram_s = query_vram_telemetry_strict(gpu_uuid)
    if not vram_s.telemetry_ok or not vram_s.driver_version.strip():
        raise RuntimeError(f"Failed to query strict driver/VRAM telemetry: {vram_s.source}")
    tel = capture_gpu_telemetry_snapshot(gpu_uuid)
    ov_abi, ov_arch, ov_cudart = inspect_built_overlay_symbols(overlay_so_path)
    wp_rt = _query_warp_runtime_provenance(ov_cudart)
    installed_pkgs, installed_rec_shas = _read_installed_packages("cu128")

    return verify_allocated_node_preflight_strict(
        contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
        input_manifest_path=input_manifest_path, expected_input_manifest_sha256=expected_input_manifest_sha256,
        gpu_model=gpu_model, detected_arch=detected_arch, detected_sm_count=sm_count,
        detected_gpu_name=gpu_name, detected_gpu_uuid=gpu_uuid, detected_driver_version=vram_s.driver_version,
        telemetry=tel, warp_runtime=wp_rt, installed_packages=installed_pkgs,
        installed_package_record_sha256=installed_rec_shas, env=os.environ,
        local_scenes_dir=local_scenes_dir, scene_manifest=scene_manifest,
        image_record_path=image_record_path, expected_image_record_sha256=expected_image_record_sha256,
        container_env_git_commit=_read_container_git_commit(), overlay_so_path=overlay_so_path,
        overlay_receipt_path=overlay_receipt_path, expected_overlay_receipt_sha256=expected_overlay_receipt_sha256,
        overlay_abi_version=ov_abi, overlay_compiled_arch=ov_arch, overlay_cudart_version=ov_cudart,
        prior_rollouts_dir=prior_rollouts_dir, artifacts_root=artifacts_root,
        target_ladder_stage=target_ladder_stage, local_scenes_tar_path=local_scenes_tar_path,
        pre_init_cache_counts=(xdg_pre, cuda_pre), require_slurm=require_slurm,
        require_initial_empty_cache=require_initial_empty_cache, allow_unprobed_vram_profile=allow_unprobed_vram_profile,
        prior_cert_options=prior_cert_options,
    )


def execute_track3b1_single_cell_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    cell_id: str,
    job_provenance_path: pathlib.Path,
    expected_job_provenance_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    out_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    require_slurm: bool = True,
    hooks: Track1WorkerHooks | None = None,
) -> tuple[Phase1RolloutRecord, VerifiedRolloutArtifactReceipt]:
    """Fresh-process single-cell Track 3B-1 worker stopping BEFORE allocation on failed VRAM/pool guards (V6-1..V6-5)."""
    hk = default_track1_worker_hooks() if hooks is None else hooks
    contract, _ = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    cell_map = {c.cell_id: c for c in contract.track3b1_cells}
    if cell_id not in cell_map:
        raise ValueError(f"Unknown Track 3B-1 cell_id: {cell_id!r}")
    cell: Phase1RolloutCellSpec = cell_map[cell_id]

    gpu_uuid = hk.init_gpu_uuid()
    job_prov = verify_child_worker_against_job_provenance(
        job_provenance_path=job_provenance_path, expected_job_provenance_sha256=expected_job_provenance_sha256,
        requested_gpu_model=cell.gpu_model, contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
        input_manifest_path=input_manifest_path, expected_input_manifest_sha256=expected_input_manifest_sha256,
        local_scenes_dir=local_scenes_dir, overlay_so_path=overlay_so_path,
        env=os.environ, detected_gpu_uuid=gpu_uuid, require_slurm=require_slurm,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{cell.cell_id}_trace.npz"
    t0_path = out_dir / f"{cell.cell_id}_t0_state.npz"
    record_path = out_dir / f"{cell.cell_id}_record.json"
    if trace_path.exists() or record_path.exists() or t0_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Track 3B-1 artifact for {cell.cell_id}")

    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    ent = resolve_approved_input_entry(
        input_manifest, scene=cell.scene, window=cell.window,
        nworld=cell.nworld, steps=cell.steps, logical_env_ids=cell.logical_env_ids,
    )
    proc_uuid = str(uuid.uuid4())
    start_iso = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()

    # V6-1: Prelaunch VRAM, telemetry, and pool-source stop-guard BEFORE model allocation or simulation!
    pre_tel = hk.query_telemetry(gpu_uuid)
    pre_pool_mib, pre_pool_src = hk.query_pool_highwater()
    pre_vg_ok = False
    pre_vg_reason = "pre_telemetry_failed"
    vram_profile = None
    if pre_tel.telemetry_ok and pre_tel.mem_total_mib is not None and pre_tel.mem_free_mib is not None:
        vram_profile = select_vram_profile_for_node(cell.gpu_model, pre_tel.mem_total_mib, contract.vram_guard_profiles)
        pre_vg = evaluate_phase1_vram_guard(
            profile=vram_profile, phase="prelaunch", free_mib=pre_tel.mem_free_mib,
            pool_highwater_mib=pre_pool_mib, pool_highwater_source=pre_pool_src,
        )
        pre_vg_ok = pre_vg.passed
        pre_vg_reason = ";".join(pre_vg.reasons)
    else:
        pre_vg_reason = f"pre_telemetry_failed:{pre_tel.error}"

    if not pre_vg_ok or vram_profile is None:
        fail_rec = Phase1RolloutRecord(
            cell_id=cell.cell_id, process_uuid=proc_uuid, pid=os.getpid(), start_utc_iso=start_iso,
            slurm_job_id=job_prov.slurm.slurm_job_id, hostname=platform.node(), gpu_model=cell.gpu_model,
            expected_arch=GPU_MODEL_EXPECTED_ARCH[cell.gpu_model], detected_arch=job_prov.detected_arch,
            gpu_uuid=gpu_uuid, driver_version=job_prov.detected_driver_version,
            image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
            input_bundle_rel=ent.rel_path, input_bundle_sha256=ent.sha256,
            checkpoint_source=cell.checkpoint_source, checkpoint_npz_rel="", checkpoint_sha256="",
            ladder_stage=cell.ladder_stage, scene=cell.scene, window=cell.window, nworld=cell.nworld,
            steps=cell.steps, variant=cell.variant, trace_npz_rel="", trace_npz_sha256="",
            t0_state_npz_rel="", t0_state_npz_sha256="", final_seven_field_sha256="",
            t0_pre_capture_sha256="", t0_post_restore_sha256="", t0_restore_matched=False,
            step_cursor=0, mj_overflow_union=0, warp_error_union=0, all_finite=False,
            physical_witness_passed=False, wp_pool_highwater_mib=0.0, wp_pool_highwater_source="prelaunch_aborted",
            telemetry_pre=pre_tel, telemetry_post=pre_tel, vram_guard_passed=False,
            passed=False, failure_reason=f"prelaunch_vram_guard_failed:{pre_vg_reason}",
        )
        fail_aud = VerifiedRolloutArtifactReceipt(
            cell_id=cell.cell_id, trace_npz_path="", verified_trace_npz_sha256="",
            verified_input_bundle_sha256=ent.sha256, verified_t0_state_npz_sha256="",
            verified_final_seven_field_sha256="", recomputed_mj_overflow_union=-1, recomputed_warp_error_union=-1,
            recomputed_all_finite=False, recomputed_min_world_contacts=0, recomputed_min_body_com_z_m=None,
            recomputed_min_geom_z_m=None, recomputed_witness_passed=False, passed=False,
            audit_errors=(f"prelaunch_vram_guard_failed:{pre_vg_reason}",),
        )
        record_path.write_text(fail_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (out_dir / f"{cell.cell_id}_audit_receipt.json").write_text(fail_aud.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return fail_rec, fail_aud

    input_bundle_path = (artifacts_root / ent.rel_path).resolve()
    in_ok, in_errs, qpos0, qvel0, ctrl_seq = verify_and_load_cell_input_bundle(
        cell=cell, input_bundle_path=input_bundle_path, expected_sha256=ent.sha256
    )
    if not in_ok or qpos0 is None or qvel0 is None or ctrl_seq is None:
        raise RuntimeError(f"Frozen input bundle invalid for {cell.cell_id}: {in_errs}")

    ckpt_path: pathlib.Path | None = None
    ckpt_rel = ""
    ckpt_sha = ""
    if cell.checkpoint_source == "stage3a_ac59348e":
        ckpt_path = stage3a_t350_ckpt_path.resolve()
        ckpt_sha = sha256_file_bytes(ckpt_path)
        if ckpt_sha != STAGE3A_T350_CKPT_SHA256:
            raise RuntimeError(f"Pinned Stage 3A t350 checkpoint SHA mismatch: {ckpt_sha}")
        if ckpt_path.is_relative_to(artifacts_root.resolve()):
            ckpt_rel = str(ckpt_path.relative_to(artifacts_root.resolve()))
        else:
            staged_ckpt = out_dir / f"{cell.cell_id}_stage3a_t350_ckpt.npz"
            staged_ckpt.write_bytes(ckpt_path.read_bytes())
            ckpt_rel = str(staged_ckpt.resolve().relative_to(artifacts_root.resolve()))
    elif cell.checkpoint_source == "self_n1_t350":
        ckpt_path = (out_dir / f"{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz").resolve()
        ckpt_sha = sha256_file_bytes(ckpt_path)
        ckpt_rel = str(ckpt_path.relative_to(artifacts_root.resolve()))

    sim_out = hk.run_sim(cell, local_scenes_dir, overlay_so_path, ckpt_path, out_dir, qpos0, qvel0, ctrl_seq)

    post_tel = hk.query_telemetry(gpu_uuid)
    pool_mib, pool_src = hk.query_pool_highwater()
    post_vg = evaluate_phase1_vram_guard(
        profile=vram_profile, phase="post_cell",
        free_mib=(post_tel.mem_free_mib if post_tel.mem_free_mib is not None else -1.0),
        pool_highwater_mib=pool_mib, pool_highwater_source=pool_src,
    )
    post_vg_ok = bool(post_tel.telemetry_ok and post_tel.mem_free_mib is not None and post_vg.passed)

    t0_pre_sha = compute_eleven_field_state_sha256(sim_out.pre_state)
    t0_post_sha = compute_eleven_field_state_sha256(sim_out.post_state)
    t0_npz_sha = save_t0_continuation_npz(t0_path, pre_state=sim_out.pre_state, post_state=sim_out.post_state)

    save_map: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        **sim_out.trace_np,
        "logical_env_ids": np.array(cell.logical_env_ids, dtype=np.dtype("<i4")),
        "applied_ctrl_seq": np.ascontiguousarray(sim_out.applied_ctrl_seq, dtype=np.dtype("<f4")),
        "mj_overflow_per_step": np.ascontiguousarray(sim_out.mj_per_step, dtype=np.dtype("<i4")),
        "warp_error_per_step": np.ascontiguousarray(sim_out.wp_per_step, dtype=np.dtype("<i4")),
        "contact_offsets": sim_out.contact_offsets,
        "contact_worldid_flat": sim_out.contact_worldid_flat,
        "contact_geom_flat": sim_out.contact_geom_flat,
        "body_com_z_kin": sim_out.body_com_z_kin,
        "min_moving_coll_geom_z_tw": sim_out.min_moving_coll_geom_z_tw,
    }
    if sim_out.mug_bottom_z_kin is not None:
        save_map["mug_bottom_z_kin"] = sim_out.mug_bottom_z_kin
    np.savez(str(trace_path), allow_pickle=False, **save_map)
    trace_sha = sha256_file_bytes(trace_path)
    final_sha = compute_final_seven_field_sha256(sim_out.trace_np)
    mj_or = int(np.bitwise_or.reduce(sim_out.mj_per_step))
    wp_or = int(np.bitwise_or.reduce(sim_out.wp_per_step))
    all_fin = all(bool(np.all(np.isfinite(sim_out.trace_np[f]))) for f in TRACKED_SEVEN_FIELDS)

    health_v = evaluate_common_execution_health(
        CommonExecutionHealth(
            all_finite=all_fin, t0_state_npz_sha256=t0_npz_sha, t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha),
            mj_overflow_union=mj_or, warp_error_union=wp_or, step_cursor=sim_out.step_cursor,
            expected_steps=cell.steps, pre_telemetry_ok=pre_tel.telemetry_ok, post_telemetry_ok=post_tel.telemetry_ok,
            pre_vram_guard_passed=pre_vg_ok, post_vram_guard_passed=post_vg_ok,
            wp_pool_highwater_source=pool_src, deterministic_preflight_required=False,
            preflight_final_parity_checked=False, preflight_final_unequal_words=0,
        )
    )
    rel_trace = str(trace_path.resolve().relative_to(artifacts_root.resolve()))
    rel_t0 = str(t0_path.resolve().relative_to(artifacts_root.resolve()))
    prelim = Phase1RolloutRecord(
        cell_id=cell.cell_id, process_uuid=proc_uuid, pid=os.getpid(), start_utc_iso=start_iso,
        slurm_job_id=job_prov.slurm.slurm_job_id, hostname=platform.node(), gpu_model=cell.gpu_model,
        expected_arch=GPU_MODEL_EXPECTED_ARCH[cell.gpu_model], detected_arch=job_prov.detected_arch,
        gpu_uuid=gpu_uuid, driver_version=job_prov.detected_driver_version,
        image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
        input_bundle_rel=ent.rel_path, input_bundle_sha256=ent.sha256,
        checkpoint_source=cell.checkpoint_source, checkpoint_npz_rel=ckpt_rel, checkpoint_sha256=ckpt_sha,
        ladder_stage=cell.ladder_stage, scene=cell.scene, window=cell.window, nworld=cell.nworld,
        steps=cell.steps, variant=cell.variant, trace_npz_rel=rel_trace, trace_npz_sha256=trace_sha,
        t0_state_npz_rel=rel_t0, t0_state_npz_sha256=t0_npz_sha, final_seven_field_sha256=final_sha,
        t0_pre_capture_sha256=t0_pre_sha, t0_post_restore_sha256=t0_post_sha,
        t0_restore_matched=(t0_pre_sha == t0_post_sha), step_cursor=sim_out.step_cursor,
        mj_overflow_union=mj_or, warp_error_union=wp_or, all_finite=all_fin,
        physical_witness_passed=True, wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
        telemetry_pre=pre_tel, telemetry_post=post_tel, vram_guard_passed=(pre_vg_ok and post_vg_ok),
        passed=health_v.passed, failure_reason=";".join(health_v.reasons),
    )
    base_pins = BaseHardwarePins(
        approved_image_sha256=job_prov.slurm.container_image_sha256,
        approved_overlay_so_sha256=job_prov.overlay_so_sha256,
        approved_driver_version=job_prov.detected_driver_version,
    )
    ep_pins: EndpointProvenancePins = resolve_cell_endpoint_pins(
        base_pins=base_pins, cell=cell, input_manifest=input_manifest,
        approved_self_t350_ckpt_sha256=(ckpt_sha if cell.checkpoint_source == "self_n1_t350" else None),
    )
    audit = audit_rollout_artifact_from_disk(
        record=prelim, cell=cell, artifacts_root=artifacts_root, pins=ep_pins,
        scene_root_dir=local_scenes_dir, scene_manifest_path=scene_manifest,
        kinematic_recomputer=hk.kinematic_recomputer,
    )
    final_rec = prelim.model_copy(
        update={
            "physical_witness_passed": audit.recomputed_witness_passed,
            "passed": (health_v.passed and audit.passed),
            "failure_reason": ";".join((*health_v.reasons, *audit.audit_errors)),
        }
    )
    record_path.write_text(final_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{cell.cell_id}_audit_receipt.json").write_text(audit.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return final_rec, audit
