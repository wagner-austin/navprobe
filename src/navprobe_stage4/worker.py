"""Fresh-process single-cell Stage 4 GPU benchmark worker (imports Warp/MuJoCo-Warp lazily inside live run)."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import uuid

import numpy as np

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    evaluate_dual_vram_guard,
    limits_for_host,
    verify_isolated_cell_caches,
)
from navprobe_stage4.overlay import OverlayPRSession, PureWheelObserver, WarpArrayLike
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    verify_expected_stack_preflight,
    verify_imported_module_under_root,
    verify_live_runtime_assertions,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    TRACKED_SEVEN_FIELDS,
    ExpectedStackPins,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4FailureReceipt,
)
from navprobe_stage4.witness import (
    SCENE_XML_REL,
    compute_cpu_kinematic_witnesses,
    compute_final_seven_field_sha256,
    evaluate_physical_witness,
    verify_and_load_frozen_input_bundle,
    verify_eleven_field_restore_exact,
    verify_scene_closure_manifest,
)


def _read_loaded_cuda_nvrtc_maps() -> tuple[str, ...]:
    maps_path = pathlib.Path("/proc/self/maps")
    if not maps_path.is_file():
        return ()
    found: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        p = parts[-1]
        low = p.lower()
        if any(tok in low for tok in ("libcuda", "libnvrtc", "libcudart", "warp.so", "libwarp_det_overlay")):
            found.add(p)
    return tuple(sorted(found))


def _fmt_ver_tuple(ver: object) -> str:
    if isinstance(ver, tuple) and len(ver) >= 2:
        return ".".join(str(x) for x in ver)
    if isinstance(ver, str):
        return ver
    return ""


def _capture_eleven_fields(d: object) -> dict[str, Float32Array]:
    out: dict[str, Float32Array] = {}
    for fname in CONTINUATION_ELEVEN_FIELDS:
        arr = np.ascontiguousarray(getattr(d, fname).numpy())
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"MjData.{fname}: expected <f4, got {arr.dtype}")
        out[fname] = arr.copy()
    return out


def _restore_eleven_fields(d: object, state: dict[str, Float32Array]) -> None:
    import warp as wp

    for fname in CONTINUATION_ELEVEN_FIELDS:
        dst = getattr(d, fname)
        dst_dtype = getattr(dst, "dtype", wp.float32)
        dst.assign(wp.array(state[fname], dtype=dst_dtype))
    getattr(d, "overflow").zero_()


def _snapshot_seven_fields(d: object) -> dict[str, Float32Array]:
    out: dict[str, Float32Array] = {}
    for fname in TRACKED_SEVEN_FIELDS:
        arr = np.ascontiguousarray(getattr(d, fname).numpy())
        if arr.dtype != np.dtype("<f4"):
            raise ValueError(f"MjData.{fname}: expected <f4, got {arr.dtype}")
        out[fname] = arr.copy()
    return out


def _extract_effective_model_options(
    mjm: object, det_mode_str: str, nconmax: int, njmax: int
) -> tuple[dict[str, str | int | float | bool], str]:
    opt = getattr(mjm, "opt")
    grav = [float(x) for x in np.asarray(getattr(opt, "gravity"), dtype=np.float64).tolist()]
    info: dict[str, str | int | float | bool] = {
        "timestep": float(getattr(opt, "timestep")),
        "gravity_x": grav[0],
        "gravity_y": grav[1],
        "gravity_z": grav[2],
        "iterations": int(getattr(opt, "iterations")),
        "ls_iterations": int(getattr(opt, "ls_iterations")),
        "tolerance": float(getattr(opt, "tolerance")),
        "ls_tolerance": float(getattr(opt, "ls_tolerance")),
        "cone": int(getattr(opt, "cone")),
        "solver": int(getattr(opt, "solver")),
        "integrator": int(getattr(opt, "integrator")),
        "jacobian": int(getattr(opt, "jacobian")),
        "nq": int(getattr(mjm, "nq")),
        "nv": int(getattr(mjm, "nv")),
        "nu": int(getattr(mjm, "nu")),
        "nbody": int(getattr(mjm, "nbody")),
        "ngeom": int(getattr(mjm, "ngeom")),
        "nsensordata": int(getattr(mjm, "nsensordata")),
        "nconmax": int(nconmax),
        "njmax": int(njmax),
        "deterministic_mode": det_mode_str,
    }
    raw = json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return info, hashlib.sha256(raw).hexdigest()


def run_single_cell_live(
    *,
    cell: Stage4CellSpec,
    pins: ExpectedStackPins,
    contract_path: pathlib.Path,
    expected_contract_sha256: str | None,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> Stage4CellRecord:
    """Execute one fresh-process Stage 4 cell with strict pre-init and post-init provenance verification."""
    start_iso = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
    t_wall0 = time.monotonic()
    proc_uuid = str(uuid.uuid4())
    limits = limits_for_host(cell.host)
    if limits.gpu_uuid != pins.gpu_uuid:
        raise ValueError(f"Expected GPU UUID {pins.gpu_uuid} != host limit UUID {limits.gpu_uuid}")

    out_dir.mkdir(parents=True, exist_ok=True)
    phase: str = "preflight"
    completed_steps: int = 0
    raw_rollout_rel: str | None = None
    t0_rel_saved: str | None = None

    try:
        # 1. Strict pre-init stack, staged harness, module-origin, tree-hash, contract, and cache checks
        preflight_rec = verify_expected_stack_preflight(
            cell_id=cell.cell_id,
            pins=pins,
            assets_root=assets_root,
            contract_path=contract_path,
            expected_contract_sha256=expected_contract_sha256,
            harness_root=harness_root,
            harness_manifest_path=harness_manifest_path,
        )
        preflight_path = out_dir / f"{cell.cell_id}_preflight_receipt.json"
        preflight_bytes = (preflight_rec.model_dump_json(indent=2) + "\n").encode("utf-8")
        preflight_path.write_bytes(preflight_bytes)
        preflight_sha = hashlib.sha256(preflight_bytes).hexdigest()

        xdg_p, cuda_p, xdg_init, cuda_init = verify_isolated_cell_caches(
            os.environ, scratch_root=scratch_root, require_initial_empty=True
        )

        # 2. Verify 194-file scene closure and frozen input bundle
        scenes_root = assets_root / "scenes_root"
        scene_closure_sha, _ = verify_scene_closure_manifest(scenes_root, assets_root / "scene_closure_manifest.json")
        inputs_bundle = verify_and_load_frozen_input_bundle(
            assets_root / cell.input_bundle_rel, cell.input_bundle_sha256,
            scene=cell.scene, nworld=cell.nworld, steps=cell.steps,
        )

        # 3. Pre-launch telemetry & dual VRAM guard
        tel_pre = capture_gpu_telemetry(pins.gpu_uuid)
        vram_pre = evaluate_dual_vram_guard(
            limits=limits, phase="prelaunch", telemetry=tel_pre,
            wp_pool_highwater_mib=0.0, wp_pool_highwater_source="prelaunch_zero",
        )
        if not vram_pre.passed:
            raise RuntimeError(f"Pre-launch VRAM guard failed on {cell.host}: {vram_pre.reasons}")

        # 4. Lazy GPU imports + module-origin verification + mandatory live runtime assertions BEFORE simulation!
        phase = "gpu_init"
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        from warp._src import context as wp_ctx

        venv_root = pathlib.Path(sys.prefix).resolve()
        for mod_name, mod_obj in (("warp", wp), ("mujoco_warp", mjw), ("mujoco", mujoco), ("numpy", np)):
            verify_imported_module_under_root(getattr(mod_obj, "__file__", None), venv_root, mod_name)

        wp.config.mode = "release"
        wp.config.enable_backward = False
        wp.config.verify_cuda = False
        wp.init()
        dev = wp.get_device("cuda:0")
        live_uuid = str(getattr(dev, "uuid", ""))
        gpu_arch = f"sm_{int(getattr(dev, 'arch', 0))}"
        gpu_name = str(getattr(dev, "name", ""))

        drv_res = subprocess.run(
            ["nvidia-smi", f"--id={pins.gpu_uuid}", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        live_drv = drv_res.stdout.strip().splitlines()[0].strip()
        tk_int = int(wp_ctx.runtime.core.wp_cuda_toolkit_version())
        nvrtc_ver = _fmt_ver_tuple(wp_ctx.get_nvrtc_version()) if hasattr(wp_ctx, "get_nvrtc_version") else ""
        loaded_maps = _read_loaded_cuda_nvrtc_maps()
        verify_live_runtime_assertions(
            pins=pins, live_gpu_uuid=live_uuid, live_gpu_arch=gpu_arch, live_driver_version=live_drv,
            live_toolkit_version=tk_int, live_nvrtc_version=nvrtc_ver, loaded_maps=loaded_maps,
        )

        # 5. Load pinned XML model with sparse Jacobian and deterministic mode
        phase = "capture_restore"
        mjm = mujoco.MjModel.from_xml_path(str(scenes_root / SCENE_XML_REL[cell.scene]))
        mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
        mjd = mujoco.MjData(mjm)
        if int(mjm.nkey) > 0:
            mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
        mujoco.mj_forward(mjm, mjd)

        det_mode_str = "NONE" if cell.variant == "NONE_W" else "ALL"
        eff_opts, eff_opts_sha = _extract_effective_model_options(mjm, det_mode_str, cell.nconmax, cell.njmax)
        m = mjw.put_model(mjm)
        m.opt.deterministic = mjw.DeterminismType.ALL if det_mode_str == "ALL" else mjw.DeterminismType.NONE
        d = mjw.put_data(mjm, mjd, nworld=cell.nworld, nconmax=cell.nconmax, njmax=cell.njmax)

        d.qpos.assign(wp.array(inputs_bundle.qpos0, dtype=wp.float32))
        d.qvel.assign(wp.array(inputs_bundle.qvel0, dtype=wp.float32))
        d.ctrl.assign(wp.array(inputs_bundle.ctrl_seq[0], dtype=wp.float32))
        mjw.forward(m, d)
        wp.synchronize()
        pre_state = _capture_eleven_fields(d)

        # 6. Install PR overlay or pure-wheel observer
        t_cap0 = time.monotonic()
        sess: OverlayPRSession | None = None
        pure_obs: PureWheelObserver | None = None
        d_step_err: WarpArrayLike | None = None
        d_step_cur: WarpArrayLike | None = None
        d_mj_hist: WarpArrayLike | None = None
        d_wp_hist: WarpArrayLike | None = None
        overlay_abi: int | None = None
        overlay_sha_actual: str | None = None

        if cell.variant == "ALL_PR":
            if pins.overlay_so_staged_rel is None or pins.overlay_so_sha256 is None:
                raise ValueError(f"{cell.cell_id}: ALL_PR requires pinned overlay .so")
            d_step_err = wp.zeros((1,), dtype=wp.int32)
            d_step_cur = wp.zeros((1,), dtype=wp.int32)
            d_mj_hist = wp.zeros((cell.steps,), dtype=wp.int32)
            d_wp_hist = wp.zeros((cell.steps,), dtype=wp.int32)
            sess = OverlayPRSession(
                so_path=assets_root / pins.overlay_so_staged_rel,
                expected_so_sha256=pins.overlay_so_sha256,
                d_step_error=d_step_err,
            )
            sess.install()
            overlay_abi = sess.overlay.abi_version
            overlay_sha_actual = sess.overlay.so_sha256
        else:
            pure_obs = PureWheelObserver()
            pure_obs.install()

        try:
            _restore_eleven_fields(d, pre_state)
            mjw.step(m, d)
            wp.synchronize()
            _restore_eleven_fields(d, pre_state)

            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
                if sess is not None and d_mj_hist is not None and d_wp_hist is not None and d_step_cur is not None:
                    sess.record_step_witness(
                        stream_ptr=int(wp.get_stream("cuda:0").cuda_stream),
                        d_mj_overflow_ptr=int(d.overflow.ptr),
                        nworld=cell.nworld,
                        d_mj_hist_ptr=int(d_mj_hist.ptr),
                        d_wp_hist_ptr=int(d_wp_hist.ptr),
                        d_step_cursor_ptr=int(d_step_cur.ptr),
                        max_steps=cell.steps,
                    )
            graph = cap.graph
            wp.synchronize()
            _restore_eleven_fields(d, pre_state)
            wp.synchronize()
            t_cap_s = time.monotonic() - t_cap0

            post_state = _capture_eleven_fields(d)
            t0_path = out_dir / f"{cell.cell_id}_t0_state.npz"
            np.savez(
                str(t0_path),
                pre_qpos=pre_state["qpos"], pre_qvel=pre_state["qvel"], pre_qacc=pre_state["qacc"],
                pre_qfrc_smooth=pre_state["qfrc_smooth"], pre_qfrc_constraint=pre_state["qfrc_constraint"],
                pre_qacc_warmstart=pre_state["qacc_warmstart"], pre_ctrl=pre_state["ctrl"],
                pre_time=pre_state["time"], pre_qfrc_applied=pre_state["qfrc_applied"],
                pre_xfrc_applied=pre_state["xfrc_applied"], pre_sensordata=pre_state["sensordata"],
                post_qpos=post_state["qpos"], post_qvel=post_state["qvel"], post_qacc=post_state["qacc"],
                post_qfrc_smooth=post_state["qfrc_smooth"], post_qfrc_constraint=post_state["qfrc_constraint"],
                post_qacc_warmstart=post_state["qacc_warmstart"], post_ctrl=post_state["ctrl"],
                post_time=post_state["time"], post_qfrc_applied=post_state["qfrc_applied"],
                post_xfrc_applied=post_state["xfrc_applied"], post_sensordata=post_state["sensordata"],
            )
            t0_rel_saved = t0_path.name

            t0_matched, t0_pre_sha, t0_post_sha, t0_diff = verify_eleven_field_restore_exact(
                pre_state, post_state, scene=cell.scene, nworld=cell.nworld
            )
            if not t0_matched:
                raise RuntimeError(f"11-field restore mismatch on {cell.cell_id}: differing={t0_diff}")

            if d_step_err is not None and d_step_cur is not None and d_mj_hist is not None and d_wp_hist is not None:
                d_step_err.zero_()
                d_step_cur.zero_()
                d_mj_hist.zero_()
                d_wp_hist.zero_()

            # 7. Graph replay rollout recording raw native arrays
            phase = "rollout"
            t_roll0 = time.monotonic()
            trace_lists: dict[str, list[Float32Array]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
            for f, arr in _snapshot_seven_fields(d).items():
                trace_lists[f].append(arr)

            applied_ctrls: list[Float32Array] = []
            contact_offsets: list[int] = [0]
            contact_wids: list[Int32Array] = []
            contact_geoms: list[Int32Array] = []
            nefc_per_step = np.zeros((cell.steps, cell.nworld), dtype=np.dtype("<i4"))
            nacon_per_step = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
            mj_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
            wp_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))

            for s_idx in range(cell.steps):
                d.ctrl.assign(wp.array(inputs_bundle.ctrl_seq[s_idx], dtype=wp.float32))
                ctrl_now = np.ascontiguousarray(d.ctrl.numpy())
                if ctrl_now.dtype != np.dtype("<f4"):
                    raise ValueError(f"d.ctrl dtype {ctrl_now.dtype} != <f4")
                applied_ctrls.append(ctrl_now.copy())
                d.overflow.zero_()
                if pure_obs is not None:
                    pure_obs.reset_step_error()
                wp.capture_launch(graph)
                wp.synchronize()

                for f, arr in _snapshot_seven_fields(d).items():
                    trace_lists[f].append(arr)
                nacon = int(d.nacon.numpy()[0])
                nacon_per_step[s_idx] = nacon
                nefc_per_step[s_idx] = np.asarray(d.nefc.numpy(), dtype=np.dtype("<i4"))
                contact_wids.append(np.asarray(d.contact.worldid.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
                contact_geoms.append(np.asarray(d.contact.geom.numpy(), dtype=np.dtype("<i4"))[:nacon].copy())
                contact_offsets.append(contact_offsets[-1] + nacon)
                mj_host[s_idx] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
                if pure_obs is not None:
                    wp_host[s_idx] = pure_obs.read_warp_error_union()
                completed_steps = s_idx + 1

            t_roll_s = time.monotonic() - t_roll0
            mj_per_step: Int32Array = (
                np.asarray(d_mj_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_mj_hist is not None else mj_host
            )
            wp_per_step: Int32Array = (
                np.asarray(d_wp_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_wp_hist is not None else wp_host
            )
            step_cur = int(d_step_cur.numpy()[0]) if d_step_cur is not None else cell.steps
        finally:
            if sess is not None:
                sess.uninstall()
            if pure_obs is not None:
                pure_obs.uninstall()

        # 8. Post-cell Warp pool highwater + telemetry + runtime maps
        pool_mib = 0.0
        pool_src = "unavailable"
        if hasattr(wp, "get_mempool_used_mem_high"):
            pool_mib = float(int(wp.get_mempool_used_mem_high(dev))) / (1024.0 * 1024.0)
            pool_src = "wp.get_mempool_used_mem_high"
        tel_post = capture_gpu_telemetry(pins.gpu_uuid)
        vram_post = evaluate_dual_vram_guard(
            limits=limits, phase="post_cell", telemetry=tel_post,
            wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
        )

        rt_prov = RuntimeProvenanceRecord(
            python_executable=sys.executable, python_version=sys.version.splitlines()[0], hostname=platform.node(),
            gpu_uuid=live_uuid, gpu_name=gpu_name, gpu_arch=gpu_arch, driver_version=live_drv,
            warp_version=importlib.metadata.version("warp-lang"), warp_cuda_toolkit_version=tk_int,
            warp_nvrtc_version=nvrtc_ver, warp_config_mode=str(wp.config.mode),
            warp_config_enable_backward=bool(wp.config.enable_backward),
            warp_config_verify_cuda=bool(wp.config.verify_cuda),
            mujoco_version=importlib.metadata.version("mujoco"),
            mujoco_warp_version=importlib.metadata.version("mujoco-warp"),
            numpy_version=importlib.metadata.version("numpy"),
            loaded_cuda_nvrtc_maps=_read_loaded_cuda_nvrtc_maps(),
            overlay_so_sha256=overlay_sha_actual, overlay_abi_version=overlay_abi,
            effective_model_options_sha256=eff_opts_sha, effective_model_options=eff_opts,
        )

        # 9. DURABLY SAVE raw rollout arrays BEFORE CPU kinematics can raise!
        trace_np: dict[str, Float32Array] = {f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
        wflat = np.concatenate(contact_wids, axis=0) if contact_wids else np.zeros((0,), dtype=np.dtype("<i4"))
        gflat = np.concatenate(contact_geoms, axis=0) if contact_geoms else np.zeros((0, 2), dtype=np.dtype("<i4"))
        offs = np.asarray(contact_offsets, dtype=np.dtype("<i4"))
        applied_ctrl_arr = np.stack(applied_ctrls, axis=0)
        lids_arr = np.asarray(inputs_bundle.logical_env_ids, dtype=np.dtype("<i4"))

        raw_path = out_dir / f"{cell.cell_id}_raw_rollout.npz"
        np.savez(
            str(raw_path),
            qpos=trace_np["qpos"], qvel=trace_np["qvel"], qacc=trace_np["qacc"],
            qfrc_smooth=trace_np["qfrc_smooth"], qfrc_constraint=trace_np["qfrc_constraint"],
            qacc_warmstart=trace_np["qacc_warmstart"], sensordata=trace_np["sensordata"],
            logical_env_ids=lids_arr, applied_ctrl_seq=applied_ctrl_arr,
            mj_overflow_per_step=mj_per_step, warp_error_per_step=wp_per_step,
            nefc_per_step=nefc_per_step, nacon_per_step=nacon_per_step,
            contact_offsets=offs, contact_worldid_flat=wflat, contact_geom_flat=gflat,
        )
        raw_rollout_rel = raw_path.name

        # 10. CPU MuJoCo 4.1.0 kinematic + tactile witness evaluation
        phase = "cpu_witness"
        min_world_cum = min(int(np.count_nonzero(wflat == w)) for w in range(cell.nworld))
        kin = compute_cpu_kinematic_witnesses(scenes_root, cell.scene, trace_np["qpos"])
        phys_verdict = evaluate_physical_witness(
            scene=cell.scene, witness_scope=cell.witness_scope, logical_env_ids=inputs_bundle.logical_env_ids,
            fields=trace_np, saved_bcom=kin.body_com_z_kin, saved_mgeom=kin.min_moving_coll_geom_z_tw,
            saved_mug_z=kin.mug_bottom_z_kin, recomputed=kin, min_world_cum_contacts=min_world_cum,
        )

        # 11. Write complete trace.npz + record.json (and remove temporary raw_rollout only after trace.npz is durable)
        phase = "save_record"
        trace_path = out_dir / f"{cell.cell_id}_trace.npz"
        rec_path = out_dir / f"{cell.cell_id}_record.json"
        if kin.mug_bottom_z_kin is not None:
            np.savez(
                str(trace_path),
                qpos=trace_np["qpos"], qvel=trace_np["qvel"], qacc=trace_np["qacc"],
                qfrc_smooth=trace_np["qfrc_smooth"], qfrc_constraint=trace_np["qfrc_constraint"],
                qacc_warmstart=trace_np["qacc_warmstart"], sensordata=trace_np["sensordata"],
                logical_env_ids=lids_arr, applied_ctrl_seq=applied_ctrl_arr,
                mj_overflow_per_step=mj_per_step, warp_error_per_step=wp_per_step,
                nefc_per_step=nefc_per_step, nacon_per_step=nacon_per_step,
                contact_offsets=offs, contact_worldid_flat=wflat, contact_geom_flat=gflat,
                body_com_z_kin=kin.body_com_z_kin, min_moving_coll_geom_z_tw=kin.min_moving_coll_geom_z_tw,
                mug_bottom_z_kin=kin.mug_bottom_z_kin,
            )
        else:
            np.savez(
                str(trace_path),
                qpos=trace_np["qpos"], qvel=trace_np["qvel"], qacc=trace_np["qacc"],
                qfrc_smooth=trace_np["qfrc_smooth"], qfrc_constraint=trace_np["qfrc_constraint"],
                qacc_warmstart=trace_np["qacc_warmstart"], sensordata=trace_np["sensordata"],
                logical_env_ids=lids_arr, applied_ctrl_seq=applied_ctrl_arr,
                mj_overflow_per_step=mj_per_step, warp_error_per_step=wp_per_step,
                nefc_per_step=nefc_per_step, nacon_per_step=nacon_per_step,
                contact_offsets=offs, contact_worldid_flat=wflat, contact_geom_flat=gflat,
                body_com_z_kin=kin.body_com_z_kin, min_moving_coll_geom_z_tw=kin.min_moving_coll_geom_z_tw,
            )
        raw_path.unlink(missing_ok=True)

        trace_sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        t0_sha = hashlib.sha256(t0_path.read_bytes()).hexdigest()
        final_seven_sha = compute_final_seven_field_sha256(trace_np)
        mj_union = int(np.bitwise_or.reduce(mj_per_step)) if mj_per_step.size > 0 else 0
        wp_union = int(np.bitwise_or.reduce(wp_per_step)) if wp_per_step.size > 0 else 0

        fail_reasons: list[str] = []
        if step_cur != cell.steps:
            fail_reasons.append(f"step_cursor_{step_cur}!={cell.steps}")
        if mj_union != 0:
            fail_reasons.append(f"mj_overflow_union={mj_union}")
        if wp_union != 0:
            fail_reasons.append(f"warp_error_union={wp_union}")
        if not phys_verdict.passed:
            fail_reasons.append(f"physical_witness_failed:{phys_verdict.errors}")
        if not vram_post.passed:
            fail_reasons.append(f"vram_post_failed:{vram_post.reasons}")

        end_iso = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        record = Stage4CellRecord(
            cell_id=cell.cell_id, execution_order=cell.execution_order, execution_phase=cell.execution_phase,
            stack_id=cell.stack_id, host=cell.host, scene_key=cell.scene_key, scene=cell.scene,
            window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant, repeat=cell.repeat,
            process_uuid=proc_uuid, pid=os.getpid(), start_utc_iso=start_iso, end_utc_iso=end_iso,
            elapsed_wall_s=time.monotonic() - t_wall0, compile_and_capture_wall_s=t_cap_s, rollout_wall_s=t_roll_s,
            input_bundle_sha256=inputs_bundle.bundle_sha256, scene_closure_sha256=scene_closure_sha,
            contract_sha256=preflight_rec.contract_sha256,
            harness_source_manifest_sha256=preflight_rec.harness_source_manifest_sha256,
            preflight_receipt_rel=preflight_path.name, preflight_receipt_sha256=preflight_sha,
            xdg_cache_home=str(xdg_p), cuda_cache_path=str(cuda_p),
            xdg_cache_init_entries=xdg_init, cuda_cache_init_entries=cuda_init,
            trace_npz_rel=trace_path.name, trace_npz_sha256=trace_sha,
            t0_state_npz_rel=t0_path.name, t0_state_npz_sha256=t0_sha,
            t0_pre_capture_eleven_field_sha256=t0_pre_sha, t0_post_restore_eleven_field_sha256=t0_post_sha,
            t0_restore_matched=t0_matched, final_seven_field_sha256=final_seven_sha,
            step_cursor=step_cur, mj_overflow_union=mj_union, warp_error_union=wp_union,
            all_finite=phys_verdict.all_finite, runtime_provenance=rt_prov, physical_witness=phys_verdict,
            telemetry_pre=tel_pre, telemetry_post=tel_post, vram_pre=vram_pre, vram_post=vram_post,
            passed=(len(fail_reasons) == 0), failure_reason=";".join(fail_reasons),
        )
        rec_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return record
    except Exception as exc:
        f_phase = phase if phase in ("preflight", "gpu_init", "capture_restore", "rollout", "cpu_witness", "save_record") else "preflight"
        f_rec = Stage4FailureReceipt.model_validate_json(json.dumps({
            "cell_id": cell.cell_id,
            "execution_order": cell.execution_order,
            "host": cell.host,
            "stack_id": cell.stack_id,
            "failed_phase": f_phase,
            "completed_steps": completed_steps,
            "raw_rollout_npz_rel": raw_rollout_rel,
            "t0_state_npz_rel": t0_rel_saved,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "failed_utc_iso": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        }))
        (out_dir / f"{cell.cell_id}_failure_receipt.json").write_text(
            f_rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Stage 4 fresh-process GPU cell.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, default=None)
    ap.add_argument("--harness-root", type=pathlib.Path, required=True)
    ap.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--cell-id", type=str, required=True)
    ap.add_argument("--scratch-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    raw = json.loads(args.contract.read_text(encoding="utf-8"))
    cell_raw = next((c for c in raw["planned_cells"] if c["cell_id"] == args.cell_id), None)
    if cell_raw is None:
        raise ValueError(f"Unknown cell_id {args.cell_id!r} in {args.contract}")
    cell = Stage4CellSpec.model_validate_json(json.dumps(cell_raw))
    pins = extract_expected_stack_pins(raw, cell.stack_id)

    rec = run_single_cell_live(
        cell=cell, pins=pins, contract_path=args.contract,
        expected_contract_sha256=args.expected_contract_sha256,
        harness_root=args.harness_root, harness_manifest_path=args.harness_manifest,
        scratch_root=args.scratch_root, assets_root=args.assets_root, out_dir=args.out_dir,
    )
    print(
        f"CELL_DONE {rec.cell_id} passed={rec.passed} elapsed={rec.elapsed_wall_s:.2f}s "
        f"cap={rec.compile_and_capture_wall_s:.2f}s roll={rec.rollout_wall_s:.2f}s "
        f"final7={rec.final_seven_field_sha256[:12]} fail={rec.failure_reason or 'none'}"
    )
    return 0 if rec.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
