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
from navprobe_harness.cache_store import persist_cache_snapshot, verify_isolated_caches
from navprobe_harness.overlay import OverlayPRSession
from navprobe_harness.staging import verify_module_under_root
from navprobe_harness.warp_hooks import WarpArrayLike
from navprobe_harness.wheel_observer import PureWheelObserver

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.guards import (
    capture_gpu_telemetry,
    evaluate_dual_vram_guard,
    limits_for_host,
)
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    verify_expected_stack_preflight,
    verify_live_runtime_assertions,
)
from navprobe_stage4.rollout_io import (
    RawRolloutBundle,
    build_partial_bundle,
    persist_and_finalize_rollout,
    save_complete_trace_npz,
    save_t0_state_npz,
    write_failure_receipt,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    TRACKED_SEVEN_FIELDS,
    ExpectedStackPins,
    GpuTelemetrySnapshot,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    SCENE_XML_REL,
    KinematicWitnessArrays,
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
        dst.assign(wp.array(state[fname], dtype=getattr(dst, "dtype", wp.float32)))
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
        "timestep": float(getattr(opt, "timestep")), "gravity_x": grav[0], "gravity_y": grav[1], "gravity_z": grav[2],
        "iterations": int(getattr(opt, "iterations")), "ls_iterations": int(getattr(opt, "ls_iterations")),
        "tolerance": float(getattr(opt, "tolerance")), "ls_tolerance": float(getattr(opt, "ls_tolerance")),
        "cone": int(getattr(opt, "cone")), "solver": int(getattr(opt, "solver")),
        "integrator": int(getattr(opt, "integrator")), "jacobian": int(getattr(opt, "jacobian")),
        "nq": int(getattr(mjm, "nq")), "nv": int(getattr(mjm, "nv")), "nu": int(getattr(mjm, "nu")),
        "nbody": int(getattr(mjm, "nbody")), "ngeom": int(getattr(mjm, "ngeom")),
        "nsensordata": int(getattr(mjm, "nsensordata")), "nconmax": int(nconmax), "njmax": int(njmax),
        "deterministic_mode": det_mode_str,
    }
    return info, hashlib.sha256(json.dumps(info, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def run_single_cell_live(
    *,
    cell: Stage4CellSpec,
    pins: ExpectedStackPins,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    harness_root: pathlib.Path,
    harness_manifest_path: pathlib.Path,
    expected_harness_manifest_sha256: str,
    scratch_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_dir: pathlib.Path,
) -> Stage4CellRecord:
    """Execute one fresh-process Stage 4 cell with strict pre-init and post-init provenance verification."""
    start_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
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
    boundary_receipt_written = False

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
            expected_harness_manifest_sha256=expected_harness_manifest_sha256,
        )
        preflight_path = out_dir / f"{cell.cell_id}_preflight_receipt.json"
        preflight_bytes = (preflight_rec.model_dump_json(indent=2) + "\n").encode("utf-8")
        preflight_path.write_bytes(preflight_bytes)
        preflight_sha = hashlib.sha256(preflight_bytes).hexdigest()

        xdg_p, cuda_p, xdg_init, cuda_init, xdg_pre_sha, cuda_pre_sha, cache_run_id = verify_isolated_caches(
            os.environ,
            scratch_root=scratch_root,
            expected_host=cell.host,
            expected_cohort_id=cell.cache_cohort_id,
            cache_role=cell.cache_role,
        )
        xdg_pre_rec = persist_cache_snapshot(
            cache_dir=xdg_p, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_xdg_leaves.tsv"
        )
        cuda_pre_rec = persist_cache_snapshot(
            cache_dir=cuda_p, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_cuda_leaves.tsv"
        )
        if (xdg_pre_rec.entries, xdg_pre_rec.tree_sha256) != (xdg_init, xdg_pre_sha) or (
            cuda_pre_rec.entries, cuda_pre_rec.tree_sha256
        ) != (cuda_init, cuda_pre_sha):
            raise RuntimeError(f"Pre-init cache mutated during snapshot on {cell.cell_id}")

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
            verify_module_under_root(getattr(mod_obj, "__file__", None), venv_root, mod_name)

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
            save_t0_state_npz(t0_path, pre_state, post_state)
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

            # 7-10. Graph replay rollout -> immediate durable raw_rollout.npz -> post-cell telemetry -> CPU witness
            trace_lists: dict[str, list[Float32Array]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
            applied_ctrls: list[Float32Array] = []
            contact_offsets: list[int] = [0]
            contact_wids: list[Int32Array] = []
            contact_geoms: list[Int32Array] = []
            nefc_per_step = np.zeros((cell.steps, cell.nworld), dtype=np.dtype("<i4"))
            nacon_per_step = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
            mj_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
            wp_host = np.zeros((cell.steps,), dtype=np.dtype("<i4"))
            lids_arr = np.asarray(inputs_bundle.logical_env_ids, dtype=np.dtype("<i4"))
            t_roll_s = 0.0
            step_cur = cell.steps

            def _run_rollout() -> tuple[RawRolloutBundle, int]:
                nonlocal completed_steps, t_roll_s, step_cur
                t_roll0 = time.monotonic()
                for f, arr in _snapshot_seven_fields(d).items():
                    trace_lists[f].append(arr)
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
                mj_ps: Int32Array = (
                    np.asarray(d_mj_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_mj_hist is not None else mj_host
                )
                wp_ps: Int32Array = (
                    np.asarray(d_wp_hist.numpy(), dtype=np.dtype("<i4")).copy() if d_wp_hist is not None else wp_host
                )
                step_cur = int(d_step_cur.numpy()[0]) if d_step_cur is not None else cell.steps
                bundle = RawRolloutBundle(
                    trace_np={f: np.stack(trace_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS},
                    logical_env_ids=lids_arr,
                    applied_ctrl_seq=np.stack(applied_ctrls, axis=0),
                    mj_overflow_per_step=mj_ps,
                    warp_error_per_step=wp_ps,
                    nefc_per_step=nefc_per_step,
                    nacon_per_step=nacon_per_step,
                    contact_offsets=np.asarray(contact_offsets, dtype=np.dtype("<i4")),
                    contact_worldid_flat=(
                        np.concatenate(contact_wids, axis=0) if contact_wids else np.zeros((0,), dtype=np.dtype("<i4"))
                    ),
                    contact_geom_flat=(
                        np.concatenate(contact_geoms, axis=0)
                        if contact_geoms
                        else np.zeros((0, 2), dtype=np.dtype("<i4"))
                    ),
                )
                return bundle, completed_steps

            def _build_partial() -> tuple[RawRolloutBundle | None, int]:
                if completed_steps <= 0:
                    return None, 0
                return (
                    build_partial_bundle(
                        completed_steps=completed_steps, trace_lists=trace_lists, applied_ctrls=applied_ctrls,
                        mj_host=mj_host, wp_host=wp_host, nefc_per_step=nefc_per_step, nacon_per_step=nacon_per_step,
                        contact_offsets=contact_offsets, contact_wids=contact_wids, contact_geoms=contact_geoms,
                        lids_arr=lids_arr,
                    ),
                    completed_steps,
                )

            def _post_telemetry() -> tuple[GpuTelemetrySnapshot, VramGuardVerdict, RuntimeProvenanceRecord]:
                pool_mib = 0.0
                pool_src = "unavailable"
                if hasattr(wp, "get_mempool_used_mem_high"):
                    pool_mib = float(int(wp.get_mempool_used_mem_high(dev))) / (1024.0 * 1024.0)
                    pool_src = "wp.get_mempool_used_mem_high"
                t_post = capture_gpu_telemetry(pins.gpu_uuid)
                v_post = evaluate_dual_vram_guard(
                    limits=limits, phase="post_cell", telemetry=t_post,
                    wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
                )
                prov = RuntimeProvenanceRecord(
                    python_executable=sys.executable, python_version=sys.version.splitlines()[0],
                    hostname=platform.node(), gpu_uuid=live_uuid, gpu_name=gpu_name, gpu_arch=gpu_arch,
                    driver_version=live_drv, warp_version=importlib.metadata.version("warp-lang"),
                    warp_cuda_toolkit_version=tk_int, warp_nvrtc_version=nvrtc_ver,
                    warp_config_mode=str(wp.config.mode),
                    warp_config_enable_backward=bool(wp.config.enable_backward),
                    warp_config_verify_cuda=bool(wp.config.verify_cuda),
                    mujoco_version=importlib.metadata.version("mujoco"),
                    mujoco_warp_version=importlib.metadata.version("mujoco-warp"),
                    numpy_version=importlib.metadata.version("numpy"),
                    loaded_cuda_nvrtc_maps=_read_loaded_cuda_nvrtc_maps(),
                    overlay_so_sha256=overlay_sha_actual, overlay_abi_version=overlay_abi,
                    effective_model_options_sha256=eff_opts_sha, effective_model_options=eff_opts,
                )
                return t_post, v_post, prov

            def _cpu_witness(b: RawRolloutBundle) -> KinematicWitnessArrays:
                return compute_cpu_kinematic_witnesses(scenes_root, cell.scene, b.trace_np["qpos"])

            try:
                bundle, (tel_post, vram_post, rt_prov), kin, raw_path = persist_and_finalize_rollout(
                    cell=cell, out_dir=out_dir, t0_rel_saved=t0_rel_saved,
                    rollout_fn=_run_rollout, partial_builder_fn=_build_partial,
                    post_telemetry_fn=_post_telemetry, cpu_witness_fn=_cpu_witness,
                )
            except Exception:
                boundary_receipt_written = True
                raise
            raw_rollout_rel = raw_path.name
        finally:
            if sess is not None:
                sess.uninstall()
            if pure_obs is not None:
                pure_obs.uninstall()

        # 11. Physical witness verdict + complete trace.npz + record.json
        phase = "cpu_witness"
        min_world_cum = min(int(np.count_nonzero(bundle.contact_worldid_flat == w)) for w in range(cell.nworld))
        phys_verdict = evaluate_physical_witness(
            scene=cell.scene, witness_scope=cell.witness_scope, logical_env_ids=inputs_bundle.logical_env_ids,
            fields=bundle.trace_np, saved_bcom=kin.body_com_z_kin, saved_mgeom=kin.min_moving_coll_geom_z_tw,
            saved_mug_z=kin.mug_bottom_z_kin, recomputed=kin, min_world_cum_contacts=min_world_cum,
        )

        phase = "save_record"
        trace_path = out_dir / f"{cell.cell_id}_trace.npz"
        rec_path = out_dir / f"{cell.cell_id}_record.json"
        save_complete_trace_npz(trace_path, bundle, kin)
        raw_path.unlink(missing_ok=True)
        raw_rollout_rel = None

        trace_sha = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        t0_sha = hashlib.sha256(t0_path.read_bytes()).hexdigest()
        final_seven_sha = compute_final_seven_field_sha256(bundle.trace_np)
        mj_union = int(np.bitwise_or.reduce(bundle.mj_overflow_per_step)) if bundle.mj_overflow_per_step.size > 0 else 0
        wp_union = int(np.bitwise_or.reduce(bundle.warp_error_per_step)) if bundle.warp_error_per_step.size > 0 else 0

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

        xdg_post_rec = persist_cache_snapshot(
            cache_dir=xdg_p, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_xdg_leaves.tsv"
        )
        cuda_post_rec = persist_cache_snapshot(
            cache_dir=cuda_p, out_dir=out_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_cuda_leaves.tsv"
        )
        end_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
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
            cache_run_id=cache_run_id, cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
            xdg_cache_home=str(xdg_p), cuda_cache_path=str(cuda_p),
            xdg_cache_init_entries=xdg_init, cuda_cache_init_entries=cuda_init,
            xdg_cache_pre_sha256=xdg_pre_sha, cuda_cache_pre_sha256=cuda_pre_sha,
            xdg_cache_pre_manifest_rel=xdg_pre_rec.manifest_rel, cuda_cache_pre_manifest_rel=cuda_pre_rec.manifest_rel,
            xdg_cache_post_entries=xdg_post_rec.entries, cuda_cache_post_entries=cuda_post_rec.entries,
            xdg_cache_post_sha256=xdg_post_rec.tree_sha256, cuda_cache_post_sha256=cuda_post_rec.tree_sha256,
            xdg_cache_post_manifest_rel=xdg_post_rec.manifest_rel, cuda_cache_post_manifest_rel=cuda_post_rec.manifest_rel,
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
        if not boundary_receipt_written:
            write_failure_receipt(
                out_dir=out_dir, cell=cell, failed_phase=phase, completed_steps=completed_steps,
                raw_rollout_npz_rel=raw_rollout_rel, t0_state_npz_rel=t0_rel_saved, exc=exc,
            )
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute one Stage 4 fresh-process GPU cell.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--harness-root", type=pathlib.Path, required=True)
    ap.add_argument("--harness-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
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
        expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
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
