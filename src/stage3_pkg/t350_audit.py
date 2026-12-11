"""Stage 3A t=350 checkpoint audit (full error/finite/VRAM/provenance gates) & pointer-matched OverlayDispatchSpy."""

from __future__ import annotations

import pathlib
import platform
from collections.abc import Callable, Sequence

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from warp._src import context as wp_ctx

from typing import Protocol

from stage2_pkg.overlay_abi import compute_bucket_ladder
from stage2_pkg.protocols import (
    MjDataProto,
    MjModelWarpProto,
    NDArrayF32,
    RunSortReduceFn,
    WarpArrayProto,
    WarpDetMetaProto,
    WarpKernelProto,
    WarpRuntimeProto,
    WarpScatterTargetProto,
    WarpStreamProto,
)
from stage3_pkg.provenance import (
    compute_model_options_sha256,
    evaluate_vram_guard,
    get_and_validate_installed_packages,
    query_vram_telemetry_strict,
    sha256_file,
    validate_cuda_toolkit_version,
    verify_approved_package_and_closure,
)
from stage3_pkg.scenes import (
    TRACKED_SEVEN_FIELDS,
    PureWheelDetObserver,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import (
    DispatchPathKind,
    DispatchTargetAudit,
    T350ContinuationAuditRecord,
    Variant3Id,
)


class _OverlayLibHolder(Protocol):
    @property
    def lib(self) -> object: ...


class _OverlaySessionLike(Protocol):
    @property
    def overlay(self) -> _OverlayLibHolder: ...


class OverlayDispatchSpy:
    """Per-target pointer-matched outer spy: attributes actual delegated C symbols by (keys_ptr, values_ptr, dest_ptr) and separates skipped targets."""

    def __init__(self, variant: Variant3Id, sess: _OverlaySessionLike) -> None:
        self.variant = variant
        self.sess = sess
        self.targets: list[DispatchTargetAudit] = []
        self._seen: set[tuple[bool, str, str, str]] = set()
        self._cur_kernel: str = "unknown"
        self._orig_run: object = None
        self._orig_launch: object = None
        self._orig_cap_sym: object = None
        self._orig_dev_sym: object = None
        # Recorded native calls per run_sort_reduce invocation: (symbol, keys_ptr, values_ptr, dest_ptr)
        self._invoked_calls: list[tuple[str, int, int, int]] = []
        self._installed: bool = False

    def install(self) -> None:
        if self._installed:
            return
        import warp._src.deterministic as wdet

        ov_lib = self.sess.overlay.lib
        orig_cap_obj = getattr(ov_lib, "wp_deterministic_sort_reduce_captured_device")
        orig_dev_obj = getattr(ov_lib, "wp_overlay_sort_reduce_device_checked")
        self._orig_cap_sym = orig_cap_obj
        self._orig_dev_sym = orig_dev_obj
        orig_cap: Callable[..., object] = orig_cap_obj
        orig_dev: Callable[..., object] = orig_dev_obj
        spy = self

        def traced_cap(*args: object) -> object:
            # Signature: (keys, values, capacity, counter, overflow, step_err, dest_array, ...)
            k_p = int(args[0]) if len(args) > 0 and isinstance(args[0], int) else -1
            v_p = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else -1
            d_p = int(args[6]) if len(args) > 6 and isinstance(args[6], int) else -1
            spy._invoked_calls.append(("wp_deterministic_sort_reduce_captured_device", k_p, v_p, d_p))
            return orig_cap(*args)

        def traced_dev(*args: object) -> object:
            # Signature: (keys, values, count, dest_array, ...)
            k_p = int(args[0]) if len(args) > 0 and isinstance(args[0], int) else -1
            v_p = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else -1
            d_p = int(args[3]) if len(args) > 3 and isinstance(args[3], int) else -1
            spy._invoked_calls.append(("wp_overlay_sort_reduce_device_checked", k_p, v_p, d_p))
            return orig_dev(*args)

        setattr(ov_lib, "wp_deterministic_sort_reduce_captured_device", traced_cap)
        setattr(ov_lib, "wp_overlay_sort_reduce_device_checked", traced_dev)

        self._orig_run = wdet.run_sort_reduce
        self._orig_launch = wdet.launch_deterministic
        orig_run: RunSortReduceFn = wdet.run_sort_reduce
        orig_launch: Callable[..., object] = wdet.launch_deterministic

        def wrapped_run(
            runtime: WarpRuntimeProto,
            scatter_targets: Sequence[WarpScatterTargetProto],
            scatter_buffers: Sequence[tuple[WarpArrayProto, WarpArrayProto, WarpArrayProto, int]],
            dest_arrays: Sequence[WarpArrayProto | None],
            device: wp.Device | str | None,
            determinism_mode: int,
            record_counts: Sequence[int] | None = None,
            stream_is_capturing: bool = False,
        ) -> object:
            spy._invoked_calls.clear()
            res = orig_run(
                runtime,
                scatter_targets,
                scatter_buffers,
                dest_arrays,
                device,
                determinism_mode,
                record_counts=record_counts,
                stream_is_capturing=stream_is_capturing,
            )
            ptr_to_sym: dict[tuple[int, int, int], str] = {
                (kp, vp, dp): sym for sym, kp, vp, dp in spy._invoked_calls
            }
            for idx, target in enumerate(scatter_targets):
                keys, values, _c, cap = scatter_buffers[idx]
                dest_arr = dest_arrays[idx]
                rec_cnt = int(cap) if record_counts is None else int(record_counts[idx])
                tlabel = str(target.target_label)
                comps = int(getattr(target.value_dtype, "_length_", 1))
                kp, vp = int(keys.ptr), int(values.ptr)
                dp = int(dest_arr.ptr) if dest_arr is not None else 0

                if dest_arr is None or rec_cnt <= 0:
                    actual_sym = "skipped_not_invoked"
                    dpath: DispatchPathKind = "skipped_inactive_target"
                    dest_span = 0
                else:
                    matched_sym = ptr_to_sym.get((kp, vp, dp))
                    if matched_sym == "wp_deterministic_sort_reduce_captured_device":
                        actual_sym = matched_sym
                        dpath = "overlay_captured_cond_upstream_sort_reduce"
                    elif matched_sym == "wp_overlay_sort_reduce_device_checked":
                        actual_sym = matched_sym
                        dpath = "overlay_direct_upstream_sort_reduce"
                    elif spy.variant == "W" and matched_sym is None:
                        actual_sym = "warp._src.deterministic.run_sort_reduce"
                        dpath = "wheel_upstream_sort_reduce"
                    else:
                        raise RuntimeError(
                            f"Unmatched active scatter target {spy._cur_kernel}::{tlabel} "
                            f"(keys_ptr={kp}, values_ptr={vp}, dest_ptr={dp}, matched={matched_sym})"
                        )
                    dest_span = int(wdet._det_dest_size_elements(dest_arr))

                key_t = (bool(stream_is_capturing), spy._cur_kernel, tlabel, actual_sym)
                if key_t not in spy._seen:
                    spy._seen.add(key_t)
                    buckets = (
                        tuple(compute_bucket_ladder(int(cap), spy.variant))
                        if dpath == "overlay_captured_cond_upstream_sort_reduce"
                        else (int(cap),)
                    )
                    spy.targets.append(
                        DispatchTargetAudit(
                            site_id=len(spy.targets),
                            stream_is_capturing=bool(stream_is_capturing),
                            kernel_key=spy._cur_kernel,
                            target_label=tlabel,
                            components=comps,
                            scalar_dtype=str(target.scalar_dtype),
                            reduce_op=int(target.reduce_op),
                            capacity=int(cap),
                            dest_span=dest_span,
                            buckets=buckets,
                            dispatch_path=dpath,
                            actual_native_symbol=actual_sym,
                            keys_ptr=kp,
                            values_ptr=vp,
                            dest_ptr=dp,
                        )
                    )
            return res

        def wrapped_launch(
            kernel: WarpKernelProto,
            hooks: object,
            user_params: object,
            bounds: object,
            device: wp.Device | str | None,
            stream: WarpStreamProto,
            max_blocks: object,
            block_dim: object,
            det_meta: WarpDetMetaProto,
            fwd_args: object,
            *,
            adj_args: object = None,
            adjoint: bool = False,
            module_exec: object = None,
        ) -> object:
            prev = spy._cur_kernel
            spy._cur_kernel = str(getattr(kernel, "key", "unknown"))
            try:
                return orig_launch(
                    kernel, hooks, user_params, bounds, device, stream, max_blocks, block_dim, det_meta, fwd_args,
                    adj_args=adj_args, adjoint=adjoint, module_exec=module_exec,
                )
            finally:
                spy._cur_kernel = prev

        setattr(wdet, "run_sort_reduce", wrapped_run)
        setattr(wdet, "launch_deterministic", wrapped_launch)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        import warp._src.deterministic as wdet

        ov_lib = self.sess.overlay.lib
        if self._orig_cap_sym is not None:
            setattr(ov_lib, "wp_deterministic_sort_reduce_captured_device", self._orig_cap_sym)
        if self._orig_dev_sym is not None:
            setattr(ov_lib, "wp_overlay_sort_reduce_device_checked", self._orig_dev_sym)
        if self._orig_run is not None:
            setattr(wdet, "run_sort_reduce", self._orig_run)
        if self._orig_launch is not None:
            setattr(wdet, "launch_deterministic", self._orig_launch)
        self._installed = False


def run_make_and_audit_t350(root_dir: pathlib.Path, out_dir: pathlib.Path) -> T350ContinuationAuditRecord:
    """Generate frozen W nworld=1 sharpa_wave t=350 checkpoint with full per-step MJ/Warp error, finiteness, VRAM, and provenance gates."""
    host = platform.node()
    pins = verify_approved_package_and_closure(root_dir, host, so_path=None, scene="sharpa_wave")
    _pkgs = get_and_validate_installed_packages()

    wp.init()
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))
    active_uuid = str(wp.get_device("cuda:0").uuid)
    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_guard = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_guard.telemetry_ok or not pre_guard.guard_passed:
        raise RuntimeError(f"make-t350 preflight VRAM guard failed closed on {host}: {pre_guard.guard_reason}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mjm, xml_path, spec = load_scene_mjmodel(root_dir, "sharpa_wave")
    model_opts_sha = compute_model_options_sha256(mjm)
    qpos0, qvel0, ctrl_400, _lids = build_frozen_inputs(root_dir, mjm, "sharpa_wave", 1, 400, amp=None, perm=None)

    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=1, nconmax=spec.nconmax, njmax=spec.njmax)
    d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
    d.ctrl.assign(wp.array(ctrl_400[0], dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()
    t0 = capture_continuation_state(d)

    pure_obs = PureWheelDetObserver()
    pure_obs.install()
    try:
        restore_continuation_state(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_continuation_state(d, t0)
        pure_obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
        graph = cap.graph
        wp.synchronize()
        restore_continuation_state(d, t0)

        cont_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        prod_mj = np.zeros((400,), dtype=np.int32)
        prod_wp = np.zeros((400,), dtype=np.int32)
        prod_finite = True
        ckpt_state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] | None = None

        for s in range(400):
            d.ctrl.assign(wp.array(ctrl_400[s], dtype=wp.float32))
            d.overflow.zero_()
            pure_obs.reset_step_error()
            wp.capture_launch(graph)
            wp.synchronize()
            prod_mj[s] = int(np.bitwise_or.reduce(np.asarray(d.overflow.numpy(), dtype=np.int32)))
            prod_wp[s] = pure_obs.read_warp_error_union()
            snap = snapshot_tracked_fields(d)
            if not all(bool(np.all(np.isfinite(arr))) for arr in snap.values()):
                prod_finite = False
            if s == 349:
                ckpt_state = capture_continuation_state(d)
                for f, arr in snap.items():
                    cont_lists[f].append(arr)
            elif s >= 350:
                for f, arr in snap.items():
                    cont_lists[f].append(arr)
        assert ckpt_state is not None

        # 2. Restored continuation from frozen checkpoint into fresh graph-bound buffers
        d2: MjDataProto = mjw.put_data(mjm, mjd, nworld=1, nconmax=spec.nconmax, njmax=spec.njmax)
        restore_continuation_state(d2, ckpt_state)
        mjw.forward(m, d2)
        restore_continuation_state(d2, ckpt_state)
        wp.synchronize()
        pre_sha = sha256_state_dict(capture_continuation_state(d2))

        mjw.step(m, d2)
        wp.synchronize()
        restore_continuation_state(d2, ckpt_state)
        pure_obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap2:
            mjw.step(m, d2)
        graph2 = cap2.graph
        wp.synchronize()
        restore_continuation_state(d2, ckpt_state)
        wp.synchronize()
        post_sha = sha256_state_dict(capture_continuation_state(d2))

        rest_lists: dict[str, list[NDArrayF32]] = {f: [] for f in TRACKED_SEVEN_FIELDS}
        rest_mj = np.zeros((50,), dtype=np.int32)
        rest_wp = np.zeros((50,), dtype=np.int32)
        for f, arr in snapshot_tracked_fields(d2).items():
            rest_lists[f].append(arr)
        for idx_s, s in enumerate(range(350, 400)):
            d2.ctrl.assign(wp.array(ctrl_400[s], dtype=wp.float32))
            d2.overflow.zero_()
            pure_obs.reset_step_error()
            wp.capture_launch(graph2)
            wp.synchronize()
            rest_mj[idx_s] = int(np.bitwise_or.reduce(np.asarray(d2.overflow.numpy(), dtype=np.int32)))
            rest_wp[idx_s] = pure_obs.read_warp_error_union()
            for f, arr in snapshot_tracked_fields(d2).items():
                rest_lists[f].append(arr)
    finally:
        pure_obs.uninstall()

    ckpt_path = out_dir / "sharpa_wave_W_n1_t350_ckpt.npz"
    np.savez(
        ckpt_path,
        qpos=ckpt_state["qpos"],
        qvel=ckpt_state["qvel"],
        qacc=ckpt_state["qacc"],
        qfrc_smooth=ckpt_state["qfrc_smooth"],
        qfrc_constraint=ckpt_state["qfrc_constraint"],
        qacc_warmstart=ckpt_state["qacc_warmstart"],
        ctrl=ckpt_state["ctrl"],
        time=ckpt_state["time"],
        qfrc_applied=ckpt_state["qfrc_applied"],
        xfrc_applied=ckpt_state["xfrc_applied"],
        sensordata=ckpt_state["sensordata"],
    )
    cont_trace = {f: np.stack(cont_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    rest_trace = {f: np.stack(rest_lists[f], axis=0) for f in TRACKED_SEVEN_FIELDS}
    cont_path = out_dir / "sharpa_wave_W_n1_continuous_t350_400.npz"
    rest_path = out_dir / "sharpa_wave_W_n1_restored_t350_400.npz"
    np.savez(
        cont_path,
        qpos=cont_trace["qpos"],
        qvel=cont_trace["qvel"],
        qacc=cont_trace["qacc"],
        qfrc_smooth=cont_trace["qfrc_smooth"],
        qfrc_constraint=cont_trace["qfrc_constraint"],
        qacc_warmstart=cont_trace["qacc_warmstart"],
        sensordata=cont_trace["sensordata"],
        producer_mj_overflow_per_step=prod_mj,
        producer_warp_error_per_step=prod_wp,
    )
    np.savez(
        rest_path,
        qpos=rest_trace["qpos"],
        qvel=rest_trace["qvel"],
        qacc=rest_trace["qacc"],
        qfrc_smooth=rest_trace["qfrc_smooth"],
        qfrc_constraint=rest_trace["qfrc_constraint"],
        qacc_warmstart=rest_trace["qacc_warmstart"],
        sensordata=rest_trace["sensordata"],
        restored_mj_overflow_per_step=rest_mj,
        restored_warp_error_per_step=rest_wp,
    )

    first_diffs: dict[str, int] = {}
    full_diffs: dict[str, int] = {}
    for f in TRACKED_SEVEN_FIELDS:
        ua = cont_trace[f].view(np.uint32)
        ub = rest_trace[f].view(np.uint32)
        first_diffs[f] = int(np.sum(ua[1] != ub[1]))
        full_diffs[f] = int(np.sum(ua != ub))

    rest_finite = all(bool(np.all(np.isfinite(rest_trace[f]))) for f in TRACKED_SEVEN_FIELDS)
    prod_mj_u = int(np.bitwise_or.reduce(prod_mj))
    prod_wp_u = int(np.bitwise_or.reduce(prod_wp))
    rest_mj_u = int(np.bitwise_or.reduce(rest_mj))
    rest_wp_u = int(np.bitwise_or.reduce(rest_wp))

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_res = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)

    tot_diffs = sum(full_diffs.values())
    passed = (
        tot_diffs == 0
        and pre_sha == post_sha
        and prod_finite
        and rest_finite
        and prod_mj_u == 0
        and prod_wp_u == 0
        and rest_mj_u == 0
        and rest_wp_u == 0
        and vram_res.guard_passed
    )
    rec = T350ContinuationAuditRecord(
        host=host,
        gpu_name=post_vram.gpu_name,
        active_gpu_uuid=post_vram.gpu_uuid,
        driver_version=post_vram.driver_version,
        cuda_toolkit_version=cuda_tk,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        scene_closure_sha256=pins.scene_closure_sha256,
        xml_sha256=sha256_file(xml_path),
        model_options_sha256=model_opts_sha,
        ckpt_path_rel=ckpt_path.name,
        ckpt_sha256=sha256_file(ckpt_path),
        continuous_trace_sha256=sha256_file(cont_path),
        restored_graph_trace_sha256=sha256_file(rest_path),
        pre_capture_sha256=pre_sha,
        post_restore_sha256=post_sha,
        producer_all_finite=prod_finite,
        restored_all_finite=rest_finite,
        producer_mj_overflow_union=prod_mj_u,
        producer_warp_error_union=prod_wp_u,
        restored_mj_overflow_union=rest_mj_u,
        restored_warp_error_union=rest_wp_u,
        first_step_t351_bit_diffs=first_diffs,
        full_t350_400_bit_diffs=full_diffs,
        total_bit_diffs=tot_diffs,
        vram_guard=vram_res,
        passed=passed,
    )
    (out_dir / "t350_continuation_audit.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return rec
