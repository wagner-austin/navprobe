"""6-component spatial_vectorf composite synthetic test & PureWheel overflow fault test with full approved provenance."""

from __future__ import annotations

import pathlib
import platform

import numpy as np
import warp as wp
from warp._src import context as wp_ctx

from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import NDArrayF32, NDArrayI32, WarpArrayProto
from stage3_pkg.artifact_schemas import build_composite_inputs
from stage3_pkg.provenance import (
    evaluate_vram_guard,
    get_and_validate_installed_packages,
    query_vram_telemetry_strict,
    sha256_file,
    validate_cuda_toolkit_version,
    verify_approved_package_and_closure,
)
from stage3_pkg.schema import (
    COMPOSITE_CAPACITY,
    COMPOSITE_COMPONENTS,
    COMPOSITE_EMITTED,
    COMPOSITE_N_DEST,
    CompositeSyntheticTestRecord,
    Variant3Id,
    WheelObserverFaultRecord,
)
from stage3_pkg.synth_kernels import synth_spatial_vec_scatter_kernel


def _run_one_variant(
    variant: Variant3Id,
    so_path: pathlib.Path,
    capacity: int,
    emitted: int,
    n_dest: int,
    dests_np: NDArrayI32,
    vals_np: NDArrayF32,
    use_graph: bool,
) -> NDArrayF32:
    d_n_emit: WarpArrayProto = wp.array(np.array([emitted], dtype=np.int32), dtype=wp.int32)
    d_dests: WarpArrayProto = wp.array(dests_np, dtype=wp.int32)
    d_vals: WarpArrayProto = wp.array(vals_np, dtype=wp.spatial_vectorf)
    d_out: WarpArrayProto = wp.zeros((n_dest,), dtype=wp.spatial_vectorf)

    sess: OverlaySession | None = None
    if variant != "W":
        sess = OverlaySession(variant=variant, so_path=so_path)
        sess.install()
    try:
        if not use_graph:
            wp.launch(synth_spatial_vec_scatter_kernel, dim=capacity, inputs=[d_n_emit, d_dests, d_vals, d_out])
            wp.synchronize()
            return np.ascontiguousarray(d_out.numpy(), dtype=np.float32).copy()

        wp.launch(synth_spatial_vec_scatter_kernel, dim=capacity, inputs=[d_n_emit, d_dests, d_vals, d_out])
        wp.synchronize()
        d_out.zero_()
        with wp.ScopedCapture() as cap:
            wp.launch(synth_spatial_vec_scatter_kernel, dim=capacity, inputs=[d_n_emit, d_dests, d_vals, d_out])
        graph = cap.graph
        wp.synchronize()
        d_out.zero_()
        wp.capture_launch(graph)
        wp.synchronize()
        d_out.zero_()
        wp.capture_launch(graph)
        wp.synchronize()
        return np.ascontiguousarray(d_out.numpy(), dtype=np.float32).copy()
    finally:
        if sess is not None:
            sess.uninstall()


def run_composite_synthetic_suite(
    root_dir: pathlib.Path,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> CompositeSyntheticTestRecord:
    host = platform.node()
    pins = verify_approved_package_and_closure(root_dir, host, so_path=so_path)
    _pkgs = get_and_validate_installed_packages()

    wp.init()
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))
    active_uuid = str(wp.get_device("cuda:0").uuid)
    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_guard = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_guard.telemetry_ok or not pre_guard.guard_passed:
        raise RuntimeError(f"test-composite preflight VRAM guard failed closed on {host}: {pre_guard.guard_reason}")

    out_dir.mkdir(parents=True, exist_ok=True)
    capacity = COMPOSITE_CAPACITY
    emitted = COMPOSITE_EMITTED
    n_dest = COMPOSITE_N_DEST
    dests_np, vals_np = build_composite_inputs(capacity, emitted, n_dest)
    variants: tuple[Variant3Id, ...] = ("W", "U", "P", "PR")

    outs_eager: dict[Variant3Id, NDArrayF32] = {}
    outs_graph: dict[Variant3Id, NDArrayF32] = {}
    for v in variants:
        outs_eager[v] = _run_one_variant(v, so_path, capacity, emitted, n_dest, dests_np, vals_np, use_graph=False)
        outs_graph[v] = _run_one_variant(v, so_path, capacity, emitted, n_dest, dests_np, vals_np, use_graph=True)

    ref_eager = outs_eager["W"]
    ref_graph = outs_graph["W"]

    diffs_eager: dict[str, int] = {}
    diffs_graph: dict[str, int] = {}
    diffs_evg: dict[str, int] = {}
    for v in variants:
        diffs_eager[v] = int(np.sum(outs_eager[v].view(np.uint32) != ref_eager.view(np.uint32)))
        diffs_graph[v] = int(np.sum(outs_graph[v].view(np.uint32) != ref_graph.view(np.uint32)))
        diffs_evg[v] = int(np.sum(outs_eager[v].view(np.uint32) != outs_graph[v].view(np.uint32)))

    npz_path = out_dir / f"composite_6comp_{host}.npz"
    np.savez(
        npz_path,
        dests=dests_np,
        vals=vals_np,
        out_W_eager=outs_eager["W"],
        out_W_graph=outs_graph["W"],
        out_U_eager=outs_eager["U"],
        out_U_graph=outs_graph["U"],
        out_P_eager=outs_eager["P"],
        out_P_graph=outs_graph["P"],
        out_PR_eager=outs_eager["PR"],
        out_PR_graph=outs_graph["PR"],
    )

    all_six_nz = all(bool(np.any(ref_graph[:, c] != 0.0)) for c in range(6))
    cancel_ok = all(abs(float(ref_graph[0, c]) - (1.0 / (c + 1))) < 1e-4 for c in range(6))
    sz_ok = (
        bool(np.all(ref_graph[1] == 0.0))
        and int(np.sum(ref_graph[1].view(np.uint32) != ref_eager[1].view(np.uint32))) == 0
    )
    zero_diffs = (
        all(d == 0 for d in diffs_eager.values())
        and all(d == 0 for d in diffs_graph.values())
        and all(d == 0 for d in diffs_evg.values())
    )

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_res = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)
    passed = all_six_nz and cancel_ok and sz_ok and zero_diffs and vram_res.guard_passed

    return CompositeSyntheticTestRecord(
        host=host,
        gpu_name=post_vram.gpu_name,
        active_gpu_uuid=post_vram.gpu_uuid,
        driver_version=post_vram.driver_version,
        cuda_toolkit_version=cuda_tk,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        scene_closure_sha256=pins.scene_closure_sha256,
        so_sha256=sha256_file(so_path),
        artifact_npz_rel=npz_path.name,
        artifact_npz_sha256=sha256_file(npz_path),
        components=COMPOSITE_COMPONENTS,
        capacity=capacity,
        emitted_count=emitted,
        variants_tested=variants,
        bit_diffs_vs_W_eager=diffs_eager,
        bit_diffs_vs_W_graph=diffs_graph,
        bit_diffs_eager_vs_graph_by_variant=diffs_evg,
        all_six_components_nonzero=all_six_nz,
        cancellation_checked=cancel_ok,
        signed_zero_checked=sz_ok,
        vram_guard=vram_res,
        passed=passed,
    )


def run_pure_wheel_overflow_fault_test(root_dir: pathlib.Path) -> WheelObserverFaultRecord:
    """Prove PureWheelDetObserver separates scatter counters from overflow_buf: E=64 clean -> 0; forced overflow -> !=0."""
    from stage2_pkg.synth_kernels import reg_while_dec_kernel, synth_overflow_kernel
    from stage3_pkg.scenes import PureWheelDetObserver

    host = platform.node()
    pins = verify_approved_package_and_closure(root_dir, host, so_path=None)
    _pkgs = get_and_validate_installed_packages()

    wp.init()
    cuda_tk = validate_cuda_toolkit_version(str(getattr(wp_ctx.runtime, "toolkit_version", "")))
    active_uuid = str(wp.get_device("cuda:0").uuid)
    pre_vram = query_vram_telemetry_strict(active_uuid)
    pre_guard = evaluate_vram_guard(host, pre_vram, pre_vram, 0.0)
    if not pre_guard.telemetry_ok or not pre_guard.guard_passed:
        raise RuntimeError(f"test-wheel-observer preflight VRAM guard failed closed: {pre_guard.guard_reason}")

    d_out: WarpArrayProto = wp.zeros((16,), dtype=wp.float32)
    d_cond = wp.array(np.array([2], dtype=np.int32), dtype=wp.int32)

    obs = PureWheelDetObserver()
    obs.install()
    try:
        wp.launch(synth_overflow_kernel, dim=64, inputs=[1, d_out])
        wp.synchronize()
        obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap_clean:
            wp.launch(synth_overflow_kernel, dim=64, inputs=[1, d_out])
        g_clean = cap_clean.graph
        wp.synchronize()
        clean_ov_cnt = len(obs.overflow_bufs)
        clean_excl_cnt = obs.excluded_counter_buf_count
        d_out.zero_()
        obs.reset_step_error()
        wp.capture_launch(g_clean)
        wp.synchronize()
        clean_err = obs.read_warp_error_union()
        clean_sum = float(np.sum(np.asarray(d_out.numpy(), dtype=np.float32)))

        obs.reset_capture_tracking()
        d_cond.assign(wp.array(np.array([2], dtype=np.int32), dtype=wp.int32))
        wp.launch(reg_while_dec_kernel, dim=1, inputs=[d_cond])
        wp.synchronize()
        d_cond.assign(wp.array(np.array([2], dtype=np.int32), dtype=wp.int32))

        def _fault_body() -> None:
            # Warp allocate_scatter_buffers enforces capacity = max(dim_size * records_per_thread, 1024),
            # so dim=64 requires reps=17 (E = 64 * 17 = 1088 > C = 1024) to trigger a genuine scatter overflow.
            wp.launch(synth_overflow_kernel, dim=64, inputs=[17, d_out])
            wp.launch(reg_while_dec_kernel, dim=1, inputs=[d_cond])

        with wp.ScopedCapture() as cap_fault:
            wp.capture_while(d_cond, _fault_body)
        g_fault = cap_fault.graph
        wp.synchronize()
        obs.reset_step_error()
        d_cond.assign(wp.array(np.array([2], dtype=np.int32), dtype=wp.int32))
        wp.capture_launch(g_fault)
        wp.synchronize()
        fault_err = obs.read_warp_error_union()
    finally:
        obs.uninstall()

    post_vram = query_vram_telemetry_strict(active_uuid)
    pool_hw_mib = float(wp.get_mempool_used_mem_high("cuda:0")) / float(1024 * 1024)
    vram_res = evaluate_vram_guard(host, pre_vram, post_vram, pool_hw_mib)
    passed = (
        clean_err == 0
        and clean_sum == 64.0
        and clean_ov_cnt == 1
        and clean_excl_cnt >= 1
        and fault_err != 0
        and vram_res.guard_passed
    )
    return WheelObserverFaultRecord(
        host=host,
        gpu_name=post_vram.gpu_name,
        active_gpu_uuid=post_vram.gpu_uuid,
        driver_version=post_vram.driver_version,
        cuda_toolkit_version=cuda_tk,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        scene_closure_sha256=pins.scene_closure_sha256,
        clean_emitted_sum=clean_sum,
        clean_identified_overflow_bufs=clean_ov_cnt,
        clean_excluded_counter_bufs=clean_excl_cnt,
        clean_graph_warp_error=clean_err,
        fault_while_graph_warp_error=fault_err,
        vram_guard=vram_res,
        passed=passed,
    )
