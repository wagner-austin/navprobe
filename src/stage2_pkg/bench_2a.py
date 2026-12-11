"""Stage 2A unprofiled randomized-block timing, fail-closed CUPTI profiling, and explicit-ID observe harness."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from stage2_pkg.cupti_profiler import LiveCuptiSession
from stage2_pkg.host_env import (
    active_warp_gpu_uuid,
    collect_harness_hashes,
    cuda_mem_info_mib,
    final_six_field_sha256,
    gpu_uuids_match,
    installed_package_version,
    load_libcudart,
    query_nvidia_smi,
)
from stage2_pkg.overlay_loader import (
    GraphObserverState,
    OverlaySession,
    inspect_retained_graph_buffers,
    summarize_observe_history,
)
from stage2_pkg.protocols import MjDataProto, WarpArrayProto
from stage2_pkg.schema import (
    HOST_GUARDRAILS,
    CuptiProfileReport,
    ObserveReport,
    ResourceReport,
    TrackId,
    TrialProvenance,
    TrialRecord,
    VariantId,
    evaluate_resource_guardrails,
    parse_variant_id,
)
from stage2_pkg.sim_fixtures import (
    SIX_FIELDS,
    capture_t0,
    load_fixture_xml,
    restore_t0,
    t0_state_sha256,
)


def run_single_trial(
    variant: VariantId,
    nworld: int,
    steps: int,
    track: TrackId,
    so_path: pathlib.Path,
    out_file: pathlib.Path,
    block_id: int = 0,
    order_in_block: int = 0,
    seed: int = 0,
) -> TrialRecord:
    host = platform.node()
    if host not in HOST_GUARDRAILS:
        raise RuntimeError(f"Unknown host for guardrails: {host!r}")
    load_bef = list(os.getloadavg())
    smi_bef = query_nvidia_smi()
    if smi_bef.mem_free_mib < HOST_GUARDRAILS[host].preflight_min_free_mib:
        raise RuntimeError(f"Preflight VRAM guardrail failed on {host}: free={smi_bef.mem_free_mib} MiB")

    cudart = load_libcudart()
    wp.init()
    active_uuid = active_warp_gpu_uuid()
    uuid_match = gpu_uuids_match(active_uuid, smi_bef.gpu_uuid)

    xml_path, nconmax, njmax = load_fixture_xml("humanoid")
    xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    manifest_path = so_path.parent / "overlay_build_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing overlay build manifest: {manifest_path}")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)
    mjw.forward(m, d)
    wp.synchronize()
    t0 = capture_t0(d)
    t0_pre_sha = t0_state_sha256(t0)
    baseline_pool_mib = wp.get_mempool_used_mem_current("cuda:0") / (1024.0 * 1024.0)

    max_obs = 100000
    d_step_error: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_cursor: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    d_wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)

    obs = GraphObserverState(
        max_entries=max_obs if track == "observe" else 16,
        d_step_error=d_step_error,
        d_step_cursor=d_step_cursor,
        d_hist_site=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_hist_step=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_hist_e=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_hist_cap=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_hist_ov=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_hist_sel_b=wp.zeros((max_obs,), dtype=wp.int32) if track == "observe" else None,
        d_cursor=wp.zeros((1,), dtype=wp.int32) if track == "observe" else None,
    )
    sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
    sess.install()

    cupti_sess: LiveCuptiSession | None = None
    cupti_ver: str | None = None
    try:
        restore_t0(d, t0)
        mjw.step(m, d)
        wp.synchronize()
        restore_t0(d, t0)

        if track == "cupti":
            import importlib.metadata

            cupti_ver = importlib.metadata.version("cupti-python")
            cupti_sess = LiveCuptiSession()
            cupti_sess.start()

        free_pre_cap, mem_tot = cuda_mem_info_mib(cudart)
        t_cap0 = time.perf_counter()
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
            stream_ptr = int(wp.get_stream("cuda:0").cuda_stream)
            sess.record_step_witness(
                stream_ptr=stream_ptr,
                d_mj_overflow_ptr=int(d.overflow.ptr),
                nworld=nworld,
                d_mj_hist_ptr=int(d_mj_hist.ptr),
                d_wp_hist_ptr=int(d_wp_hist.ptr),
                d_step_cursor_ptr=int(d_step_cursor.ptr),
                max_steps=steps,
            )
        graph = cap.graph
        wp.synchronize()
        capture_ms = (time.perf_counter() - t_cap0) * 1e3
        free_post_cap, _ = cuda_mem_info_mib(cudart)

        # Warmup launch (1 step), then full state + witness reset
        restore_t0(d, t0)
        d_step_error.zero_()
        d_step_cursor.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        d.overflow.zero_()
        if obs.d_cursor is not None:
            obs.d_cursor.zero_()

        t_inst0 = time.perf_counter()
        wp.capture_launch(graph)
        wp.synchronize()
        first_launch_ms = (time.perf_counter() - t_inst0) * 1e3

        restore_t0(d, t0)
        t0_post_sha = t0_state_sha256(capture_t0(d))
        d_step_error.zero_()
        d_step_cursor.zero_()
        d_mj_hist.zero_()
        d_wp_hist.zero_()
        d.overflow.zero_()
        if obs.d_cursor is not None:
            obs.d_cursor.zero_()

        if cupti_sess is not None:
            cupti_sess.finish_warmup_and_reset()

        t0_wall = time.perf_counter()
        for _s in range(steps):
            wp.capture_launch(graph)
        wp.synchronize()
        wall_ms = (time.perf_counter() - t0_wall) * 1e3

        cupti_rep: CuptiProfileReport | None = None
        if cupti_sess is not None:
            raw_gz = out_file.with_suffix(".cupti_raw.jsonl.gz")
            cupti_rep = cupti_sess.finish_measured_and_stop(wall_ms=wall_ms, steps=steps, raw_out_path=raw_gz)

        free_post_rep, _ = cuda_mem_info_mib(cudart)
        pool_high = wp.get_mempool_used_mem_high("cuda:0") / (1024.0 * 1024.0)
        pool_cur = wp.get_mempool_used_mem_current("cuda:0") / (1024.0 * 1024.0)
        pool_res_high = (
            wp.get_mempool_reserved_mem_high("cuda:0") / (1024.0 * 1024.0)
            if hasattr(wp, "get_mempool_reserved_mem_high")
            else None
        )
        smi_aft = query_nvidia_smi()
        load_aft = list(os.getloadavg())

        res_rep = ResourceReport(
            smi_before=smi_bef,
            smi_after=smi_aft,
            active_gpu_uuid=active_uuid,
            active_gpu_uuid_matches=uuid_match and (smi_bef.gpu_uuid == smi_aft.gpu_uuid),
            mempool_used_high_mib=round(pool_high, 4),
            mempool_used_current_mib=round(pool_cur, 4),
            mempool_reserved_high_mib=round(pool_res_high, 4) if pool_res_high is not None else None,
            cuda_mem_total_mib=round(mem_tot, 2),
            cuda_free_pre_capture_mib=round(free_pre_cap, 2),
            cuda_free_post_capture_mib=round(free_post_cap, 2),
            cuda_free_post_replay_mib=round(free_post_rep, 2),
            cuda_delta_capture_mib=round(free_pre_cap - free_post_cap, 2),
            cuda_delta_replay_mib=round(free_pre_cap - free_post_rep, 2),
            loadavg_before=load_bef,
            loadavg_after=load_aft,
        )

        step_cur = int(d_step_cursor.numpy()[0])
        mj_per_step = [int(x) for x in d_mj_hist.numpy().tolist()]
        wp_per_step = [int(x) for x in d_wp_hist.numpy().tolist()]
        mj_union = 0
        for v in mj_per_step:
            mj_union |= v
        wp_union = 0
        for v in wp_per_step:
            wp_union |= v
        all_finite = all(bool(np.all(np.isfinite(getattr(d, f).numpy()))) for f in SIX_FIELDS)
        final_sha = final_six_field_sha256(d)
        guard_errs = evaluate_resource_guardrails(host, res_rep)

        obs_rep: ObserveReport | None = None
        if (
            track == "observe"
            and obs.d_cursor is not None
            and obs.d_hist_site is not None
            and obs.d_hist_step is not None
            and obs.d_hist_e is not None
            and obs.d_hist_cap is not None
            and obs.d_hist_ov is not None
            and obs.d_hist_sel_b is not None
        ):
            obs_npz = out_file.with_suffix(".observe_raw.npz")
            obs_rep = summarize_observe_history(
                sites_meta=obs.sites_meta,
                cursor_total=int(obs.d_cursor.numpy()[0]),
                max_entries=obs.max_entries,
                hist_site=np.asarray(obs.d_hist_site.numpy(), dtype=np.int32),
                hist_step=np.asarray(obs.d_hist_step.numpy(), dtype=np.int32),
                hist_e=np.asarray(obs.d_hist_e.numpy(), dtype=np.int32),
                hist_cap=np.asarray(obs.d_hist_cap.numpy(), dtype=np.int32),
                hist_ov=np.asarray(obs.d_hist_ov.numpy(), dtype=np.int32),
                hist_sel_b=np.asarray(obs.d_hist_sel_b.numpy(), dtype=np.int32),
                raw_npz_path=obs_npz,
            )

        failures: list[str] = list(guard_errs)
        if t0_pre_sha != t0_post_sha:
            failures.append(f"t0_restore_mismatch:{t0_pre_sha[:10]}!={t0_post_sha[:10]}")
        if step_cur != steps:
            failures.append(f"step_witness_cursor={step_cur}!=expected={steps}")
        if mj_union != 0:
            failures.append(f"mj_overflow_union={mj_union}")
        if wp_union != 0:
            failures.append(f"warp_error_union={wp_union}")
        if not all_finite:
            failures.append("nonfinite_final_state")
        if cupti_rep is not None and not cupti_rep.health_ok:
            failures.extend(cupti_rep.health_errors)
        if obs_rep is not None and not obs_rep.health_ok:
            failures.extend(obs_rep.health_errors)

        n_bufs, dedup_bytes, _ptrs = inspect_retained_graph_buffers(graph)
        prov = TrialProvenance(
            host=host,
            python_version=platform.python_version(),
            mujoco_version=str(mujoco.__version__),
            mujoco_warp_version=installed_package_version("mujoco-warp"),
            warp_version=str(wp.__version__),
            numpy_version=str(np.__version__),
            cupti_version=cupti_ver,
            warp_kernel_cache_dir=str(getattr(wp.config, "kernel_cache_dir", "")),
            xml_path=str(xml_path),
            xml_sha256=xml_sha,
            so_path=str(so_path),
            so_sha256=sess.overlay.so_sha256,
            build_manifest_path=str(manifest_path),
            build_manifest_sha256=manifest_sha,
            harness_files_sha256=collect_harness_hashes(),
            t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha,
            t0_restore_exact_match=(t0_pre_sha == t0_post_sha),
        )

        return TrialRecord(
            host=host,
            pid=os.getpid(),
            track=track,
            variant=variant,
            nworld=nworld,
            steps=steps,
            block_id=block_id,
            order_in_block=order_in_block,
            seed=seed,
            status="ok" if len(failures) == 0 else "failed",
            failure_reasons=failures,
            guardrail_errors=guard_errs,
            all_finite=all_finite,
            mj_overflow_per_step=mj_per_step,
            warp_error_per_step=wp_per_step,
            step_witness_cursor=step_cur,
            mj_overflow_union=mj_union,
            warp_error_union=wp_union,
            final_six_field_sha256=final_sha,
            wall_elapsed_ms=round(wall_ms, 5),
            ms_per_step=round(wall_ms / steps, 6),
            capture_ms=round(capture_ms, 4),
            first_launch_ms=round(first_launch_ms, 4),
            baseline_pool_mib=round(baseline_pool_mib, 4),
            pool_above_baseline_mib=round(pool_high - baseline_pool_mib, 4),
            graph_unique_buffers=n_bufs,
            graph_dedup_mib=round(dedup_bytes / (1024.0 * 1024.0), 4),
            ws_reuse_hits=sess.workspace_reuse_hits,
            ws_reuse_misses=sess.workspace_reuse_misses,
            capture_branch_count_total=sum(b.num_branches for b in sess.capture_branch_stats),
            provenance=prov,
            resources=res_rep,
            cupti=cupti_rep,
            observe=obs_rep,
        )
    finally:
        if cupti_sess is not None:
            cupti_sess.stop()
        sess.uninstall()


def run_suite_orchestrator(
    track: TrackId,
    variants: list[VariantId],
    nworld: int,
    steps: int,
    blocks: int,
    seed: int,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
    timeout_s: int = 180,
    runner: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, object]]:
    """Spawn fresh subprocess per trial with finite timeout, failure preservation, and immediate parity check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    all_rows: list[dict[str, object]] = []
    ref_sha: str | None = None
    ref_variant: str | None = None
    total = blocks * len(variants)
    idx = 0

    def _default_runner(cmd: list[str], to: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=to)

    exec_fn = runner if runner is not None else _default_runner

    for b in range(blocks):
        order = list(variants)
        rng.shuffle(order)
        for pos, v in enumerate(order):
            idx += 1
            tmp_json = out_dir / f"trial_{track}_n{nworld}_b{b}_{v}.json"
            cmd = [
                sys.executable,
                "-m",
                "stage2_pkg.bench_2a",
                "--mode",
                "single",
                "--track",
                track,
                "--variant",
                v,
                "--nworld",
                str(nworld),
                "--steps",
                str(steps),
                "--block-id",
                str(b),
                "--order-in-block",
                str(pos),
                "--seed",
                str(seed),
                "--so-path",
                str(so_path),
                "--out-file",
                str(tmp_json),
            ]
            try:
                proc = exec_fn(cmd, timeout_s)
            except subprocess.TimeoutExpired as exc:
                fail_rec: dict[str, object] = {
                    "status": "timeout",
                    "variant": v,
                    "nworld": nworld,
                    "block_id": b,
                    "order_in_block": pos,
                    "timeout_s": timeout_s,
                    "stdout_tail": str(exc.stdout or "")[-800:],
                    "stderr_tail": str(exc.stderr or "")[-800:],
                }
                tmp_json.write_text(json.dumps(fail_rec, indent=2) + "\n", encoding="utf-8")
                all_rows.append(fail_rec)
                (out_dir / f"{track}_n{nworld}_results.json").write_text(
                    json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                raise RuntimeError(f"Trial timeout after {timeout_s}s: {v} b={b}") from exc

            if proc.returncode != 0 or not tmp_json.exists():
                fail_rec_rc: dict[str, object] = (
                    json.loads(tmp_json.read_text(encoding="utf-8"))
                    if tmp_json.exists()
                    else {
                        "status": "failed",
                        "variant": v,
                        "nworld": nworld,
                        "block_id": b,
                        "returncode": proc.returncode,
                        "stdout_tail": proc.stdout[-800:],
                        "stderr_tail": proc.stderr[-800:],
                    }
                )
                tmp_json.write_text(json.dumps(fail_rec_rc, indent=2) + "\n", encoding="utf-8")
                all_rows.append(fail_rec_rc)
                (out_dir / f"{track}_n{nworld}_results.json").write_text(
                    json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                raise RuntimeError(f"Trial failed rc={proc.returncode}: {v} b={b}")

            rec_obj = TrialRecord.model_validate_json(tmp_json.read_text(encoding="utf-8"))
            if rec_obj.status != "ok":
                all_rows.append(rec_obj.model_dump())
                (out_dir / f"{track}_n{nworld}_results.json").write_text(
                    json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                raise RuntimeError(f"Trial status failed: {v} b={b} reasons={rec_obj.failure_reasons}")

            # G8: Immediate per-variant parity stop gate against W/U (or first trial's hash)
            if ref_sha is None:
                ref_sha = rec_obj.final_six_field_sha256
                ref_variant = v
            elif rec_obj.final_six_field_sha256 != ref_sha:
                all_rows.append(rec_obj.model_dump())
                (out_dir / f"{track}_n{nworld}_results.json").write_text(
                    json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                raise RuntimeError(
                    f"PARITY STOP GATE: {v} sha={rec_obj.final_six_field_sha256} != {ref_variant} sha={ref_sha}"
                )

            all_rows.append(rec_obj.model_dump())
            print(
                f"[{track} {idx}/{total}] rc=0 pid={rec_obj.pid} n={nworld} b={b} {v:2s} -> {rec_obj.status} "
                f"ms/step={rec_obj.ms_per_step:.4f} cap_ms={rec_obj.capture_ms:.1f} "
                f"pool={rec_obj.resources.mempool_used_high_mib:.2f} dedup={rec_obj.graph_dedup_mib:.2f} "
                f"hits={rec_obj.ws_reuse_hits}/{rec_obj.ws_reuse_misses} sha={rec_obj.final_six_field_sha256[:10]}"
            )

    suite_path = out_dir / f"{track}_n{nworld}_results.json"
    suite_path.write_text(json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WROTE_SUITE:", suite_path)
    return all_rows


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["single", "suite"])
    parser.add_argument("--track", default="timing", choices=["timing", "cupti", "observe"])
    parser.add_argument("--variant", default="U")
    parser.add_argument("--variants", default="W,U,E,P,R,PR")
    parser.add_argument("--nworld", type=int, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--block-id", type=int, default=0)
    parser.add_argument("--order-in-block", type=int, default=0)
    parser.add_argument("--so-path", default="/home/corvis/scratch/navprobe-phase2/build/libwarp_det_overlay.so")
    parser.add_argument("--out-file", default="")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    track_lit: TrackId = "cupti" if args.track == "cupti" else ("observe" if args.track == "observe" else "timing")
    so_path = pathlib.Path(args.so_path)

    if args.mode == "single":
        v = parse_variant_id(args.variant)
        out_f = pathlib.Path(args.out_file) if args.out_file else pathlib.Path(f"/tmp/trial_{v}.json")
        out_f.parent.mkdir(parents=True, exist_ok=True)
        rec = run_single_trial(
            variant=v,
            nworld=args.nworld,
            steps=args.steps,
            track=track_lit,
            so_path=so_path,
            out_file=out_f,
            block_id=args.block_id,
            order_in_block=args.order_in_block,
            seed=args.seed,
        )
        out_f.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if rec.status != "ok":
            print(f"[FAIL {v} n={args.nworld}] reasons={rec.failure_reasons}")
            raise SystemExit(2)
        return

    vlist = [parse_variant_id(x.strip()) for x in args.variants.split(",") if x.strip()]
    run_suite_orchestrator(
        track=track_lit,
        variants=vlist,
        nworld=args.nworld,
        steps=args.steps,
        blocks=args.blocks,
        seed=args.seed,
        so_path=so_path,
        out_dir=pathlib.Path(args.out_dir),
        timeout_s=args.timeout_s,
    )


if __name__ == "__main__":
    main()
