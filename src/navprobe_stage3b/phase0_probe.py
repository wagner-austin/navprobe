"""Allocated-node bounded Phase 0 GPU capability probe for Stage 3B on UCI HPC3."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import pathlib
import platform
import sys
from typing import Literal

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from navprobe_stage3b.build_overlay import inspect_built_overlay_symbols, sha256_file
from navprobe_stage3b.phase0_schema import (
    ARCH_TO_INT,
    COHORT_EXPECTED_CUDART_MAJOR_MINOR,
    COHORT_PACKAGE_PINS,
    GPU_MODEL_EXPECTED_ARCH,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ArchSm,
    CapabilityProbeRecord,
    CohortId,
    CuptiProbeResult,
    Hpc3GpuModel,
    SceneProbeParityResult,
    SlurmNodeContext,
    VramReading,
    WitnessInjectionResult,
    parse_driver_major,
)
from stage2_pkg.counterexamples import run_synthetic_suite
from stage2_pkg.cupti_profiler import LiveCuptiSession
from stage2_pkg.overlay_abi import GraphObserverState
from stage2_pkg.overlay_loader import OverlaySession
from stage2_pkg.protocols import MjDataProto, MjModelWarpProto, WarpArrayProto
from stage3_pkg.provenance import query_vram_telemetry_strict
from stage3_pkg.scenes import (
    PureWheelDetObserver,
    build_frozen_inputs,
    capture_continuation_state,
    load_scene_mjmodel,
    restore_continuation_state,
    sha256_state_dict,
    snapshot_tracked_fields,
)
from stage3_pkg.schema import SceneId
from stage3_pkg.wheel_helper_kernel import record_wheel_step_witness_wp_kernel


def _to_vram_reading(expected_gpu_uuid: str) -> VramReading:
    s = query_vram_telemetry_strict(expected_gpu_uuid)
    return VramReading(
        telemetry_ok=s.telemetry_ok,
        source=s.source,
        expected_gpu_uuid=s.expected_gpu_uuid,
        gpu_uuid=s.gpu_uuid,
        gpu_name=s.gpu_name,
        driver_version=s.driver_version,
        total_mib=s.total_mib,
        used_mib=s.used_mib,
        free_mib=s.free_mib,
    )


def _arch_int_to_sm(arch_int: int) -> ArchSm:
    for sm, val in ARCH_TO_INT.items():
        if val == arch_int:
            return sm
    raise RuntimeError(f"Unsupported CUDA compute capability integer: {arch_int}")


def _verify_scene_closure(root_dir: pathlib.Path, manifest_path: pathlib.Path) -> tuple[str, int]:
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != PINNED_STAGE3A_SCENE_CLOSURE_SHA256:
        raise RuntimeError(
            f"Scene closure manifest SHA-256 mismatch: expected {PINNED_STAGE3A_SCENE_CLOSURE_SHA256}, got {manifest_sha}"
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_obj = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files_obj, dict) or len(files_obj) != PINNED_STAGE3A_SCENE_CLOSURE_FILES:
        raise RuntimeError(
            f"Scene closure file count mismatch: expected {PINNED_STAGE3A_SCENE_CLOSURE_FILES}"
        )
    for rel, expected_sha in files_obj.items():
        fp = root_dir / str(rel)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing scene closure file: {fp}")
        got = sha256_file(fp)
        if got != str(expected_sha):
            raise RuntimeError(f"Scene file SHA-256 mismatch for {rel}: expected {expected_sha}, got {got}")
    return manifest_sha, len(files_obj)


def _check_installed_packages(cohort: CohortId) -> dict[str, str]:
    pins = COHORT_PACKAGE_PINS[cohort]
    installed: dict[str, str] = {}
    for name, expected in pins.items():
        try:
            got = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Required package {name!r} is not installed") from exc
        installed[name] = got
        if got != expected:
            raise RuntimeError(f"Package version mismatch for {name!r}: expected {expected!r}, got {got!r}")
    return installed


def _run_witness_injection_probe() -> WitnessInjectionResult:
    try:
        d_mj_ov: WarpArrayProto = wp.array(np.array([2, 4], dtype=np.int32), dtype=wp.int32)
        d_wp_err: WarpArrayProto = wp.array(np.array([5], dtype=np.int32), dtype=wp.int32)
        d_mj_hist: WarpArrayProto = wp.zeros((4,), dtype=wp.int32)
        d_wp_hist: WarpArrayProto = wp.zeros((4,), dtype=wp.int32)
        d_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d_mj_ov, 2, d_wp_err, d_mj_hist, d_wp_hist, d_cur, 4],
        )
        d_mj_ov.zero_()
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d_mj_ov, 2, d_wp_err, d_mj_hist, d_wp_hist, d_cur, 4],
        )
        wp.synchronize()
        mj_h = np.asarray(d_mj_hist.numpy(), dtype=np.int32)
        wp_h = np.asarray(d_wp_hist.numpy(), dtype=np.int32)
        cur = int(np.asarray(d_cur.numpy(), dtype=np.int32)[0])
        ok = (int(mj_h[0]) == 6) and (int(wp_h[0]) == 5) and (int(mj_h[1]) == 0) and (int(wp_h[1]) == 0) and (cur == 2)
        return WitnessInjectionResult(
            passed=ok,
            step0_mj_or=int(mj_h[0]),
            step0_wp_err=int(wp_h[0]),
            step1_mj_or=int(mj_h[1]),
            step1_wp_err=int(wp_h[1]),
            cursor=cur,
            error="" if ok else "witness injection assertions failed",
        )
    except Exception as exc:
        return WitnessInjectionResult(
            passed=False,
            step0_mj_or=-1,
            step0_wp_err=-1,
            step1_mj_or=-1,
            step1_wp_err=-1,
            cursor=-1,
            error=f"{type(exc).__name__}: {exc}",
        )


def _count_state_bit_diffs(
    a: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    b: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
) -> int:
    diffs = 0
    for key in sorted(a.keys()):
        xa = np.ascontiguousarray(a[key]).view(np.uint8)
        xb = np.ascontiguousarray(b[key]).view(np.uint8)
        if xa.shape != xb.shape:
            diffs += max(int(xa.size), int(xb.size), 1)
        else:
            diffs += int(np.count_nonzero(xa != xb))
    return diffs


def _run_scene_variant(
    *,
    root_dir: pathlib.Path,
    scene: SceneId,
    variant: Literal["W", "U", "PR"],
    use_graph: bool,
    steps: int,
    so_path: pathlib.Path,
    cupti_out_gz: pathlib.Path | None = None,
) -> tuple[
    dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    int,
    int,
    CuptiProbeResult | None,
]:
    amp = 0.3 if scene == "unitree_g1_with_hands" else None
    mjm, _xml_path, spec = load_scene_mjmodel(root_dir, scene)
    qpos0, qvel0, ctrl_steps, _env_ids = build_frozen_inputs(root_dir, mjm, scene, 1, steps, amp, None)
    mjd = mujoco.MjData(mjm)
    if int(mjm.nkey) > 0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mujoco.mj_forward(mjm, mjd)
    m: MjModelWarpProto = mjw.put_model(mjm)
    m.opt.deterministic = mjw.DeterminismType.ALL
    d: MjDataProto = mjw.put_data(mjm, mjd, nworld=1, nconmax=spec.nconmax, njmax=spec.njmax)
    d.qpos.assign(wp.array(qpos0, dtype=wp.float32))
    d.qvel.assign(wp.array(qvel0, dtype=wp.float32))
    d.ctrl.assign(wp.array(ctrl_steps[0], dtype=wp.float32))
    mjw.forward(m, d)
    wp.synchronize()
    t0_state = capture_continuation_state(d)
    d_ctrl_steps: list[WarpArrayProto] = [
        wp.array(np.ascontiguousarray(ctrl_steps[s], dtype=np.float32), dtype=wp.float32) for s in range(steps)
    ]

    mj_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    wp_hist: WarpArrayProto = wp.zeros((steps,), dtype=wp.int32)
    step_cur: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)
    d_step_err: WarpArrayProto = wp.zeros((1,), dtype=wp.int32)

    cupti_res: CuptiProbeResult | None = None
    wheel_obs: PureWheelDetObserver | None = None
    overlay_sess: OverlaySession | None = None
    if variant == "W":
        wheel_obs = PureWheelDetObserver()
        wheel_obs.install()
    elif variant in ("U", "PR"):
        obs = GraphObserverState(
            max_entries=16,
            d_step_error=d_step_err,
            d_step_cursor=step_cur,
        )
        overlay_sess = OverlaySession(variant=variant, so_path=so_path, observer=obs)
        overlay_sess.install()
    else:
        raise ValueError(f"Unsupported probe variant: {variant}")

    wp_err_src: WarpArrayProto = wheel_obs.step_error_buf if wheel_obs is not None else d_step_err
    try:
        # Warmup eager step to compile kernels before capture
        restore_continuation_state(d, t0_state)
        mjw.step(m, d)
        wp.launch(
            record_wheel_step_witness_wp_kernel,
            dim=1,
            inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
            device="cuda:0",
        )
        wp.synchronize()
        restore_continuation_state(d, t0_state)
        mj_hist.zero_()
        wp_hist.zero_()
        step_cur.zero_()
        d_step_err.zero_()
        if wheel_obs is not None:
            wheel_obs.reset_step_error()
        wp.synchronize()

        if use_graph:
            with wp.ScopedCapture() as cap:
                mjw.step(m, d)
                if overlay_sess is not None:
                    cur_stream = wp.get_stream("cuda:0")
                    overlay_sess.record_step_witness(
                        int(cur_stream.cuda_stream),
                        int(d.overflow.ptr),
                        1,
                        int(mj_hist.ptr),
                        int(wp_hist.ptr),
                        int(step_cur.ptr),
                        steps,
                    )
                else:
                    wp.launch(
                        record_wheel_step_witness_wp_kernel,
                        dim=1,
                        inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
                        device="cuda:0",
                    )
            wp.synchronize()
            restore_continuation_state(d, t0_state)
            mj_hist.zero_()
            wp_hist.zero_()
            step_cur.zero_()
            d_step_err.zero_()
            if wheel_obs is not None:
                wheel_obs.reset_step_error()
            wp.synchronize()

            if cupti_out_gz is not None:
                sess = LiveCuptiSession()
                sess.start()
                try:
                    wp.copy(d.ctrl, d_ctrl_steps[0])
                    wp.capture_launch(cap.graph)
                    wp.synchronize()
                    sess.finish_warmup_and_reset()
                    restore_continuation_state(d, t0_state)
                    mj_hist.zero_()
                    wp_hist.zero_()
                    step_cur.zero_()
                    d_step_err.zero_()
                    wp.synchronize()
                    for s in range(steps):
                        wp.copy(d.ctrl, d_ctrl_steps[s])
                        wp.capture_launch(cap.graph)
                    wp.synchronize()
                    rep = sess.finish_measured_and_stop(wall_ms=1.0, steps=steps, raw_out_path=cupti_out_gz)
                finally:
                    sess.stop()
                cupti_res = CuptiProbeResult(
                    attempted=True,
                    passed=bool(rep.health_ok and rep.record_count > 0),
                    record_count=rep.record_count,
                    dropped_total=rep.warmup_dropped_total + rep.measured_dropped_total,
                    invalid_timestamp_count=rep.warmup_invalid_timestamp_count + rep.invalid_timestamp_count,
                    mapped_context_count=len(rep.mapped_context_handles),
                    error="; ".join(rep.health_errors),
                )
            else:
                for s in range(steps):
                    wp.copy(d.ctrl, d_ctrl_steps[s])
                    wp.capture_launch(cap.graph)
                wp.synchronize()
        else:
            for s in range(steps):
                wp.copy(d.ctrl, d_ctrl_steps[s])
                mjw.step(m, d)
                wp.launch(
                    record_wheel_step_witness_wp_kernel,
                    dim=1,
                    inputs=[d.overflow, 1, wp_err_src, mj_hist, wp_hist, step_cur, steps],
                    device="cuda:0",
                )
            wp.synchronize()

        snap = snapshot_tracked_fields(d)
        mj_u = int(np.bitwise_or.reduce(np.asarray(mj_hist.numpy(), dtype=np.int32)))
        wp_u = int(np.bitwise_or.reduce(np.asarray(wp_hist.numpy(), dtype=np.int32)))
        return snap, mj_u, wp_u, cupti_res
    finally:
        if wheel_obs is not None:
            wheel_obs.uninstall()
        if overlay_sess is not None:
            overlay_sess.uninstall()


def run_phase0_probe(
    *,
    cohort: CohortId,
    gpu_model: Hpc3GpuModel,
    root_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    so_path: pathlib.Path,
    out_dir: pathlib.Path,
    container_image_path: str,
    container_image_sha256: str,
    steps: int,
) -> CapabilityProbeRecord:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"phase0_probe_{cohort}_{gpu_model}.json"
    if out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing probe output: {out_json}")

    errors: list[str] = []
    wp.init()
    dev = wp.get_device("cuda:0")
    dev_uuid = str(getattr(dev, "uuid", ""))
    dev_arch_int = int(getattr(dev, "arch", 0))
    detected_arch = _arch_int_to_sm(dev_arch_int)
    sm_count = int(getattr(dev, "sm_count", 0))
    dev_name = str(getattr(dev, "name", ""))
    expected_arch = GPU_MODEL_EXPECTED_ARCH[gpu_model]
    if detected_arch != expected_arch:
        errors.append(f"Detected arch {detected_arch} != expected {expected_arch} for {gpu_model}")

    vram_pre = _to_vram_reading(dev_uuid)
    if not vram_pre.telemetry_ok:
        errors.append(f"Pre-probe VRAM telemetry failed: {vram_pre.source}")

    installed = _check_installed_packages(cohort)
    closure_sha, closure_count = _verify_scene_closure(root_dir, scene_manifest)

    abi_ver, compiled_arch, cudart_ver = inspect_built_overlay_symbols(so_path)
    so_sha = sha256_file(so_path)
    if abi_ver != 2:
        errors.append(f"Overlay ABI version mismatch: {abi_ver}")
    if compiled_arch != dev_arch_int:
        errors.append(f"Overlay compiled arch {compiled_arch} != detected GPU arch {dev_arch_int}")
    exp_maj, exp_min = COHORT_EXPECTED_CUDART_MAJOR_MINOR[cohort]
    got_maj, got_min = cudart_ver // 1000, (cudart_ver % 1000) // 10
    if (got_maj, got_min) != (exp_maj, exp_min):
        errors.append(f"Overlay CUDART {got_maj}.{got_min} != cohort {cohort} expected {exp_maj}.{exp_min}")

    synth_dir = out_dir / f"synth_{cohort}_{gpu_model}"
    synth_summary = run_synthetic_suite(so_path=so_path, out_dir=synth_dir)
    synth_ok = bool(synth_summary.get("all_passed", False))
    synth_bits_sha = str(synth_summary.get("raw_bits_sha256", ""))
    if not synth_ok:
        errors.append("Synthetic counterexample suite failed")

    wit_res = _run_witness_injection_probe()
    if not wit_res.passed:
        errors.append(f"Witness injection probe failed: {wit_res.error}")

    scene_results: list[SceneProbeParityResult] = []
    cupti_result = CuptiProbeResult(
        attempted=False,
        passed=False,
        record_count=0,
        dropped_total=0,
        invalid_timestamp_count=0,
        mapped_context_count=0,
        error="not run",
    )
    for sc in ("sharpa_wave", "unitree_g1_with_hands"):
        sc_id: SceneId = sc
        we_snap, we_mj, we_wp, _ = _run_scene_variant(
            root_dir=root_dir, scene=sc_id, variant="W", use_graph=False, steps=steps, so_path=so_path
        )
        wg_snap, wg_mj, wg_wp, _ = _run_scene_variant(
            root_dir=root_dir, scene=sc_id, variant="W", use_graph=True, steps=steps, so_path=so_path
        )
        ug_snap, ug_mj, ug_wp, _ = _run_scene_variant(
            root_dir=root_dir, scene=sc_id, variant="U", use_graph=True, steps=steps, so_path=so_path
        )
        cupti_gz = (out_dir / f"cupti_probe_{cohort}_{gpu_model}.cupti_raw.jsonl.gz") if sc_id == "sharpa_wave" else None
        pg_snap, pg_mj, pg_wp, c_res = _run_scene_variant(
            root_dir=root_dir,
            scene=sc_id,
            variant="PR",
            use_graph=True,
            steps=steps,
            so_path=so_path,
            cupti_out_gz=cupti_gz,
        )
        if c_res is not None:
            cupti_result = c_res
            if not c_res.passed:
                errors.append(f"CUPTI probe failed: {c_res.error}")

        d_ew = _count_state_bit_diffs(we_snap, wg_snap)
        d_wu = _count_state_bit_diffs(wg_snap, ug_snap)
        d_wp = _count_state_bit_diffs(wg_snap, pg_snap)
        mj_u = we_mj | wg_mj | ug_mj | pg_mj
        wp_u = we_wp | wg_wp | ug_wp | pg_wp
        if d_ew != 0 or d_wu != 0 or d_wp != 0 or mj_u != 0 or wp_u != 0:
            errors.append(f"Scene {sc_id} parity/error failure: diffs=({d_ew},{d_wu},{d_wp}) masks=({mj_u},{wp_u})")

        scene_results.append(
            SceneProbeParityResult(
                scene=sc_id,
                nworld=1,
                steps=steps,
                w_eager_ok=(we_mj == 0 and we_wp == 0),
                w_graph_ok=(wg_mj == 0 and wg_wp == 0),
                u_graph_ok=(ug_mj == 0 and ug_wp == 0),
                pr_graph_ok=(pg_mj == 0 and pg_wp == 0),
                w_eager_vs_w_graph_bit_diffs=d_ew,
                w_graph_vs_u_graph_bit_diffs=d_wu,
                w_graph_vs_pr_graph_bit_diffs=d_wp,
                w_graph_final_seven_field_sha256=sha256_state_dict(wg_snap),
                u_graph_final_seven_field_sha256=sha256_state_dict(ug_snap),
                pr_graph_final_seven_field_sha256=sha256_state_dict(pg_snap),
                mj_overflow_union=mj_u,
                warp_error_union=wp_u,
            )
        )

    vram_post = _to_vram_reading(dev_uuid)
    if not vram_post.telemetry_ok:
        errors.append(f"Post-probe VRAM telemetry failed: {vram_post.source}")

    drv = vram_pre.driver_version or vram_post.driver_version
    supports_r580 = parse_driver_major(drv) >= 580 if drv else False

    slurm_ctx = SlurmNodeContext(
        hostname=platform.node(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "local"),
        slurm_partition=os.environ.get("SLURM_JOB_PARTITION", "local"),
        slurm_nodelist=os.environ.get("SLURM_NODELIST", platform.node()),
        slurm_job_qos=os.environ.get("SLURM_JOB_QOS", "local"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        tmpdir=os.environ.get("TMPDIR", ""),
        container_image_path=container_image_path,
        container_image_sha256=container_image_sha256,
    )

    rec = CapabilityProbeRecord(
        cohort=cohort,
        gpu_model_requested=gpu_model,
        expected_arch=expected_arch,
        detected_arch=detected_arch,
        detected_sm_count=sm_count,
        detected_gpu_name=dev_name,
        detected_gpu_uuid=dev_uuid,
        detected_driver_version=drv,
        driver_supports_cu134_r580_plus=supports_r580,
        warp_toolkit_version=str(getattr(wp.config, "cuda_toolkit_version", getattr(wp, "toolkit_version", "unknown"))),
        python_version=platform.python_version(),
        installed_packages=installed,
        slurm_context=slurm_ctx,
        vram_pre=vram_pre,
        vram_post=vram_post,
        overlay_so_path=str(so_path),
        overlay_so_sha256=so_sha,
        overlay_abi_version=abi_ver,
        overlay_compiled_arch=compiled_arch,
        overlay_cudart_version=cudart_ver,
        scene_closure_sha256=closure_sha,
        scene_closure_file_count=closure_count,
        synthetic_counterexamples_passed=synth_ok,
        synthetic_raw_bits_sha256=synth_bits_sha,
        witness_injection=wit_res,
        scene_probes=scene_results,
        cupti_probe=cupti_result,
        overall_passed=(len(errors) == 0),
        errors=errors,
    )
    out_json.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3B Phase 0 allocated-node GPU capability probe")
    ap.add_argument("--cohort", required=True, choices=["cu128", "cu134"])
    ap.add_argument("--gpu-model", required=True, choices=list(GPU_MODEL_EXPECTED_ARCH.keys()))
    ap.add_argument("--root-dir", type=pathlib.Path, required=True)
    ap.add_argument("--scene-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--so-path", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--container-image-path", default="local-uncontainerized")
    ap.add_argument("--container-image-sha256", default="none")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args(argv)
    rec = run_phase0_probe(
        cohort=args.cohort,
        gpu_model=args.gpu_model,
        root_dir=args.root_dir,
        scene_manifest=args.scene_manifest,
        so_path=args.so_path,
        out_dir=args.out_dir,
        container_image_path=args.container_image_path,
        container_image_sha256=args.container_image_sha256,
        steps=args.steps,
    )
    print(
        f"PROBE {rec.gpu_model_requested} ({rec.detected_arch}) driver={rec.detected_driver_version} "
        f"r580+={rec.driver_supports_cu134_r580_plus} overall_passed={rec.overall_passed} errors={len(rec.errors)}"
    )
    return 0 if rec.overall_passed else 2


if __name__ == "__main__":
    sys.exit(main())
