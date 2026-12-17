"""Allocated-node Track 3B-2 fresh-process isolated single-trial worker (V6-1, V6-3, V6-4, V6-5)."""

from __future__ import annotations

import datetime
import os
import pathlib
import platform
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_constants import GPU_MODEL_EXPECTED_ARCH
from navprobe_stage3b.phase1_audit_csr import (
    compare_raw_contact_multisets_csr,
    compute_final_seven_field_sha256,
)
from navprobe_stage3b.phase1_exec_track2_live import (
    Track2TrialSimOutput,
    live_run_track2_trial_sim,
)
from navprobe_stage3b.phase1_inputs import (
    compute_eleven_field_state_sha256,
    load_verified_input_manifest,
    resolve_approved_input_entry,
    save_t0_continuation_npz,
)
from navprobe_stage3b.phase1_job_anchors import verify_certified_job_anchors_for_child
from navprobe_stage3b.phase1_live_device import (
    live_init_gpu_uuid,
    live_query_pool_highwater,
)
from navprobe_stage3b.phase1_preflight import (
    load_and_verify_frozen_contract,
    sha256_file_bytes,
    verify_child_worker_against_job_provenance,
)
from navprobe_stage3b.phase1_runner import (
    capture_gpu_telemetry_snapshot,
    evaluate_phase1_vram_guard,
    select_vram_profile_for_node,
)
from navprobe_stage3b.phase1_schema import Phase1Track3b2TrialSpec
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CuptiTrialRecord,
    Phase1ObserveTrialRecord,
    Phase1TimingTrialRecord,
)
from navprobe_stage3b.phase1_stats import (
    Float32Array,
    verify_scientific_full_trace_parity,
)
from navprobe_stage3b.phase1_types import (
    TRACKED_SEVEN_FIELDS,
    Phase1GpuTelemetrySnapshot,
)
from navprobe_stage3b.phase1_verdicts import (
    CommonExecutionHealth,
    evaluate_cupti_trial_verdict,
    evaluate_observe_trial_verdict,
    evaluate_timing_trial_verdict,
)

Track2TrialRunFn = Callable[
    [Phase1Track3b2TrialSpec, pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path, str, pathlib.Path],
    Track2TrialSimOutput,
]


@dataclass(frozen=True)
class Track2TrialHooks:
    """Explicit DI seam for Track 3B-2 worker so CPU tests drive real control flow & real verdicts (V6-1, V6-5)."""

    init_gpu_uuid: Callable[[], str]
    query_telemetry: Callable[[str], Phase1GpuTelemetrySnapshot]
    query_pool_highwater: Callable[[], tuple[float, str]]
    run_trial_sim: Track2TrialRunFn


def _save_trial_witness_npz(
    path: pathlib.Path,
    *,
    mj_hist: NDArray[np.int32],
    wp_hist: NDArray[np.int32],
    final_snap: dict[str, Float32Array],
) -> str:
    """Persist raw per-step MJ/Warp masks and 7-field final state outside the timing loop (V5-5, V6-3)."""
    payload: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        "mj_overflow_per_step": np.ascontiguousarray(mj_hist, dtype=np.dtype("<i4")),
        "warp_error_per_step": np.ascontiguousarray(wp_hist, dtype=np.dtype("<i4")),
    }
    for f in TRACKED_SEVEN_FIELDS:
        arr = np.ascontiguousarray(final_snap[f], dtype=np.dtype("<f4"))
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        payload[f"final_{f}"] = np.ascontiguousarray(arr, dtype=np.dtype("<f4"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), allow_pickle=False, **payload)
    return sha256_file_bytes(path)


def default_track2_trial_hooks() -> Track2TrialHooks:
    return Track2TrialHooks(
        init_gpu_uuid=live_init_gpu_uuid,
        query_telemetry=capture_gpu_telemetry_snapshot,
        query_pool_highwater=live_query_pool_highwater,
        run_trial_sim=live_run_track2_trial_sim,
    )


def _write_prelaunch_abort_record(
    *,
    spec: Phase1Track3b2TrialSpec,
    out_path: pathlib.Path,
    t_uuid: str,
    start_iso: str,
    slurm_job: str,
    gpu_uuid: str,
    detected_arch: Literal["sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_120"],
    driver_version: str,
    input_sha: str,
    image_sha: str,
    overlay_so_sha: str,
    tel_pre: Phase1GpuTelemetrySnapshot,
    reason: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exp_arch = GPU_MODEL_EXPECTED_ARCH[spec.gpu_model]
    if spec.track == "timing":
        rec_t = Phase1TimingTrialRecord(
            trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
            start_utc_iso=start_iso, hostname=platform.node(), gpu_model=spec.gpu_model,
            expected_arch=exp_arch, detected_arch=detected_arch, gpu_uuid=gpu_uuid, driver_version=driver_version,
            input_bundle_sha256=input_sha, image_sha256=image_sha, overlay_so_sha256=overlay_so_sha,
            scene=spec.scene, window=spec.window, nworld=spec.nworld, steps=spec.steps,
            timing_variant=spec.timing_variant, block_id=spec.block_id, order_in_block=spec.order_in_block,
            schedule_seed=spec.schedule_seed, wall_ms_total=0.0, wall_ms_per_step=0.0,
            t0_state_npz_rel="", t0_state_npz_sha256="", t0_pre_capture_sha256="", t0_post_restore_sha256="",
            t0_restore_matched=False, final_seven_field_sha256="", witness_npz_rel="", witness_npz_sha256="",
            preflight_final_parity_checked=False, preflight_final_unequal_words=0, final_state_all_finite=False,
            step_cursor=0, mj_overflow_union=0, warp_error_union=0, wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="prelaunch_aborted", vram_guard_passed=False, telemetry_pre=tel_pre,
            telemetry_post=tel_pre, trial_passed=False, failure_reason=reason,
        )
        out_path.write_text(rec_t.model_dump_json(indent=2) + "\n", encoding="utf-8")
    elif spec.track == "cupti":
        tv_c: Literal["ALL_U", "ALL_PR"] = "ALL_PR" if spec.timing_variant == "ALL_PR" else "ALL_U"
        rec_c = Phase1CuptiTrialRecord(
            trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
            start_utc_iso=start_iso, gpu_model=spec.gpu_model, expected_arch=exp_arch, detected_arch=detected_arch,
            gpu_uuid=gpu_uuid, driver_version=driver_version, input_bundle_sha256=input_sha,
            image_sha256=image_sha, overlay_so_sha256=overlay_so_sha, scene=spec.scene, window=spec.window,
            nworld=spec.nworld, steps=spec.steps, timing_variant=tv_c, rep_idx=spec.block_id,
            record_count=0, kernel_record_count=0, memset_record_count=0, memcpy_record_count=0,
            invalid_timestamp_count=0, context_count_mapped=0, drop_query_count=0, all_drop_queries_ok_zero=False,
            gpu_interval_union_ms_per_step=0.0, gpu_kernel_sum_ms_per_step=0.0, raw_events_rel="", raw_events_sha256="",
            telemetry_pre=tel_pre, telemetry_post=tel_pre, wp_pool_highwater_source="prelaunch_aborted",
            vram_guard_passed=False, preflight_final_unequal_words=0, mj_overflow_union=0, warp_error_union=0,
            trial_passed=False, failure_reason=reason,
        )
        out_path.write_text(rec_c.model_dump_json(indent=2) + "\n", encoding="utf-8")
    else:
        tv_o: Literal["ALL_U", "ALL_PR"] = "ALL_PR" if spec.timing_variant == "ALL_PR" else "ALL_U"
        rec_o = Phase1ObserveTrialRecord(
            trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
            start_utc_iso=start_iso, gpu_model=spec.gpu_model, expected_arch=exp_arch, detected_arch=detected_arch,
            gpu_uuid=gpu_uuid, driver_version=driver_version, input_bundle_sha256=input_sha,
            image_sha256=image_sha, overlay_so_sha256=overlay_so_sha, scene=spec.scene, window=spec.window,
            nworld=spec.nworld, steps=spec.steps, timing_variant=tv_o, observed_event_count=0,
            truncated_event_count=0, sum_emitted_e=0, sum_selected_b=0, sum_capacity_c=0,
            telemetry_pre=tel_pre, telemetry_post=tel_pre, wp_pool_highwater_source="prelaunch_aborted",
            vram_guard_passed=False, full_trace_parity_checked=False, full_trace_compared_words=0,
            full_trace_unequal_words=0, contacts_multiset_matched=False, mj_overflow_union=0, warp_error_union=0,
            trial_passed=False, failure_reason=reason,
        )
        out_path.write_text(rec_o.model_dump_json(indent=2) + "\n", encoding="utf-8")


def execute_track3b2_single_trial_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    trial_spec_id: str,
    job_provenance_path: pathlib.Path,
    expected_job_provenance_sha256: str,
    certified_anchors_path: pathlib.Path,
    expected_certified_anchors_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    artifacts_root: pathlib.Path,
    out_path: pathlib.Path,
    require_slurm: bool = True,
    hooks: Track2TrialHooks | None = None,
) -> int:
    """Execute ONE isolated Track 3B-2 trial; stops IMMEDIATELY before allocation on prelaunch guard failure (V6-1..V6-5)."""
    hk = default_track2_trial_hooks() if hooks is None else hooks
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing trial output: {out_path}")
    contract, _ = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    matches = [s for s in contract.track3b2_trials if s.trial_spec_id == trial_spec_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous trial_spec_id: {trial_spec_id!r}")
    spec: Phase1Track3b2TrialSpec = matches[0]
    exp_arch = GPU_MODEL_EXPECTED_ARCH[spec.gpu_model]

    gpu_uuid = hk.init_gpu_uuid()
    job_prov = verify_child_worker_against_job_provenance(
        job_provenance_path=job_provenance_path, expected_job_provenance_sha256=expected_job_provenance_sha256,
        requested_gpu_model=spec.gpu_model, contract_path=contract_path, expected_contract_sha256=expected_contract_sha256,
        input_manifest_path=input_manifest_path, expected_input_manifest_sha256=expected_input_manifest_sha256,
        local_scenes_dir=local_scenes_dir, overlay_so_path=overlay_so_path,
        env=os.environ, detected_gpu_uuid=gpu_uuid, require_slurm=require_slurm,
    )
    input_manifest, _ = load_verified_input_manifest(input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root)
    ent = resolve_approved_input_entry(
        input_manifest, scene=spec.scene, window=spec.window, nworld=spec.nworld,
        steps=spec.steps, logical_env_ids=tuple(range(spec.nworld)),
    )
    _anc_rec, anchors_by_cid = verify_certified_job_anchors_for_child(
        anchors_path=certified_anchors_path, expected_anchors_sha256=expected_certified_anchors_sha256, job_prov=job_prov
    )

    start_iso = datetime.datetime.now(tz=datetime.UTC).isoformat()
    t_uuid = str(uuid.uuid4())
    slurm_job = job_prov.slurm.slurm_job_id

    # V6-1: IMMEDIATELY abort BEFORE input loading, model allocation, warmup, capture, or replay on prelaunch failure!
    tel_pre = hk.query_telemetry(gpu_uuid)
    pre_pool_mib, pre_pool_src = hk.query_pool_highwater()
    pre_vg_ok = False
    pre_vg_reason = "pre_telemetry_failed"
    vram_profile = None
    if tel_pre.telemetry_ok and tel_pre.mem_total_mib is not None and tel_pre.mem_free_mib is not None:
        vram_profile = select_vram_profile_for_node(spec.gpu_model, tel_pre.mem_total_mib, contract.vram_guard_profiles)
        pre_vg = evaluate_phase1_vram_guard(
            profile=vram_profile, phase="prelaunch", free_mib=tel_pre.mem_free_mib,
            pool_highwater_mib=pre_pool_mib, pool_highwater_source=pre_pool_src,
        )
        pre_vg_ok = pre_vg.passed
        pre_vg_reason = ";".join(pre_vg.reasons)
    else:
        pre_vg_reason = f"pre_telemetry_failed:{tel_pre.error}"

    if not pre_vg_ok or vram_profile is None:
        _write_prelaunch_abort_record(
            spec=spec, out_path=out_path, t_uuid=t_uuid, start_iso=start_iso, slurm_job=slurm_job,
            gpu_uuid=gpu_uuid, detected_arch=job_prov.detected_arch, driver_version=job_prov.detected_driver_version,
            input_sha=ent.sha256, image_sha=job_prov.slurm.container_image_sha256,
            overlay_so_sha=job_prov.overlay_so_sha256, tel_pre=tel_pre,
            reason=f"prelaunch_vram_guard_failed:{pre_vg_reason}",
        )
        return 2

    # V6-5: O(1) verified lookup of job-certified preflight anchor (no 576x per-child kinematic re-audits!)
    pf_final_sha = ""
    pf_trace_path: pathlib.Path | None = None
    pf_anchor_certified = False
    if spec.preflight_cell_id is not None:
        if spec.preflight_cell_id not in anchors_by_cid:
            raise RuntimeError(f"Certified job anchors missing preflight_cell_id={spec.preflight_cell_id!r}")
        anc = anchors_by_cid[spec.preflight_cell_id]
        if anc.approved_input_bundle_sha256 != ent.sha256:
            raise RuntimeError(f"Certified anchor input SHA {anc.approved_input_bundle_sha256} != manifest {ent.sha256}")
        pf_final_sha = anc.verified_final_seven_field_sha256
        pf_trace_path = (artifacts_root / anc.verified_trace_npz_rel).resolve()
        pf_anchor_certified = True

    frozen_in_path = (artifacts_root / ent.rel_path).resolve()
    sim = hk.run_trial_sim(
        spec, local_scenes_dir, overlay_so_path, stage3a_t350_ckpt_path, frozen_in_path, ent.sha256, out_path
    )

    tel_post = hk.query_telemetry(gpu_uuid)
    pool_mib, pool_src = hk.query_pool_highwater()
    post_vg = evaluate_phase1_vram_guard(
        profile=vram_profile, phase="post_cell",
        free_mib=(tel_post.mem_free_mib if tel_post.mem_free_mib is not None else -1.0),
        pool_highwater_mib=pool_mib, pool_highwater_source=pool_src,
    )
    post_vg_ok = bool(tel_post.telemetry_ok and tel_post.mem_free_mib is not None and post_vg.passed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0_path = out_path.with_suffix(".t0_state.npz")
    t0_pre_sha = compute_eleven_field_state_sha256(sim.pre_state)
    t0_post_sha = compute_eleven_field_state_sha256(sim.post_state)
    t0_npz_sha = save_t0_continuation_npz(t0_path, pre_state=sim.pre_state, post_state=sim.post_state)
    t0_rel = str(t0_path.resolve().relative_to(artifacts_root.resolve()))

    mj_or = int(np.bitwise_or.reduce(sim.mj_hist))
    wp_or = int(np.bitwise_or.reduce(sim.wp_hist))
    final_sha = compute_final_seven_field_sha256(sim.final_snap)
    all_fin = all(bool(np.all(np.isfinite(sim.final_snap[f]))) for f in TRACKED_SEVEN_FIELDS)
    pf_diff = 0 if (not pf_final_sha or final_sha == pf_final_sha) else 1

    common_health = CommonExecutionHealth(
        all_finite=all_fin, t0_state_npz_sha256=t0_npz_sha, t0_pre_capture_sha256=t0_pre_sha,
        t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha),
        mj_overflow_union=mj_or, warp_error_union=wp_or, step_cursor=sim.step_cursor,
        expected_steps=spec.steps, pre_telemetry_ok=tel_pre.telemetry_ok, post_telemetry_ok=tel_post.telemetry_ok,
        pre_vram_guard_passed=pre_vg_ok, post_vram_guard_passed=post_vg_ok, wp_pool_highwater_source=pool_src,
        deterministic_preflight_required=(spec.timing_variant != "NONE_W"),
        preflight_final_parity_checked=(spec.timing_variant != "NONE_W"), preflight_final_unequal_words=pf_diff,
    )
    wit_path = out_path.with_suffix(".witness.npz")
    wit_sha = _save_trial_witness_npz(wit_path, mj_hist=sim.mj_hist, wp_hist=sim.wp_hist, final_snap=sim.final_snap)
    wit_rel = str(wit_path.resolve().relative_to(artifacts_root.resolve()))

    if spec.track == "timing":
        tv_verdict = evaluate_timing_trial_verdict(
            health=common_health, wall_ms_total=sim.wall_ms, wall_ms_per_step=sim.wall_ms / float(spec.steps),
            witness_npz_sha256=wit_sha,
        )
        rec_t = Phase1TimingTrialRecord(
            trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
            start_utc_iso=start_iso, hostname=platform.node(), gpu_model=spec.gpu_model,
            expected_arch=exp_arch, detected_arch=job_prov.detected_arch, gpu_uuid=gpu_uuid,
            driver_version=job_prov.detected_driver_version, input_bundle_sha256=ent.sha256,
            image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
            scene=spec.scene, window=spec.window, nworld=spec.nworld, steps=spec.steps,
            timing_variant=spec.timing_variant, block_id=spec.block_id, order_in_block=spec.order_in_block,
            schedule_seed=spec.schedule_seed, wall_ms_total=sim.wall_ms, wall_ms_per_step=sim.wall_ms / float(spec.steps),
            t0_state_npz_rel=t0_rel, t0_state_npz_sha256=t0_npz_sha, t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha),
            final_seven_field_sha256=final_sha, witness_npz_rel=wit_rel, witness_npz_sha256=wit_sha,
            preflight_final_parity_checked=(spec.timing_variant != "NONE_W"), preflight_final_unequal_words=pf_diff,
            final_state_all_finite=all_fin, step_cursor=sim.step_cursor, mj_overflow_union=mj_or,
            warp_error_union=wp_or, wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
            vram_guard_passed=(pre_vg_ok and post_vg_ok), telemetry_pre=tel_pre, telemetry_post=tel_post,
            trial_passed=tv_verdict.passed, failure_reason=";".join(tv_verdict.reasons),
        )
        out_path.write_text(rec_t.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return 0 if tv_verdict.passed else 2

    if spec.track == "cupti":
        assert sim.cupti_rep is not None and sim.cupti_raw_events_path is not None
        rep_path = out_path.with_suffix(".cupti_report.json")
        rep_path.write_text(sim.cupti_rep.model_dump_json(indent=2) + "\n", encoding="utf-8")
        rep_sha = sha256_file_bytes(rep_path)
        rep_rel = str(rep_path.resolve().relative_to(artifacts_root.resolve()))
        ev_rel = str(sim.cupti_raw_events_path.resolve().relative_to(artifacts_root.resolve()))
        cv = evaluate_cupti_trial_verdict(
            health=common_health, cupti_health_ok=sim.cupti_rep.health_ok,
            all_drop_queries_ok=sim.cupti_rep.all_drop_queries_ok,
            warmup_dropped_total=sim.cupti_rep.warmup_dropped_total,
            measured_dropped_total=sim.cupti_rep.measured_dropped_total,
            warmup_invalid_timestamp_count=sim.cupti_rep.warmup_invalid_timestamp_count,
            invalid_timestamp_count=sim.cupti_rep.invalid_timestamp_count,
            record_count=sim.cupti_rep.record_count, kernel_record_count=sim.cupti_rep.kernel_record_count,
            context_count_mapped=len(sim.cupti_rep.mapped_context_handles),
            raw_events_sha256=sim.cupti_rep.raw_events_sha256, cupti_report_sha256=rep_sha, witness_npz_sha256=wit_sha,
        )
        tv_c: Literal["ALL_U", "ALL_PR"] = "ALL_PR" if spec.timing_variant == "ALL_PR" else "ALL_U"
        rec_c = Phase1CuptiTrialRecord(
            trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
            start_utc_iso=start_iso, gpu_model=spec.gpu_model, expected_arch=exp_arch,
            detected_arch=job_prov.detected_arch, gpu_uuid=gpu_uuid, driver_version=job_prov.detected_driver_version,
            input_bundle_sha256=ent.sha256, image_sha256=job_prov.slurm.container_image_sha256,
            overlay_so_sha256=job_prov.overlay_so_sha256, scene=spec.scene, window=spec.window,
            nworld=spec.nworld, steps=spec.steps, timing_variant=tv_c, rep_idx=spec.block_id,
            record_count=sim.cupti_rep.record_count, kernel_record_count=sim.cupti_rep.kernel_record_count,
            memset_record_count=sim.cupti_rep.memset_record_count, memcpy_record_count=sim.cupti_rep.memcpy_record_count,
            invalid_timestamp_count=sim.cupti_rep.invalid_timestamp_count,
            context_count_mapped=len(sim.cupti_rep.mapped_context_handles),
            drop_query_count=len(sim.cupti_rep.warmup_drop_queries) + len(sim.cupti_rep.measured_drop_queries),
            all_drop_queries_ok_zero=(
                sim.cupti_rep.all_drop_queries_ok and sim.cupti_rep.warmup_dropped_total == 0
                and sim.cupti_rep.measured_dropped_total == 0
            ),
            gpu_interval_union_ms_per_step=sim.cupti_rep.gpu_union_ms_per_step,
            gpu_kernel_sum_ms_per_step=sim.cupti_rep.gpu_sum_ms_per_step,
            raw_events_rel=ev_rel, raw_events_sha256=sim.cupti_rep.raw_events_sha256,
            cupti_report_json_rel=rep_rel, cupti_report_json_sha256=rep_sha,
            witness_npz_rel=wit_rel, witness_npz_sha256=wit_sha,
            t0_state_npz_rel=t0_rel, t0_state_npz_sha256=t0_npz_sha, t0_pre_capture_sha256=t0_pre_sha,
            t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha),
            final_seven_field_sha256=final_sha, final_state_all_finite=all_fin, step_cursor=sim.step_cursor,
            wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
            telemetry_pre=tel_pre, telemetry_post=tel_post, cupti_health_ok=sim.cupti_rep.health_ok,
            warmup_invalid_timestamp_count=sim.cupti_rep.warmup_invalid_timestamp_count,
            vram_guard_passed=(pre_vg_ok and post_vg_ok), preflight_final_unequal_words=pf_diff,
            mj_overflow_union=mj_or, warp_error_union=wp_or, trial_passed=cv.passed, failure_reason=";".join(cv.reasons),
        )
        out_path.write_text(rec_c.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return 0 if cv.passed else 2

    # Observe track
    assert (
        sim.obs_rep is not None and sim.obs_raw_npz_path is not None and sim.obs_trace is not None
        and sim.obs_contact_offsets is not None and sim.obs_contact_worldids is not None
        and sim.obs_contact_geoms is not None and pf_trace_path is not None
    )
    obs_raw_sha = sha256_file_bytes(sim.obs_raw_npz_path)
    obs_rep_p = out_path.with_suffix(".observe_report.json")
    obs_rep_p.write_text(sim.obs_rep.model_dump_json(indent=2) + "\n", encoding="utf-8")
    obs_rep_sha = sha256_file_bytes(obs_rep_p)
    obs_trace_npz = out_path.with_suffix(".observe_trace.npz")
    obs_save: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        **sim.obs_trace,
        "logical_env_ids": np.arange(spec.nworld, dtype=np.dtype("<i4")),
        "mj_overflow_per_step": sim.mj_hist, "warp_error_per_step": sim.wp_hist,
        "contact_offsets": sim.obs_contact_offsets,
        "contact_worldid_flat": sim.obs_contact_worldids,
        "contact_geom_flat": sim.obs_contact_geoms,
    }
    np.savez(str(obs_trace_npz), allow_pickle=False, **obs_save)
    obs_trace_sha = sha256_file_bytes(obs_trace_npz)

    with np.load(str(pf_trace_path), allow_pickle=False) as uz:
        unobs_trace: dict[str, Float32Array] = {f: np.ascontiguousarray(uz[f]) for f in TRACKED_SEVEN_FIELDS}
        unobs_mj, unobs_wp = np.ascontiguousarray(uz["mj_overflow_per_step"]), np.ascontiguousarray(uz["warp_error_per_step"])
        unobs_off, unobs_wid, unobs_geom = (
            np.ascontiguousarray(uz["contact_offsets"]),
            np.ascontiguousarray(uz["contact_worldid_flat"]),
            np.ascontiguousarray(uz["contact_geom_flat"]),
        )
    csr_v = compare_raw_contact_multisets_csr(
        scene=spec.scene, offsets_a=sim.obs_contact_offsets, worldid_flat_a=sim.obs_contact_worldids,
        geom_flat_a=sim.obs_contact_geoms, offsets_b=unobs_off, worldid_flat_b=unobs_wid, geom_flat_b=unobs_geom,
        steps_a=spec.steps, nworld_a=spec.nworld,
    )
    parity = verify_scientific_full_trace_parity(
        sim.obs_trace, unobs_trace, scene=spec.scene, expected_nworld=spec.nworld, expected_steps=spec.steps,
        mj_overflow_per_step_a=sim.mj_hist, warp_error_per_step_a=sim.wp_hist, witness_recomputed_a=pf_anchor_certified,
        mj_overflow_per_step_b=unobs_mj, warp_error_per_step_b=unobs_wp, witness_recomputed_b=pf_anchor_certified,
        contacts_matched=csr_v.matched,
    )
    witness_inherited = bool(pf_anchor_certified and parity.valid_match)
    ov = evaluate_observe_trial_verdict(
        health=common_health, obs_health_ok=sim.obs_rep.health_ok, truncated=sim.obs_rep.truncated,
        observed_event_count=sim.obs_rep.cursor_total, sum_capacity_c=sim.obs_rep.total_sum_c,
        full_trace_parity_valid=parity.valid_match, contacts_multiset_matched=csr_v.matched,
        witness_inherited_from_certified_anchor=witness_inherited,
        observe_trace_npz_sha256=obs_trace_sha, observe_raw_npz_sha256=obs_raw_sha,
        observe_report_json_sha256=obs_rep_sha,
    )
    tv_o: Literal["ALL_U", "ALL_PR"] = "ALL_PR" if spec.timing_variant == "ALL_PR" else "ALL_U"
    rec_o = Phase1ObserveTrialRecord(
        trial_spec_id=spec.trial_spec_id, trial_uuid=t_uuid, slurm_job_id=slurm_job, pid=os.getpid(),
        start_utc_iso=start_iso, gpu_model=spec.gpu_model, expected_arch=exp_arch, detected_arch=job_prov.detected_arch,
        gpu_uuid=gpu_uuid, driver_version=job_prov.detected_driver_version, input_bundle_sha256=ent.sha256,
        image_sha256=job_prov.slurm.container_image_sha256, overlay_so_sha256=job_prov.overlay_so_sha256,
        scene=spec.scene, window=spec.window, nworld=spec.nworld, steps=spec.steps, timing_variant=tv_o,
        observed_event_count=sim.obs_rep.cursor_total, truncated_event_count=int(sim.obs_rep.truncated),
        sum_emitted_e=sim.obs_rep.total_sum_e, sum_selected_b=sim.obs_rep.total_sum_b,
        sum_capacity_c=sim.obs_rep.total_sum_c,
        observe_trace_npz_rel=str(obs_trace_npz.resolve().relative_to(artifacts_root.resolve())),
        observe_trace_npz_sha256=obs_trace_sha,
        observe_raw_npz_rel=str(sim.obs_raw_npz_path.resolve().relative_to(artifacts_root.resolve())),
        observe_raw_npz_sha256=obs_raw_sha,
        observe_report_json_rel=str(obs_rep_p.resolve().relative_to(artifacts_root.resolve())),
        observe_report_json_sha256=obs_rep_sha,
        t0_state_npz_rel=t0_rel, t0_state_npz_sha256=t0_npz_sha, t0_pre_capture_sha256=t0_pre_sha,
        t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha),
        final_seven_field_sha256=final_sha, final_state_all_finite=all_fin, step_cursor=sim.step_cursor,
        wp_pool_highwater_mib=pool_mib, wp_pool_highwater_source=pool_src,
        telemetry_pre=tel_pre, telemetry_post=tel_post, vram_guard_passed=(pre_vg_ok and post_vg_ok),
        full_trace_parity_checked=True, full_trace_compared_words=parity.compared_float32_words,
        full_trace_unequal_words=parity.unequal_float32_words, contacts_multiset_matched=csr_v.matched,
        witness_inherited_from_certified_anchor=witness_inherited, mj_overflow_union=mj_or, warp_error_union=wp_or,
        trial_passed=ov.passed, failure_reason=";".join(ov.reasons),
    )
    out_path.write_text(rec_o.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return 0 if ov.passed else 2
