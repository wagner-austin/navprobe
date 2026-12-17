"""Strict CPU unit & counterexample tests for Stage 3B Phase 1 v7 (V6-1 verdicts, V6-2 cross-artifact binding, V6-6 pins)."""

from __future__ import annotations

import hashlib
import pathlib
import shutil

import numpy as np
import pytest

from navprobe_stage3b.phase0_constants import PINNED_STAGE3A_SCENE_CLOSURE_SHA256
from navprobe_stage3b.phase1_audit import audit_rollout_artifact_from_disk
from navprobe_stage3b.phase1_audit_archive import (
    audit_stage3a_archive_reference_edge_from_disk,
)
from navprobe_stage3b.phase1_audit_csr import (
    BaseHardwarePins,
    EndpointProvenancePins,
    compare_raw_contact_multisets_csr,
    compute_final_seven_field_sha256,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_audit_edges import (
    audit_frozen_comparison_edge_from_disk,
    certify_completed_ladder_stages_from_disk,
)
from navprobe_stage3b.phase1_cli import main as phase1_cli_main
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    FrozenInputManifestEntry,
    StateArrayMap,
    compute_eleven_field_state_sha256,
    expected_continuation_shape,
    make_input_bundle_key,
    save_t0_continuation_npz,
)
from navprobe_stage3b.phase1_physical_witness import (
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    KinematicWitnessArrays,
    compute_per_frame_min_moving_geom_z_tw,
    evaluate_recomputed_physical_witnesses,
    validate_sharpa_tactile_sensor_metadata,
)
from navprobe_stage3b.phase1_plan import build_phase1_frozen_contract
from navprobe_stage3b.phase1_runner import evaluate_phase1_vram_guard
from navprobe_stage3b.phase1_schema import Phase1RolloutCellSpec, Phase1RolloutRecord
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_timing_stats import (
    ApprovedCellTimingPins,
    aggregate_cell_timing_ratios,
)
from navprobe_stage3b.phase1_types import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_FIELD_DIMS,
    STAGE3A_T350_CKPT_SHA256,
    TRACKED_SEVEN_FIELDS,
    Phase1GpuTelemetrySnapshot,
    SceneId,
)
from navprobe_stage3b.phase1_verdicts import (
    CommonExecutionHealth,
    evaluate_cupti_trial_verdict,
    evaluate_observe_trial_verdict,
    evaluate_timing_trial_verdict,
)
from stage3_pkg.schema import SCENE_EXPECTED_SCHEMAS
from stage3_pkg.tactile import evaluate_tactile_witness


def make_healthy_telemetry(gpu_uuid: str = "GPU-fixture", *, free_mib: float = 15000.0, total_mib: float = 16384.0) -> Phase1GpuTelemetrySnapshot:
    return Phase1GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-11T00:00:00Z", gpu_uuid=gpu_uuid, sm_clock_mhz=1380, mem_clock_mhz=877,
        temp_c=40, power_w=100.0, gpu_util_pct=50, mem_used_mib=total_mib - free_mib,
        mem_free_mib=free_mib, mem_total_mib=total_mib, telemetry_ok=True,
    )


SHARPA_PINNED_SENSOR_ADR = np.array([0, 2130, 4269, 6408, 8547], dtype=np.int32)
SHARPA_PINNED_SENSOR_DIM = np.array(list(SHARPA_EXPECTED_TACTILE_SENSOR_DIMS), dtype=np.int32)
SHARPA_PINNED_SENSOR_CUTOFF = np.zeros((5,), dtype=np.float64)


def qpos_based_mock_kinematics(scene: SceneId, qpos: Float32Array, _logical_env_ids: tuple[int, ...]) -> KinematicWitnessArrays:
    """Synthetic kinematic recomputer deriving body/geom/mug z DIRECTLY from raw qpos[:, :, 2] (V5-3)."""
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    t_len, nworld, _nq = qpos.shape
    root_z = qpos[:, :, 2].astype(np.float64)
    bcom = np.broadcast_to(root_z[:, :, np.newaxis], (t_len, nworld, sc.nbody - 1)).copy()
    mgeom = (root_z - 0.005).copy()
    mug_z: np.ndarray[tuple[int, ...], np.dtype[np.float64]] | None = root_z.copy() if scene == "sharpa_wave" else None
    if scene == "sharpa_wave":
        return KinematicWitnessArrays(
            body_com_z_kin=bcom,
            min_moving_coll_geom_z_tw=mgeom,
            mug_bottom_z_kin=mug_z,
            sensor_adr=SHARPA_PINNED_SENSOR_ADR.copy(),
            sensor_dim=SHARPA_PINNED_SENSOR_DIM.copy(),
            sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF.copy(),
        )
    return KinematicWitnessArrays(body_com_z_kin=bcom, min_moving_coll_geom_z_tw=mgeom, mug_bottom_z_kin=mug_z)


def build_consistent_state_and_fields(
    *,
    cell: Phase1RolloutCellSpec,
    root_z: float = 0.25,
    perturb_qpos_env0_step1: float = 0.0,
) -> tuple[dict[str, Float32Array], Float32Array, StateArrayMap]:
    """Build mathematically consistent 7-field trajectory, ctrl_seq, and frame-0 11-field t0 state (V6-2)."""
    dims = SCENE_FIELD_DIMS[cell.scene]
    sc = SCENE_EXPECTED_SCHEMAS[cell.scene]
    t_len = cell.steps + 1
    fields: dict[str, Float32Array] = {}
    for f in TRACKED_SEVEN_FIELDS:
        arr = np.full((t_len, cell.nworld, dims[f]), np.float32(0.5), dtype=np.dtype("<f4"))
        for slot, eid in enumerate(cell.logical_env_ids):
            arr[:, slot, :] = np.float32(0.5 + 0.01 * float(eid))
        if f == "qpos":
            arr[:, :, 2] = np.float32(root_z)
            if cell.scene == "sharpa_wave":
                start_abs = 350 if cell.window.startswith("t350_") else 0
                for frame_i in range(t_len):
                    if start_abs + frame_i >= 400:
                        arr[frame_i, :, 2] = np.float32(root_z + 0.07)
            if perturb_qpos_env0_step1 != 0.0:
                arr[1, cell.logical_env_ids.index(0), 0] = np.float32(arr[1, cell.logical_env_ids.index(0), 0] + perturb_qpos_env0_step1)
        if f == "sensordata" and cell.scene == "sharpa_wave":
            arr[:, :, :] = np.float32(0.0)
            for slot, eid in enumerate(cell.logical_env_ids):
                arr[:, slot, :900] = np.float32(0.25 + 0.001 * float(eid))
        fields[f] = arr

    ctrl_seq: Float32Array = np.zeros((cell.steps, cell.nworld, sc.nu), dtype=np.dtype("<f4"))
    for slot, eid in enumerate(cell.logical_env_ids):
        ctrl_seq[:, slot, :] = np.float32(0.1 + 0.005 * float(eid))

    # Real frame-0 11-field continuation state matching fields[f][0] and ctrl_seq[0]!
    t0_state: StateArrayMap = {}
    for fld in CONTINUATION_ELEVEN_FIELDS:
        if fld in TRACKED_SEVEN_FIELDS:
            t0_state[fld] = np.ascontiguousarray(fields[fld][0], dtype=np.dtype("<f4"))
        elif fld == "ctrl":
            t0_state[fld] = np.ascontiguousarray(ctrl_seq[0], dtype=np.dtype("<f4"))
        else:
            t0_state[fld] = np.zeros(expected_continuation_shape(cell.scene, cell.nworld, fld), dtype=np.dtype("<f4"))
    return fields, ctrl_seq, t0_state


def write_complete_rollout_fixture(
    *,
    artifacts_root: pathlib.Path,
    cell: Phase1RolloutCellSpec,
    image_sha: str,
    overlay_sha: str,
    driver_version: str = "580.82.07",
    process_uuid: str | None = None,
    root_z: float = 0.25,
    fabricate_saved_heights: bool = False,
    omit_input_bundle: bool = False,
    tamper_t0_post: bool = False,
    perturb_qpos_env0_step1: float = 0.0,
    shared_input_rel_override: str | None = None,
) -> tuple[Phase1RolloutRecord, pathlib.Path, FrozenInputManifestEntry]:
    """Write strictly consistent rollout NPZ, frozen input bundle, checkpoint NPZ (when needed) & 11-field t0 NPZ (V6-2)."""
    fields, ctrl_seq, pre_st = build_consistent_state_and_fields(
        cell=cell, root_z=root_z, perturb_qpos_env0_step1=perturb_qpos_env0_step1
    )
    # For shared/self t350 checkpoints, deliberately give unused pre-checkpoint qpos0 a different value to prove V6-2 semantics!
    qpos0_in = (fields["qpos"][0] + np.float32(3.0)) if cell.checkpoint_source != "none" else fields["qpos"][0]
    qvel0_in = (fields["qvel"][0] + np.float32(2.0)) if cell.checkpoint_source != "none" else fields["qvel"][0]

    bkey = make_input_bundle_key(
        scene=cell.scene, window=cell.window, nworld=cell.nworld, steps=cell.steps, logical_env_ids=cell.logical_env_ids
    )
    in_rel = shared_input_rel_override or f"frozen_inputs/{bkey}.npz"
    in_path = artifacts_root / in_rel
    in_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(in_path),
        qpos0=np.ascontiguousarray(qpos0_in, dtype=np.dtype("<f4")),
        qvel0=np.ascontiguousarray(qvel0_in, dtype=np.dtype("<f4")),
        ctrl_seq=np.ascontiguousarray(ctrl_seq, dtype=np.dtype("<f4")),
        logical_env_ids=np.array(cell.logical_env_ids, dtype=np.dtype("<i4")),
    )
    in_sha = hashlib.sha256(in_path.read_bytes()).hexdigest()
    if omit_input_bundle:
        in_path.unlink()

    ckpt_rel = ""
    ckpt_sha = ""
    if cell.saves_self_t350_ckpt:
        self_ckpt_p = artifacts_root / "rollouts" / f"{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
        self_ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(self_ckpt_p), allow_pickle=False, **pre_st)
    if cell.checkpoint_source == "self_n1_t350":
        ckpt_rel = f"rollouts/{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
        ckpt_p = artifacts_root / ckpt_rel
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        if not ckpt_p.is_file():
            np.savez(str(ckpt_p), allow_pickle=False, **pre_st)
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    elif cell.checkpoint_source == "stage3a_ac59348e":
        # Shared env-0 broadcast checkpoint (all worlds start from env0 state!)
        for fld in CONTINUATION_ELEVEN_FIELDS:
            pre_st[fld] = np.ascontiguousarray(np.tile(pre_st[fld][:1], (cell.nworld,) + (1,) * (pre_st[fld].ndim - 1)), dtype=np.dtype("<f4"))
            if fld in TRACKED_SEVEN_FIELDS:
                fields[fld][0] = pre_st[fld]
        ckpt_rel = f"checkpoints/{cell.cell_id}_stage3a_t350_ckpt.npz"
        ckpt_p = artifacts_root / ckpt_rel
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        env0_ckpt = {fld: np.ascontiguousarray(pre_st[fld][:1], dtype=np.dtype("<f4")) for fld in CONTINUATION_ELEVEN_FIELDS}
        np.savez(str(ckpt_p), allow_pickle=False, **env0_ckpt)
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

    post_st: StateArrayMap = {k: v.copy() for k, v in pre_st.items()}
    if tamper_t0_post:
        post_st["qpos"] = np.ones_like(post_st["qpos"])
    t0_pre_sha = compute_eleven_field_state_sha256(pre_st)
    t0_post_sha = compute_eleven_field_state_sha256(post_st)
    t0_rel = f"rollouts/{cell.cell_id}_t0_state.npz"
    t0_sha = save_t0_continuation_npz(artifacts_root / t0_rel, pre_state=pre_st, post_state=post_st)

    kin = qpos_based_mock_kinematics(cell.scene, fields["qpos"], cell.logical_env_ids)
    bcom = np.full_like(kin.body_com_z_kin, 0.8) if fabricate_saved_heights else kin.body_com_z_kin
    mgeom = np.full_like(kin.min_moving_coll_geom_z_tw, 0.1) if fabricate_saved_heights else kin.min_moving_coll_geom_z_tw

    offsets = np.arange(0, (cell.steps + 1) * cell.nworld, cell.nworld, dtype=np.dtype("<i4"))
    wflat = np.tile(np.arange(cell.nworld, dtype=np.dtype("<i4")), cell.steps)
    gflat = np.array([(1, 2 + (eid % 5)) for _ in range(cell.steps) for eid in cell.logical_env_ids], dtype=np.dtype("<i4")).reshape((-1, 2))
    payload: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        **fields,
        "logical_env_ids": np.array(cell.logical_env_ids, dtype=np.dtype("<i4")),
        "applied_ctrl_seq": np.ascontiguousarray(ctrl_seq, dtype=np.dtype("<f4")),
        "mj_overflow_per_step": np.zeros((cell.steps,), dtype=np.dtype("<i4")),
        "warp_error_per_step": np.zeros((cell.steps,), dtype=np.dtype("<i4")),
        "contact_offsets": offsets, "contact_worldid_flat": wflat, "contact_geom_flat": gflat,
        "body_com_z_kin": bcom, "min_moving_coll_geom_z_tw": mgeom,
    }
    if kin.mug_bottom_z_kin is not None:
        payload["mug_bottom_z_kin"] = np.full_like(kin.mug_bottom_z_kin, 0.5) if fabricate_saved_heights else kin.mug_bottom_z_kin
    trace_rel = f"rollouts/{cell.cell_id}_trace.npz"
    trace_p = artifacts_root / trace_rel
    trace_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(trace_p), allow_pickle=False, **payload)
    trace_sha = hashlib.sha256(trace_p.read_bytes()).hexdigest()

    tel = make_healthy_telemetry("GPU-fixture")
    rec = Phase1RolloutRecord(
        cell_id=cell.cell_id, process_uuid=process_uuid or f"proc-{cell.cell_id}", pid=12345,
        start_utc_iso="2026-12-11T00:00:00Z", slurm_job_id="70001", hostname="hpc3-gpu-17-04",
        gpu_model=cell.gpu_model, expected_arch=cell.expected_arch, detected_arch=cell.expected_arch,
        gpu_uuid="GPU-fixture", driver_version=driver_version, image_sha256=image_sha, overlay_so_sha256=overlay_sha,
        input_bundle_rel=in_rel, input_bundle_sha256=in_sha, checkpoint_source=cell.checkpoint_source,
        checkpoint_npz_rel=ckpt_rel, checkpoint_sha256=ckpt_sha, ladder_stage=cell.ladder_stage,
        scene=cell.scene, window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant,
        trace_npz_rel=trace_rel, trace_npz_sha256=trace_sha, t0_state_npz_rel=t0_rel, t0_state_npz_sha256=t0_sha,
        final_seven_field_sha256=compute_final_seven_field_sha256(fields), t0_pre_capture_sha256=t0_pre_sha,
        t0_post_restore_sha256=t0_post_sha, t0_restore_matched=(t0_pre_sha == t0_post_sha), step_cursor=cell.steps,
        mj_overflow_union=0, warp_error_union=0, all_finite=True, physical_witness_passed=True,
        wp_pool_highwater_mib=128.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        telemetry_pre=tel, telemetry_post=tel, vram_guard_passed=True, passed=True,
    )
    rec_p = artifacts_root / "rollouts" / f"{cell.cell_id}_record.json"
    rec_p.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    is_shared_ckpt = cell.checkpoint_source == "stage3a_ac59348e"
    man_ent = FrozenInputManifestEntry(
        bundle_key=bkey, scene=cell.scene, window=cell.window, nworld=cell.nworld,
        steps=cell.steps, logical_env_ids=cell.logical_env_ids, rel_path=in_rel, sha256=in_sha,
        checkpoint_rel_path=(ckpt_rel if is_shared_ckpt else ""),
        checkpoint_sha256=(ckpt_sha if is_shared_ckpt else ""),
    )
    return rec, rec_p, man_ent


def test_v6_1_verdicts_and_unavailable_pool_fail_closed() -> None:
    contract = build_phase1_frozen_contract()
    v100_prof = next(p for p in contract.vram_guard_profiles if p.gpu_model == "V100")
    # V6-1: unavailable pool telemetry MUST fail closed (never treated as measured 0 MiB!)
    vg_bad = evaluate_phase1_vram_guard(
        profile=v100_prof, phase="post_cell", free_mib=15000.0, pool_highwater_mib=0.0, pool_highwater_source="unavailable"
    )
    assert vg_bad.passed is False and any("wp_pool_highwater_unavailable" in r for r in vg_bad.reasons)

    ok_h = CommonExecutionHealth(
        all_finite=True, t0_state_npz_sha256="b" * 64, t0_pre_capture_sha256="a" * 64, t0_post_restore_sha256="a" * 64,
        t0_restore_matched=True, mj_overflow_union=0, warp_error_union=0, step_cursor=50, expected_steps=50,
        pre_telemetry_ok=True, post_telemetry_ok=True, pre_vram_guard_passed=True, post_vram_guard_passed=True,
        wp_pool_highwater_source="wp.get_mempool_used_mem_high", deterministic_preflight_required=True,
        preflight_final_parity_checked=True, preflight_final_unequal_words=0,
    )
    assert evaluate_timing_trial_verdict(health=ok_h, wall_ms_total=100.0, wall_ms_per_step=2.0, witness_npz_sha256="c" * 64).passed is True
    bad_pool_h = ok_h.model_copy(update={"wp_pool_highwater_source": "unavailable"})
    tv_bad = evaluate_timing_trial_verdict(health=bad_pool_h, wall_ms_total=100.0, wall_ms_per_step=2.0, witness_npz_sha256="c" * 64)
    assert tv_bad.passed is False and any("wp_pool_highwater_unavailable" in r for r in tv_bad.reasons)

    # CUPTI & Observe fail-closed verdicts
    cv_bad = evaluate_cupti_trial_verdict(
        health=ok_h, cupti_health_ok=False, all_drop_queries_ok=True, warmup_dropped_total=0, measured_dropped_total=0,
        warmup_invalid_timestamp_count=0, invalid_timestamp_count=0, record_count=0, kernel_record_count=0,
        context_count_mapped=0, raw_events_sha256="a" * 64, cupti_report_sha256="b" * 64, witness_npz_sha256="c" * 64,
    )
    assert cv_bad.passed is False and "cupti_profiler_health_not_ok" in cv_bad.reasons
    ov_bad = evaluate_observe_trial_verdict(
        health=ok_h, obs_health_ok=True, truncated=False, observed_event_count=0, sum_capacity_c=0,
        full_trace_parity_valid=True, contacts_multiset_matched=True, witness_inherited_from_certified_anchor=True,
        observe_trace_npz_sha256="a" * 64, observe_raw_npz_sha256="b" * 64, observe_report_json_sha256="c" * 64,
    )
    assert ov_bad.passed is False and any("observe_zero_capacity" in r for r in ov_bad.reasons)


def test_v6_2_cross_artifact_binding_checkpoints_and_codex_counterexamples(tmp_path: pathlib.Path) -> None:
    contract = build_phase1_frozen_contract()
    c_path = tmp_path / "contract.json"
    c_path.write_text(contract.model_dump_json(indent=2), encoding="utf-8")
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()

    g1_cell = next(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.scene == "unitree_g1_with_hands" and c.nworld == 1 and c.variant == "W_graph")
    rec_ok, _rec_ok_p, man_ent = write_complete_rollout_fixture(
        artifacts_root=tmp_path / "ok", cell=g1_cell, image_sha="a" * 64, overlay_sha="d" * 64
    )
    pins_ok = EndpointProvenancePins(
        approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64,
        approved_driver_version="580.82.07", approved_input_bundle_sha256=man_ent.sha256,
    )
    aud_ok = audit_rollout_artifact_from_disk(
        record=rec_ok, cell=g1_cell, artifacts_root=tmp_path / "ok", pins=pins_ok, kinematic_recomputer=qpos_based_mock_kinematics
    )
    assert aud_ok.passed is True, aud_ok.audit_errors

    # CODEX V6-2 COUNTEREXAMPLE 1: unrelated raw t0 (qpos=9.0 honestly rehashed) MUST FAIL!
    t0_path = (tmp_path / "ok") / rec_ok.t0_state_npz_rel
    with np.load(str(t0_path), allow_pickle=False) as z:
        st = {f: np.ascontiguousarray(z[f"pre_{f}"]) for f in CONTINUATION_ELEVEN_FIELDS}
    st["qpos"][:] = np.float32(9.0)
    t0_sha_9 = save_t0_continuation_npz(t0_path, pre_state=st, post_state=st)
    st_sha_9 = compute_eleven_field_state_sha256(st)
    rec_unrel_t0 = rec_ok.model_copy(
        update={"t0_state_npz_sha256": t0_sha_9, "t0_pre_capture_sha256": st_sha_9, "t0_post_restore_sha256": st_sha_9}
    )
    aud_unrel = audit_rollout_artifact_from_disk(
        record=rec_unrel_t0, cell=g1_cell, artifacts_root=tmp_path / "ok", pins=pins_ok, kinematic_recomputer=qpos_based_mock_kinematics
    )
    assert aud_unrel.passed is False
    assert any("t0_post_vs_trace_frame0_mismatch:qpos" in e for e in aud_unrel.audit_errors)
    assert any("t0_post_qpos_vs_input_qpos0_mismatch" in e for e in aud_unrel.audit_errors)

    # CODEX V6-2 COUNTEREXAMPLE 2: replaced control bundle (ctrl=123.0 honestly rehashed) MUST FAIL against approved manifest!
    rec_ctrl, _, ent_ctrl = write_complete_rollout_fixture(
        artifacts_root=tmp_path / "ctrl_tamper", cell=g1_cell, image_sha="a" * 64, overlay_sha="d" * 64
    )
    in_p = (tmp_path / "ctrl_tamper") / rec_ctrl.input_bundle_rel
    with np.load(str(in_p), allow_pickle=False) as z:
        in_map = {f: np.ascontiguousarray(z[f]) for f in z.files}
    in_map["ctrl_seq"][:] = np.float32(123.0)
    np.savez(str(in_p), allow_pickle=False, **in_map)
    new_in_sha = hashlib.sha256(in_p.read_bytes()).hexdigest()
    rec_rep_in = rec_ctrl.model_copy(update={"input_bundle_sha256": new_in_sha})
    pins_approved = EndpointProvenancePins(
        approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64,
        approved_driver_version="580.82.07", approved_input_bundle_sha256=ent_ctrl.sha256,
    )
    aud_rep = audit_rollout_artifact_from_disk(
        record=rec_rep_in, cell=g1_cell, artifacts_root=tmp_path / "ctrl_tamper", pins=pins_approved,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )
    assert aud_rep.passed is False and any("unapproved_input_bundle_sha256" in e for e in aud_rep.audit_errors)
    # Even if someone forged pins to match the tampered bundle, applied_ctrl_seq mismatch STILL catches it!
    pins_forged = pins_approved.model_copy(update={"approved_input_bundle_sha256": new_in_sha})
    aud_forged = audit_rollout_artifact_from_disk(
        record=rec_rep_in, cell=g1_cell, artifacts_root=tmp_path / "ctrl_tamper", pins=pins_forged,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )
    assert aud_forged.passed is False and any("applied_ctrl_seq_vs_input_bundle_mismatch" in e for e in aud_forged.audit_errors)

    # V6-2 self_n1_t350 checkpoint + CLI --mode audit-rollout (positive + wrong checkpoint negative!)
    self_cell = next(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.checkpoint_source == "self_n1_t350")
    rec_self, rec_self_p, ent_self = write_complete_rollout_fixture(
        artifacts_root=tmp_path / "ckpt_test", cell=self_cell, image_sha="a" * 64, overlay_sha="d" * 64
    )
    man_self = FrozenInputManifest(scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256, entries=(ent_self,))
    man_self_p = tmp_path / "ckpt_test" / "input_manifest.json"
    man_self_p.write_text(man_self.model_dump_json(indent=2), encoding="utf-8")
    man_self_sha = hashlib.sha256(man_self_p.read_bytes()).hexdigest()
    assert phase1_cli_main(
        [
            "--mode", "audit-rollout", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
            "--input-manifest", str(man_self_p), "--expected-input-manifest-sha256", man_self_sha,
            "--record-json", str(rec_self_p), "--artifacts-root", str(tmp_path / "ckpt_test"),
            "--approved-image-sha256", "a" * 64, "--approved-overlay-sha256", "d" * 64,
            "--approved-driver-version", "580.82.07", "--approved-self-t350-ckpt-sha256", rec_self.checkpoint_sha256,
            "--out", str(tmp_path / "self_aud.json"),
        ],
        kinematic_recomputer=qpos_based_mock_kinematics,
    ) == 0
    # Tampering checkpoint bytes fails closed!
    ckpt_p = (tmp_path / "ckpt_test") / rec_self.checkpoint_npz_rel
    with np.load(str(ckpt_p), allow_pickle=False) as cz:
        bad_ck = {k: np.ascontiguousarray(cz[k]) for k in cz.files}
    bad_ck["qpos"][:] = np.float32(77.0)
    np.savez(str(ckpt_p), allow_pickle=False, **bad_ck)
    bad_ck_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    rec_bad_ck = rec_self.model_copy(update={"checkpoint_sha256": bad_ck_sha})
    pins_bad_ck = EndpointProvenancePins(
        approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64,
        approved_driver_version="580.82.07", approved_input_bundle_sha256=ent_self.sha256,
        approved_checkpoint_sha256=bad_ck_sha,
    )
    aud_bad_ck = audit_rollout_artifact_from_disk(
        record=rec_bad_ck, cell=self_cell, artifacts_root=tmp_path / "ckpt_test", pins=pins_bad_ck,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )
    assert aud_bad_ck.passed is False and any("checkpoint_vs_t0_bitwise_mismatch:qpos" in e for e in aud_bad_ck.audit_errors)

    # V5-3 G1 root_z=-100m with fabricated positive height arrays MUST STILL FAIL!
    rec_bad_z, _, ent_bad_z = write_complete_rollout_fixture(
        artifacts_root=tmp_path / "z100", cell=g1_cell, image_sha="a" * 64, overlay_sha="d" * 64,
        root_z=-100.0, fabricate_saved_heights=True,
    )
    pins_z = EndpointProvenancePins(
        approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64,
        approved_driver_version="580.82.07", approved_input_bundle_sha256=ent_bad_z.sha256,
    )
    aud_z = audit_rollout_artifact_from_disk(
        record=rec_bad_z, cell=g1_cell, artifacts_root=tmp_path / "z100", pins=pins_z, kinematic_recomputer=qpos_based_mock_kinematics
    )
    assert aud_z.passed is False and any("recomputed_body_com_z_below_zero" in e for e in aud_z.audit_errors)

    # Per-frame min moving geom z + distinct per-arch overlay pins + Stage 3A archive ref edge + ladder cert
    g_xpos = np.zeros((3, 1, 2, 3), dtype=np.dtype("<f8"))
    g_xpos[0, 0, 1, 2], g_xpos[1, 0, 1, 2], g_xpos[2, 0, 1, 2] = 0.50, 0.20, 0.40
    g_xmat = np.broadcast_to(np.eye(3, dtype=np.dtype("<f8")), (3, 1, 2, 3, 3)).copy()
    pf = compute_per_frame_min_moving_geom_z_tw(
        geom_bodyid=np.array([0, 1], dtype=np.int32), geom_contype=np.array([1, 1], dtype=np.int32),
        geom_conaffinity=np.array([1, 1], dtype=np.int32), geom_type=np.array([0, 2], dtype=np.int32),
        geom_size=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float64),
        geom_dataid=np.array([-1, -1], dtype=np.int32), mesh_vert=np.zeros((0, 3), dtype=np.float64),
        mesh_vertadr=np.zeros((0,), dtype=np.int32), mesh_vertnum=np.zeros((0,), dtype=np.int32),
        geom_xpos=g_xpos, geom_xmat=g_xmat,
    )
    assert np.allclose(pf[:, 0], [0.45, 0.15, 0.35])

    # Cross-arch distinct .so pins + Stage 3A archive ref edge
    edge = next(
        e for e in contract.track3b1_edges
        if e.stratum == "controlled_same_driver_cross_arch"
        and "unitree_g1_with_hands" in e.cell_a_id and e.cell_a_id.startswith("V100__") and e.cell_b_id.startswith("A30__")
    )
    ca = next(c for c in contract.track3b1_cells if c.cell_id == edge.cell_a_id)
    cb = next(c for c in contract.track3b1_cells if c.cell_id == edge.cell_b_id)
    cr = tmp_path / "cross"
    ra, _, ea = write_complete_rollout_fixture(artifacts_root=cr, cell=ca, image_sha="a" * 64, overlay_sha="d" * 64)
    rb, _, eb = write_complete_rollout_fixture(artifacts_root=cr, cell=cb, image_sha="a" * 64, overlay_sha="e" * 64)
    pa = EndpointProvenancePins(approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64, approved_driver_version="580.82.07", approved_input_bundle_sha256=ea.sha256)
    pb = EndpointProvenancePins(approved_image_sha256="a" * 64, approved_overlay_so_sha256="e" * 64, approved_driver_version="580.82.07", approved_input_bundle_sha256=eb.sha256)
    assert audit_frozen_comparison_edge_from_disk(
        edge=edge, cell_a=ca, cell_b=cb, record_a=ra, record_b=rb, artifacts_root=cr,
        pins_a=pa, pins_b=pb, kinematic_recomputer=qpos_based_mock_kinematics,
    ).edge_passed is True

    ref_e = next(e for e in contract.stage3a_archive_reference_edges if e.hpc3_cell_id == ca.cell_id)
    arch_root = tmp_path / "s3a"
    af = arch_root / ref_e.stage3a_archive_rel_path
    af.parent.mkdir(parents=True, exist_ok=True)
    af.write_bytes((cr / ra.trace_npz_rel).read_bytes())
    matched_ref = ref_e.model_copy(update={"stage3a_trace_sha256": hashlib.sha256(af.read_bytes()).hexdigest()})
    assert audit_stage3a_archive_reference_edge_from_disk(
        ref_edge=matched_ref, hpc3_cell=ca, hpc3_record=ra, hpc3_pins=pa,
        artifacts_root=cr, stage3a_archive_root=arch_root, kinematic_recomputer=qpos_based_mock_kinematics,
    ).audit_passed is True

    # Ladder certification with frozen manifest (distinct process_uuid passes, shared repeat UUID fails)
    n1_root = tmp_path / "n1"
    v100_n1_n9 = tuple(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.ladder_stage in ("ladder_n1", "ladder_n9"))
    recs_all: list[Phase1RolloutRecord] = []
    entries_by_key: dict[str, FrozenInputManifestEntry] = {}
    for idx, c in enumerate(v100_n1_n9):
        r, _, me = write_complete_rollout_fixture(
            artifacts_root=n1_root, cell=c, image_sha="a" * 64, overlay_sha="d" * 64, process_uuid=f"proc-{idx}"
        )
        recs_all.append(r)
        entries_by_key[me.bundle_key] = me
    man_all = FrozenInputManifest(scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256, entries=tuple(entries_by_key.values()))
    base_v100 = BaseHardwarePins(approved_image_sha256="a" * 64, approved_overlay_so_sha256="d" * 64, approved_driver_version="580.82.07")
    cert, _, _ = certify_completed_ladder_stages_from_disk(
        rollout_records=tuple(recs_all), planned_cells=contract.track3b1_cells, planned_edges=contract.track3b1_edges,
        artifacts_root=n1_root, gpu_model="V100", base_pins=base_v100, input_manifest=man_all,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )
    assert cert == {"ladder_n1", "ladder_n9"}

    # CSR bounds + B=10 rejection still enforced
    off, wid, bad_g = np.array([0, 1], dtype=np.dtype("<i4")), np.array([0], dtype=np.dtype("<i4")), np.array([[999999, 1000000]], dtype=np.dtype("<i4"))
    with pytest.raises(ValueError, match="out of scene model range"):
        compare_raw_contact_multisets_csr(scene="sharpa_wave", offsets_a=off, worldid_flat_a=wid, geom_flat_a=bad_g, offsets_b=off, worldid_flat_b=wid, geom_flat_b=bad_g, steps_a=1, nworld_a=1)
    specs = tuple(s for s in contract.track3b2_trials if s.track == "timing" and s.gpu_model == "A30" and s.scene == "sharpa_wave" and s.nworld == 64)
    a30_prof = next(p for p in contract.vram_guard_profiles if p.gpu_model == "A30")
    pins_t = ApprovedCellTimingPins(
        approved_gpu_model="A30", approved_vram_profile=a30_prof,
        approved_image_sha256="a" * 64, approved_overlay_so_sha256="e" * 64,
        approved_input_bundle_rel="frozen_inputs/x.npz", approved_input_bundle_sha256="c" * 64,
        approved_driver_version="580.82.07",
        approved_preflight_final_sha_by_variant={"ALL_W": "f" * 64, "ALL_U": "f" * 64, "ALL_PR": "f" * 64},
        approved_preflight_t0_eleven_field_sha_by_variant={"ALL_W": "1" * 64, "ALL_U": "1" * 64, "ALL_PR": "1" * 64},
        approved_preflight_trace_sha_by_variant={"ALL_W": "2" * 64, "ALL_U": "2" * 64, "ALL_PR": "2" * 64},
    )
    with pytest.raises(ValueError, match="full frozen B=10 schedule"):
        aggregate_cell_timing_ratios((), expected_trial_specs=specs[:8], approved_pins=pins_t, audited_receipts=())
    assert STAGE3A_T350_CKPT_SHA256 == "ac59348e4e7d7441f95a4eb9ee76798529780d550892472842f61e32e131c6b6"


def test_sharpa_tactile_channel_major_and_metadata_validation() -> None:
    """Canonical channel-major tactile witness + strict pinned-model metadata counterexamples."""
    contract = build_phase1_frozen_contract()
    cell = next(c for c in contract.track3b1_cells if c.cell_id == "A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0")
    fields, _ctrl, _t0 = build_consistent_state_and_fields(cell=cell, root_z=0.03)
    # Place 408 active ch0 taxels across the 5 channel-major sensors (ch1/ch2 zero):
    # sensor 0: 90, sensor 1: 80, sensor 2: 80, sensor 3: 80, sensor 4: 78 => 408 total,
    # whereas buggy flat reshape(T, 3562, 3) collapses contiguous triples to 137 < 200!
    sens = np.zeros_like(fields["sensordata"])
    counts_per_sensor = (90, 80, 80, 80, 78)
    for sid, cnt in enumerate(counts_per_sensor):
        adr = int(SHARPA_PINNED_SENSOR_ADR[sid])
        sens[400, 0, adr : adr + cnt] = np.float32(0.002)
    fields["sensordata"] = sens
    buggy_flat = int(np.max(np.sum(np.any(sens[:, 0, :].reshape((cell.steps + 1, 3562, 3)) > 0.0, axis=2), axis=1)))
    assert buggy_flat < 200

    recomp = qpos_based_mock_kinematics("sharpa_wave", fields["qpos"], cell.logical_env_ids)
    ok, _mc, _mg, errs = evaluate_recomputed_physical_witnesses(
        cell=cell, fields=fields, saved_bcom=recomp.body_com_z_kin,
        saved_mgeom=recomp.min_moving_coll_geom_z_tw, saved_mug_z=recomp.mug_bottom_z_kin,
        recomputed=recomp, min_world_contacts=4762,
    )
    assert ok is True and errs == []

    # Multi-channel union on same taxel counts ONCE (distinct taxel, not 3x!)
    sens_199 = np.zeros_like(sens)
    sens_199[400, 0, 0:199] = np.float32(0.002)
    sens_199[400, 0, 710 : 710 + 199] = np.float32(0.001)
    sens_199[400, 0, 1420 : 1420 + 199] = np.float32(0.001)
    f_199 = {**fields, "sensordata": sens_199}
    ok_199, _, _, errs_199 = evaluate_recomputed_physical_witnesses(
        cell=cell, fields=f_199, saved_bcom=recomp.body_com_z_kin,
        saved_mgeom=recomp.min_moving_coll_geom_z_tw, saved_mug_z=recomp.mug_bottom_z_kin,
        recomputed=recomp, min_world_contacts=4762,
    )
    assert ok_199 is False and any("active_taxels_below_min:199<200" in e for e in errs_199)

    # Negative tactile value fails
    sens_neg = sens.copy()
    sens_neg[400, 0, 5] = np.float32(-1e-4)
    ok_neg, _, _, errs_neg = evaluate_recomputed_physical_witnesses(
        cell=cell, fields={**fields, "sensordata": sens_neg}, saved_bcom=recomp.body_com_z_kin,
        saved_mgeom=recomp.min_moving_coll_geom_z_tw, saved_mug_z=recomp.mug_bottom_z_kin,
        recomputed=recomp, min_world_contacts=4762,
    )
    assert ok_neg is False and "invalid_or_negative_sharpa_tactile_sensordata" in errs_neg

    # Positive cutoff violation fails
    recomp_cut = KinematicWitnessArrays(
        body_com_z_kin=recomp.body_com_z_kin, min_moving_coll_geom_z_tw=recomp.min_moving_coll_geom_z_tw,
        mug_bottom_z_kin=recomp.mug_bottom_z_kin, sensor_adr=SHARPA_PINNED_SENSOR_ADR,
        sensor_dim=SHARPA_PINNED_SENSOR_DIM, sensor_cutoff=np.full((5,), 0.001, dtype=np.float64),
    )
    ok_cut, _, _, errs_cut = evaluate_recomputed_physical_witnesses(
        cell=cell, fields=fields, saved_bcom=recomp.body_com_z_kin,
        saved_mgeom=recomp.min_moving_coll_geom_z_tw, saved_mug_z=recomp.mug_bottom_z_kin,
        recomputed=recomp_cut, min_world_contacts=4762,
    )
    assert ok_cut is False and "sharpa_tactile_sensordata_exceeds_cutoff" in errs_cut

    # Missing metadata fails closed
    recomp_missing = KinematicWitnessArrays(
        body_com_z_kin=recomp.body_com_z_kin, min_moving_coll_geom_z_tw=recomp.min_moving_coll_geom_z_tw,
        mug_bottom_z_kin=recomp.mug_bottom_z_kin,
    )
    ok_miss, _, _, errs_miss = evaluate_recomputed_physical_witnesses(
        cell=cell, fields=fields, saved_bcom=recomp.body_com_z_kin,
        saved_mgeom=recomp.min_moving_coll_geom_z_tw, saved_mug_z=recomp.mug_bottom_z_kin,
        recomputed=recomp_missing, min_world_contacts=4762,
    )
    assert ok_miss is False and "missing_sharpa_tactile_sensor_metadata" in errs_miss

    # Overlapping / duplicate segments attempting to double-count 120 taxels into 240 -> REJECTED!
    dup_adr = np.array([0, 0, 2130, 4269, 6408], dtype=np.int32)
    assert any("overlapping" in e for e in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=dup_adr, sensor_dim=SHARPA_PINNED_SENSOR_DIM, sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF, nsensordata=10686
    ))
    # Out-of-bounds segment -> REJECTED
    oob_adr = np.array([0, 2130, 4269, 6408, 9000], dtype=np.int32)
    assert any("invalid_sharpa_tactile_sensor_segment" in e for e in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=oob_adr, sensor_dim=SHARPA_PINNED_SENSOR_DIM, sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF, nsensordata=10686
    ))
    # Dim not divisible by 3 -> REJECTED
    bad_dim = np.array([2131, 2138, 2139, 2139, 2139], dtype=np.int32)
    assert any("invalid_sharpa_tactile_sensor_segment" in e for e in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=SHARPA_PINNED_SENSOR_ADR, sensor_dim=bad_dim, sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF, nsensordata=10686
    ))
    # Negative / nonfinite cutoff -> REJECTED
    assert "invalid_or_negative_sharpa_tactile_sensor_cutoff" in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=SHARPA_PINNED_SENSOR_ADR, sensor_dim=SHARPA_PINNED_SENSOR_DIM,
        sensor_cutoff=np.array([0.0, -0.1, 0.0, 0.0, 0.0], dtype=np.float64), nsensordata=10686,
    )
    assert "invalid_or_negative_sharpa_tactile_sensor_cutoff" in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=SHARPA_PINNED_SENSOR_ADR, sensor_dim=SHARPA_PINNED_SENSOR_DIM,
        sensor_cutoff=np.array([0.0, float("nan"), 0.0, 0.0, 0.0], dtype=np.float64), nsensordata=10686,
    )
    # Empty / misaligned / incomplete coverage -> REJECTED
    assert any("misaligned_or_empty" in e for e in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=np.zeros((0,), dtype=np.int32), sensor_dim=np.zeros((0,), dtype=np.int32),
        sensor_cutoff=np.zeros((0,), dtype=np.float64), nsensordata=10686,
    ))
    assert any("incomplete" in e for e in validate_sharpa_tactile_sensor_metadata(
        sensor_adr=np.array([0, 2130, 4269, 6408], dtype=np.int32),
        sensor_dim=np.array([2130, 2139, 2139, 2139], dtype=np.int32),
        sensor_cutoff=np.zeros((4,), dtype=np.float64), nsensordata=10686,
    ))


def test_phase1_audit_path_on_archived_a30_60520880_and_stage3a_demure(tmp_path: pathlib.Path) -> None:
    """Run actual Phase 1 audit path on preserved A30 60520880 and Stage 3A demure traces without modifying archives."""
    a30_dir = pathlib.Path("/home/corvis/archives/navprobe-stage3b-phase1-exec-20261212/track3b1_A30_60520880/run_artifacts")
    a30_trace = a30_dir / "A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0_trace.npz"
    a30_rec_p = a30_dir / "A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0_record.json"
    a30_t0 = a30_dir / "A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0_t0_state.npz"
    prep_in = pathlib.Path("/home/corvis/archives/navprobe-stage3b-phase1-prep-20261211/job_60499092_freeze_inputs/frozen_inputs/sharpa_wave__s0_600__n1__s600__id.npz")
    s3a_trace = pathlib.Path("/home/corvis/archives/navprobe-stage3a-20261211/raw_artifacts/phase_b_v7_1_stage1/demure/track32/sharpa_wave_s0_600_ALL_W_n1_id_r0_trace.npz")
    if not (a30_trace.is_file() and a30_rec_p.is_file() and a30_t0.is_file() and prep_in.is_file() and s3a_trace.is_file()):
        pytest.skip("Preserved HPC3/Stage3A host archives not present in this test environment")

    contract = build_phase1_frozen_contract()
    cell = next(c for c in contract.track3b1_cells if c.cell_id == "A30__sharpa_wave__s0_600__n1_id__ALL_W_graph__r0")
    orig_rec = Phase1RolloutRecord.model_validate_json(a30_rec_p.read_text(encoding="utf-8"))
    assert orig_rec.passed is False and orig_rec.failure_reason == "active_taxels_below_min:167<200"

    # 1. Stage read-only copies under tmp_path so preserved archive bytes are NEVER mutated
    stage_root = tmp_path / "readonly_reaudit"
    (stage_root / "frozen_inputs").mkdir(parents=True)
    (stage_root / "track3b1_A30_60520880").mkdir(parents=True)
    shutil.copyfile(prep_in, stage_root / orig_rec.input_bundle_rel)
    shutil.copyfile(a30_trace, stage_root / orig_rec.trace_npz_rel)
    shutil.copyfile(a30_t0, stage_root / orig_rec.t0_state_npz_rel)

    fields_a30, _mj, _wp, _off, _wflat, _gflat, bcom_a30, mgeom_a30, mug_a30, _ctrl = load_rollout_npz_raw(
        a30_trace, scene="sharpa_wave", expected_steps=600, expected_nworld=1, expected_logical_env_ids=(0,)
    )
    assert mug_a30 is not None
    tact_a30 = evaluate_tactile_witness(
        sensor_adr=SHARPA_PINNED_SENSOR_ADR,
        sensor_dim=SHARPA_PINNED_SENSOR_DIM,
        sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF,
        sensordata=fields_a30["sensordata"],
    )
    assert tact_a30.passed is True
    assert tact_a30.max_distinct_active_taxels_by_env == (408,)
    assert tact_a30.max_active_taxels_ch0_by_env == (408,)

    def _pinned_a30_oracle(scene: SceneId, _qpos: Float32Array, _lids: tuple[int, ...]) -> KinematicWitnessArrays:
        assert scene == "sharpa_wave"
        return KinematicWitnessArrays(
            body_com_z_kin=bcom_a30, min_moving_coll_geom_z_tw=mgeom_a30, mug_bottom_z_kin=mug_a30,
            sensor_adr=SHARPA_PINNED_SENSOR_ADR, sensor_dim=SHARPA_PINNED_SENSOR_DIM, sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF,
        )

    # Full audit_rollout_artifact_from_disk on preserved A30 60520880 (in-memory candidate record with passed=True; file untouched!)
    cand_rec = orig_rec.model_copy(update={"physical_witness_passed": True, "passed": True, "failure_reason": ""})
    pins = EndpointProvenancePins(
        approved_image_sha256=orig_rec.image_sha256,
        approved_overlay_so_sha256=orig_rec.overlay_so_sha256,
        approved_driver_version=orig_rec.driver_version,
        approved_input_bundle_sha256=orig_rec.input_bundle_sha256,
    )
    reaudit_a30 = audit_rollout_artifact_from_disk(
        record=cand_rec, cell=cell, artifacts_root=stage_root, pins=pins, kinematic_recomputer=_pinned_a30_oracle
    )
    assert reaudit_a30.passed is True, reaudit_a30.audit_errors
    assert reaudit_a30.recomputed_witness_passed is True
    assert reaudit_a30.recomputed_min_world_contacts == 4762
    assert reaudit_a30.recomputed_mj_overflow_union == 0
    assert reaudit_a30.recomputed_warp_error_union == 0

    # 2. Preserved Stage 3A demure trace through actual evaluate_recomputed_physical_witnesses
    with np.load(str(s3a_trace), allow_pickle=False) as sz:
        s3a_fields: dict[str, Float32Array] = {f: np.ascontiguousarray(sz[f], dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}
    tact_s3a = evaluate_tactile_witness(
        sensor_adr=SHARPA_PINNED_SENSOR_ADR,
        sensor_dim=SHARPA_PINNED_SENSOR_DIM,
        sensor_cutoff=SHARPA_PINNED_SENSOR_CUTOFF,
        sensordata=s3a_fields["sensordata"],
    )
    assert tact_s3a.passed is True
    assert tact_s3a.max_distinct_active_taxels_by_env == (408,)
    assert tact_s3a.max_active_taxels_ch0_by_env == (408,)
    ok_s3a, _mc_s3a, _mg_s3a, errs_s3a = evaluate_recomputed_physical_witnesses(
        cell=cell, fields=s3a_fields, saved_bcom=bcom_a30, saved_mgeom=mgeom_a30, saved_mug_z=mug_a30,
        recomputed=_pinned_a30_oracle("sharpa_wave", s3a_fields["qpos"], (0,)), min_world_contacts=4762,
    )
    assert ok_s3a is True and errs_s3a == []
