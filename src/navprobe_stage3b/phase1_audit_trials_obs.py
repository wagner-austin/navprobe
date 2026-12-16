"""Shared V7-3/V7-4 trial initial-state & resource recomputers plus V7-1 real-schema observe trial auditor."""

from __future__ import annotations

import hashlib
import math
import pathlib

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_schema import GPU_MODEL_EXPECTED_ARCH, Hpc3GpuModel, is_hex64
from navprobe_stage3b.phase1_audit import resolve_contained_path
from navprobe_stage3b.phase1_audit_csr import (
    compare_raw_contact_multisets_csr,
    compute_final_seven_field_sha256,
    load_rollout_npz_raw,
)
from navprobe_stage3b.phase1_inputs import (
    StateArrayMap,
    StateArrayView,
    compute_eleven_field_state_sha256,
    verify_checkpoint_matches_t0_state,
    verify_saved_t0_continuation_npz,
)
from navprobe_stage3b.phase1_runner import (
    VRAM_SUM_TOLERANCE_MIN_MIB,
    VRAM_SUM_TOLERANCE_REL,
    evaluate_phase1_vram_guard,
    select_vram_profile_for_node,
    verify_frozen_input_bundle,
)
from navprobe_stage3b.phase1_schema import (
    SCENE_FIELD_DIMS,
    STAGE3A_T350_CKPT_SHA256,
    TRACKED_SEVEN_FIELDS,
    Phase1GpuTelemetrySnapshot,
    Phase1ObserveTrialAuditReceipt,
    Phase1ObserveTrialRecord,
    Phase1Track3b2TrialSpec,
    TimingVariantId,
)
from navprobe_stage3b.phase1_stats import (
    ApprovedCellTimingPins,
    Float32Array,
    Int32Array,
    compare_raw_float32_arrays_strict,
)
from stage2_pkg.schema import ObserveReport, ObserveSiteSummary

# Exact keys written by stage2_pkg.overlay_abi.summarize_observe_history (shared writer/reader schema, V7-1)
OBSERVE_RAW_REQUIRED_KEYS: frozenset[str] = frozenset({
    "cursor_total",
    "max_entries",
    "site_id",
    "step_id",
    "e_counter",
    "capacity",
    "overflow",
    "selected_b",
})


def _check_telemetry_consistency(tel: Phase1GpuTelemetrySnapshot, expected_uuid: str, label: str) -> list[str]:
    errs: list[str] = []
    if not tel.telemetry_ok:
        errs.append(f"{label}_telemetry_not_ok:{tel.error}")
    if not expected_uuid.strip() or tel.gpu_uuid != expected_uuid:
        errs.append(f"{label}_gpu_uuid_mismatch:{tel.gpu_uuid!r}!={expected_uuid!r}")
    if tel.mem_total_mib is None or tel.mem_free_mib is None or tel.mem_used_mib is None:
        errs.append(f"{label}_missing_vram_fields")
        return errs
    if not (math.isfinite(tel.mem_total_mib) and math.isfinite(tel.mem_free_mib) and math.isfinite(tel.mem_used_mib)):
        errs.append(f"{label}_nonfinite_vram_fields")
        return errs
    if tel.mem_total_mib <= 0.0 or tel.mem_free_mib < 0.0 or tel.mem_used_mib < 0.0:
        errs.append(f"{label}_invalid_vram_sign")
    tol = max(VRAM_SUM_TOLERANCE_MIN_MIB, VRAM_SUM_TOLERANCE_REL * tel.mem_total_mib)
    if (tel.mem_used_mib + tel.mem_free_mib) > (tel.mem_total_mib + tol):
        errs.append(f"{label}_vram_used_plus_free_exceeds_total")
    return errs


def recompute_trial_resource_and_metadata_verdict(
    *,
    spec: Phase1Track3b2TrialSpec,
    approved_pins: ApprovedCellTimingPins,
    gpu_model: Hpc3GpuModel,
    expected_arch: str,
    detected_arch: str,
    gpu_uuid: str,
    driver_version: str,
    image_sha256: str,
    overlay_so_sha256: str,
    input_bundle_sha256: str,
    scene: str,
    window: str,
    nworld: int,
    steps: int,
    step_cursor: int,
    vram_guard_passed: bool,
    trial_passed: bool,
    telemetry_pre: Phase1GpuTelemetrySnapshot,
    telemetry_post: Phase1GpuTelemetrySnapshot,
    wp_pool_highwater_mib: float,
    wp_pool_highwater_source: str,
) -> tuple[bool, list[str]]:
    """Independently recompute pre/post VRAM & pool predicates from retained readings (NEVER trusts clean booleans) (V7-4)."""
    errs: list[str] = []
    if gpu_model != spec.gpu_model or gpu_model != approved_pins.approved_gpu_model:
        errs.append(f"gpu_model_mismatch:{gpu_model}/{spec.gpu_model}/{approved_pins.approved_gpu_model}")
    exp_a = GPU_MODEL_EXPECTED_ARCH[spec.gpu_model]
    if expected_arch != exp_a or detected_arch != exp_a:
        errs.append(f"arch_mismatch:exp={expected_arch},det={detected_arch},model={exp_a}")
    if scene != spec.scene or window != spec.window or nworld != spec.nworld or steps != spec.steps:
        errs.append("trial_spec_dims_or_window_mismatch")
    if step_cursor != spec.steps:
        errs.append(f"step_cursor_mismatch:{step_cursor}!={spec.steps}")
    if image_sha256 != approved_pins.approved_image_sha256:
        errs.append("unapproved_image_sha256")
    if overlay_so_sha256 != approved_pins.approved_overlay_so_sha256:
        errs.append("unapproved_overlay_so_sha256")
    if input_bundle_sha256 != approved_pins.approved_input_bundle_sha256:
        errs.append("unapproved_input_bundle_sha256")
    if driver_version != approved_pins.approved_driver_version:
        errs.append("unapproved_driver_version")
    if not vram_guard_passed or not trial_passed:
        errs.append(f"record_reported_failed:vram={vram_guard_passed},passed={trial_passed}")

    errs.extend(_check_telemetry_consistency(telemetry_pre, gpu_uuid, "pre"))
    errs.extend(_check_telemetry_consistency(telemetry_post, gpu_uuid, "post"))

    prof = approved_pins.approved_vram_profile
    if prof.gpu_model != spec.gpu_model:
        errs.append(f"approved_vram_profile_model_mismatch:{prof.gpu_model}!={spec.gpu_model}")
    if telemetry_pre.mem_total_mib is not None and math.isfinite(telemetry_pre.mem_total_mib) and telemetry_pre.mem_total_mib > 0.0:
        try:
            selected = select_vram_profile_for_node(spec.gpu_model, telemetry_pre.mem_total_mib, (prof,))
            if selected.profile_id != prof.profile_id:
                errs.append("vram_profile_id_mismatch")
        except ValueError as exc:
            errs.append(f"vram_profile_selection_failed:{exc}")
    if telemetry_pre.mem_free_mib is not None:
        pre_v = evaluate_phase1_vram_guard(
            profile=prof, phase="prelaunch", free_mib=telemetry_pre.mem_free_mib,
            pool_highwater_mib=0.0, pool_highwater_source="prelaunch_zero",
        )
        if not pre_v.passed:
            errs.append(f"recomputed_prelaunch_vram_guard_failed:{','.join(pre_v.reasons)}")
    if telemetry_post.mem_free_mib is not None:
        post_v = evaluate_phase1_vram_guard(
            profile=prof, phase="post_cell", free_mib=telemetry_post.mem_free_mib,
            pool_highwater_mib=wp_pool_highwater_mib, pool_highwater_source=wp_pool_highwater_source,
        )
        if not post_v.passed:
            errs.append(f"recomputed_post_vram_guard_failed:{','.join(post_v.reasons)}")
    return len(errs) == 0, errs


def verify_trial_initial_t0_binding(
    *,
    spec: Phase1Track3b2TrialSpec,
    timing_variant: TimingVariantId,
    approved_pins: ApprovedCellTimingPins,
    artifacts_root: pathlib.Path,
    t0_pre: StateArrayView,
    t0_post: StateArrayView,
) -> tuple[bool, list[str]]:
    """Bind trial 11-field t0 state to certified deterministic anchor OR NONE input/checkpoint semantics (V7-3)."""
    errs: list[str] = []
    if not t0_pre or not t0_post:
        return False, ["missing_t0_state_arrays_for_initial_binding"]
    re_pre_sha = compute_eleven_field_state_sha256(t0_pre)
    re_post_sha = compute_eleven_field_state_sha256(t0_post)
    if re_pre_sha != re_post_sha:
        errs.append("t0_pre_vs_post_hash_mismatch")

    if timing_variant != "NONE_W":
        exp_t0_sha = approved_pins.approved_preflight_t0_eleven_field_sha_by_variant.get(timing_variant)
        if exp_t0_sha is None or not is_hex64(exp_t0_sha):
            errs.append(f"missing_approved_anchor_t0_sha:{timing_variant}")
        elif re_post_sha != exp_t0_sha:
            errs.append(f"trial_t0_vs_certified_anchor_t0_mismatch:{re_post_sha}!={exp_t0_sha}")
        return len(errs) == 0, errs

    # NONE_W semantics: do NOT require nondeterministic auxiliary fields to match ALL; bind qpos/qvel/ctrl or shared ckpt!
    if spec.window == "t350_400_shared":
        ckpt_sha = approved_pins.approved_checkpoint_sha256 or STAGE3A_T350_CKPT_SHA256
        ckpt_p = resolve_contained_path(artifacts_root, approved_pins.approved_checkpoint_rel)
        if ckpt_p is None:
            errs.append(f"none_w_missing_approved_checkpoint_rel:{approved_pins.approved_checkpoint_rel!r}")
        else:
            ck_ok, ck_errs = verify_checkpoint_matches_t0_state(
                ckpt_path=ckpt_p, expected_ckpt_sha256=ckpt_sha, scene=spec.scene,
                nworld=spec.nworld, allow_env0_broadcast=True, t0_pre_state=t0_pre,
            )
            if not ck_ok:
                errs.extend(ck_errs)
    else:
        in_p = resolve_contained_path(artifacts_root, approved_pins.approved_input_bundle_rel)
        if in_p is None:
            errs.append(f"none_w_invalid_approved_input_bundle_rel:{approved_pins.approved_input_bundle_rel!r}")
        else:
            try:
                verify_frozen_input_bundle(
                    in_p, approved_pins.approved_input_bundle_sha256, scene=spec.scene,
                    nworld=spec.nworld, steps=spec.steps, expected_logical_env_ids=tuple(range(spec.nworld)),
                )
                with np.load(str(in_p), allow_pickle=False) as iz:
                    qpos0 = np.ascontiguousarray(iz["qpos0"], dtype=np.dtype("<f4"))
                    qvel0 = np.ascontiguousarray(iz["qvel0"], dtype=np.dtype("<f4"))
                    ctrl0 = np.ascontiguousarray(iz["ctrl_seq"][0], dtype=np.dtype("<f4"))
                for name, t0_a, in_a in (("qpos", t0_post["qpos"], qpos0), ("qvel", t0_post["qvel"], qvel0), ("ctrl", t0_post["ctrl"], ctrl0)):
                    ta = np.ascontiguousarray(t0_a, dtype=np.dtype("<f4"))
                    if ta.shape != in_a.shape or int(np.count_nonzero(ta.view(np.uint32) != in_a.view(np.uint32))) != 0:
                        errs.append(f"none_w_t0_{name}_vs_input_bundle_mismatch")
            except (OSError, ValueError) as exc:
                errs.append(f"none_w_input_bundle_check_failed:{exc}")
    return len(errs) == 0, errs


def _validate_native_observe_raw_and_report(
    *,
    raw_p: pathlib.Path,
    expected_raw_sha: str,
    rep_p: pathlib.Path,
    expected_rep_sha: str,
    record: Phase1ObserveTrialRecord,
    spec: Phase1Track3b2TrialSpec,
) -> tuple[bool, bool, int, int, int, int, list[str]]:
    """Audit real summarize_observe_history NPZ & ObserveReport JSON with native dtype checks BEFORE casting (V7-1)."""
    errs: list[str] = []
    rep_ok = False
    raw_ok = False
    site_by_id: dict[int, ObserveSiteSummary] = {}
    rep_obj: ObserveReport | None = None

    if not rep_p.is_file() or not is_hex64(expected_rep_sha):
        errs.append("observe_report_json_missing")
    elif hashlib.sha256(rep_p.read_bytes()).hexdigest() != expected_rep_sha:
        errs.append("observe_report_json_sha_mismatch")
    else:
        try:
            rep_obj = ObserveReport.model_validate_json(rep_p.read_text(encoding="utf-8"))
            if not rep_obj.health_ok or rep_obj.truncated or rep_obj.invalid_entry_total != 0 or rep_obj.missing_site_mapping_total != 0:
                errs.append("observe_report_health_or_truncation_failed")
            if rep_obj.raw_history_sha256 != expected_raw_sha:
                errs.append("observe_report_raw_sha_mismatch")
            if not rep_obj.sites:
                errs.append("observe_report_empty_sites")
            for st in rep_obj.sites:
                if st.site_id in site_by_id or st.capacity <= 0 or not st.buckets:
                    errs.append(f"observe_report_invalid_site:{st.site_id}")
                site_by_id[st.site_id] = st
            rep_ok = len(errs) == 0
        except (OSError, ValueError) as exc:
            errs.append(f"observe_report_parse_failed:{exc}")

    ev_cnt = 0
    sum_e = 0
    sum_b = 0
    sum_c = 0
    if not raw_p.is_file() or not is_hex64(expected_raw_sha):
        errs.append("observe_raw_npz_missing")
        return False, rep_ok, 0, 0, 0, 0, errs
    if hashlib.sha256(raw_p.read_bytes()).hexdigest() != expected_raw_sha:
        errs.append("observe_raw_npz_sha_mismatch")
        return False, rep_ok, 0, 0, 0, 0, errs

    raw_errs: list[str] = []
    with np.load(str(raw_p), allow_pickle=False) as rz:
        missing = sorted(OBSERVE_RAW_REQUIRED_KEYS - set(rz.files))
        if missing:
            raw_errs.append(f"observe_raw_npz_missing_keys:{missing}")
        else:
            raw_arrays: dict[str, NDArray[np.generic]] = {k: rz[k] for k in OBSERVE_RAW_REQUIRED_KEYS}
            for k, arr in raw_arrays.items():
                if arr.dtype != np.dtype("<i4"):
                    raw_errs.append(f"observe_raw_bad_dtype:{k}:{arr.dtype}!=<i4")
            if raw_arrays["cursor_total"].shape != (1,) or raw_arrays["max_entries"].shape != (1,):
                raw_errs.append("observe_raw_bad_scalar_shapes")
            if not raw_errs:
                cur_tot = int(raw_arrays["cursor_total"][0])
                max_ent = int(raw_arrays["max_entries"][0])
                if cur_tot <= 0 or max_ent <= 0 or cur_tot > max_ent:
                    raw_errs.append(f"observe_raw_invalid_or_truncated_cursor:cur={cur_tot},max={max_ent}")
                else:
                    vec_keys = ("site_id", "step_id", "e_counter", "capacity", "overflow", "selected_b")
                    for vk in vec_keys:
                        if raw_arrays[vk].shape != (cur_tot,):
                            raw_errs.append(f"observe_raw_bad_len:{vk}:{raw_arrays[vk].shape}!=({cur_tot},)")
                if not raw_errs:
                    ev_cnt = cur_tot
                    s_arr = raw_arrays["site_id"]
                    st_arr = raw_arrays["step_id"]
                    e_arr = raw_arrays["e_counter"]
                    c_arr = raw_arrays["capacity"]
                    o_arr = raw_arrays["overflow"]
                    b_arr = raw_arrays["selected_b"]
                    for idx in range(cur_tot):
                        sid = int(s_arr[idx])
                        stp = int(st_arr[idx])
                        ev = int(e_arr[idx])
                        cv = int(c_arr[idx])
                        ov = int(o_arr[idx])
                        bv = int(b_arr[idx])
                        if stp < 0 or stp >= spec.steps:
                            raw_errs.append(f"observe_raw_step_out_of_window:{stp}")
                            break
                        if sid not in site_by_id:
                            raw_errs.append(f"observe_raw_unknown_site_id:{sid}")
                            break
                        site_m = site_by_id[sid]
                        if cv <= 0 or cv != site_m.capacity:
                            raw_errs.append(f"observe_raw_capacity_mismatch:site={sid},cap={cv}!={site_m.capacity}")
                            break
                        if ov != 0:
                            raw_errs.append(f"observe_raw_nonzero_overflow:{ov}")
                            break
                        if ev < 0 or ev > cv:
                            raw_errs.append(f"observe_raw_invalid_e_counter:e={ev},c={cv}")
                            break
                        if bv == -99:
                            if spec.timing_variant == "ALL_PR":
                                raw_errs.append("observe_raw_pr_missing_selected_b")
                                break
                            eff_b = 0 if ev == 0 else cv
                        else:
                            if bv < 0:
                                raw_errs.append(f"observe_raw_negative_selected_b:{bv}")
                                break
                            if ev == 0 and bv != 0:
                                raw_errs.append(f"observe_raw_nonzero_b_for_zero_e:b={bv}")
                                break
                            if ev > 0 and (bv < ev or bv > cv or bv not in site_m.buckets):
                                raw_errs.append(f"observe_raw_invalid_selected_b:e={ev},b={bv},c={cv}")
                                break
                            eff_b = bv
                        sum_e += ev
                        sum_b += eff_b
                        sum_c += cv
                    if not raw_errs:
                        if ev_cnt != record.observed_event_count or sum_e != record.sum_emitted_e or sum_b != record.sum_selected_b or sum_c != record.sum_capacity_c:
                            raw_errs.append("observe_raw_totals_mismatch_record")
                        if rep_obj is not None and (
                            ev_cnt != rep_obj.cursor_total or sum_e != rep_obj.total_sum_e
                            or sum_b != rep_obj.total_sum_b or sum_c != rep_obj.total_sum_c
                        ):
                            raw_errs.append("observe_raw_totals_mismatch_report")
    errs.extend(raw_errs)
    raw_ok = len(raw_errs) == 0 and rep_ok
    return raw_ok, rep_ok, ev_cnt, sum_e, sum_b, sum_c, errs


def audit_observe_trial_from_disk(
    *,
    record: Phase1ObserveTrialRecord,
    spec: Phase1Track3b2TrialSpec,
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
    anchor_trace_path: pathlib.Path,
) -> Phase1ObserveTrialAuditReceipt:
    """Independently audit observe raw NPZ (real schema), ObserveReport, native-dtype trace, t0 & VRAM (V7-1, V7-3, V7-4)."""
    errs: list[str] = []
    if record.trial_spec_id != spec.trial_spec_id or record.timing_variant != spec.timing_variant:
        errs.append("observe_record_spec_mismatch")
    if record.truncated_event_count != 0:
        errs.append(f"observe_record_truncated:{record.truncated_event_count}")

    res_ok, res_errs = recompute_trial_resource_and_metadata_verdict(
        spec=spec, approved_pins=approved_pins, gpu_model=record.gpu_model,
        expected_arch=record.expected_arch, detected_arch=record.detected_arch, gpu_uuid=record.gpu_uuid,
        driver_version=record.driver_version, image_sha256=record.image_sha256,
        overlay_so_sha256=record.overlay_so_sha256, input_bundle_sha256=record.input_bundle_sha256,
        scene=record.scene, window=record.window, nworld=record.nworld, steps=record.steps,
        step_cursor=record.step_cursor, vram_guard_passed=record.vram_guard_passed,
        trial_passed=record.trial_passed, telemetry_pre=record.telemetry_pre, telemetry_post=record.telemetry_post,
        wp_pool_highwater_mib=record.wp_pool_highwater_mib, wp_pool_highwater_source=record.wp_pool_highwater_source,
    )
    errs.extend(res_errs)

    raw_p = resolve_contained_path(artifacts_root, record.observe_raw_npz_rel) or pathlib.Path("/nonexistent")
    rep_p = resolve_contained_path(artifacts_root, record.observe_report_json_rel) or pathlib.Path("/nonexistent")
    raw_ok, rep_ok, ev_cnt, sum_e, sum_b, sum_c, r_errs = _validate_native_observe_raw_and_report(
        raw_p=raw_p, expected_raw_sha=record.observe_raw_npz_sha256,
        rep_p=rep_p, expected_rep_sha=record.observe_report_json_sha256,
        record=record, spec=spec,
    )
    errs.extend(r_errs)

    t0_p = resolve_contained_path(artifacts_root, record.t0_state_npz_rel)
    t0_pre: StateArrayMap = {}
    t0_post: StateArrayMap = {}
    if t0_p is None or not is_hex64(record.t0_state_npz_sha256):
        t0_ok, t0_errs = False, ["observe_t0_state_npz_missing"]
    else:
        t0_ok, t0_errs, t0_pre, t0_post = verify_saved_t0_continuation_npz(
            t0_npz_path=t0_p, expected_t0_npz_sha256=record.t0_state_npz_sha256,
            scene=spec.scene, nworld=spec.nworld,
            expected_pre_sha256=record.t0_pre_capture_sha256, expected_post_sha256=record.t0_post_restore_sha256,
        )
    errs.extend(t0_errs)
    t0_bound, tb_errs = verify_trial_initial_t0_binding(
        spec=spec, timing_variant=record.timing_variant, approved_pins=approved_pins,
        artifacts_root=artifacts_root, t0_pre=t0_pre, t0_post=t0_post,
    )
    errs.extend(tb_errs)

    tr_ok = False
    unequal_w = -1
    contacts_ok = False
    tr_p = resolve_contained_path(artifacts_root, record.observe_trace_npz_rel)
    exp_anc_sha = approved_pins.approved_preflight_trace_sha_by_variant.get(record.timing_variant, "")
    if tr_p is None or not tr_p.is_file() or not is_hex64(record.observe_trace_npz_sha256):
        errs.append("observe_trace_npz_missing")
    elif hashlib.sha256(tr_p.read_bytes()).hexdigest() != record.observe_trace_npz_sha256:
        errs.append("observe_trace_npz_sha_mismatch")
    elif not anchor_trace_path.is_file():
        errs.append(f"observe_anchor_trace_missing:{anchor_trace_path}")
    elif not is_hex64(exp_anc_sha) or hashlib.sha256(anchor_trace_path.read_bytes()).hexdigest() != exp_anc_sha:
        errs.append("observe_anchor_trace_sha256_mismatch")
    else:
        tr_errs: list[str] = []
        dims = SCENE_FIELD_DIMS[spec.scene]
        try:
            with np.load(str(tr_p), allow_pickle=False) as oz:
                req_tr = set(TRACKED_SEVEN_FIELDS) | {
                    "logical_env_ids", "mj_overflow_per_step", "warp_error_per_step",
                    "contact_offsets", "contact_worldid_flat", "contact_geom_flat",
                }
                miss_tr = sorted(req_tr - set(oz.files))
                if miss_tr:
                    tr_errs.append(f"observe_trace_missing_keys:{miss_tr}")
                else:
                    # V7-1: Validate native dtypes & shapes BEFORE ANY conversion!
                    lids_raw = oz["logical_env_ids"]
                    if lids_raw.dtype != np.dtype("<i4") or lids_raw.shape != (spec.nworld,) or tuple(int(x) for x in lids_raw.tolist()) != tuple(range(spec.nworld)):
                        tr_errs.append(f"observe_trace_bad_logical_env_ids:{lids_raw.dtype}/{lids_raw.shape}")
                    mj_raw = oz["mj_overflow_per_step"]
                    wp_raw = oz["warp_error_per_step"]
                    for mk, ma in (("mj_overflow_per_step", mj_raw), ("warp_error_per_step", wp_raw)):
                        if ma.dtype != np.dtype("<i4") or ma.shape != (spec.steps,):
                            tr_errs.append(f"observe_trace_bad_mask_native:{mk}:{ma.dtype}/{ma.shape}")
                    for ck in ("contact_offsets", "contact_worldid_flat", "contact_geom_flat"):
                        if oz[ck].dtype != np.dtype("<i4"):
                            tr_errs.append(f"observe_trace_bad_csr_dtype:{ck}:{oz[ck].dtype}")
                    obs_f: dict[str, Float32Array] = {}
                    for fld in TRACKED_SEVEN_FIELDS:
                        fa = oz[fld]
                        if fa.dtype != np.dtype("<f4") or fa.shape != (spec.steps + 1, spec.nworld, dims[fld]):
                            tr_errs.append(f"observe_trace_bad_field_native:{fld}:{fa.dtype}/{fa.shape}")
                            continue
                        if not bool(np.all(np.isfinite(fa))):
                            tr_errs.append(f"observe_trace_nonfinite:{fld}")
                        obs_f[fld] = np.ascontiguousarray(fa)
                        if fld in t0_post:
                            t0_a = np.ascontiguousarray(t0_post[fld], dtype=np.dtype("<f4"))
                            if int(np.count_nonzero(obs_f[fld][0].view(np.uint32) != t0_a.view(np.uint32))) != 0:
                                tr_errs.append(f"observe_trace_frame0_vs_t0_mismatch:{fld}")
                    if not tr_errs:
                        mj_o: Int32Array = np.ascontiguousarray(mj_raw)
                        wp_o: Int32Array = np.ascontiguousarray(wp_raw)
                        off_o: NDArray[np.int32] = np.ascontiguousarray(oz["contact_offsets"])
                        wf_o: NDArray[np.int32] = np.ascontiguousarray(oz["contact_worldid_flat"])
                        gf_o: NDArray[np.int32] = np.ascontiguousarray(oz["contact_geom_flat"])
                        anc_f, mj_a, wp_a, off_a, wf_a, gf_a, _, _, _, _ = load_rollout_npz_raw(
                            anchor_trace_path, scene=spec.scene, expected_steps=spec.steps,
                            expected_nworld=spec.nworld, expected_logical_env_ids=tuple(range(spec.nworld)),
                        )
                        csr_v = compare_raw_contact_multisets_csr(
                            scene=spec.scene, offsets_a=off_o, worldid_flat_a=wf_o, geom_flat_a=gf_o,
                            offsets_b=off_a, worldid_flat_b=wf_a, geom_flat_b=gf_a, steps_a=spec.steps, nworld_a=spec.nworld,
                        )
                        contacts_ok = csr_v.matched
                        cmp_v = compare_raw_float32_arrays_strict(
                            obs_f, anc_f,
                            mj_overflow_a=int(np.bitwise_or.reduce(mj_o)), warp_error_a=int(np.bitwise_or.reduce(wp_o)),
                            witness_passed_a=record.witness_inherited_from_certified_anchor,
                            mj_overflow_b=int(np.bitwise_or.reduce(mj_a)), warp_error_b=int(np.bitwise_or.reduce(wp_a)),
                            witness_passed_b=True, contacts_matched=contacts_ok,
                        )
                        unequal_w = cmp_v.unequal_float32_words
                        obs_final_sha = compute_final_seven_field_sha256(obs_f)
                        if obs_final_sha != record.final_seven_field_sha256:
                            tr_errs.append(f"observe_record_final_sha_mismatch:{obs_final_sha}!={record.final_seven_field_sha256}")
                        if record.full_trace_compared_words != cmp_v.compared_float32_words:
                            tr_errs.append("observe_record_compared_words_mismatch")
                        if record.full_trace_unequal_words != unequal_w:
                            tr_errs.append("observe_record_unequal_words_mismatch")
                        if not cmp_v.valid_match:
                            tr_errs.extend(cmp_v.rejection_reasons)
                        elif not tr_errs:
                            tr_ok = True
        except (OSError, ValueError, KeyError) as exc:
            tr_errs.append(f"observe_trace_audit_error:{exc}")
        errs.extend(tr_errs)

    return Phase1ObserveTrialAuditReceipt(
        trial_spec_id=spec.trial_spec_id, timing_variant=record.timing_variant,
        observe_raw_npz_verified=raw_ok, observe_report_json_verified=rep_ok, observe_trace_npz_verified=tr_ok,
        t0_state_npz_verified=t0_ok, initial_t0_bound=t0_bound, telemetry_and_pool_ok=res_ok,
        recomputed_event_count=ev_cnt, recomputed_sum_emitted_e=sum_e, recomputed_sum_selected_b=sum_b,
        recomputed_sum_capacity_c=sum_c, recomputed_full_trace_unequal_words=unequal_w,
        recomputed_contacts_matched=contacts_ok, passed=(len(errs) == 0), audit_errors=tuple(errs),
    )
