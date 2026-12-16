"""Independent on-disk trial auditors for Track 3B-2 timing, CUPTI (raw JSONL recomputed), and job audits (V7-1..V7-4)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import pathlib

import numpy as np

from navprobe_stage3b.phase0_schema import is_hex64
from navprobe_stage3b.phase1_audit import resolve_contained_path
from navprobe_stage3b.phase1_audit_csr import compute_final_seven_field_sha256
from navprobe_stage3b.phase1_audit_trials_obs import (
    audit_observe_trial_from_disk as audit_observe_trial_from_disk,
    recompute_trial_resource_and_metadata_verdict,
)
from navprobe_stage3b.phase1_t0_binding import verify_trial_initial_t0_binding
from navprobe_stage3b.phase1_inputs import StateArrayMap, verify_saved_t0_continuation_npz
from navprobe_stage3b.phase1_schema import (
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    Phase1CuptiTrialAuditReceipt,
    Phase1CuptiTrialRecord,
    Phase1ObserveTrialAuditReceipt,
    Phase1ObserveTrialRecord,
    Phase1TimingTrialAuditReceipt,
    Phase1TimingTrialRecord,
    Phase1Track3b2JobSpec,
    Phase1Track3b2TrialSpec,
    SceneId,
)
from navprobe_stage3b.phase1_stats import (
    ApprovedCellTimingPins,
    CellTimingAggregateVerdict,
    Float32Array,
    Int32Array,
    aggregate_cell_timing_ratios,
)
from stage2_pkg.cupti_profiler import merge_intervals_ms
from stage2_pkg.schema import CuptiDropQueryResult, CuptiProfileReport

CUPTI_EVENT_REQUIRED_KEYS: frozenset[str] = frozenset({"kind", "event", "start_ns", "end_ns", "context_id", "stream_id"})
CUPTI_MS_ROUNDING_TOL: float = 1e-4
HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_cucontext_handle_hex(raw: str) -> int | None:
    """Strictly parse a canonical 0x-prefixed CUcontext handle hex string (V8-2)."""
    if not raw.startswith("0x") or len(raw) <= 2:
        return None
    digits = raw[2:]
    if not all(ch in HEX_CHARS for ch in digits):
        return None
    return int(digits, 16)


def _validate_cupti_drop_queries_and_handles(
    *,
    rep: CuptiProfileReport,
    obs_ctxs: set[int],
    obs_pairs: set[tuple[int, int]],
) -> list[str]:
    """Bind every warmup/measured CUPTI drop query's CUcontext handle, phase, and error state to mapped contexts (V8-2)."""
    errs: list[str] = []
    mapped_by_cid: dict[int, int] = {}
    if not rep.mapped_context_handles:
        errs.append("cupti_empty_mapped_context_handles")
    for k_str, hdl_hex in rep.mapped_context_handles.items():
        if not k_str.isdigit() or int(k_str) <= 0 or str(int(k_str)) != k_str:
            errs.append(f"cupti_malformed_mapped_context_id:{k_str!r}")
            continue
        hdl_val = _parse_cucontext_handle_hex(hdl_hex)
        if hdl_val is None or hdl_val <= 0:
            errs.append(f"cupti_malformed_mapped_context_handle:{k_str}:{hdl_hex!r}")
            continue
        mapped_by_cid[int(k_str)] = hdl_val

    for cid in sorted(obs_ctxs):
        if cid not in mapped_by_cid:
            errs.append(f"cupti_unmapped_activity_context:{cid}")

    meas_pairs: set[tuple[int, int]] = set()
    for expected_phase, q_list in (("warmup", rep.warmup_drop_queries), ("measured", rep.measured_drop_queries)):
        if not q_list:
            errs.append(f"cupti_missing_{expected_phase}_drop_queries")
            continue
        seen_pairs: set[tuple[int, int]] = set()
        for q in q_list:
            q_rec: CuptiDropQueryResult = q
            if q_rec.phase != expected_phase:
                errs.append(f"cupti_drop_query_wrong_phase:expected={expected_phase},got={q_rec.phase}")
            if not q_rec.ok or q_rec.dropped != 0 or (q_rec.error is not None and q_rec.error != ""):
                errs.append(
                    f"cupti_drop_query_failed_or_error_present:{expected_phase}:({q_rec.context_id},{q_rec.stream_id}):ok={q_rec.ok},dropped={q_rec.dropped},err={q_rec.error!r}"
                )
            hdl_val = _parse_cucontext_handle_hex(q_rec.context_handle_hex)
            if hdl_val is None:
                errs.append(f"cupti_drop_query_malformed_handle:{expected_phase}:{q_rec.context_handle_hex!r}")
                continue
            if q_rec.context_id < 0 or q_rec.stream_id < 0:
                errs.append(f"cupti_drop_query_negative_ids:{expected_phase}:({q_rec.context_id},{q_rec.stream_id})")
                continue
            pair = (q_rec.context_id, q_rec.stream_id)
            if pair in seen_pairs:
                errs.append(f"cupti_drop_query_duplicate_pair:{expected_phase}:{pair}")
            seen_pairs.add(pair)
            if q_rec.context_id == 0:
                if q_rec.stream_id != 0 or hdl_val != 0:
                    errs.append(
                        f"cupti_global_drop_query_bad_handle_or_stream:{expected_phase}:sid={q_rec.stream_id},hdl={q_rec.context_handle_hex!r}"
                    )
            else:
                if q_rec.stream_id <= 0:
                    errs.append(f"cupti_nonglobal_drop_query_nonpositive_stream:{expected_phase}:({q_rec.context_id},{q_rec.stream_id})")
                exp_hdl = mapped_by_cid.get(q_rec.context_id)
                if exp_hdl is None:
                    errs.append(f"cupti_drop_query_unmapped_context_id:{expected_phase}:{q_rec.context_id}")
                elif hdl_val <= 0 or hdl_val != exp_hdl:
                    errs.append(
                        f"cupti_drop_query_handle_mismatch:{expected_phase}:cid={q_rec.context_id},got={q_rec.context_handle_hex!r},expected={hex(exp_hdl)!r}"
                    )
        if (0, 0) not in seen_pairs:
            errs.append(f"cupti_missing_global_zero_drop_query:{expected_phase}")
        if expected_phase == "measured":
            meas_pairs = seen_pairs

    missing_pairs = sorted(obs_pairs - meas_pairs)
    if missing_pairs:
        errs.append(f"cupti_missing_per_stream_drop_queries:{missing_pairs[:5]}")
    return errs


def _verify_witness_npz_raw(
    *,
    witness_path: pathlib.Path,
    expected_sha256: str,
    scene: SceneId,
    nworld: int,
    steps: int,
) -> tuple[bool, int, int, bool, str, list[str]]:
    """Open raw timing/CUPTI witness NPZ, check native dtypes BEFORE conversion, masks==0, finiteness & final SHA."""
    errs: list[str] = []
    if not witness_path.is_file():
        return False, -1, -1, False, "", [f"witness_npz_missing:{witness_path}"]
    actual_sha = hashlib.sha256(witness_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        errs.append(f"witness_npz_sha256_mismatch:{actual_sha}!={expected_sha256}")

    dims = SCENE_FIELD_DIMS[scene]
    mj_or = -1
    wp_or = -1
    all_fin = False
    final_sha = ""
    try:
        with np.load(str(witness_path), allow_pickle=False) as z:
            req = {"mj_overflow_per_step", "warp_error_per_step"} | {f"final_{f}" for f in TRACKED_SEVEN_FIELDS}
            missing = sorted(req - set(z.files))
            if missing:
                return False, -1, -1, False, "", [*errs, f"witness_missing_arrays:{missing}"]
            mj_raw = z["mj_overflow_per_step"]
            wp_raw = z["warp_error_per_step"]
            if mj_raw.dtype != np.dtype("<i4") or mj_raw.shape != (steps,):
                errs.append(f"witness_bad_mj_mask:{mj_raw.shape}/{mj_raw.dtype}")
            if wp_raw.dtype != np.dtype("<i4") or wp_raw.shape != (steps,):
                errs.append(f"witness_bad_wp_mask:{wp_raw.shape}/{wp_raw.dtype}")
            if mj_raw.dtype == np.dtype("<i4") and wp_raw.dtype == np.dtype("<i4"):
                mj: Int32Array = np.ascontiguousarray(mj_raw)
                wp: Int32Array = np.ascontiguousarray(wp_raw)
                mj_or = int(np.bitwise_or.reduce(mj)) if mj.size > 0 else 0
                wp_or = int(np.bitwise_or.reduce(wp)) if wp.size > 0 else 0
                if mj_or != 0 or wp_or != 0:
                    errs.append(f"witness_nonzero_raw_masks:mj={mj_or},wp={wp_or}")

            fin_fields: dict[str, Float32Array] = {}
            all_fin = True
            for fld in TRACKED_SEVEN_FIELDS:
                raw_a = z[f"final_{fld}"]
                if raw_a.dtype != np.dtype("<f4") or raw_a.shape != (nworld, dims[fld]):
                    errs.append(f"witness_bad_final_{fld}:{raw_a.shape}/{raw_a.dtype}")
                    all_fin = False
                    continue
                if not bool(np.all(np.isfinite(raw_a))):
                    errs.append(f"witness_nonfinite_final_{fld}")
                    all_fin = False
                fin_fields[fld] = np.ascontiguousarray(raw_a)[np.newaxis, :, :]
            if len(fin_fields) == len(TRACKED_SEVEN_FIELDS):
                final_sha = compute_final_seven_field_sha256(fin_fields)
    except (OSError, ValueError) as exc:
        errs.append(f"witness_load_error:{exc}")
    return len(errs) == 0, mj_or, wp_or, all_fin, final_sha, errs


def audit_timing_trial_from_disk(
    *,
    record: Phase1TimingTrialRecord,
    spec: Phase1Track3b2TrialSpec,
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
) -> Phase1TimingTrialAuditReceipt:
    """Independently audit timing witness NPZ, raw 11-field t0 & anchor/NONE binding, and recomputed VRAM predicates (V7-3, V7-4)."""
    errs: list[str] = []
    if record.trial_spec_id != spec.trial_spec_id or record.timing_variant != spec.timing_variant:
        errs.append("timing_record_spec_mismatch")
    if record.block_id != spec.block_id or record.order_in_block != spec.order_in_block or record.schedule_seed != spec.schedule_seed:
        errs.append("timing_record_schedule_mismatch")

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

    wit_p = resolve_contained_path(artifacts_root, record.witness_npz_rel)
    if wit_p is None or not is_hex64(record.witness_npz_sha256):
        wit_ok, mj_or, wp_or, all_fin, final_sha, w_errs = False, -1, -1, False, "", ["invalid_or_missing_witness_npz_ref"]
    else:
        wit_ok, mj_or, wp_or, all_fin, final_sha, w_errs = _verify_witness_npz_raw(
            witness_path=wit_p, expected_sha256=record.witness_npz_sha256,
            scene=spec.scene, nworld=spec.nworld, steps=spec.steps,
        )
    errs.extend(w_errs)
    if final_sha and final_sha != record.final_seven_field_sha256:
        errs.append(f"record_final_sha_mismatch:{final_sha}!={record.final_seven_field_sha256}")

    t0_p = resolve_contained_path(artifacts_root, record.t0_state_npz_rel)
    t0_pre: StateArrayMap = {}
    t0_post: StateArrayMap = {}
    if t0_p is None or not is_hex64(record.t0_state_npz_sha256):
        t0_ok, t0_errs = False, ["invalid_or_missing_t0_state_npz_ref"]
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

    anchor_ok = True
    if spec.timing_variant != "NONE_W":
        exp_anchor = approved_pins.approved_preflight_final_sha_by_variant.get(spec.timing_variant)
        if exp_anchor is None or not final_sha or final_sha != exp_anchor:
            anchor_ok = False
            errs.append(f"preflight_anchor_final_sha_mismatch:{spec.timing_variant}")

    return Phase1TimingTrialAuditReceipt(
        trial_spec_id=spec.trial_spec_id, timing_variant=spec.timing_variant,
        witness_npz_sha256_verified=wit_ok, t0_state_npz_verified=t0_ok, initial_t0_bound=t0_bound,
        recomputed_mj_overflow_union=mj_or, recomputed_warp_error_union=wp_or,
        recomputed_all_finite=all_fin, recomputed_final_seven_field_sha256=final_sha,
        preflight_anchor_matched=anchor_ok, telemetry_and_pool_ok=res_ok,
        passed=(len(errs) == 0), audit_errors=tuple(errs),
    )


def _parse_and_recompute_cupti_events_gz(
    *,
    ev_path: pathlib.Path,
    expected_sha: str,
    steps: int,
) -> tuple[bool, int, int, int, int, float, float, set[int], set[tuple[int, int]], list[str]]:
    """Parse real build_cupti_report_from_records JSONL.gz activities and independently recompute counts & intervals (V7-2)."""
    errs: list[str] = []
    if not ev_path.is_file() or not is_hex64(expected_sha):
        return False, 0, 0, 0, 0, 0.0, 0.0, set(), set(), ["cupti_raw_events_gz_missing"]
    if hashlib.sha256(ev_path.read_bytes()).hexdigest() != expected_sha:
        return False, 0, 0, 0, 0, 0.0, 0.0, set(), set(), ["cupti_raw_events_gz_sha_mismatch"]

    intervals: list[tuple[int, int]] = []
    tot_cnt = 0
    kern_cnt = 0
    memset_cnt = 0
    memcpy_cnt = 0
    ctx_ids: set[int] = set()
    ctx_streams: set[tuple[int, int]] = set()
    try:
        with gzip.open(ev_path, "rt", encoding="utf-8") as gz:
            for line_no, raw_ln in enumerate(gz, start=1):
                ln = raw_ln.strip()
                if not ln:
                    continue
                try:
                    obj: object = json.loads(ln)
                except ValueError as exc:
                    errs.append(f"cupti_raw_event_json_invalid:line={line_no}:{exc}")
                    break
                if not isinstance(obj, dict) or set(obj.keys()) != CUPTI_EVENT_REQUIRED_KEYS:
                    errs.append(f"cupti_raw_event_schema_mismatch:line={line_no}")
                    break
                kind_v = obj["kind"]
                evt_v = obj["event"]
                s_ns = obj["start_ns"]
                e_ns = obj["end_ns"]
                cid_v = obj["context_id"]
                sid_v = obj["stream_id"]
                if not (
                    _is_strict_int(kind_v) and isinstance(evt_v, str) and bool(evt_v)
                    and _is_strict_int(s_ns) and _is_strict_int(e_ns)
                    and _is_strict_int(cid_v) and _is_strict_int(sid_v)
                ):
                    errs.append(f"cupti_raw_event_bad_types:line={line_no}")
                    break
                assert isinstance(kind_v, int) and isinstance(s_ns, int) and isinstance(e_ns, int) and isinstance(cid_v, int) and isinstance(sid_v, int)
                if s_ns <= 0 or e_ns < s_ns:
                    errs.append(f"cupti_raw_event_invalid_timestamps:line={line_no}:s={s_ns},e={e_ns}")
                    break
                if cid_v <= 0 or sid_v <= 0:
                    errs.append(f"cupti_raw_event_invalid_ctx_or_stream:line={line_no}:cid={cid_v},sid={sid_v}")
                    break
                if evt_v.startswith("10|") and len(evt_v) > 3:
                    if kind_v not in (3, 10):
                        errs.append(f"cupti_raw_event_kind_prefix_mismatch:line={line_no}:kind={kind_v},evt={evt_v!r}")
                        break
                    kern_cnt += 1
                elif evt_v.startswith("2|") and len(evt_v) > 2:
                    if kind_v != 2:
                        errs.append(f"cupti_raw_event_kind_prefix_mismatch:line={line_no}:kind={kind_v},evt={evt_v!r}")
                        break
                    memset_cnt += 1
                elif evt_v.startswith("1|") and len(evt_v) > 2:
                    if kind_v != 1:
                        errs.append(f"cupti_raw_event_kind_prefix_mismatch:line={line_no}:kind={kind_v},evt={evt_v!r}")
                        break
                    memcpy_cnt += 1
                else:
                    errs.append(f"cupti_raw_event_unknown_prefix:line={line_no}:{evt_v!r}")
                    break
                tot_cnt += 1
                intervals.append((s_ns, e_ns))
                ctx_ids.add(cid_v)
                ctx_streams.add((cid_v, sid_v))
    except (OSError, ValueError) as exc:
        errs.append(f"cupti_raw_events_gz_corrupt:{exc}")

    if not errs and (tot_cnt <= 0 or kern_cnt <= 0):
        errs.append(f"cupti_raw_events_empty_or_zero_kernels:tot={tot_cnt},kern={kern_cnt}")
    union_per_step = merge_intervals_ms(intervals) / float(steps) if intervals else 0.0
    sum_per_step = (sum(e - s for s, e in intervals) / 1e6) / float(steps) if intervals else 0.0
    return len(errs) == 0, tot_cnt, kern_cnt, memset_cnt, memcpy_cnt, union_per_step, sum_per_step, ctx_ids, ctx_streams, errs


def audit_cupti_trial_from_disk(
    *,
    record: Phase1CuptiTrialRecord,
    spec: Phase1Track3b2TrialSpec,
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
) -> Phase1CuptiTrialAuditReceipt:
    """Recompute CUPTI counts/intervals/drop coverage directly from raw JSONL.gz + verify t0, witness & VRAM (V7-2..V7-4)."""
    errs: list[str] = []
    if record.trial_spec_id != spec.trial_spec_id or record.timing_variant != spec.timing_variant or record.rep_idx != spec.block_id:
        errs.append("cupti_record_spec_mismatch")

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

    ev_p = resolve_contained_path(artifacts_root, record.raw_events_rel) or pathlib.Path("/nonexistent")
    ev_ok, rec_cnt, kern_cnt, ms_cnt, mc_cnt, u_ms, s_ms, obs_ctxs, obs_pairs, ev_errs = _parse_and_recompute_cupti_events_gz(
        ev_path=ev_p, expected_sha=record.raw_events_sha256, steps=spec.steps
    )
    errs.extend(ev_errs)

    rep_ok = False
    rep_p = resolve_contained_path(artifacts_root, record.cupti_report_json_rel)
    if rep_p is None or not rep_p.is_file() or not is_hex64(record.cupti_report_json_sha256):
        errs.append("cupti_report_json_missing")
    elif hashlib.sha256(rep_p.read_bytes()).hexdigest() != record.cupti_report_json_sha256:
        errs.append("cupti_report_json_sha_mismatch")
    else:
        rep_errs: list[str] = []
        try:
            rep = CuptiProfileReport.model_validate_json(rep_p.read_text(encoding="utf-8"))
            if not rep.health_ok or not rep.all_drop_queries_ok or rep.warmup_dropped_total != 0 or rep.measured_dropped_total != 0:
                rep_errs.append("cupti_report_drop_or_health_failed")
            if rep.warmup_invalid_timestamp_count != 0 or rep.invalid_timestamp_count != 0:
                rep_errs.append("cupti_report_invalid_timestamps")
            if rep.raw_events_sha256 != record.raw_events_sha256:
                rep_errs.append("cupti_report_raw_events_sha_mismatch")
            # Recomputed counts & intervals MUST agree with BOTH report JSON AND trial record!
            if (rep.record_count != rec_cnt or rep.kernel_record_count != kern_cnt
                    or rep.memset_record_count != ms_cnt or rep.memcpy_record_count != mc_cnt):
                rep_errs.append(f"cupti_report_counts_contradict_raw:rep=({rep.record_count},{rep.kernel_record_count}),raw=({rec_cnt},{kern_cnt})")
            if (record.record_count != rec_cnt or record.kernel_record_count != kern_cnt
                    or record.memset_record_count != ms_cnt or record.memcpy_record_count != mc_cnt):
                rep_errs.append("cupti_record_counts_contradict_raw")
            if not math.isclose(rep.gpu_union_ms_per_step, u_ms, abs_tol=CUPTI_MS_ROUNDING_TOL):
                rep_errs.append(f"cupti_report_union_ms_contradicts_raw:{rep.gpu_union_ms_per_step}!={u_ms:.6f}")
            if not math.isclose(rep.gpu_sum_ms_per_step, s_ms, abs_tol=CUPTI_MS_ROUNDING_TOL):
                rep_errs.append(f"cupti_report_sum_ms_contradicts_raw:{rep.gpu_sum_ms_per_step}!={s_ms:.6f}")
            if not math.isclose(record.gpu_interval_union_ms_per_step, u_ms, abs_tol=CUPTI_MS_ROUNDING_TOL):
                rep_errs.append("cupti_record_union_ms_contradicts_raw")
            if not math.isclose(record.gpu_kernel_sum_ms_per_step, s_ms, abs_tol=CUPTI_MS_ROUNDING_TOL):
                rep_errs.append("cupti_record_sum_ms_contradicts_raw")
            # CUDA 12.8 drop-query coverage, CUcontext handle binding, phase/list consistency & context mapping (V8-2)!
            rep_errs.extend(_validate_cupti_drop_queries_and_handles(rep=rep, obs_ctxs=obs_ctxs, obs_pairs=obs_pairs))
            if len(rep.mapped_context_handles) != record.context_count_mapped:
                rep_errs.append("cupti_context_count_mismatch")
            if (len(rep.warmup_drop_queries) + len(rep.measured_drop_queries)) != record.drop_query_count:
                rep_errs.append("cupti_drop_query_count_mismatch")
            rep_ok = len(rep_errs) == 0
        except (OSError, ValueError) as exc:
            rep_errs.append(f"cupti_report_parse_failed:{exc}")
        errs.extend(rep_errs)

    wit_p = resolve_contained_path(artifacts_root, record.witness_npz_rel)
    if wit_p is None or not is_hex64(record.witness_npz_sha256):
        wit_ok, mj_or, wp_or, _fin, final_sha, w_errs = False, -1, -1, False, "", ["cupti_witness_npz_missing"]
    else:
        wit_ok, mj_or, wp_or, _fin, final_sha, w_errs = _verify_witness_npz_raw(
            witness_path=wit_p, expected_sha256=record.witness_npz_sha256,
            scene=spec.scene, nworld=spec.nworld, steps=spec.steps,
        )
    errs.extend(w_errs)
    if final_sha and final_sha != record.final_seven_field_sha256:
        errs.append(f"cupti_record_final_sha_mismatch:{final_sha}!={record.final_seven_field_sha256}")

    t0_p = resolve_contained_path(artifacts_root, record.t0_state_npz_rel)
    t0_pre: StateArrayMap = {}
    t0_post: StateArrayMap = {}
    if t0_p is None or not is_hex64(record.t0_state_npz_sha256):
        t0_ok, t0_errs = False, ["cupti_t0_state_npz_missing"]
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

    exp_anchor = approved_pins.approved_preflight_final_sha_by_variant.get(record.timing_variant)
    anchor_ok = bool(exp_anchor is not None and final_sha and final_sha == exp_anchor)
    if not anchor_ok:
        errs.append("cupti_preflight_anchor_mismatch")

    return Phase1CuptiTrialAuditReceipt(
        trial_spec_id=spec.trial_spec_id, timing_variant=record.timing_variant,
        report_json_verified=rep_ok, raw_events_gz_verified=ev_ok, witness_npz_verified=wit_ok,
        t0_state_npz_verified=t0_ok, initial_t0_bound=t0_bound, telemetry_and_pool_ok=res_ok,
        recomputed_record_count=rec_cnt, recomputed_kernel_record_count=kern_cnt,
        recomputed_gpu_union_ms_per_step=round(u_ms, 6), recomputed_gpu_sum_ms_per_step=round(s_ms, 6),
        recomputed_mj_overflow_union=mj_or, recomputed_warp_error_union=wp_or,
        preflight_anchor_matched=anchor_ok, passed=(len(errs) == 0), audit_errors=tuple(errs),
    )


def audit_cell_timing_from_disk(
    *,
    trials: tuple[Phase1TimingTrialRecord, ...],
    expected_trial_specs: tuple[Phase1Track3b2TrialSpec, ...],
    artifacts_root: pathlib.Path,
    approved_pins: ApprovedCellTimingPins,
) -> tuple[CellTimingAggregateVerdict, tuple[Phase1TimingTrialAuditReceipt, ...]]:
    """Audit EVERY timing trial's raw on-disk witness, initial t0 binding & VRAM profile BEFORE aggregating ratios."""
    spec_by_id = {s.trial_spec_id: s for s in expected_trial_specs}
    receipts: list[Phase1TimingTrialAuditReceipt] = []
    for tr in trials:
        sp = spec_by_id.get(tr.trial_spec_id)
        if sp is None:
            continue
        receipts.append(
            audit_timing_trial_from_disk(record=tr, spec=sp, artifacts_root=artifacts_root, approved_pins=approved_pins)
        )
    receipts_t = tuple(receipts)
    verdict = aggregate_cell_timing_ratios(
        trials, expected_trial_specs=expected_trial_specs, approved_pins=approved_pins, audited_receipts=receipts_t
    )
    return verdict, receipts_t


def audit_track3b2_job_from_disk(
    *,
    job: Phase1Track3b2JobSpec,
    job_trial_specs: tuple[Phase1Track3b2TrialSpec, ...],
    trials_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    pins_by_nworld: dict[int, ApprovedCellTimingPins],
    anchor_trace_by_cell_id: dict[str, pathlib.Path],
) -> tuple[
    tuple[CellTimingAggregateVerdict, ...],
    tuple[Phase1TimingTrialAuditReceipt, ...],
    tuple[Phase1CuptiTrialAuditReceipt, ...],
    tuple[Phase1ObserveTrialAuditReceipt, ...],
    list[str],
]:
    """Audit ALL timing, CUPTI, and observe trials in a Track 3B-2 job from disk."""
    errs: list[str] = []
    cell_verdicts: list[CellTimingAggregateVerdict] = []
    t_receipts: list[Phase1TimingTrialAuditReceipt] = []
    c_receipts: list[Phase1CuptiTrialAuditReceipt] = []
    o_receipts: list[Phase1ObserveTrialAuditReceipt] = []

    for nw in job.nworlds:
        t_specs = tuple(s for s in job_trial_specs if s.track == "timing" and s.nworld == nw)
        t_recs: list[Phase1TimingTrialRecord] = []
        for sp in t_specs:
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_timing_record:{sp.trial_spec_id}")
                continue
            t_recs.append(Phase1TimingTrialRecord.model_validate_json(p.read_text(encoding="utf-8")))
        ver, recs = audit_cell_timing_from_disk(
            trials=tuple(t_recs), expected_trial_specs=t_specs,
            artifacts_root=artifacts_root, approved_pins=pins_by_nworld[nw],
        )
        cell_verdicts.append(ver)
        t_receipts.extend(recs)
        if not ver.valid:
            errs.append(f"timing_cell_invalid:n{nw}:{','.join(ver.rejection_reasons)}")

        for sp in (s for s in job_trial_specs if s.track == "cupti" and s.nworld == nw):
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_cupti_record:{sp.trial_spec_id}")
                continue
            crec = Phase1CuptiTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            caud = audit_cupti_trial_from_disk(
                record=crec, spec=sp, artifacts_root=artifacts_root, approved_pins=pins_by_nworld[nw]
            )
            c_receipts.append(caud)
            if not caud.passed:
                errs.append(f"cupti_trial_audit_failed:{sp.trial_spec_id}:{','.join(caud.audit_errors)}")

        for sp in (s for s in job_trial_specs if s.track == "observe" and s.nworld == nw):
            p = trials_dir / f"{sp.trial_spec_id}.json"
            if not p.is_file():
                errs.append(f"missing_observe_record:{sp.trial_spec_id}")
                continue
            orec = Phase1ObserveTrialRecord.model_validate_json(p.read_text(encoding="utf-8"))
            anc_p = anchor_trace_by_cell_id.get(sp.preflight_cell_id or "", pathlib.Path("/nonexistent"))
            oaud = audit_observe_trial_from_disk(
                record=orec, spec=sp, artifacts_root=artifacts_root,
                approved_pins=pins_by_nworld[nw], anchor_trace_path=anc_p,
            )
            o_receipts.append(oaud)
            if not oaud.passed:
                errs.append(f"observe_trial_audit_failed:{sp.trial_spec_id}:{','.join(oaud.audit_errors)}")

    return tuple(cell_verdicts), tuple(t_receipts), tuple(c_receipts), tuple(o_receipts), errs
