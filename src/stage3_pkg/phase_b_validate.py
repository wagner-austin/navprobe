"""Centralized fail-closed validators for Stage 3A Phase B (v7_1) gates, preflight anchors, trials, and raw evidence."""

from __future__ import annotations

import gzip
import json
import math
import pathlib

import numpy as np

from stage3_pkg.artifact_schemas import is_valid_sha256_hex, validate_host_gpu_metadata
from stage3_pkg.gate_validators import validate_small_preflight_gate_manifest, verify_record_integrity
from stage3_pkg.observer_validate import validate_ring_records
from stage3_pkg.phase_b_schema import (
    EXPECTED_TIMING_AMP,
    EXPECTED_TIMING_WINDOW,
    EXPECTED_WARP_ERROR_STATUS,
    PHASE_B_TIMING_SIZES,
    PHASE_B_TIMING_STEPS,
    PINNED_SCENE_XML_SHA256,
    PhaseBLargePreflightGateManifest,
    PhaseBTrackId,
    PhaseBTrialRecord,
    expected_tracked_field_dim,
    final_seven_field_sha256_from_trace_npz,
    parse_timing_variant,
)
from stage3_pkg.provenance import evaluate_vram_guard, sha256_file
from stage3_pkg.record_integrity import check_approved_pins_and_vram
from stage3_pkg.scenes import SCENE_SPECS, TRACKED_SEVEN_FIELDS, sha256_state_dict
from stage3_pkg.schema import (
    APPROVED_V6_2_FULL_PREFLIGHT_GATE_SHA256,
    APPROVED_V6_2_PREFLIGHT_PINS,
    APPROVED_V6_2_T350_AUDIT_SHA256,
    APPROVED_V6_2_T350_CKPT_SHA256,
    APPROVED_V7_1_LARGE_GATE_SHA256,
    APPROVED_V7_1_PREFLIGHT_LARGE_PINS,
    EXPECTED_SCENE_CLOSURE_FILE_COUNT,
    PINNED_HOST_SO_SHA256,
    PINNED_MODEL_OPTIONS_SHA256,
    PINNED_SOFTWARE_STACK,
    REQUIRED_PACKAGES,
    SCENE_EXPECTED_SCHEMAS,
    SCHEMA_VERSION,
    ApprovedPackagePins,
    RolloutRecord,
    SceneId,
    SmallPreflightGateManifest,
)


def expected_large_preflight_cell_keys() -> set[str]:
    keys: set[str] = set()
    scenes: tuple[SceneId, ...] = ("sharpa_wave", "unitree_g1_with_hands")
    for h in ("diphtheria", "demure"):
        for sc in scenes:
            n = PHASE_B_TIMING_SIZES[sc][1]
            win = EXPECTED_TIMING_WINDOW[sc]
            for var in ("W", "U", "PR"):
                keys.add(f"{h}/{sc}/{win}/ALL/{var}/n{n}/id/r0")
    return keys


def rollout_gate_cell_key(host: str, scene: SceneId, nworld: int, variant: str) -> str:
    win = EXPECTED_TIMING_WINDOW[scene]
    return f"{host.split('.')[0]}/{scene}/{win}/ALL/{variant}/n{nworld}/id/r0"


def verify_phase_b_gate_manifest(
    gate_manifest_path: pathlib.Path,
    nworld: int,
    pins: ApprovedPackagePins,
) -> tuple[str, dict[str, str]]:
    """Verify prerequisite artifact-bound preflight gate manifest for n=64 (v6_2) or n=128/256 (v7_1)."""
    if not gate_manifest_path.exists():
        raise FileNotFoundError(f"Missing prerequisite gate manifest: {gate_manifest_path}")
    gate_sha = sha256_file(gate_manifest_path)
    if nworld == 64:
        if gate_sha != APPROVED_V6_2_FULL_PREFLIGHT_GATE_SHA256:
            raise ValueError(
                f"n=64 gate manifest SHA mismatch: {gate_sha} != {APPROVED_V6_2_FULL_PREFLIGHT_GATE_SHA256}"
            )
        gm = SmallPreflightGateManifest.model_validate_json(gate_manifest_path.read_text(encoding="utf-8"))
        g_errs = validate_small_preflight_gate_manifest(
            gm, APPROVED_V6_2_PREFLIGHT_PINS, expected_phase="full-preflight"
        )
        if g_errs:
            raise ValueError(f"n=64 gate manifest validation failed: {g_errs}")
        return gate_sha, dict(gm.rollout_record_shas)

    lgm = PhaseBLargePreflightGateManifest.model_validate_json(gate_manifest_path.read_text(encoding="utf-8"))
    exp_keys = expected_large_preflight_cell_keys()
    pins_ok = (lgm.approved_pins == pins) or (
        lgm.approved_pins == APPROVED_V7_1_PREFLIGHT_LARGE_PINS and gate_sha == APPROVED_V7_1_LARGE_GATE_SHA256
    )
    if (
        lgm.schema_version != SCHEMA_VERSION
        or not pins_ok
        or not lgm.overall_passed
        or lgm.expected_cell_count != 12
        or lgm.unique_rollout_count != 12
        or lgm.comparison_count != 14
        or lgm.comparisons_passed != 14
        or set(lgm.rollout_record_shas.keys()) != exp_keys
        or set(lgm.trace_npz_shas.keys()) != exp_keys
        or set(lgm.final_seven_field_shas.keys()) != exp_keys
        or any(not is_valid_sha256_hex(v) for v in lgm.rollout_record_shas.values())
        or any(not is_valid_sha256_hex(v) for v in lgm.trace_npz_shas.values())
        or any(not is_valid_sha256_hex(v) for v in lgm.final_seven_field_shas.values())
    ):
        raise ValueError(f"Large preflight gate manifest validation failed: {gate_manifest_path}")
    return gate_sha, dict(lgm.rollout_record_shas)


def load_and_verify_preflight_anchor(
    preflight_record_path: pathlib.Path,
    gate_manifest_path: pathlib.Path,
    expected_host: str,
    expected_scene: SceneId,
    expected_nworld: int,
    expected_steps: int,
    expected_det_mode: str,
    expected_variant: str,
    expected_model_opts_sha: str,
    pins: ApprovedPackagePins,
    root_dir: pathlib.Path,
) -> tuple[str, str, str]:
    """Fail-closed verification of preflight anchor bound to verified gate manifest + full record integrity."""
    gate_sha, gate_shas = verify_phase_b_gate_manifest(gate_manifest_path, expected_nworld, pins)
    if not preflight_record_path.exists():
        raise FileNotFoundError(f"Missing required preflight record: {preflight_record_path}")
    cell_k = rollout_gate_cell_key(expected_host, expected_scene, expected_nworld, expected_variant)
    exp_rec_sha = gate_shas.get(cell_k)
    if exp_rec_sha is None:
        raise ValueError(f"Gate manifest missing cell key {cell_k}")
    rec_sha = sha256_file(preflight_record_path)
    if rec_sha != exp_rec_sha:
        raise ValueError(f"Preflight record SHA mismatch vs gate for {cell_k}: {rec_sha} != {exp_rec_sha}")

    rec = RolloutRecord.model_validate_json(preflight_record_path.read_text(encoding="utf-8"))
    exp_pins = (
        APPROVED_V6_2_PREFLIGHT_PINS
        if expected_nworld == 64
        else (APPROVED_V7_1_PREFLIGHT_LARGE_PINS if gate_sha == APPROVED_V7_1_LARGE_GATE_SHA256 else pins)
    )
    int_errs = verify_record_integrity(
        preflight_record_path.parent, rec, exp_pins, root_dir=root_dir, require_xml_recompute=True
    )
    if int_errs:
        raise ValueError(f"Preflight anchor failed strict integrity audit: {int_errs}")
    if rec.host.split(".")[0] != expected_host.split(".")[0]:
        raise ValueError(f"Preflight host mismatch: {rec.host} != {expected_host}")
    if (
        rec.scene != expected_scene
        or rec.window_label != EXPECTED_TIMING_WINDOW[expected_scene]
        or rec.nworld != expected_nworld
        or rec.steps != expected_steps
        or rec.det_mode != expected_det_mode
        or rec.variant != expected_variant
        or rec.model_options_sha256 != expected_model_opts_sha
    ):
        raise ValueError(f"Preflight anchor metadata mismatch for {cell_k}")
    trace_path = preflight_record_path.parent / rec.trace_npz_rel
    exp_final_sha = final_seven_field_sha256_from_trace_npz(
        trace_path, expected_step_idx=expected_steps, expected_scene=expected_scene, expected_nworld=expected_nworld
    )
    return gate_sha, rec_sha, exp_final_sha


def _validate_witness_npz(rec: PhaseBTrialRecord, json_path: pathlib.Path, prefix: str) -> list[str]:
    errs: list[str] = []
    wp_path = json_path.parent / rec.witness_npz_rel
    if not is_valid_sha256_hex(rec.witness_npz_sha256) or not wp_path.exists():
        return [f"{prefix}:missing_witness_npz:{rec.witness_npz_rel}"]
    if sha256_file(wp_path) != rec.witness_npz_sha256:
        return [f"{prefix}:witness_npz_sha_mismatch"]
    with np.load(str(wp_path)) as z:
        for mk, exp_u, exp_nz in (
            ("mj_overflow_per_step", rec.mj_overflow_union, rec.mj_overflow_nonzero_steps),
            ("warp_error_per_step", rec.warp_error_union, rec.warp_error_nonzero_steps),
        ):
            if mk not in z:
                errs.append(f"{prefix}:witness_missing:{mk}")
                continue
            arr = z[mk]
            if arr.dtype != np.int32 or arr.shape != (rec.steps,):
                errs.append(f"{prefix}:witness_bad_mask_schema:{mk}:{arr.dtype}{arr.shape}")
                continue
            re_u = int(np.bitwise_or.reduce(arr)) if arr.size > 0 else 0
            re_nz = int(np.sum(arr != 0))
            if re_u != exp_u or re_nz != exp_nz or re_u != 0 or re_nz != 0:
                errs.append(f"{prefix}:witness_mask_nonzero_or_mismatch:{mk}:u={re_u}:nz={re_nz}")
        if "step_witness_cursor" not in z:
            errs.append(f"{prefix}:witness_missing:step_witness_cursor")
        else:
            cur_arr = z["step_witness_cursor"]
            if cur_arr.dtype != np.int32 or cur_arr.shape != (1,) or int(cur_arr[0]) != rec.steps:
                errs.append(f"{prefix}:witness_bad_cursor:{cur_arr.dtype}{cur_arr.shape}")

        state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {}
        fields_ok = True
        for f in TRACKED_SEVEN_FIELDS:
            if f not in z:
                errs.append(f"{prefix}:witness_missing_field:{f}")
                fields_ok = False
                continue
            farr = z[f]
            exp_dim = expected_tracked_field_dim(rec.scene, f)
            if farr.dtype != np.float32 or farr.shape != (rec.nworld, exp_dim):
                errs.append(f"{prefix}:witness_bad_field_schema:{f}:{farr.dtype}{farr.shape}")
                fields_ok = False
                continue
            if not bool(np.all(np.isfinite(farr))):
                errs.append(f"{prefix}:witness_nonfinite_field:{f}")
                fields_ok = False
                continue
            state[f] = np.ascontiguousarray(farr)
        if fields_ok:
            re_sha = sha256_state_dict(state)
            if re_sha != rec.final_seven_field_sha256:
                errs.append(f"{prefix}:witness_final_sha_mismatch:{re_sha[:12]}!={rec.final_seven_field_sha256[:12]}")
    return errs


def _validate_cupti_raw_gz(rec: PhaseBTrialRecord, json_path: pathlib.Path, prefix: str) -> list[str]:
    errs: list[str] = []
    cr = rec.cupti_report
    if cr is None:
        return [f"{prefix}:missing_cupti_report"]
    if (
        not cr.health_ok
        or not cr.all_drop_queries_ok
        or cr.warmup_dropped_total != 0
        or cr.measured_dropped_total != 0
        or cr.invalid_timestamp_count != 0
        or cr.warmup_invalid_timestamp_count != 0
        or cr.kernel_record_count <= 0
    ):
        errs.append(f"{prefix}:cupti_unhealthy:{cr.health_errors}")
    if not any(q.context_id == 0 and q.stream_id == 0 and q.ok and q.dropped == 0 for q in cr.warmup_drop_queries):
        errs.append(f"{prefix}:cupti_missing_global_warmup_drop_query")
    if not any(q.context_id == 0 and q.stream_id == 0 and q.ok and q.dropped == 0 for q in cr.measured_drop_queries):
        errs.append(f"{prefix}:cupti_missing_global_measured_drop_query")
    if any((not q.ok or q.dropped != 0) for q in (*cr.warmup_drop_queries, *cr.measured_drop_queries)):
        errs.append(f"{prefix}:cupti_nonzero_or_failed_drop_query")
    raw_p = json_path.with_suffix(".cupti_raw.jsonl.gz")
    if not raw_p.exists() or sha256_file(raw_p) != cr.raw_events_sha256:
        errs.append(f"{prefix}:cupti_missing_or_corrupt_raw_gz")
        return errs
    tot = k_cnt = ms_cnt = mc_cnt = inv_ts = 0
    try:
        with gzip.open(raw_p, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                ev = str(row["event"])
                s_ns = int(row["start_ns"])
                e_ns = int(row["end_ns"])
                if s_ns <= 0 or e_ns < s_ns:
                    inv_ts += 1
                tot += 1
                if ev.startswith("10|"):
                    k_cnt += 1
                elif ev.startswith("2|"):
                    ms_cnt += 1
                elif ev.startswith("1|"):
                    mc_cnt += 1
    except Exception as exc:
        errs.append(f"{prefix}:cupti_raw_gz_decode_error:{type(exc).__name__}")
        return errs
    if (
        tot != cr.record_count
        or k_cnt != cr.kernel_record_count
        or ms_cnt != cr.memset_record_count
        or mc_cnt != cr.memcpy_record_count
        or inv_ts != 0
    ):
        errs.append(f"{prefix}:cupti_raw_count_mismatch:raw=({tot},{k_cnt},{ms_cnt},{mc_cnt},{inv_ts})")
    return errs


def _validate_observe_raw_npz(rec: PhaseBTrialRecord, json_path: pathlib.Path, prefix: str) -> list[str]:
    errs: list[str] = []
    orep = rec.observe_report
    if orep is None:
        return [f"{prefix}:missing_observe_report"]
    if not orep.health_ok or orep.truncated:
        errs.append(f"{prefix}:observe_unhealthy_or_truncated:{orep.health_errors}")
    raw_npz = json_path.with_suffix(".observe_raw.npz")
    if not raw_npz.exists() or sha256_file(raw_npz) != orep.raw_history_sha256:
        return [f"{prefix}:observe_missing_or_corrupt_npz"]
    with np.load(str(raw_npz)) as z:
        req = ("site_id", "step_id", "e_counter", "capacity", "overflow", "selected_b")
        for rk in req:
            if rk not in z:
                errs.append(f"{prefix}:observe_raw_missing:{rk}")
            elif z[rk].dtype != np.int32:
                errs.append(f"{prefix}:observe_raw_non_int32:{rk}:{z[rk].dtype}")
        if errs:
            return errs
        _ok_r, ring_errs = validate_ring_records(
            obs_count=orep.cursor_total,
            max_entries=orep.max_entries,
            obs_step_cursor=rec.step_witness_cursor,
            steps=rec.steps,
            sites_capacities=[s.capacity for s in orep.sites],
            h_site=z["site_id"],
            h_step=z["step_id"],
            h_e=z["e_counter"],
            h_cap=z["capacity"],
            h_ov=z["overflow"],
            h_sel_b=z["selected_b"],
            expect_unbucketed_u=(rec.variant == "U"),
        )
        errs.extend(f"{prefix}:observe_ring:{e}" for e in ring_errs)
    return errs


def validate_phase_b_trial(
    rec: PhaseBTrialRecord,
    json_path: pathlib.Path,
    expected_track: PhaseBTrackId,
    pins: ApprovedPackagePins,
    expected_final_shas: dict[tuple[str, SceneId, int, str], str],
    expected_preflight_rec_shas: dict[tuple[str, SceneId, int, str], str],
    expected_gate_shas_by_size: dict[int, str],
    prefix: str,
    root_dir: pathlib.Path | None = None,
) -> list[str]:
    errs: list[str] = []
    if rec.schema_version != SCHEMA_VERSION:
        errs.append(f"{prefix}:bad_schema_version:{rec.schema_version}")
    if rec.track != expected_track:
        errs.append(f"{prefix}:track_mismatch:{rec.track}!={expected_track}")
    h = rec.host.split(".")[0]
    if h not in ("diphtheria", "demure"):
        errs.append(f"{prefix}:unexpected_host:{h}")
    if rec.arch_sm != "sm_86":
        errs.append(f"{prefix}:unexpected_arch_sm:{rec.arch_sm}")
    if rec.steps != PHASE_B_TIMING_STEPS:
        errs.append(f"{prefix}:unexpected_steps:{rec.steps}!={PHASE_B_TIMING_STEPS}")
    if rec.nworld not in PHASE_B_TIMING_SIZES[rec.scene]:
        errs.append(f"{prefix}:unexpected_nworld:{rec.scene}:{rec.nworld}")
    if rec.window_label != EXPECTED_TIMING_WINDOW[rec.scene]:
        errs.append(f"{prefix}:unexpected_window:{rec.window_label}")
    if rec.amp != EXPECTED_TIMING_AMP[rec.scene]:
        errs.append(f"{prefix}:unexpected_amp:{rec.amp}")
    sc_exp = SCENE_EXPECTED_SCHEMAS[rec.scene]
    if rec.nconmax != sc_exp.nconmax or rec.njmax != sc_exp.njmax:
        errs.append(f"{prefix}:unexpected_capacities:({rec.nconmax},{rec.njmax})")
    if rec.scene_closure_verified_file_count != EXPECTED_SCENE_CLOSURE_FILE_COUNT:
        errs.append(f"{prefix}:bad_closure_count:{rec.scene_closure_verified_file_count}")
    exp_xml = PINNED_SCENE_XML_SHA256[rec.scene]
    if root_dir is not None:
        xp = root_dir / SCENE_SPECS[rec.scene].xml_rel
        if not xp.exists() or sha256_file(xp) != exp_xml:
            errs.append(f"{prefix}:root_xml_missing_or_mismatch")
    if rec.xml_sha256 != exp_xml:
        errs.append(f"{prefix}:xml_sha_mismatch")
    if rec.model_options_sha256 != PINNED_MODEL_OPTIONS_SHA256[rec.scene]:
        errs.append(f"{prefix}:model_options_sha_mismatch")
    for req_pkg in REQUIRED_PACKAGES:
        if rec.installed_packages.get(req_pkg) != PINNED_SOFTWARE_STACK[req_pkg]:
            errs.append(f"{prefix}:software_pin_mismatch:{req_pkg}:{rec.installed_packages.get(req_pkg)}")
    if expected_track == "cupti" and rec.installed_packages.get("cupti-python", "not-installed") == "not-installed":
        errs.append(f"{prefix}:cupti_package_missing")

    re_vram = evaluate_vram_guard(h, rec.vram_guard.pre, rec.vram_guard.post, rec.vram_guard.wp_pool_highwater_mib)
    vram_ok = re_vram.telemetry_ok and re_vram.guard_passed and rec.vram_guard.guard_passed
    if not vram_ok:
        errs.append(f"{prefix}:recomputed_vram_guard_failed:{re_vram.guard_reason}")
    errs.extend(
        check_approved_pins_and_vram(
            rec.harness_source_sha256,
            rec.contract_sha256,
            rec.package_manifest_sha256,
            rec.scene_closure_sha256,
            rec.cuda_toolkit_version,
            vram_ok,
            pins,
            prefix,
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            rec.host, rec.gpu_name, rec.active_gpu_uuid, rec.driver_version, rec.vram_guard, h, prefix
        )
    )
    if rec.scene == "sharpa_wave":
        if rec.t350_ckpt_sha256 != APPROVED_V6_2_T350_CKPT_SHA256 or rec.t350_audit_sha256 != APPROVED_V6_2_T350_AUDIT_SHA256:
            errs.append(f"{prefix}:t350_checkpoint_binding_mismatch")
    elif rec.t350_ckpt_sha256 is not None or rec.t350_audit_sha256 is not None:
        errs.append(f"{prefix}:unexpected_t350_binding_for_g1")

    exp_gate_sha = expected_gate_shas_by_size.get(rec.nworld)
    if exp_gate_sha is None or rec.gate_manifest_sha256 != exp_gate_sha:
        errs.append(f"{prefix}:gate_manifest_sha_mismatch")

    det, var = parse_timing_variant(rec.timing_variant)
    if rec.det_mode != det or rec.variant != var:
        errs.append(f"{prefix}:timing_variant_inconsistent")
    if var == "W":
        if rec.so_sha256 is not None or rec.so_path_used is not None:
            errs.append(f"{prefix}:unexpected_overlay_for_W")
    elif rec.so_sha256 != PINNED_HOST_SO_SHA256.get(h):
        errs.append(f"{prefix}:overlay_so_mismatch")
    if rec.step_witness_cursor != rec.steps:
        errs.append(f"{prefix}:step_cursor_mismatch:{rec.step_witness_cursor}!={rec.steps}")
    if rec.warp_error_status != EXPECTED_WARP_ERROR_STATUS[rec.timing_variant]:
        errs.append(f"{prefix}:bad_warp_error_status:{rec.warp_error_status!r}")

    for tname, tval in (
        ("capture_ms", rec.capture_ms),
        ("first_launch_ms", rec.first_launch_ms),
        ("wall_ms", rec.wall_ms),
        ("ms_per_step", rec.ms_per_step),
    ):
        if not math.isfinite(tval) or tval <= 0.0:
            errs.append(f"{prefix}:nonpositive_or_nonfinite_time:{tname}={tval}")
    if math.isfinite(rec.wall_ms) and math.isfinite(rec.ms_per_step) and rec.steps > 0:
        if abs(rec.ms_per_step - (rec.wall_ms / float(rec.steps))) > 1e-4:
            errs.append(f"{prefix}:wall_vs_ms_per_step_inconsistent:{rec.wall_ms}/{rec.steps}!={rec.ms_per_step}")

    if not rec.health_ok or len(rec.health_errors) > 0:
        errs.append(f"{prefix}:health_not_ok:{rec.health_errors}")
    if (
        not rec.all_fields_finite
        or rec.mj_overflow_union != 0
        or rec.mj_overflow_nonzero_steps != 0
        or rec.warp_error_union != 0
        or rec.warp_error_nonzero_steps != 0
    ):
        errs.append(f"{prefix}:nonzero_error_or_nonfinite")
    if rec.t0_pre_capture_sha256 != rec.t0_post_restore_sha256 or not is_valid_sha256_hex(rec.t0_pre_capture_sha256):
        errs.append(f"{prefix}:t0_restore_mismatch")

    if rec.timing_variant == "NONE_W":
        if (
            rec.preflight_record_sha256 is not None
            or rec.expected_final_seven_field_sha256 is not None
            or rec.matches_preflight_final_sha256 is not None
        ):
            errs.append(f"{prefix}:unexpected_preflight_binding_on_NONE")
    else:
        exp_pf_rec = expected_preflight_rec_shas.get((h, rec.scene, rec.nworld, var))
        exp_final = expected_final_shas.get((h, rec.scene, rec.nworld, var))
        if exp_pf_rec is None or rec.preflight_record_sha256 != exp_pf_rec:
            errs.append(f"{prefix}:preflight_record_sha_mismatch")
        if (
            exp_final is None
            or rec.expected_final_seven_field_sha256 != exp_final
            or rec.final_seven_field_sha256 != exp_final
            or rec.matches_preflight_final_sha256 is not True
        ):
            errs.append(f"{prefix}:final_sha_mismatch")

    errs.extend(_validate_witness_npz(rec, json_path, prefix))
    if expected_track == "timing":
        if rec.cupti_report is not None or rec.observe_report is not None:
            errs.append(f"{prefix}:clean_timing_contains_profile_or_observe_report")
    elif expected_track == "cupti":
        if rec.observe_report is not None:
            errs.append(f"{prefix}:cupti_trial_contains_observe_report")
        errs.extend(_validate_cupti_raw_gz(rec, json_path, prefix))
    else:
        if rec.cupti_report is not None:
            errs.append(f"{prefix}:observe_trial_contains_cupti_report")
        errs.extend(_validate_observe_raw_npz(rec, json_path, prefix))
    return errs
