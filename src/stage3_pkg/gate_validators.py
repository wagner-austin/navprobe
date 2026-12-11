"""Centralized fail-closed helper and gate validators backed by shared artifact_schemas (v6)."""

from __future__ import annotations

import json
import pathlib
from typing import Literal

import numpy as np
from pydantic import ValidationError

from stage3_pkg.artifact_schemas import (
    build_composite_inputs,
    expected_gate_cell_key_set,
    is_valid_sha256_hex,
    validate_continuation_npz,
    validate_ctrl_npy,
    validate_eager_histograms_npz,
    validate_host_gpu_metadata,
    validate_int32_zero_mask,
    validate_seven_field_trace_npz,
)
from stage3_pkg.observer_validate import validate_ring_records
from stage3_pkg.provenance import sha256_file
from stage3_pkg.record_integrity import check_approved_pins_and_vram, verify_record_integrity
from stage3_pkg.scenes import CONTINUATION_ARRAY_FIELDS, TRACKED_SEVEN_FIELDS, sha256_state_dict
from stage3_pkg.schema import (
    APPROVED_V6_2_PREFLIGHT_PINS,
    APPROVED_V6_2_T350_AUDIT_SHA256,
    APPROVED_V6_2_T350_CKPT_SHA256,
    COMPOSITE_CAPACITY,
    COMPOSITE_COMPONENTS,
    COMPOSITE_EMITTED,
    COMPOSITE_N_DEST,
    EXPECTED_FULL_PREFLIGHT_COMPARISON_COUNT,
    EXPECTED_SMALL_COMPARISON_COUNT,
    PINNED_HOST_SO_SHA256,
    PINNED_MODEL_OPTIONS_SHA256,
    SCENE_EXPECTED_SCHEMAS,
    SCHEMA_VERSION,
    TRACK31_PHASE_B_SUMMARY_SPECS,
    TRACK31_SUMMARY_SPECS,
    ApprovedPackagePins,
    CompositeSyntheticTestRecord,
    SmallPreflightGateManifest,
    T350ContinuationAuditRecord,
    VramGuardResult,
    WheelObserverFaultRecord,
)

__all__ = [
    "EXPECTED_TRACK31_SUMMARIES",
    "check_approved_pins_and_vram",
    "validate_small_preflight_gate_manifest",
    "verify_composite_record",
    "verify_record_integrity",
    "verify_t350_audit_record",
    "verify_track31_summary",
    "verify_wheel_fault_record",
]

EXPECTED_TRACK31_SUMMARIES: tuple[str, ...] = tuple(TRACK31_SUMMARY_SPECS.keys())
_UNOBS_STATUS: str = "intentionally_unmeasured_unobserved_control_state_parity_only_does_not_verify_unmeasured_error_word"


def verify_wheel_fault_record(
    wrec: WheelObserverFaultRecord,
    pins: ApprovedPackagePins,
    expected_host: str | None = None,
) -> list[str]:
    exp_host = expected_host if expected_host is not None else wrec.host.split(".")[0]
    prefix = f"wheel_fault:{exp_host}"
    errs: list[str] = []
    if wrec.schema_version != SCHEMA_VERSION:
        errs.append(f"{prefix}:unexpected_schema_version:{wrec.schema_version}")
    errs.extend(
        check_approved_pins_and_vram(
            wrec.harness_source_sha256,
            wrec.contract_sha256,
            wrec.package_manifest_sha256,
            wrec.scene_closure_sha256,
            wrec.cuda_toolkit_version,
            wrec.vram_guard.telemetry_ok and wrec.vram_guard.guard_passed,
            pins,
            prefix,
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            wrec.host, wrec.gpu_name, wrec.active_gpu_uuid, wrec.driver_version, wrec.vram_guard, exp_host, prefix
        )
    )
    derived = (
        wrec.clean_emitted_sum == 64.0
        and wrec.clean_identified_overflow_bufs == 1
        and wrec.clean_excluded_counter_bufs >= 1
        and wrec.clean_graph_warp_error == 0
        and wrec.fault_while_graph_warp_error != 0
        and wrec.vram_guard.telemetry_ok
        and wrec.vram_guard.guard_passed
    )
    if not derived or not wrec.passed:
        errs.append(f"{prefix}:component_verdict_failed")
    return errs


def verify_composite_record(
    crec: CompositeSyntheticTestRecord,
    json_path: pathlib.Path,
    host: str,
    pins: ApprovedPackagePins,
) -> list[str]:
    prefix = f"composite:{host}"
    errs: list[str] = []
    if crec.schema_version != SCHEMA_VERSION:
        errs.append(f"{prefix}:unexpected_schema_version:{crec.schema_version}")
    errs.extend(
        check_approved_pins_and_vram(
            crec.harness_source_sha256,
            crec.contract_sha256,
            crec.package_manifest_sha256,
            crec.scene_closure_sha256,
            crec.cuda_toolkit_version,
            crec.vram_guard.telemetry_ok and crec.vram_guard.guard_passed,
            pins,
            prefix,
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            crec.host, crec.gpu_name, crec.active_gpu_uuid, crec.driver_version, crec.vram_guard, host, prefix
        )
    )
    if crec.so_sha256 != PINNED_HOST_SO_SHA256.get(host):
        errs.append(f"{prefix}:unapproved_so_sha")
    if (
        crec.components != COMPOSITE_COMPONENTS
        or crec.capacity != COMPOSITE_CAPACITY
        or crec.emitted_count != COMPOSITE_EMITTED
        or tuple(crec.variants_tested) != ("W", "U", "P", "PR")
    ):
        errs.append(f"{prefix}:unexpected_synthetic_spec")
    npz_p = json_path.parent / crec.artifact_npz_rel
    if not npz_p.exists() or sha256_file(npz_p) != crec.artifact_npz_sha256:
        errs.append(f"{prefix}:missing_or_corrupt_npz")
        return errs

    z = np.load(str(npz_p))
    req_keys = (
        "dests",
        "vals",
        "out_W_eager",
        "out_W_graph",
        "out_U_eager",
        "out_U_graph",
        "out_P_eager",
        "out_P_graph",
        "out_PR_eager",
        "out_PR_graph",
    )
    missing_arr = False
    for k in req_keys:
        if k not in z:
            errs.append(f"{prefix}:missing_npz_array:{k}")
            missing_arr = True
    if missing_arr:
        return errs

    exp_dests, exp_vals = build_composite_inputs(COMPOSITE_CAPACITY, COMPOSITE_EMITTED, COMPOSITE_N_DEST)
    dests = z["dests"]
    vals = z["vals"]
    if dests.dtype != np.int32 or dests.shape != (COMPOSITE_CAPACITY,) or not np.array_equal(dests, exp_dests):
        errs.append(f"{prefix}:invalid_or_noncanonical_dests:{dests.dtype}{dests.shape}")
    if vals.dtype != np.float32 or vals.shape != (COMPOSITE_CAPACITY, COMPOSITE_COMPONENTS) or vals.tobytes() != exp_vals.tobytes():
        errs.append(f"{prefix}:invalid_or_noncanonical_vals:{vals.dtype}{vals.shape}")

    for v in ("W", "U", "P", "PR"):
        for mode in ("eager", "graph"):
            arr = z[f"out_{v}_{mode}"]
            if arr.dtype != np.float32 or arr.shape != (COMPOSITE_N_DEST, COMPOSITE_COMPONENTS):
                errs.append(f"{prefix}:bad_output_schema:out_{v}_{mode}:{arr.dtype}{arr.shape}")
            elif not bool(np.all(np.isfinite(arr))):
                errs.append(f"{prefix}:nonfinite_output:out_{v}_{mode}")
    if errs:
        return errs

    ref_e = np.ascontiguousarray(z["out_W_eager"])
    ref_g = np.ascontiguousarray(z["out_W_graph"])
    all_nz = all(bool(np.any(ref_g[:, c] != 0.0)) for c in range(COMPOSITE_COMPONENTS))
    cancel_ok = all(abs(float(ref_g[0, c]) - (1.0 / (c + 1))) < 1e-4 for c in range(COMPOSITE_COMPONENTS))
    sz_ok = bool(np.all(ref_g[1] == 0.0)) and int(np.sum(ref_g[1].view(np.uint32) != ref_e[1].view(np.uint32))) == 0
    re_e: dict[str, int] = {}
    re_g: dict[str, int] = {}
    re_evg: dict[str, int] = {}
    for v in ("W", "U", "P", "PR"):
        oe = np.ascontiguousarray(z[f"out_{v}_eager"])
        og = np.ascontiguousarray(z[f"out_{v}_graph"])
        re_e[v] = int(np.sum(oe.view(np.uint32) != ref_e.view(np.uint32)))
        re_g[v] = int(np.sum(og.view(np.uint32) != ref_g.view(np.uint32)))
        re_evg[v] = int(np.sum(oe.view(np.uint32) != og.view(np.uint32)))
    if crec.bit_diffs_vs_W_eager != re_e or crec.bit_diffs_vs_W_graph != re_g or crec.bit_diffs_eager_vs_graph_by_variant != re_evg:
        errs.append(f"{prefix}:diff_dict_mismatch")
    zero_diffs = all(d == 0 for d in (*re_e.values(), *re_g.values(), *re_evg.values()))
    if not (
        all_nz
        and cancel_ok
        and sz_ok
        and zero_diffs
        and crec.all_six_components_nonzero
        and crec.cancellation_checked
        and crec.signed_zero_checked
        and crec.passed
    ):
        errs.append(f"{prefix}:raw_recompute_or_flag_failed")
    return errs


def verify_t350_audit_record(
    trec: T350ContinuationAuditRecord,
    json_path: pathlib.Path,
    pins: ApprovedPackagePins,
) -> list[str]:
    prefix = "t350_audit"
    errs: list[str] = []
    if trec.schema_version != SCHEMA_VERSION:
        errs.append(f"{prefix}:unexpected_schema_version:{trec.schema_version}")
    eff_pins = pins
    if (
        json_path.exists()
        and sha256_file(json_path) == APPROVED_V6_2_T350_AUDIT_SHA256
        and trec.ckpt_sha256 == APPROVED_V6_2_T350_CKPT_SHA256
        and trec.package_manifest_sha256 == APPROVED_V6_2_PREFLIGHT_PINS.package_manifest_sha256
    ):
        eff_pins = APPROVED_V6_2_PREFLIGHT_PINS
    errs.extend(
        check_approved_pins_and_vram(
            trec.harness_source_sha256,
            trec.contract_sha256,
            trec.package_manifest_sha256,
            trec.scene_closure_sha256,
            trec.cuda_toolkit_version,
            trec.vram_guard.telemetry_ok and trec.vram_guard.guard_passed,
            eff_pins,
            prefix,
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            trec.host, trec.gpu_name, trec.active_gpu_uuid, trec.driver_version, trec.vram_guard, "diphtheria", prefix
        )
    )
    if trec.xml_sha256 != SCENE_EXPECTED_SCHEMAS["sharpa_wave"].xml_sha256:
        errs.append(f"{prefix}:unapproved_xml_sha")
    if trec.model_options_sha256 != PINNED_MODEL_OPTIONS_SHA256["sharpa_wave"]:
        errs.append(f"{prefix}:unapproved_model_options_sha:{trec.model_options_sha256}")

    ckpt_p = json_path.parent / trec.ckpt_path_rel
    cont_p = json_path.parent / "sharpa_wave_W_n1_continuous_t350_400.npz"
    rest_p = json_path.parent / "sharpa_wave_W_n1_restored_t350_400.npz"
    for lbl, fp, exp in (
        ("ckpt", ckpt_p, trec.ckpt_sha256),
        ("continuous_trace", cont_p, trec.continuous_trace_sha256),
        ("restored_trace", rest_p, trec.restored_graph_trace_sha256),
    ):
        if not fp.exists() or not is_valid_sha256_hex(exp) or sha256_file(fp) != exp:
            errs.append(f"{prefix}:missing_or_sha_mismatch:{lbl}")
    if errs:
        return errs

    ckpt_z = np.load(str(ckpt_p))
    cz = np.load(str(cont_p))
    rz = np.load(str(rest_p))
    errs.extend(validate_continuation_npz(ckpt_z, "sharpa_wave", nworld=1, prefix=f"{prefix}_ckpt", require_logical_ids=False))
    errs.extend(validate_seven_field_trace_npz(cz, "sharpa_wave", t_len=51, nworld=1, prefix=f"{prefix}_cont", require_logical_ids=False))
    errs.extend(validate_seven_field_trace_npz(rz, "sharpa_wave", t_len=51, nworld=1, prefix=f"{prefix}_rest", require_logical_ids=False))
    errs.extend(validate_int32_zero_mask(cz, "producer_mj_overflow_per_step", 400, f"{prefix}_cont"))
    errs.extend(validate_int32_zero_mask(cz, "producer_warp_error_per_step", 400, f"{prefix}_cont"))
    errs.extend(validate_int32_zero_mask(rz, "restored_mj_overflow_per_step", 50, f"{prefix}_rest"))
    errs.extend(validate_int32_zero_mask(rz, "restored_warp_error_per_step", 50, f"{prefix}_rest"))
    if errs:
        return errs

    ckpt_state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {k: ckpt_z[k] for k in CONTINUATION_ARRAY_FIELDS}
    raw_ckpt_state_sha = sha256_state_dict(ckpt_state)
    if trec.pre_capture_sha256 != raw_ckpt_state_sha or trec.post_restore_sha256 != raw_ckpt_state_sha:
        errs.append(f"{prefix}:restore_fingerprint_mismatch_vs_raw_ckpt")

    re_first: dict[str, int] = {}
    re_full: dict[str, int] = {}
    for f in TRACKED_SEVEN_FIELDS:
        ca = np.ascontiguousarray(cz[f])
        ra = np.ascontiguousarray(rz[f])
        ck = np.ascontiguousarray(ckpt_z[f])
        if ck.tobytes() != ca[0].tobytes() or ck.tobytes() != ra[0].tobytes():
            errs.append(f"{prefix}:ckpt_vs_t350_snapshot_mismatch:{f}")
        re_first[f] = int(np.sum(ca[1].view(np.uint32) != ra[1].view(np.uint32)))
        re_full[f] = int(np.sum(ca.view(np.uint32) != ra.view(np.uint32)))
    tot_diffs = sum(re_full.values())
    if trec.first_step_t351_bit_diffs != re_first or trec.full_t350_400_bit_diffs != re_full or trec.total_bit_diffs != tot_diffs:
        errs.append(f"{prefix}:bit_diff_summary_mismatch")

    derived = (
        tot_diffs == 0
        and trec.producer_all_finite
        and trec.restored_all_finite
        and trec.producer_mj_overflow_union == 0
        and trec.producer_warp_error_union == 0
        and trec.restored_mj_overflow_union == 0
        and trec.restored_warp_error_union == 0
        and trec.passed
    )
    if not derived:
        errs.append(f"{prefix}:derived_component_verdict_failed")
    return errs


def verify_track31_summary(td: dict[str, object], json_path: pathlib.Path, pins: ApprovedPackagePins) -> list[str]:
    stem = json_path.name
    prefix = f"track31:{stem}"
    spec = TRACK31_SUMMARY_SPECS.get(stem) or TRACK31_PHASE_B_SUMMARY_SPECS.get(stem)
    if spec is None:
        return [f"{prefix}:unknown_track31_slot"]

    errs: list[str] = []
    if td.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"{prefix}:unexpected_schema_version:{td.get('schema_version')}")
    try:
        vg = VramGuardResult.model_validate(td.get("vram_guard"))
    except ValidationError:
        return [f"{prefix}:invalid_vram_guard_schema"]

    errs.extend(
        check_approved_pins_and_vram(
            str(td.get("harness_source_sha256", "")),
            str(td.get("contract_sha256", "")),
            str(td.get("package_manifest_sha256", "")),
            str(td.get("scene_closure_sha256", "")),
            str(td.get("cuda_toolkit_version", "")),
            vg.telemetry_ok and vg.guard_passed,
            pins,
            prefix,
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            str(td.get("host", "")),
            str(td.get("gpu_name", "")),
            str(td.get("active_gpu_uuid", "")),
            str(td.get("driver_version", "")),
            vg,
            spec.host,
            prefix,
        )
    )
    sc = SCENE_EXPECTED_SCHEMAS[spec.scene]
    if td.get("scene") != spec.scene or td.get("amp") != spec.amp or td.get("nworld") != spec.nworld or td.get("steps") != spec.steps:
        errs.append(f"{prefix}:slot_identity_mismatch")
    if td.get("xml_sha256") != sc.xml_sha256:
        errs.append(f"{prefix}:unapproved_xml_sha")
    if td.get("model_options_sha256") != PINNED_MODEL_OPTIONS_SHA256[spec.scene]:
        errs.append(f"{prefix}:unapproved_model_options_sha")
    if td.get("so_sha256") != PINNED_HOST_SO_SHA256[spec.host]:
        errs.append(f"{prefix}:unapproved_so_sha")
    if td.get("unobs_warp_error_status") != _UNOBS_STATUS:
        errs.append(f"{prefix}:bad_unobs_warp_error_status")

    req_files = (
        ("inputs_npz_rel", "inputs_npz_sha256"),
        ("ctrl_npy_rel", "ctrl_npy_sha256"),
        ("unobs_trace_npz_rel", "unobs_trace_npz_sha256"),
        ("obs_trace_npz_rel", "obs_trace_npz_sha256"),
        ("eager_trace_npz_rel", "eager_trace_npz_sha256"),
        ("graph_e_history_npz_rel", "graph_e_history_npz_sha256"),
        ("eager_invocation_histograms_npz_rel", "eager_invocation_histograms_npz_sha256"),
    )
    resolved: dict[str, pathlib.Path] = {}
    for rel_k, sha_k in req_files:
        rel_v = td.get(rel_k)
        sha_v = td.get(sha_k)
        if not isinstance(rel_v, str) or not isinstance(sha_v, str) or not rel_v or not is_valid_sha256_hex(sha_v):
            errs.append(f"{prefix}:missing_or_bad_ref:{rel_k}")
            continue
        fp = json_path.parent / rel_v
        if not fp.exists() or sha256_file(fp) != sha_v:
            errs.append(f"{prefix}:missing_or_sha_mismatch:{rel_k}")
            continue
        resolved[rel_k] = fp
    if errs:
        return errs

    exp_ids = tuple(range(spec.nworld))
    iz = np.load(str(resolved["inputs_npz_rel"]))
    cz = np.load(str(resolved["ctrl_npy_rel"]))
    uz = np.load(str(resolved["unobs_trace_npz_rel"]))
    oz = np.load(str(resolved["obs_trace_npz_rel"]))
    ez = np.load(str(resolved["eager_trace_npz_rel"]))

    errs.extend(validate_continuation_npz(iz, spec.scene, spec.nworld, f"{prefix}_inputs", require_logical_ids=True, expected_logical_ids=exp_ids))
    errs.extend(validate_ctrl_npy(cz, spec.scene, spec.steps, spec.nworld, f"{prefix}_ctrl"))
    if "warp_error_per_step" in uz:
        errs.append(f"{prefix}:unexpected_unmeasured_unobs_wp")
    for lbl, zobj, need_wp in (("unobs", uz, False), ("obs", oz, True), ("eager", ez, True)):
        errs.extend(validate_seven_field_trace_npz(zobj, spec.scene, spec.steps + 1, spec.nworld, f"{prefix}_{lbl}", require_logical_ids=True, expected_logical_ids=exp_ids))
        errs.extend(validate_int32_zero_mask(zobj, "mj_overflow_per_step", spec.steps, f"{prefix}_{lbl}"))
        if need_wp:
            errs.extend(validate_int32_zero_mask(zobj, "warp_error_per_step", spec.steps, f"{prefix}_{lbl}"))
    if errs:
        return errs

    re_uo: dict[str, int] = {}
    re_ue: dict[str, int] = {}
    for f in TRACKED_SEVEN_FIELDS:
        ua, oa, ea = np.ascontiguousarray(uz[f]), np.ascontiguousarray(oz[f]), np.ascontiguousarray(ez[f])
        if ua[0].tobytes() != np.ascontiguousarray(iz[f]).tobytes():
            errs.append(f"{prefix}:trace0_vs_inputs_mismatch:{f}")
        re_uo[f] = int(np.sum(ua.view(np.uint32) != oa.view(np.uint32)))
        re_ue[f] = int(np.sum(ua.view(np.uint32) != ea.view(np.uint32)))
    if td.get("diff_unobs_vs_obs_graph") != re_uo or td.get("diff_unobs_vs_eager") != re_ue:
        errs.append(f"{prefix}:diff_summary_mismatch")
    if any(v != 0 for v in (*re_uo.values(), *re_ue.values())) or td.get("three_mode_parity_ok") is not True:
        errs.append(f"{prefix}:three_mode_parity_failed")

    gz = np.load(str(resolved["graph_e_history_npz_rel"]))
    sites_meta = td.get("sites_meta")
    if not isinstance(sites_meta, list) or not sites_meta or "total_events" not in gz or gz["total_events"].shape != (1,) or not np.issubdtype(gz["total_events"].dtype, np.integer):
        errs.append(f"{prefix}:missing_or_bad_ring_meta")
    else:
        caps = [int(sm["capacity"]) for sm in sites_meta if isinstance(sm, dict) and isinstance(sm.get("capacity"), int)]
        obs_cnt = int(gz["total_events"][0])
        obs_cur = td.get("obs_step_cursor")
        r_ok, r_errs = validate_ring_records(
            obs_count=obs_cnt,
            max_entries=max(65536, spec.steps * 128),
            obs_step_cursor=obs_cur if isinstance(obs_cur, int) else -1,
            steps=spec.steps,
            sites_capacities=caps,
            h_site=gz["site_id"],
            h_step=gz["step_idx"],
            h_e=gz["e_counter"],
            h_cap=gz["capacity"],
            h_ov=gz["overflow"],
            h_sel_b=gz["selected_b"],
            expect_unbucketed_u=True,
        )
        if not r_ok:
            errs.extend(f"{prefix}:ring:{e}" for e in r_errs)
        if td.get("graph_observer_total_events") != obs_cnt or td.get("graph_observer_truncated") is not False or td.get("ring_valid") is not True:
            errs.append(f"{prefix}:ring_summary_mismatch")

    tmap = td.get("target_key_to_id")
    if not isinstance(tmap, dict) or not tmap or set(tmap.values()) != set(range(len(tmap))):
        errs.append(f"{prefix}:invalid_target_key_to_id")
        return errs
    hz = np.load(str(resolved["eager_invocation_histograms_npz_rel"]))
    h_errs, re_agg = validate_eager_histograms_npz(hz, spec.steps, len(tmap), f"{prefix}_hist")
    errs.extend(h_errs)

    claimed_agg = td.get("all_invocation_target_histograms")
    if not isinstance(claimed_agg, dict) or set(claimed_agg.keys()) != set(tmap.keys()):
        errs.append(f"{prefix}:target_histograms_key_mismatch")
    elif not h_errs:
        for tkey, tid_raw in tmap.items():
            tid = int(tid_raw)
            row = claimed_agg.get(tkey)
            exp_st = re_agg.get(tid)
            if not isinstance(row, dict) or exp_st is None:
                errs.append(f"{prefix}:missing_target_agg:{tkey}")
                continue
            for stat_k, stat_v in exp_st.items():
                if row.get(stat_k) != stat_v:
                    errs.append(f"{prefix}:target_agg_mismatch:{tkey}:{stat_k}")

    sel_ev = td.get("selected_exact_sum_events")
    if not isinstance(sel_ev, list) or len(sel_ev) == 0:
        errs.append(f"{prefix}:missing_selected_exact_sum_events")
    else:
        for idx_ev, ev in enumerate(sel_ev):
            if not isinstance(ev, dict):
                errs.append(f"{prefix}:bad_selected_event:{idx_ev}")
                continue
            rn, rs = ev.get("raw_npz_rel"), ev.get("raw_npz_sha256")
            en, es = ev.get("exact_dests_json_rel"), ev.get("exact_dests_json_sha256")
            ev_cap, ev_e, ev_c = ev.get("capacity"), ev.get("e_counter"), ev.get("components")
            if not (
                isinstance(rn, str) and isinstance(rs, str) and is_valid_sha256_hex(rs)
                and isinstance(en, str) and isinstance(es, str) and is_valid_sha256_hex(es)
                and isinstance(ev_cap, int) and isinstance(ev_e, int) and isinstance(ev_c, int)
                and 0 < ev_e <= ev_cap and ev_c >= 1
            ):
                errs.append(f"{prefix}:bad_selected_event_meta:{idx_ev}")
                continue
            rp, ep = json_path.parent / rn, json_path.parent / en
            if not rp.exists() or sha256_file(rp) != rs or not ep.exists() or sha256_file(ep) != es:
                errs.append(f"{prefix}:selected_event_file_or_sha_mismatch:{idx_ev}")
                continue
            rz_ev = np.load(str(rp))
            exp_val_shape = (ev_e,) if ev_c == 1 else (ev_e, ev_c)
            if (
                "keys_i64" not in rz_ev
                or "values_raw" not in rz_ev
                or "e_counter" not in rz_ev
                or "capacity" not in rz_ev
                or "components" not in rz_ev
                or rz_ev["keys_i64"].dtype != np.int64
                or rz_ev["keys_i64"].shape != (ev_e,)
                or rz_ev["values_raw"].dtype != np.float32
                or rz_ev["values_raw"].shape != exp_val_shape
                or not bool(np.all(np.isfinite(rz_ev["values_raw"])))
                or rz_ev["e_counter"].dtype != np.int32
                or rz_ev["e_counter"].shape != (1,)
                or int(rz_ev["e_counter"][0]) != ev_e
                or rz_ev["capacity"].dtype != np.int32
                or rz_ev["capacity"].shape != (1,)
                or int(rz_ev["capacity"][0]) != ev_cap
                or rz_ev["components"].dtype != np.int32
                or rz_ev["components"].shape != (1,)
                or int(rz_ev["components"][0]) != ev_c
            ):
                errs.append(f"{prefix}:selected_event_raw_schema_mismatch:{idx_ev}")
            ej = json.loads(ep.read_text(encoding="utf-8"))
            if not isinstance(ej, dict) or set(ej.keys()) != {str(c) for c in range(ev_c)}:
                errs.append(f"{prefix}:selected_event_exact_json_mismatch:{idx_ev}")

    if (
        td.get("all_fields_finite") is not True
        or td.get("mj_overflow_union") != 0
        or td.get("warp_error_union_measured_obs_and_eager") != 0
        or td.get("eager_bounds_valid") is not True
        or td.get("observer_health_ok") is not True
    ):
        errs.append(f"{prefix}:derived_observer_health_failed")
    return errs


def validate_small_preflight_gate_manifest(
    gate: SmallPreflightGateManifest,
    pins: ApprovedPackagePins,
    expected_phase: Literal["small", "full-preflight"] = "small",
) -> list[str]:
    """Single source of truth validating SmallPreflightGateManifest key universe, SHAs, and consistency."""
    errs: list[str] = []
    if gate.schema_version != SCHEMA_VERSION:
        errs.append(f"unexpected_gate_schema_version:{gate.schema_version}!={SCHEMA_VERSION}")
    if gate.expect_phase != expected_phase:
        errs.append(f"wrong_expect_phase:{gate.expect_phase}!={expected_phase}")
    if gate.harness_source_sha256 != pins.harness_source_sha256:
        errs.append("gate_unapproved_harness_sha")
    if gate.contract_sha256 != pins.contract_sha256:
        errs.append("gate_unapproved_contract_sha")
    if gate.package_manifest_sha256 != pins.package_manifest_sha256:
        errs.append("gate_unapproved_package_manifest_sha")
    if gate.scene_closure_sha256 != pins.scene_closure_sha256:
        errs.append("gate_unapproved_scene_closure_sha")

    exp_key_set = expected_gate_cell_key_set(expected_phase)
    exp_cells = len(exp_key_set)
    exp_cmps = EXPECTED_SMALL_COMPARISON_COUNT if expected_phase == "small" else EXPECTED_FULL_PREFLIGHT_COMPARISON_COUNT
    if gate.expected_cell_count != exp_cells:
        errs.append(f"unexpected_expected_cell_count:{gate.expected_cell_count}!={exp_cells}")
    if gate.unique_rollout_count != exp_cells or set(gate.rollout_record_shas.keys()) != exp_key_set:
        errs.append(f"rollout_key_universe_mismatch:{gate.unique_rollout_count}/{len(gate.rollout_record_shas)}!={exp_cells}")
    if not all(is_valid_sha256_hex(v) for v in gate.rollout_record_shas.values()):
        errs.append("invalid_rollout_record_sha_format")
    if gate.duplicate_key_count != 0:
        errs.append(f"duplicate_keys:{gate.duplicate_key_count}")
    if gate.missing_expected_cell_count != 0:
        errs.append(f"missing_cells:{gate.missing_expected_cell_count}")
    if gate.record_integrity_error_count != 0:
        errs.append(f"integrity_errors:{gate.record_integrity_error_count}")
    if gate.provenance_error_count != 0:
        errs.append(f"provenance_errors:{gate.provenance_error_count}")
    if gate.prerequisite_error_count != 0:
        errs.append(f"prerequisite_errors:{gate.prerequisite_error_count}")
    if gate.missing_comparison_count != 0 or gate.comparison_count != exp_cmps:
        errs.append(f"comparison_coverage:{gate.comparison_count}/{gate.missing_comparison_count}!={exp_cmps}/0")
    if set(gate.wheel_observer_fault_shas.keys()) != {"diphtheria", "demure", "lavender"} or not all(
        is_valid_sha256_hex(v) for v in gate.wheel_observer_fault_shas.values()
    ):
        errs.append("incomplete_or_invalid_wheel_observer_fault_shas")
    if set(gate.composite_6comp_shas.keys()) != {"diphtheria", "demure"} or not all(
        is_valid_sha256_hex(v) for v in gate.composite_6comp_shas.values()
    ):
        errs.append("incomplete_or_invalid_composite_6comp_shas")
    if set(gate.track31_summary_shas.keys()) != set(EXPECTED_TRACK31_SUMMARIES) or not all(
        is_valid_sha256_hex(v) for v in gate.track31_summary_shas.values()
    ):
        errs.append("incomplete_or_invalid_track31_summary_shas")
    if not is_valid_sha256_hex(gate.t350_audit_sha256) or not is_valid_sha256_hex(gate.t350_ckpt_sha256):
        errs.append("missing_or_invalid_t350_shas")
    if not gate.all_determinism_comparisons_valid_match:
        errs.append("determinism_comparisons_not_all_valid")
    if not gate.overall_passed:
        errs.append("overall_passed_false")
    return errs
