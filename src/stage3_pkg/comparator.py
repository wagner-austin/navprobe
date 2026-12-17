"""Strict fail-closed raw-byte comparator (pinned scene dims, native f32 inputs, finiteness/error masks, contacts)."""

from __future__ import annotations

import pathlib
from typing import Literal

import numpy as np

from stage3_pkg.provenance import sha256_file
from stage3_pkg.scenes import CONTINUATION_ARRAY_FIELDS, TRACKED_SEVEN_FIELDS
from stage3_pkg.schema import (
    SCENE_EXPECTED_SCHEMAS,
    BitwiseComparisonRecord,
    FirstMismatch,
    SceneId,
)


def _validate_logical_ids(arr: np.ndarray[tuple[int, ...], np.dtype[np.generic]], label: str) -> list[int]:
    if arr.ndim != 1 or arr.size == 0 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label}: invalid logical_env_ids shape/dtype {arr.shape}/{arr.dtype}")
    ids = [int(x) for x in arr.tolist()]
    if any(x < 0 for x in ids):
        raise ValueError(f"{label}: negative logical_env_ids {ids[:10]}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label}: duplicate logical_env_ids {ids[:10]}")
    return ids


def _expected_field_width(scene: SceneId, fname: str) -> tuple[int, ...]:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    if fname == "qpos":
        return (sc.nq,)
    if fname in ("qvel", "qacc", "qfrc_smooth", "qfrc_constraint", "qacc_warmstart", "qfrc_applied"):
        return (sc.nv,)
    if fname == "sensordata":
        return (sc.nsensordata,)
    if fname == "ctrl":
        return (sc.nu,)
    if fname == "xfrc_applied":
        return (sc.nbody, 6)
    if fname == "time":
        return ()
    raise ValueError(f"Unknown field {fname!r}")


def compare_traces_bitwise(
    label: str,
    trace_a_path: pathlib.Path,
    trace_b_path: pathlib.Path,
    inputs_a_path: pathlib.Path,
    inputs_b_path: pathlib.Path,
    ctrl_a_path: pathlib.Path,
    ctrl_b_path: pathlib.Path,
    env_ids: tuple[int, ...] | None = None,
    fields: tuple[str, ...] = TRACKED_SEVEN_FIELDS,
    comparison_kind: Literal["determinism_check", "control_mode_diff_diagnostic"] = "determinism_check",
    expected_scene: SceneId | None = None,
    expected_steps: int | None = None,
) -> BitwiseComparisonRecord:
    """Strict fail-closed raw-byte comparator enforcing scene dims, native f32 inputs, finiteness, and zero error masks."""
    ta = np.load(str(trace_a_path))
    tb = np.load(str(trace_b_path))
    ia = np.load(str(inputs_a_path))
    ib = np.load(str(inputs_b_path))
    ca = np.load(str(ctrl_a_path))
    cb = np.load(str(ctrl_b_path))

    reasons: list[str] = []
    ids_a = _validate_logical_ids(ta["logical_env_ids"], trace_a_path.name)
    ids_b = _validate_logical_ids(tb["logical_env_ids"], trace_b_path.name)
    if "logical_env_ids" not in ia or "logical_env_ids" not in ib:
        reasons.append("missing_logical_env_ids_in_inputs")
    else:
        in_ids_a = _validate_logical_ids(ia["logical_env_ids"], inputs_a_path.name)
        in_ids_b = _validate_logical_ids(ib["logical_env_ids"], inputs_b_path.name)
        if in_ids_a != ids_a:
            reasons.append("trace_a_vs_inputs_a_logical_env_ids_mismatch")
        if in_ids_b != ids_b:
            reasons.append("trace_b_vs_inputs_b_logical_env_ids_mismatch")

    map_a = {eid: idx for idx, eid in enumerate(ids_a)}
    map_b = {eid: idx for idx, eid in enumerate(ids_b)}
    common = tuple(sorted(set(ids_a) & set(ids_b))) if env_ids is None else env_ids
    if not common or any(eid not in map_a or eid not in map_b for eid in common):
        raise ValueError(f"Requested env_ids {common} missing from {trace_a_path.name} or {trace_b_path.name}")

    # 1. Strict native float32 check on ALL 11 continuation input fields + scene-pinned shapes
    init_equal = True
    for k in CONTINUATION_ARRAY_FIELDS:
        if k not in ia or k not in ib:
            init_equal = False
            reasons.append(f"missing_input_field:{k}")
            continue
        aa = ia[k]
        bb = ib[k]
        if aa.dtype != np.float32 or bb.dtype != np.float32:
            init_equal = False
            reasons.append(f"input_non_float32:{k}:{aa.dtype}_vs_{bb.dtype}")
            continue
        if aa.ndim != bb.ndim or aa.shape[0] != len(ids_a) or bb.shape[0] != len(ids_b) or aa.shape[1:] != bb.shape[1:]:
            init_equal = False
            reasons.append(f"input_schema_mismatch:{k}")
            continue
        if expected_scene is not None and aa.shape[1:] != _expected_field_width(expected_scene, k):
            init_equal = False
            reasons.append(f"input_scene_dim_mismatch:{k}:{aa.shape[1:]}!={_expected_field_width(expected_scene, k)}")
            continue
        for eid in common:
            if np.ascontiguousarray(aa[map_a[eid]]).tobytes() != np.ascontiguousarray(bb[map_b[eid]]).tobytes():
                init_equal = False
                reasons.append(f"input_bytes_mismatch:{k}:env{eid}")
                break

    if "qpos" not in ta or "qpos" not in tb:
        raise ValueError("Missing qpos in trace")
    t_steps = int(ta["qpos"].shape[0])
    if int(tb["qpos"].shape[0]) != t_steps or t_steps < 2:
        reasons.append(f"invalid_step_length:{t_steps}_vs_{int(tb['qpos'].shape[0])}")
    if expected_steps is not None and t_steps != expected_steps + 1:
        reasons.append(f"unexpected_step_length:{t_steps}!={expected_steps + 1}")

    exp_nu = SCENE_EXPECTED_SCHEMAS[expected_scene].nu if expected_scene is not None else None
    ctrl_equal = (
        ca.dtype == np.float32
        and cb.dtype == np.float32
        and ca.ndim == 3
        and cb.ndim == 3
        and ca.shape[0] == t_steps - 1
        and cb.shape[0] == t_steps - 1
        and ca.shape[1] == len(ids_a)
        and cb.shape[1] == len(ids_b)
        and ca.shape[2] == cb.shape[2]
        and ca.shape[2] > 0
        and (exp_nu is None or ca.shape[2] == exp_nu)
    )
    if not ctrl_equal:
        reasons.append(f"ctrl_schema_mismatch:{ca.dtype}{ca.shape}_vs_{cb.dtype}{cb.shape}")
    else:
        for eid in common:
            if np.ascontiguousarray(ca[:, map_a[eid], :]).tobytes() != np.ascontiguousarray(cb[:, map_b[eid], :]).tobytes():
                ctrl_equal = False
                reasons.append(f"ctrl_bytes_mismatch:env{eid}")
                break

    # 2. Strict native float32 trace fields, scene-pinned widths, raw finiteness, earliest-step mismatch
    field_diffs: dict[str, int] = {}
    total_comps = 0
    total_diffs = 0
    earliest_mm: FirstMismatch | None = None
    earliest_key: tuple[int, int, int, int] | None = None
    traces_finite = True

    for f_ord, fname in enumerate(fields):
        if fname not in ta or fname not in tb:
            reasons.append(f"missing_trace_field:{fname}")
            field_diffs[fname] = -1
            continue
        fa = ta[fname]
        fb = tb[fname]
        exp_w = _expected_field_width(expected_scene, fname) if expected_scene is not None else None
        if (
            fa.dtype != np.float32
            or fb.dtype != np.float32
            or fa.ndim != 3
            or fb.ndim != 3
            or fa.shape[0] != t_steps
            or fb.shape[0] != t_steps
            or fa.shape[1] != len(ids_a)
            or fb.shape[1] != len(ids_b)
            or fa.shape[2] != fb.shape[2]
            or fa.shape[2] <= 0
            or (exp_w is not None and fa.shape[2:] != exp_w)
        ):
            reasons.append(f"trace_field_schema_mismatch:{fname}:{fa.dtype}{fa.shape}_vs_{fb.dtype}{fb.shape}")
            field_diffs[fname] = -1
            continue
        if not bool(np.all(np.isfinite(fa))):
            traces_finite = False
            reasons.append(f"nonfinite_trace_a:{fname}")
        if not bool(np.all(np.isfinite(fb))):
            traces_finite = False
            reasons.append(f"nonfinite_trace_b:{fname}")
        diffs_f = 0
        for eid in common:
            sl_a = np.ascontiguousarray(fa[:, map_a[eid], :])
            sl_b = np.ascontiguousarray(fb[:, map_b[eid], :])
            ua = sl_a.view(np.uint32)
            ub = sl_b.view(np.uint32)
            total_comps += int(ua.size)
            neq = ua != ub
            cnt = int(np.sum(neq))
            diffs_f += cnt
            if cnt > 0:
                nz = np.argwhere(neq)
                st = int(nz[0, 0])
                col_i = int(nz[0, 1])
                cand_key = (st, f_ord, eid, col_i)
                if earliest_key is None or cand_key < earliest_key:
                    earliest_key = cand_key
                    av_u = int(ua[st, col_i])
                    bv_u = int(ub[st, col_i])
                    earliest_mm = FirstMismatch(
                        step=st,
                        env_id=eid,
                        field=fname,
                        flat_idx=col_i,
                        a_hex=f"0x{av_u:08x}",
                        b_hex=f"0x{bv_u:08x}",
                        a_val=float(sl_a[st, col_i]),
                        b_val=float(sl_b[st, col_i]),
                    )
        field_diffs[fname] = diffs_f
        total_diffs += diffs_f

    # 3. Raw per-step error mask validation (required non-empty shape (t_steps-1,), zero for valid scientific match!)
    masks_clean = True
    for side_lbl, tz in (("a", ta), ("b", tb)):
        for mkey in ("mj_overflow_per_step", "warp_error_per_step"):
            if mkey not in tz:
                masks_clean = False
                reasons.append(f"missing_mask_{side_lbl}:{mkey}")
                continue
            marr = tz[mkey]
            if marr.ndim != 1 or marr.shape[0] != t_steps - 1 or not np.issubdtype(marr.dtype, np.integer):
                masks_clean = False
                reasons.append(f"mask_shape_mismatch_{side_lbl}:{mkey}:{marr.shape}")
                continue
            if int(np.bitwise_or.reduce(marr)) != 0:
                masks_clean = False
                reasons.append(f"nonzero_mask_{side_lbl}:{mkey}:{int(np.bitwise_or.reduce(marr))}")

    # 4. Separate per-env contact count & contact geom-pair multiset check (exact non-empty shape (t_steps-1, nworld)!)
    c_cnt_diffs = 0
    c_pair_diffs = 0
    if "total_contacts_tw" not in ta or "total_contacts_tw" not in tb or "contact_pair_hashes_tw" not in ta or "contact_pair_hashes_tw" not in tb:
        reasons.append("missing_contact_comparison_arrays")
        contacts_match = False
    else:
        ca_tw = ta["total_contacts_tw"]
        cb_tw = tb["total_contacts_tw"]
        ha_tw = ta["contact_pair_hashes_tw"]
        hb_tw = tb["contact_pair_hashes_tw"]
        if (
            ca_tw.shape != (t_steps - 1, len(ids_a))
            or cb_tw.shape != (t_steps - 1, len(ids_b))
            or ha_tw.shape != (t_steps - 1, len(ids_a))
            or hb_tw.shape != (t_steps - 1, len(ids_b))
        ):
            reasons.append(f"contact_history_shape_mismatch:{ca_tw.shape}_vs_{cb_tw.shape}")
            contacts_match = False
        else:
            for eid in common:
                c_cnt_diffs += int(np.sum(ca_tw[:, map_a[eid]] != cb_tw[:, map_b[eid]]))
                c_pair_diffs += int(np.sum(ha_tw[:, map_a[eid]] != hb_tw[:, map_b[eid]]))
            contacts_match = (c_cnt_diffs == 0) and (c_pair_diffs == 0)

    raw_health_ok = traces_finite and masks_clean
    schema_valid = (len(reasons) == 0) and (total_comps > 0)
    byte_match = all(v == 0 for v in field_diffs.values()) and (total_comps > 0)
    valid_match = schema_valid and raw_health_ok and init_equal and ctrl_equal and byte_match and contacts_match

    return BitwiseComparisonRecord(
        label=label,
        comparison_kind=comparison_kind,
        trace_a_rel=trace_a_path.name,
        trace_b_rel=trace_b_path.name,
        trace_a_sha256=sha256_file(trace_a_path),
        trace_b_sha256=sha256_file(trace_b_path),
        compared_env_ids=common,
        compared_steps=t_steps,
        schema_and_inputs_valid=schema_valid,
        raw_traces_finite_and_error_free=raw_health_ok,
        input_initial_state_bytes_equal=init_equal,
        input_ctrl_bytes_equal=ctrl_equal,
        field_bit_diffs=field_diffs,
        total_scalar_comparisons=total_comps,
        total_bit_diffs=total_diffs,
        byte_match=byte_match,
        first_mismatch=earliest_mm,
        per_env_contact_count_diffs=c_cnt_diffs,
        per_env_contact_pair_multiset_diffs=c_pair_diffs,
        contacts_match=contacts_match,
        rejection_reasons=tuple(reasons),
        valid_match=valid_match,
    )
