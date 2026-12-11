"""Shared strict native-dtype, scene-aware artifact schema and key-universe validation leaf module (v6)."""

from __future__ import annotations

import string
from collections.abc import Mapping
from typing import Literal

import numpy as np

from stage2_pkg.protocols import NDArrayF32, NDArrayI32
from stage3_pkg.scenes import CONTINUATION_ARRAY_FIELDS, TRACKED_SEVEN_FIELDS
from stage3_pkg.schema import (
    SCENE_EXPECTED_SCHEMAS,
    SceneId,
    VramGuardResult,
)

CellKey = tuple[str, str, str, str, str, int, bool, int]
_HEX_CHARS: frozenset[str] = frozenset(string.hexdigits.lower())


def is_valid_sha256_hex(val: str) -> bool:
    return len(val) == 64 and all(ch in _HEX_CHARS for ch in val)


def cell_key_str(key: CellKey) -> str:
    host, scene, win, det, var, nworld, is_perm, rep = key
    return f"{host}/{scene}/{win}/{det}/{var}/n{nworld}/{'perm' if is_perm else 'id'}/r{rep}"


def expected_small_preflight_keys() -> list[CellKey]:
    keys: list[CellKey] = []
    for host in ("diphtheria", "demure"):
        for scene, win in (("sharpa_wave", "s0_600"), ("unitree_g1_with_hands", "amp0.3_s0_100")):
            for n in (1, 9):
                for v in ("W", "U", "PR"):
                    keys.append((host, scene, win, "ALL", v, n, False, 0))
                keys.append((host, scene, win, "NONE", "W", n, False, 0))
            for v in ("W", "PR"):
                keys.append((host, scene, win, "ALL", v, 9, True, 0))
    for scene, win in (("sharpa_wave", "s0_600"), ("unitree_g1_with_hands", "amp0.3_s0_100")):
        keys.append(("lavender", scene, win, "ALL", "W", 1, False, 0))
        keys.append(("lavender", scene, win, "NONE", "W", 1, False, 0))
    return keys


def expected_n64_preflight_keys() -> list[CellKey]:
    keys: list[CellKey] = []
    for host in ("diphtheria", "demure"):
        for scene, win in (("sharpa_wave", "t350_400"), ("unitree_g1_with_hands", "amp0.3_s0_50")):
            for v in ("W", "U", "PR"):
                keys.append((host, scene, win, "ALL", v, 64, False, 0))
    return keys


def expected_gate_cell_key_set(phase: Literal["small", "full-preflight"]) -> set[str]:
    keys = expected_small_preflight_keys()
    if phase == "full-preflight":
        keys.extend(expected_n64_preflight_keys())
    return {cell_key_str(k) for k in keys}


def build_composite_inputs(capacity: int, emitted: int, n_dest: int) -> tuple[NDArrayI32, NDArrayF32]:
    """Single canonical source of truth for the 6-component spatial_vectorf synthetic test inputs."""
    dests = np.zeros((capacity,), dtype=np.int32)
    vals = np.zeros((capacity, 6), dtype=np.float32)

    for c in range(6):
        dests[0] = 0
        vals[0, c] = np.float32(1.0e7)
        dests[1] = 0
        vals[1, c] = np.float32(1.0 / (c + 1))
        dests[2] = 0
        vals[2, c] = np.float32(-1.0e7)

    dests[3] = 1
    vals[3, :] = np.array([-0.0, -0.0, -0.0, -0.0, -0.0, -0.0], dtype=np.float32)
    dests[4] = 1
    vals[4, :] = np.array([-0.0, -0.0, -0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    for i in range(5, emitted):
        dests[i] = np.int32(2 + (i % (n_dest - 2)))
        for c in range(6):
            sign = -1.0 if ((i + c) % 2 == 1) else 1.0
            vals[i, c] = np.float32(sign * (0.125 * (c + 1) + 0.003 * i))

    return dests, vals


def expected_continuation_shapes(scene: SceneId, nworld: int) -> dict[str, tuple[int, ...]]:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    return {
        "qpos": (nworld, sc.nq),
        "qvel": (nworld, sc.nv),
        "qacc": (nworld, sc.nv),
        "qfrc_smooth": (nworld, sc.nv),
        "qfrc_constraint": (nworld, sc.nv),
        "qacc_warmstart": (nworld, sc.nv),
        "ctrl": (nworld, sc.nu),
        "time": (nworld,),
        "qfrc_applied": (nworld, sc.nv),
        "xfrc_applied": (nworld, sc.nbody, 6),
        "sensordata": (nworld, sc.nsensordata),
    }


def expected_seven_field_shapes(scene: SceneId, t_len: int, nworld: int) -> dict[str, tuple[int, ...]]:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    return {
        "qpos": (t_len, nworld, sc.nq),
        "qvel": (t_len, nworld, sc.nv),
        "qacc": (t_len, nworld, sc.nv),
        "qfrc_smooth": (t_len, nworld, sc.nv),
        "qfrc_constraint": (t_len, nworld, sc.nv),
        "qacc_warmstart": (t_len, nworld, sc.nv),
        "sensordata": (t_len, nworld, sc.nsensordata),
    }


def _validate_logical_ids_array(
    z: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    nworld: int,
    prefix: str,
    expected_logical_ids: tuple[int, ...] | None = None,
) -> list[str]:
    errs: list[str] = []
    if "logical_env_ids" not in z:
        return [f"{prefix}:missing_logical_env_ids"]
    arr = z["logical_env_ids"]
    if arr.dtype != np.int32 or arr.shape != (nworld,):
        return [f"{prefix}:bad_logical_env_ids_schema:{arr.dtype}{arr.shape}"]
    ids_tuple = tuple(int(x) for x in arr.tolist())
    if len(set(ids_tuple)) != nworld or any(x < 0 for x in ids_tuple):
        errs.append(f"{prefix}:invalid_logical_env_ids_values")
    if expected_logical_ids is not None and ids_tuple != expected_logical_ids:
        errs.append(f"{prefix}:logical_env_ids_mismatch")
    return errs


def validate_continuation_npz(
    z: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    scene: SceneId,
    nworld: int,
    prefix: str,
    *,
    require_logical_ids: bool,
    expected_logical_ids: tuple[int, ...] | None = None,
) -> list[str]:
    """Validate all 11 continuation fields with exact native float32 dtype, exact scene shapes, and finiteness."""
    errs: list[str] = []
    if nworld <= 0:
        return [f"{prefix}:invalid_nworld:{nworld}"]
    exp_shapes = expected_continuation_shapes(scene, nworld)
    for k in CONTINUATION_ARRAY_FIELDS:
        if k not in z:
            errs.append(f"{prefix}:missing_continuation_field:{k}")
            continue
        arr = z[k]
        if arr.dtype != np.float32 or arr.shape != exp_shapes[k]:
            errs.append(f"{prefix}:bad_continuation_schema:{k}:{arr.dtype}{arr.shape}!={exp_shapes[k]}")
        elif not bool(np.all(np.isfinite(arr))):
            errs.append(f"{prefix}:nonfinite_continuation_field:{k}")
    if require_logical_ids:
        errs.extend(_validate_logical_ids_array(z, nworld, prefix, expected_logical_ids=expected_logical_ids))
    return errs


def validate_ctrl_npy(
    arr: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    scene: SceneId,
    steps: int,
    nworld: int,
    prefix: str,
) -> list[str]:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    exp_shape = (steps, nworld, sc.nu)
    if steps <= 0 or nworld <= 0 or arr.dtype != np.float32 or arr.shape != exp_shape:
        return [f"{prefix}:bad_ctrl_schema:{arr.dtype}{arr.shape}!={exp_shape}"]
    if not bool(np.all(np.isfinite(arr))):
        return [f"{prefix}:nonfinite_ctrl"]
    return []


def validate_seven_field_trace_npz(
    z: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    scene: SceneId,
    t_len: int,
    nworld: int,
    prefix: str,
    *,
    require_logical_ids: bool,
    expected_logical_ids: tuple[int, ...] | None = None,
) -> list[str]:
    """Validate all 7 tracked fields with exact native float32 dtype, exact scene shapes, and finiteness."""
    errs: list[str] = []
    if t_len <= 0 or nworld <= 0:
        return [f"{prefix}:invalid_trace_dims:{t_len},{nworld}"]
    exp_shapes = expected_seven_field_shapes(scene, t_len, nworld)
    for fname in TRACKED_SEVEN_FIELDS:
        if fname not in z:
            errs.append(f"{prefix}:missing_trace_field:{fname}")
            continue
        arr = z[fname]
        if arr.dtype != np.float32 or arr.shape != exp_shapes[fname]:
            errs.append(f"{prefix}:bad_trace_schema:{fname}:{arr.dtype}{arr.shape}!={exp_shapes[fname]}")
        elif not bool(np.all(np.isfinite(arr))):
            errs.append(f"{prefix}:nonfinite_trace_field:{fname}")
    if require_logical_ids:
        errs.extend(_validate_logical_ids_array(z, nworld, prefix, expected_logical_ids=expected_logical_ids))
    return errs


def validate_int32_zero_mask(
    z: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    key: str,
    expected_len: int,
    prefix: str,
) -> list[str]:
    if key not in z:
        return [f"{prefix}:missing_mask:{key}"]
    arr = z[key]
    if arr.dtype != np.int32 or arr.shape != (expected_len,):
        return [f"{prefix}:bad_mask_schema:{key}:{arr.dtype}{arr.shape}!=({expected_len},)"]
    if expected_len <= 0 or int(np.bitwise_or.reduce(arr)) != 0:
        return [f"{prefix}:nonzero_mask:{key}"]
    return []


def validate_host_gpu_metadata(
    host: str,
    gpu_name: str,
    active_gpu_uuid: str,
    driver_version: str,
    vram_guard: VramGuardResult,
    expected_host: str,
    prefix: str,
) -> list[str]:
    errs: list[str] = []
    host_short = host.split(".")[0]
    if host_short != expected_host:
        errs.append(f"{prefix}:unexpected_host:{host_short}!={expected_host}")
    if not gpu_name.strip():
        errs.append(f"{prefix}:empty_gpu_name")
    if not active_gpu_uuid.startswith("GPU-"):
        errs.append(f"{prefix}:invalid_gpu_uuid:{active_gpu_uuid}")
    if not driver_version.strip():
        errs.append(f"{prefix}:empty_driver_version")
    if vram_guard.host_guard_key != expected_host:
        errs.append(f"{prefix}:vram_host_key_mismatch:{vram_guard.host_guard_key}!={expected_host}")
    if not (vram_guard.telemetry_ok and vram_guard.guard_passed):
        errs.append(f"{prefix}:vram_guard_failed")
    if vram_guard.pre.gpu_uuid != active_gpu_uuid or vram_guard.post.gpu_uuid != active_gpu_uuid:
        errs.append(f"{prefix}:vram_gpu_uuid_mismatch")
    if vram_guard.pre.driver_version != driver_version or vram_guard.post.driver_version != driver_version:
        errs.append(f"{prefix}:vram_driver_version_mismatch")
    return errs


def validate_eager_histograms_npz(
    hz: Mapping[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    steps: int,
    n_targets: int,
    prefix: str,
) -> tuple[list[str], dict[int, dict[str, int]]]:
    """Validate every eager invocation histogram column, CSR conservation sum(size*count)==E_valid, and recompute target stats."""
    errs: list[str] = []
    i32_cols = (
        "step_idx",
        "invocation_idx",
        "target_id",
        "components",
        "e_counter",
        "e_valid",
        "e_invalid_active",
        "capacity",
        "dest_span",
    )
    for col in (*i32_cols, "freq_offsets", "freq_group_sizes", "freq_group_counts"):
        if col not in hz:
            errs.append(f"{prefix}:missing_hist_col:{col}")
    if errs:
        return errs, {}

    step_idx = hz["step_idx"]
    inv_idx = hz["invocation_idx"]
    target_id = hz["target_id"]
    components = hz["components"]
    e_counter = hz["e_counter"]
    e_valid = hz["e_valid"]
    e_invalid = hz["e_invalid_active"]
    capacity = hz["capacity"]
    dest_span = hz["dest_span"]
    fo = hz["freq_offsets"]
    fgs = hz["freq_group_sizes"]
    fgc = hz["freq_group_counts"]

    if step_idx.ndim != 1 or step_idx.shape[0] <= 0:
        return [f"{prefix}:empty_or_bad_hist_len:{step_idx.shape}"], {}
    n_inv = int(step_idx.shape[0])

    for col in i32_cols:
        arr = hz[col]
        if arr.dtype != np.int32 or arr.shape != (n_inv,):
            errs.append(f"{prefix}:bad_hist_col_schema:{col}:{arr.dtype}{arr.shape}!=int32({n_inv},)")
    if fo.dtype != np.int64 or fo.shape != (n_inv + 1,):
        errs.append(f"{prefix}:bad_freq_offsets_schema:{fo.dtype}{fo.shape}!=int64({n_inv + 1},)")
    if fgs.dtype != np.int32 or fgs.ndim != 1:
        errs.append(f"{prefix}:bad_freq_group_sizes_schema:{fgs.dtype}{fgs.shape}")
    if fgc.dtype != np.int32 or fgc.ndim != 1:
        errs.append(f"{prefix}:bad_freq_group_counts_schema:{fgc.dtype}{fgc.shape}")
    if errs:
        return errs, {}

    step_i = np.asarray(step_idx, dtype=np.int32)
    inv_i = np.asarray(inv_idx, dtype=np.int32)
    tid_i = np.asarray(target_id, dtype=np.int32)
    comp_i = np.asarray(components, dtype=np.int32)
    ec_i = np.asarray(e_counter, dtype=np.int32)
    ev_i = np.asarray(e_valid, dtype=np.int32)
    einv_i = np.asarray(e_invalid, dtype=np.int32)
    cap_i = np.asarray(capacity, dtype=np.int32)
    dspan_i = np.asarray(dest_span, dtype=np.int32)
    fo_i = np.asarray(fo, dtype=np.int64)
    fgs_i = np.asarray(fgs, dtype=np.int32)
    fgc_i = np.asarray(fgc, dtype=np.int32)

    if int(fo_i[0]) != 0 or not bool(np.all(np.diff(fo_i) >= 0)):
        errs.append(f"{prefix}:invalid_csr_freq_offsets")
    if int(fo_i[-1]) != int(fgs_i.shape[0]) or int(fo_i[-1]) != int(fgc_i.shape[0]):
        errs.append(f"{prefix}:invalid_csr_freq_lengths")
    if not np.array_equal(inv_i, np.arange(1, n_inv + 1, dtype=np.int32)):
        errs.append(f"{prefix}:non_sequential_invocation_idx")
    if not bool(np.all((step_i >= 1) & (step_i <= steps))) or (n_inv > 1 and not bool(np.all(np.diff(step_i) >= 0))):
        errs.append(f"{prefix}:invalid_or_decreasing_step_idx")
    if n_targets <= 0 or not bool(np.all((tid_i >= 0) & (tid_i < n_targets))):
        errs.append(f"{prefix}:invalid_target_id_bounds")
    if not bool(np.all(comp_i >= 1)) or not bool(np.all(cap_i >= 1)) or not bool(np.all(dspan_i >= 1)):
        errs.append(f"{prefix}:nonpositive_components_capacity_or_dest_span")
    if not bool(np.all((ec_i >= 0) & (ec_i <= cap_i))):
        errs.append(f"{prefix}:e_counter_out_of_bounds")
    if bool(np.any(einv_i != 0)):
        errs.append(f"{prefix}:nonzero_e_invalid_active")
    if not np.array_equal(ev_i, ec_i):
        errs.append(f"{prefix}:e_valid_ne_e_counter")
    if fgs_i.shape[0] > 0 and (not bool(np.all(fgs_i > 0)) or not bool(np.all(fgc_i > 0))):
        errs.append(f"{prefix}:nonpositive_freq_group_size_or_count")
    if errs:
        return errs, {}

    agg: dict[int, dict[str, int]] = {}
    for i in range(n_inv):
        s0 = int(fo_i[i])
        s1 = int(fo_i[i + 1])
        ev = int(ev_i[i])
        ec = int(ec_i[i])
        tid = int(tid_i[i])
        st = agg.setdefault(
            tid,
            {
                "invocations": 0,
                "nonempty_invocations": 0,
                "sum_e_counter": 0,
                "max_e_counter": 0,
                "max_group": 0,
                "total_groups_gt_32": 0,
                "total_groups_gt_128": 0,
                "total_groups_gt_1024": 0,
            },
        )
        st["invocations"] += 1
        if ec > 0:
            st["nonempty_invocations"] += 1
        st["sum_e_counter"] += ec
        st["max_e_counter"] = max(st["max_e_counter"], ec)
        if ev == 0:
            if s0 != s1:
                errs.append(f"{prefix}:nonempty_csr_for_zero_e:inv{i + 1}")
                break
            continue
        if s1 <= s0:
            errs.append(f"{prefix}:empty_csr_for_positive_e:inv{i + 1}")
            break
        gs = fgs[s0:s1].astype(np.int64)
        gc = fgc[s0:s1].astype(np.int64)
        if gs.shape[0] > 1 and not bool(np.all(np.diff(gs) > 0)):
            errs.append(f"{prefix}:unsorted_or_dup_group_sizes:inv{i + 1}")
            break
        if int(np.sum(gs * gc)) != ev:
            errs.append(f"{prefix}:csr_conservation_mismatch:inv{i + 1}")
            break
        st["max_group"] = max(st["max_group"], int(gs[-1]))
        st["total_groups_gt_32"] += int(np.sum(gc[gs > 32]))
        st["total_groups_gt_128"] += int(np.sum(gc[gs > 128]))
        st["total_groups_gt_1024"] += int(np.sum(gc[gs > 1024]))
    return errs, agg
