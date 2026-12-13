"""Primary uint32 raw-word trace comparator, IEEE-754 float32 ULP metrics, and contact CSR multiset comparator."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage4.schema import (
    SCENE_DIMS,
    TRACKED_SEVEN_FIELDS,
    ContactCsrVerdict,
    FirstDivergenceRecord,
    SceneId,
    TraceBitwiseVerdict,
)

Float32Array = NDArray[np.float32]
FloatInputArray = NDArray[np.float32] | NDArray[np.float64]
Int32Array = NDArray[np.int32]
UInt32Array = NDArray[np.uint32]

_POS_ZERO_U32: np.uint32 = np.uint32(0x00000000)
_NEG_ZERO_U32: np.uint32 = np.uint32(0x80000000)


def _float32_to_ordered_int64(u32: UInt32Array) -> NDArray[np.int64]:
    """Map finite IEEE-754 float32 raw uint32 bits to monotonic int64 where +0.0 and -0.0 both map to 0."""
    # For negative floats (sign bit set), magnitude increases as bits increase; flip lower 31 bits and negate.
    sign_mask = (u32 & np.uint32(0x80000000)) != 0
    mag = (u32 & np.uint32(0x7FFFFFFF)).astype(np.int64)
    return np.where(sign_mask, -mag, mag)


def _require_f32_contiguous(arr: FloatInputArray, label: str) -> Float32Array:
    """Strictly verify native little-endian float32 dtype without silent casting."""
    if arr.dtype != np.dtype("<f4"):
        raise ValueError(f"{label}: expected strict <f4 dtype without casting, got {arr.dtype}")
    return np.ascontiguousarray(arr)


def compute_float32_ulp_distance(a: FloatInputArray, b: FloatInputArray) -> tuple[int | None, int, int, int]:
    """Return (max_ulp_on_finite_pairs, signed_zero_diff_count, nonfinite_a, nonfinite_b).

    Signed zero (+0.0 vs -0.0) has ULP numerical distance 0, while still counting as 1 raw-bit difference.
    """
    a_c = _require_f32_contiguous(a, "ulp_a")
    b_c = _require_f32_contiguous(b, "ulp_b")
    ua: UInt32Array = a_c.view(np.uint32)
    ub: UInt32Array = b_c.view(np.uint32)

    fin_a = np.isfinite(a_c)
    fin_b = np.isfinite(b_c)
    nonfin_a = int(np.count_nonzero(~fin_a))
    nonfin_b = int(np.count_nonzero(~fin_b))

    sz_mask = ((ua == _POS_ZERO_U32) & (ub == _NEG_ZERO_U32)) | ((ua == _NEG_ZERO_U32) & (ub == _POS_ZERO_U32))
    signed_zero_diffs = int(np.count_nonzero(sz_mask))

    both_fin = fin_a & fin_b
    if not bool(np.any(both_fin)):
        return None, signed_zero_diffs, nonfin_a, nonfin_b

    oa = _float32_to_ordered_int64(ua[both_fin])
    ob = _float32_to_ordered_int64(ub[both_fin])
    max_ulp = int(np.max(np.abs(oa - ob)))
    return max_ulp, signed_zero_diffs, nonfin_a, nonfin_b


def compare_traces_raw_u32(
    *,
    fields_a: Mapping[str, FloatInputArray],
    fields_b: Mapping[str, FloatInputArray],
    logical_env_ids_a: tuple[int, ...],
    logical_env_ids_b: tuple[int, ...],
    shared_logical_env_ids: tuple[int, ...] | None = None,
) -> TraceBitwiseVerdict:
    """Compare all 7 tracked fields over frames 0..T using primary uint32 raw word equality + supplementary metrics."""
    for fname in TRACKED_SEVEN_FIELDS:
        if fname not in fields_a or fname not in fields_b:
            raise ValueError(f"Missing tracked field {fname!r} in trace comparison")

    slot_a = {eid: idx for idx, eid in enumerate(logical_env_ids_a)}
    slot_b = {eid: idx for idx, eid in enumerate(logical_env_ids_b)}
    if len(slot_a) != len(logical_env_ids_a) or len(slot_b) != len(logical_env_ids_b):
        raise ValueError("Duplicate logical_env_ids in trace comparison")
    if shared_logical_env_ids is None:
        if set(logical_env_ids_a) != set(logical_env_ids_b):
            raise ValueError(
                f"Mismatched logical_env_ids without explicit shared_logical_env_ids: "
                f"{logical_env_ids_a} vs {logical_env_ids_b}"
            )
        shared = tuple(sorted(logical_env_ids_a))
    else:
        shared = shared_logical_env_ids
    if not shared:
        raise ValueError("Empty shared_logical_env_ids in trace comparison")
    for eid in shared:
        if eid not in slot_a or eid not in slot_b:
            raise ValueError(f"Shared logical_env_id {eid} missing from trace A or B")

    idx_a = np.asarray([slot_a[eid] for eid in shared], dtype=np.int64)
    idx_b = np.asarray([slot_b[eid] for eid in shared], dtype=np.int64)

    n_frames = int(fields_a[TRACKED_SEVEN_FIELDS[0]].shape[0])
    total_words = 0
    unequal_words = 0
    total_sz_diffs = 0
    total_nonfin_a = 0
    total_nonfin_b = 0
    max_abs_f64: float | None = None
    max_ulp: int | None = None
    first_div: FirstDivergenceRecord | None = None

    # Pre-slice all 7 fields aligned to shared logical_env_ids WITHOUT any dtype casting!
    aligned_a: dict[str, Float32Array] = {}
    aligned_b: dict[str, Float32Array] = {}
    for fname in TRACKED_SEVEN_FIELDS:
        arr_a = _require_f32_contiguous(fields_a[fname], f"trace_a.{fname}")
        arr_b = _require_f32_contiguous(fields_b[fname], f"trace_b.{fname}")
        if arr_a.ndim != 3 or arr_b.ndim != 3:
            raise ValueError(f"Field {fname}: expected 3D (T+1, W, D), got {arr_a.shape} and {arr_b.shape}")
        if arr_a.shape[0] != n_frames or arr_b.shape[0] != n_frames:
            raise ValueError(f"Field {fname}: frame count mismatch {arr_a.shape[0]} vs {arr_b.shape[0]} (expected {n_frames})")
        if arr_a.shape[1] != len(logical_env_ids_a) or arr_b.shape[1] != len(logical_env_ids_b):
            raise ValueError(f"Field {fname}: nworld mismatch vs logical_env_ids")
        if arr_a.shape[2] != arr_b.shape[2]:
            raise ValueError(f"Field {fname}: component dim mismatch {arr_a.shape[2]} vs {arr_b.shape[2]}")
        sub_a = np.ascontiguousarray(arr_a[:, idx_a, :])
        sub_b = np.ascontiguousarray(arr_b[:, idx_b, :])
        aligned_a[fname] = sub_a
        aligned_b[fname] = sub_b

        ua = sub_a.view(np.uint32)
        ub = sub_b.view(np.uint32)
        diff_mask = ua != ub
        total_words += int(ua.size)
        unequal_words += int(np.count_nonzero(diff_mask))

        ulp_f, sz_f, nfa, nfb = compute_float32_ulp_distance(sub_a, sub_b)
        total_sz_diffs += sz_f
        total_nonfin_a += nfa
        total_nonfin_b += nfb
        if ulp_f is not None:
            max_ulp = ulp_f if max_ulp is None else max(max_ulp, ulp_f)

        both_fin = np.isfinite(sub_a) & np.isfinite(sub_b)
        if bool(np.any(both_fin)):
            diff_f64 = np.abs(sub_a[both_fin].astype(np.float64) - sub_b[both_fin].astype(np.float64))
            mval = float(np.max(diff_f64))
            max_abs_f64 = mval if max_abs_f64 is None else max(max_abs_f64, mval)

    # Locate exact earliest divergence in canonical (frame, TRACKED_SEVEN_FIELDS, logical_world_pos, component) order
    if unequal_words > 0:
        for frame in range(n_frames):
            for fname in TRACKED_SEVEN_FIELDS:
                fa = aligned_a[fname][frame]
                fb = aligned_b[fname][frame]
                ua_f = fa.view(np.uint32)
                ub_f = fb.view(np.uint32)
                neq = np.argwhere(ua_f != ub_f)
                if neq.shape[0] > 0:
                    w_pos = int(neq[0, 0])
                    comp = int(neq[0, 1])
                    first_div = FirstDivergenceRecord(
                        frame=frame,
                        field=fname,
                        logical_world_id=shared[w_pos],
                        component_index=comp,
                        u32_hex_a=f"0x{int(ua_f[w_pos, comp]):08x}",
                        u32_hex_b=f"0x{int(ub_f[w_pos, comp]):08x}",
                        f32_a=float(fa[w_pos, comp]),
                        f32_b=float(fb[w_pos, comp]),
                    )
                    break
            if first_div is not None:
                break

    return TraceBitwiseVerdict(
        exact_match=(unequal_words == 0),
        compared_float32_words=total_words,
        unequal_float32_words=unequal_words,
        signed_zero_diff_count=total_sz_diffs,
        nonfinite_count_a=total_nonfin_a,
        nonfinite_count_b=total_nonfin_b,
        max_abs_diff_f64=max_abs_f64,
        max_ulp_distance=max_ulp,
        first_divergence=first_div,
    )


def validate_contact_csr(
    *,
    label: str,
    scene: SceneId,
    offsets: Int32Array,
    worldid_flat: Int32Array,
    geom_flat: Int32Array,
    steps: int,
    nworld: int,
) -> int:
    """Validate CSR contact arrays against exact scene ngeom and nworld bounds."""
    ngeom = SCENE_DIMS[scene]["ngeom"]
    if offsets.dtype != np.dtype("<i4") or offsets.shape != (steps + 1,):
        raise ValueError(f"{label}.contact_offsets expected ({steps + 1},) <i4, got {offsets.shape} {offsets.dtype}")
    if int(offsets[0]) != 0:
        raise ValueError(f"{label}.contact_offsets[0] must be 0, got {int(offsets[0])}")
    if bool(np.any(np.diff(offsets) < 0)):
        raise ValueError(f"{label}.contact_offsets must be non-decreasing")
    total = int(offsets[-1])
    if worldid_flat.dtype != np.dtype("<i4") or worldid_flat.shape != (total,):
        raise ValueError(f"{label}.contact_worldid_flat mismatch: {worldid_flat.shape} {worldid_flat.dtype}")
    if geom_flat.dtype != np.dtype("<i4") or geom_flat.shape != (total, 2):
        raise ValueError(f"{label}.contact_geom_flat mismatch: {geom_flat.shape} {geom_flat.dtype}")
    if total > 0:
        if bool(np.any(worldid_flat < 0)) or bool(np.any(worldid_flat >= nworld)):
            raise ValueError(f"{label}.contact_worldid_flat out of [0, {nworld})")
        if bool(np.any(geom_flat < 0)) or bool(np.any(geom_flat >= ngeom)):
            raise ValueError(f"{label}.contact_geom_flat out of [0, {ngeom}) for {scene}")
    return total


def _step_world_multisets(
    worldid_flat: Int32Array,
    geom_flat: Int32Array,
    start: int,
    end: int,
    nworld: int,
) -> list[list[tuple[int, int]]]:
    per_world: list[list[tuple[int, int]]] = [[] for _ in range(nworld)]
    for i in range(start, end):
        w = int(worldid_flat[i])
        g0, g1 = int(geom_flat[i, 0]), int(geom_flat[i, 1])
        per_world[w].append((g0, g1) if g0 <= g1 else (g1, g0))
    for rows in per_world:
        rows.sort()
    return per_world


def compare_contact_multisets_csr(
    *,
    scene: SceneId,
    offsets_a: Int32Array,
    worldid_flat_a: Int32Array,
    geom_flat_a: Int32Array,
    offsets_b: Int32Array,
    worldid_flat_b: Int32Array,
    geom_flat_b: Int32Array,
    steps: int,
    logical_env_ids_a: tuple[int, ...],
    logical_env_ids_b: tuple[int, ...],
    shared_logical_env_ids: tuple[int, ...] | None = None,
) -> ContactCsrVerdict:
    """Compare per-(step, logical_env_id) unordered contact-pair multisets."""
    nwa = len(logical_env_ids_a)
    nwb = len(logical_env_ids_b)
    total_a = validate_contact_csr(
        label="trace_a", scene=scene, offsets=offsets_a, worldid_flat=worldid_flat_a, geom_flat=geom_flat_a, steps=steps, nworld=nwa
    )
    total_b = validate_contact_csr(
        label="trace_b", scene=scene, offsets=offsets_b, worldid_flat=worldid_flat_b, geom_flat=geom_flat_b, steps=steps, nworld=nwb
    )
    slot_a = {eid: idx for idx, eid in enumerate(logical_env_ids_a)}
    slot_b = {eid: idx for idx, eid in enumerate(logical_env_ids_b)}
    if len(slot_a) != len(logical_env_ids_a) or len(slot_b) != len(logical_env_ids_b):
        raise ValueError("Duplicate logical_env_ids in contact CSR comparison")
    if shared_logical_env_ids is None:
        if set(logical_env_ids_a) != set(logical_env_ids_b):
            raise ValueError(
                f"Mismatched logical_env_ids in contact CSR without explicit shared_logical_env_ids: "
                f"{logical_env_ids_a} vs {logical_env_ids_b}"
            )
        shared = tuple(sorted(logical_env_ids_a))
    else:
        shared = shared_logical_env_ids
    if not shared:
        raise ValueError("Empty shared_logical_env_ids in contact CSR comparison")
    for eid in shared:
        if eid not in slot_a or eid not in slot_b:
            raise ValueError(f"Shared logical_env_id {eid} missing in contact CSR comparison")

    cum_a = [0 for _ in shared]
    cum_b = [0 for _ in shared]
    diff_ws = 0
    first_step: int | None = None
    first_world: int | None = None
    for s in range(steps):
        ma = _step_world_multisets(worldid_flat_a, geom_flat_a, int(offsets_a[s]), int(offsets_a[s + 1]), nwa)
        mb = _step_world_multisets(worldid_flat_b, geom_flat_b, int(offsets_b[s]), int(offsets_b[s + 1]), nwb)
        for pos, eid in enumerate(shared):
            ca = ma[slot_a[eid]]
            cb = mb[slot_b[eid]]
            cum_a[pos] += len(ca)
            cum_b[pos] += len(cb)
            if ca != cb:
                diff_ws += 1
                if first_step is None:
                    first_step = s
                    first_world = eid

    return ContactCsrVerdict(
        matched=(diff_ws == 0),
        scene=scene,
        ngeom_bound=SCENE_DIMS[scene]["ngeom"],
        compared_world_steps=steps * len(shared),
        differing_world_steps=diff_ws,
        total_contacts_a=total_a,
        total_contacts_b=total_b,
        min_world_cum_contacts_a=min(cum_a),
        min_world_cum_contacts_b=min(cum_b),
        first_diff_step=first_step,
        first_diff_world=first_world,
    )
