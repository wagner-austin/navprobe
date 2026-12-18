"""Evaluate one Stage 4 comparison edge from two loaded traces into its typed verdict."""

from __future__ import annotations

import numpy as np

from navprobe_stage4.codegen_schema import CodegenAuxiliaryArrayDiff
from navprobe_stage4.compare import (
    Float32Array,
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
)
from navprobe_stage4.rollout_io import Float64Array, StrictLoadedTrace
from navprobe_stage4.schema import (
    SceneId,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)

_AuxArray = Float32Array | Float64Array | Int32Array


def _first_raw_diff(
    *,
    edge_id: str,
    cell_a: str,
    cell_b: str,
    name: str,
    arr_a: _AuxArray,
    arr_b: _AuxArray,
) -> CodegenAuxiliaryArrayDiff | None:
    """Compare two scientific arrays by strict dtype, shape, and raw bit pattern; return first concrete diff or None."""
    if arr_a.dtype != arr_b.dtype or arr_a.shape != arr_b.shape:
        return CodegenAuxiliaryArrayDiff(
            edge_id=edge_id,
            cell_a=cell_a,
            cell_b=cell_b,
            array_name=name,
            dtype_a=str(arr_a.dtype),
            dtype_b=str(arr_b.dtype),
            shape_a=tuple(int(x) for x in arr_a.shape),
            shape_b=tuple(int(x) for x in arr_b.shape),
        )
    a_c = np.ascontiguousarray(arr_a)
    b_c = np.ascontiguousarray(arr_b)
    if a_c.dtype == np.dtype("<f8"):
        ua = a_c.view(np.uint64)
        ub = b_c.view(np.uint64)
        width = 16
    else:
        ua = a_c.view(np.uint32)
        ub = b_c.view(np.uint32)
        width = 8
    neq = np.argwhere(ua != ub)
    if neq.shape[0] == 0:
        return None
    idx = tuple(int(x) for x in neq[0].tolist())
    raw_a = int(ua[idx])
    raw_b = int(ub[idx])
    val_a: float | int = int(a_c[idx]) if a_c.dtype == np.dtype("<i4") else float(a_c[idx])
    val_b: float | int = int(b_c[idx]) if b_c.dtype == np.dtype("<i4") else float(b_c[idx])
    return CodegenAuxiliaryArrayDiff(
        edge_id=edge_id,
        cell_a=cell_a,
        cell_b=cell_b,
        array_name=name,
        dtype_a=str(a_c.dtype),
        dtype_b=str(b_c.dtype),
        shape_a=tuple(int(x) for x in a_c.shape),
        shape_b=tuple(int(x) for x in b_c.shape),
        first_index=idx,
        raw_hex_a=f"0x{raw_a:0{width}x}",
        raw_hex_b=f"0x{raw_b:0{width}x}",
        value_a=val_a,
        value_b=val_b,
    )


def compare_auxiliary_scientific_arrays(
    *,
    edge_id: str,
    cell_a_id: str,
    cell_b_id: str,
    scene: SceneId,
    loaded_a: StrictLoadedTrace,
    loaded_b: StrictLoadedTrace,
) -> CodegenAuxiliaryArrayDiff | None:
    """Compare retained counts, raw CSR order, controls, masks, and CPU geometry byte-for-byte."""
    pairs: list[tuple[str, _AuxArray | None, _AuxArray | None]] = [
        ("applied_ctrl_seq", loaded_a.applied_ctrl_seq, loaded_b.applied_ctrl_seq),
        ("mj_overflow_per_step", loaded_a.mj_overflow_per_step, loaded_b.mj_overflow_per_step),
        ("warp_error_per_step", loaded_a.warp_error_per_step, loaded_b.warp_error_per_step),
        ("nefc_per_step", loaded_a.nefc_per_step, loaded_b.nefc_per_step),
        ("nacon_per_step", loaded_a.nacon_per_step, loaded_b.nacon_per_step),
        ("contact_offsets", loaded_a.contact_offsets, loaded_b.contact_offsets),
        ("contact_worldid_flat", loaded_a.contact_worldid_flat, loaded_b.contact_worldid_flat),
        ("contact_geom_flat", loaded_a.contact_geom_flat, loaded_b.contact_geom_flat),
        ("body_com_z_kin", loaded_a.body_com_z_kin, loaded_b.body_com_z_kin),
        ("min_moving_coll_geom_z_tw", loaded_a.min_moving_coll_geom_z_tw, loaded_b.min_moving_coll_geom_z_tw),
    ]
    if scene == "sharpa_wave":
        pairs.append(("mug_bottom_z_kin", loaded_a.mug_bottom_z_kin, loaded_b.mug_bottom_z_kin))

    for name, arr_a, arr_b in pairs:
        if arr_a is None or arr_b is None:
            raise ValueError(f"Edge {edge_id}: required scientific array {name!r} missing from loaded trace")
        diff = _first_raw_diff(
            edge_id=edge_id, cell_a=cell_a_id, cell_b=cell_b_id, name=name, arr_a=arr_a, arr_b=arr_b
        )
        if diff is not None:
            return diff
    return None


def evaluate_edge_from_loaded(
    *,
    edge: Stage4EdgeSpec,
    cell_a: Stage4CellSpec,
    loaded_a: StrictLoadedTrace,
    loaded_b: StrictLoadedTrace,
    cell_b_label: str,
    t0_sha_a: str | None = None,
    t0_sha_b: str | None = None,
    strict_scientific_arrays: bool = False,
) -> Stage4EdgeVerdict:
    """Evaluate one comparison edge strictly from pre-verified raw trace arrays."""
    if loaded_a.steps != loaded_b.steps:
        raise ValueError(f"Edge {edge.edge_id}: step count mismatch {loaded_a.steps} vs {loaded_b.steps}")

    tv = compare_traces_raw_u32(
        fields_a=loaded_a.fields,
        fields_b=loaded_b.fields,
        logical_env_ids_a=loaded_a.logical_env_ids,
        logical_env_ids_b=loaded_b.logical_env_ids,
    )
    cv = compare_contact_multisets_csr(
        scene=cell_a.scene,
        offsets_a=loaded_a.contact_offsets,
        worldid_flat_a=loaded_a.contact_worldid_flat,
        geom_flat_a=loaded_a.contact_geom_flat,
        offsets_b=loaded_b.contact_offsets,
        worldid_flat_b=loaded_b.contact_worldid_flat,
        geom_flat_b=loaded_b.contact_geom_flat,
        steps=loaded_a.steps,
        logical_env_ids_a=loaded_a.logical_env_ids,
        logical_env_ids_b=loaded_b.logical_env_ids,
    )
    aux_diff: CodegenAuxiliaryArrayDiff | None = None
    if strict_scientific_arrays:
        aux_diff = compare_auxiliary_scientific_arrays(
            edge_id=edge.edge_id,
            cell_a_id=edge.cell_a,
            cell_b_id=cell_b_label,
            scene=cell_a.scene,
            loaded_a=loaded_a,
            loaded_b=loaded_b,
        )

    both_exact = tv.exact_match and cv.matched
    t0_match = (t0_sha_a == t0_sha_b) if (t0_sha_a is not None and t0_sha_b is not None) else None
    exact_full = both_exact and (t0_match is not False) and (aux_diff is None)
    passed = exact_full if (edge.expect_exact_match is True) else True
    stop_trig = bool(edge.triggers_stop_on_diff and not exact_full)
    if not both_exact:
        note = f"diff_words={tv.unequal_float32_words},diff_contact_ws={cv.differing_world_steps}"
    elif t0_match is False:
        note = "t0_mismatch"
    elif aux_diff is not None:
        note = f"aux_diff:{aux_diff.array_name}{list(aux_diff.first_index)}:{aux_diff.raw_hex_a}!={aux_diff.raw_hex_b}"
    else:
        note = "exact_match"
    return Stage4EdgeVerdict(
        edge_id=edge.edge_id,
        stratum=edge.stratum,
        factor=edge.factor,
        cell_a=edge.cell_a,
        cell_b_label=cell_b_label,
        expect_exact_match=edge.expect_exact_match,
        triggers_stop_on_diff=edge.triggers_stop_on_diff,
        trace_verdict=tv,
        contact_verdict=cv,
        t0_eleven_field_matched=t0_match,
        edge_passed=passed,
        stop_triggered=stop_trig,
        note=note,
    )
