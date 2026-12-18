"""Evaluate one Stage 4 comparison edge from two loaded traces into its typed verdict."""

from __future__ import annotations

from navprobe_stage4.compare import (
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)


def evaluate_edge_from_loaded(
    *,
    edge: Stage4EdgeSpec,
    cell_a: Stage4CellSpec,
    loaded_a: StrictLoadedTrace,
    loaded_b: StrictLoadedTrace,
    cell_b_label: str,
    t0_sha_a: str | None = None,
    t0_sha_b: str | None = None,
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
    both_exact = tv.exact_match and cv.matched
    t0_match = (t0_sha_a == t0_sha_b) if (t0_sha_a is not None and t0_sha_b is not None) else None
    exact_with_t0 = both_exact and (t0_match is not False)
    passed = exact_with_t0 if (edge.expect_exact_match is True) else True
    stop_trig = bool(edge.triggers_stop_on_diff and not exact_with_t0)
    note = "exact_match" if both_exact else f"diff_words={tv.unequal_float32_words},diff_contact_ws={cv.differing_world_steps}"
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
