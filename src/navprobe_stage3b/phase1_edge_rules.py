"""Phase 1 rollout cell ids and the strict comparison-edge validator (R2), per edge and over a whole graph."""

from __future__ import annotations

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_schema import (
    Phase1ComparisonEdge,
    Phase1RolloutCellSpec,
)
from navprobe_stage3b.phase1_types import (
    Phase1VariantId,
    SceneId,
    WindowId,
)


def make_cell_id(
    model: Hpc3GpuModel,
    scene: SceneId,
    window: WindowId,
    nworld: int,
    layout: str,
    det_mode: str,
    variant: Phase1VariantId,
    rep: int,
) -> str:
    return f"{model}__{scene}__{window}__n{nworld}_{layout}__{det_mode}_{variant}__r{rep}"


def _validate_intervention_semantics(
    edge: Phase1ComparisonEdge,
    ca: Phase1RolloutCellSpec,
    cb: Phase1RolloutCellSpec,
) -> None:
    """Enforce strict initial-condition-family and intervention semantics (R2)."""
    if edge.intervention == "self_t350_continuation":
        if (
            ca.gpu_model != cb.gpu_model
            or ca.window != "s0_600"
            or cb.window != "t350_400_self"
            or edge.step_start_a != 350
            or edge.step_start_b != 0
            or ca.variant != cb.variant
        ):
            raise ValueError(f"{edge.edge_id}: invalid self_t350_continuation pairing")
        return

    # Outside the explicit self_t350_continuation special case, initial-condition families MUST match!
    if ca.initial_condition_family != cb.initial_condition_family:
        raise ValueError(
            f"{edge.edge_id}: incompatible initial_condition_family "
            f"({ca.initial_condition_family} vs {cb.initial_condition_family})"
        )

    if edge.intervention == "variant_w_u_pr":
        if ca.gpu_model != cb.gpu_model or ca.variant == cb.variant or ca.nworld != cb.nworld:
            raise ValueError(f"{edge.edge_id}: variant_w_u_pr requires same model/nworld and distinct variants")
    elif edge.intervention == "cross_hardware_fixed_variant":
        if ca.gpu_model == cb.gpu_model or ca.variant != cb.variant or ca.nworld != cb.nworld:
            raise ValueError(
                f"{edge.edge_id}: cross_hardware_fixed_variant requires distinct models and identical variant/nworld"
            )
    elif edge.intervention == "repeat":
        if (
            ca.gpu_model != cb.gpu_model
            or ca.variant != cb.variant
            or ca.logical_env_ids != cb.logical_env_ids
            or ca.repeat_idx == cb.repeat_idx
        ):
            raise ValueError(f"{edge.edge_id}: repeat requires same model/variant/layout and distinct repeat_idx")
    elif edge.intervention == "eager_vs_graph":
        pair_v = {ca.variant, cb.variant}
        if ca.gpu_model != cb.gpu_model or pair_v != {"W_eager", "W_graph"}:
            raise ValueError(f"{edge.edge_id}: eager_vs_graph requires same model and W_eager vs W_graph")
    elif edge.intervention == "world_permutation":
        if (
            ca.gpu_model != cb.gpu_model
            or ca.variant != cb.variant
            or ca.nworld != cb.nworld
            or ca.logical_env_ids == cb.logical_env_ids
            or set(ca.logical_env_ids) != set(cb.logical_env_ids)
        ):
            raise ValueError(f"{edge.edge_id}: world_permutation requires distinct slot orders of same ID set")
    elif edge.intervention in ("batch_size", "shared_t350_continuation"):
        if ca.gpu_model != cb.gpu_model or ca.variant != cb.variant or ca.nworld == cb.nworld:
            raise ValueError(f"{edge.edge_id}: {edge.intervention} requires same model/variant and distinct nworld")
    elif edge.intervention == "none_repeat_diagnostic" and (
        ca.det_mode != "NONE" or cb.det_mode != "NONE" or edge.expect_exact_match
    ):
        raise ValueError(f"{edge.edge_id}: none_repeat_diagnostic requires NONE cells and expect_exact_match=False")


def validate_comparison_edge(
    edge: Phase1ComparisonEdge,
    cell_map: dict[str, Phase1RolloutCellSpec],
) -> None:
    """Fail-closed semantic validator rejecting invalid or scientifically conflated comparison edges."""
    if edge.cell_a_id not in cell_map:
        raise ValueError(f"{edge.edge_id}: unknown cell_a_id {edge.cell_a_id}")
    if edge.cell_b_id not in cell_map:
        raise ValueError(f"{edge.edge_id}: unknown cell_b_id {edge.cell_b_id}")
    ca = cell_map[edge.cell_a_id]
    cb = cell_map[edge.cell_b_id]

    if ca.scene != cb.scene:
        raise ValueError(f"{edge.edge_id}: cross-scene comparison forbidden ({ca.scene} vs {cb.scene})")
    if ca.amp != cb.amp:
        raise ValueError(f"{edge.edge_id}: mismatched amp ({ca.amp} vs {cb.amp})")

    abs_start_a = ca.start_step + edge.step_start_a
    abs_start_b = cb.start_step + edge.step_start_b
    if abs_start_a != abs_start_b:
        raise ValueError(
            f"{edge.edge_id}: absolute simulation time offset mismatch ({abs_start_a} vs {abs_start_b})"
        )
    if edge.step_start_a + edge.compared_step_count > ca.steps + 1:
        raise ValueError(f"{edge.edge_id}: step slice exceeds cell_a steps")
    if edge.step_start_b + edge.compared_step_count > cb.steps + 1:
        raise ValueError(f"{edge.edge_id}: step slice exceeds cell_b steps")

    ids_a = set(ca.logical_env_ids)
    ids_b = set(cb.logical_env_ids)
    for eid in edge.shared_logical_env_ids:
        if eid not in ids_a or eid not in ids_b:
            raise ValueError(
                f"{edge.edge_id}: logical_env_id {eid} not present in both {ca.cell_id} and {cb.cell_id}"
            )

    if (ca.det_mode == "NONE" or cb.det_mode == "NONE") and edge.expect_exact_match:
        raise ValueError(f"{edge.edge_id}: NONE comparison must set expect_exact_match=False")

    if edge.stratum == "within_arch" and ca.gpu_model != cb.gpu_model:
        raise ValueError(f"{edge.edge_id}: within_arch edge cannot span {ca.gpu_model} vs {cb.gpu_model}")
    if edge.stratum == "same_arch_cross_model" and (
        ca.gpu_model == cb.gpu_model or ca.expected_arch != cb.expected_arch
    ):
        raise ValueError(f"{edge.edge_id}: same_arch_cross_model requires distinct models on same arch")
    if edge.stratum == "controlled_same_driver_cross_arch" and ca.expected_arch == cb.expected_arch:
        raise ValueError(f"{edge.edge_id}: controlled_same_driver_cross_arch requires distinct SM archs")

    _validate_intervention_semantics(edge, ca, cb)


def validate_comparison_edge_graph(
    edges: tuple[Phase1ComparisonEdge, ...],
    cells: tuple[Phase1RolloutCellSpec, ...],
) -> None:
    """Validate every edge and reject duplicate edge_ids."""
    cell_map = {c.cell_id: c for c in cells}
    seen_ids: set[str] = set()
    for edge in edges:
        if edge.edge_id in seen_ids:
            raise ValueError(f"Duplicate edge_id in comparison graph: {edge.edge_id}")
        seen_ids.add(edge.edge_id)
        validate_comparison_edge(edge, cell_map)
