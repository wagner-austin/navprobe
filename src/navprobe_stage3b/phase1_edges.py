"""Strict comparison-edge validator (R2), Track 3B-1 edge graph, and Stage 3A archive reference edges."""

from __future__ import annotations

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_schema import (
    Phase1ArchiveReferenceEdge,
    Phase1ComparisonEdge,
    Phase1RolloutCellSpec,
)
from navprobe_stage3b.phase1_types import (
    InterventionId,
    Phase1VariantId,
    SceneId,
    StratumId,
    WindowId,
)

BASELINE_EDGE_MODELS: tuple[Hpc3GpuModel, ...] = ("V100", "A30", "A100", "L40S")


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


def build_track3b1_comparison_edges(
    cells: tuple[Phase1RolloutCellSpec, ...],
    models: tuple[Hpc3GpuModel, ...] = BASELINE_EDGE_MODELS,
) -> tuple[Phase1ComparisonEdge, ...]:
    """Build and strictly validate the complete Track 3B-1 comparison edge graph."""
    cell_map = {c.cell_id: c for c in cells}
    edges: list[Phase1ComparisonEdge] = []
    id_n9 = tuple(range(9))
    id_n64 = tuple(range(64))
    all_graph_vars: tuple[Phase1VariantId, ...] = ("W_graph", "U_graph", "PR_graph")
    non_w_vars: tuple[Phase1VariantId, ...] = ("U_graph", "PR_graph")

    def _add(
        edge_id: str,
        cell_a_id: str,
        cell_b_id: str,
        stratum: StratumId,
        intervention: InterventionId,
        shared_ids: tuple[int, ...],
        step_start_a: int,
        step_start_b: int,
        step_count: int,
        expect_exact: bool,
        rationale: str,
    ) -> None:
        edge = Phase1ComparisonEdge(
            edge_id=edge_id,
            cell_a_id=cell_a_id,
            cell_b_id=cell_b_id,
            stratum=stratum,
            intervention=intervention,
            shared_logical_env_ids=shared_ids,
            step_start_a=step_start_a,
            step_start_b=step_start_b,
            compared_step_count=step_count,
            expect_exact_match=expect_exact,
            rationale=rationale,
        )
        validate_comparison_edge(edge, cell_map)
        edges.append(edge)

    for m in models:
        for var in non_w_vars:
            _add(
                f"{m}__sharpa_n1_s0_600__W_vs_{var}",
                make_cell_id(m, "sharpa_wave", "s0_600", 1, "id", "ALL", "W_graph", 0),
                make_cell_id(m, "sharpa_wave", "s0_600", 1, "id", "ALL", var, 0),
                "within_arch",
                "variant_w_u_pr",
                (0,),
                0,
                0,
                601,
                True,
                "Full 600-step grasp W/U/PR parity on env0",
            )
        _add(
            f"{m}__sharpa_n1_self_t350_restore",
            make_cell_id(m, "sharpa_wave", "s0_600", 1, "id", "ALL", "W_graph", 0),
            make_cell_id(m, "sharpa_wave", "t350_400_self", 1, "id", "ALL", "W_graph", 0),
            "within_arch",
            "self_t350_continuation",
            (0,),
            350,
            0,
            51,
            True,
            "Own t=350 11-array restore matches uninterrupted s350..400 suffix bit-identically",
        )
        for rep in (1, 2):
            _add(
                f"{m}__sharpa_n9_W_repeat_r0_vs_r{rep}",
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_graph", 0),
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_graph", rep),
                "within_arch",
                "repeat",
                id_n9,
                0,
                0,
                101,
                True,
                "Explicit fresh-process native ALL W_graph repeatability",
            )
        _add(
            f"{m}__sharpa_n9_W_eager_vs_W_graph",
            make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_eager", 0),
            make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_graph", 0),
            "within_arch",
            "eager_vs_graph",
            id_n9,
            0,
            0,
            101,
            True,
            "Explicit eager-vs-CUDA-Graph parity on sharpa n=9 s0..100",
        )
        _add(
            f"{m}__sharpa_n1_vs_n9_env0_only",
            make_cell_id(m, "sharpa_wave", "s0_600", 1, "id", "ALL", "W_graph", 0),
            make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_graph", 0),
            "within_arch",
            "batch_size",
            (0,),
            0,
            0,
            101,
            True,
            "n=1 env0 matches n=9 env0 over shared s0..100 window (nonzero IDs excluded)",
        )
        for var in all_graph_vars:
            _add(
                f"{m}__sharpa_n9_id_vs_perm__{var}",
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", var, 0),
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "perm", "ALL", var, 0),
                "within_arch",
                "world_permutation",
                id_n9,
                0,
                0,
                101,
                True,
                "World-order permutation invariance across all 9 logical IDs",
            )
        for var in non_w_vars:
            _add(
                f"{m}__sharpa_n9_W_vs_{var}",
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", "W_graph", 0),
                make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "ALL", var, 0),
                "within_arch",
                "variant_w_u_pr",
                id_n9,
                0,
                0,
                101,
                True,
                "Matched W/U/PR parity on sharpa n=9",
            )
            for nw in (64, 256):
                _add(
                    f"{m}__sharpa_t350_shared_n{nw}_W_vs_{var}",
                    make_cell_id(m, "sharpa_wave", "t350_400_shared", nw, "id", "ALL", "W_graph", 0),
                    make_cell_id(m, "sharpa_wave", "t350_400_shared", nw, "id", "ALL", var, 0),
                    "within_arch",
                    "variant_w_u_pr",
                    tuple(range(nw)),
                    0,
                    0,
                    51,
                    True,
                    f"Shared-checkpoint t350..400 W/U/PR parity at n={nw}",
                )
        _add(
            f"{m}__sharpa_t350_shared_n64_vs_n256_PR",
            make_cell_id(m, "sharpa_wave", "t350_400_shared", 64, "id", "ALL", "PR_graph", 0),
            make_cell_id(m, "sharpa_wave", "t350_400_shared", 256, "id", "ALL", "PR_graph", 0),
            "within_arch",
            "shared_t350_continuation",
            id_n64,
            0,
            0,
            51,
            True,
            "Shared-checkpoint batch invariance across logical IDs 0..63 (n=64 vs n=256)",
        )
        _add(
            f"{m}__sharpa_n9_NONE_r0_vs_r1",
            make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "NONE", "NONE_W", 0),
            make_cell_id(m, "sharpa_wave", "s0_100", 9, "id", "NONE", "NONE_W", 1),
            "within_arch",
            "none_repeat_diagnostic",
            id_n9,
            0,
            0,
            101,
            False,
            "Baseline NONE nondeterminism diagnostic",
        )

        # G1 within-model edges
        for rep in (1, 2):
            _add(
                f"{m}__g1_n9_W_repeat_r0_vs_r{rep}",
                make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "W_graph", 0),
                make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "W_graph", rep),
                "within_arch",
                "repeat",
                id_n9,
                0,
                0,
                101,
                True,
                "Explicit fresh-process native ALL W_graph repeatability on G1",
            )
        _add(
            f"{m}__g1_n9_W_eager_vs_W_graph",
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "W_eager", 0),
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "W_graph", 0),
            "within_arch",
            "eager_vs_graph",
            id_n9,
            0,
            0,
            101,
            True,
            "Explicit eager-vs-CUDA-Graph parity on G1 n=9 s0..100",
        )
        _add(
            f"{m}__g1_n1_vs_n9_env0_only",
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 1, "id", "ALL", "W_graph", 0),
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "W_graph", 0),
            "within_arch",
            "batch_size",
            (0,),
            0,
            0,
            101,
            True,
            "n=1 env0 matches n=9 env0 over shared s0..100 window (nonzero IDs excluded)",
        )
        for var in all_graph_vars:
            _add(
                f"{m}__g1_n9_id_vs_perm__{var}",
                make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", var, 0),
                make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "perm", "ALL", var, 0),
                "within_arch",
                "world_permutation",
                id_n9,
                0,
                0,
                101,
                True,
                "World-order permutation invariance across all 9 logical IDs on G1",
            )
        g1_specs: tuple[tuple[int, WindowId, int], ...] = (
            (1, "s0_100", 101),
            (9, "s0_100", 101),
            (64, "s0_50", 51),
            (128, "s0_50", 51),
        )
        for var in non_w_vars:
            for nw, win, sc in g1_specs:
                _add(
                    f"{m}__g1_{win}_n{nw}_W_vs_{var}",
                    make_cell_id(m, "unitree_g1_with_hands", win, nw, "id", "ALL", "W_graph", 0),
                    make_cell_id(m, "unitree_g1_with_hands", win, nw, "id", "ALL", var, 0),
                    "within_arch",
                    "variant_w_u_pr",
                    tuple(range(nw)),
                    0,
                    0,
                    sc,
                    True,
                    f"Matched W/U/PR parity on G1 {win} n={nw}",
                )
        _add(
            f"{m}__g1_n9_vs_n64_s0_50_PR",
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "ALL", "PR_graph", 0),
            make_cell_id(m, "unitree_g1_with_hands", "s0_50", 64, "id", "ALL", "PR_graph", 0),
            "within_arch",
            "batch_size",
            id_n9,
            0,
            0,
            51,
            True,
            "Batch invariance across shared IDs 0..8 and shared prefix s0..50 (n=9 vs n=64)",
        )
        _add(
            f"{m}__g1_n64_vs_n128_s0_50_PR",
            make_cell_id(m, "unitree_g1_with_hands", "s0_50", 64, "id", "ALL", "PR_graph", 0),
            make_cell_id(m, "unitree_g1_with_hands", "s0_50", 128, "id", "ALL", "PR_graph", 0),
            "within_arch",
            "batch_size",
            id_n64,
            0,
            0,
            51,
            True,
            "Batch invariance across shared IDs 0..63 on s0..50 (n=64 vs n=128)",
        )
        _add(
            f"{m}__g1_n9_NONE_r0_vs_r1",
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "NONE", "NONE_W", 0),
            make_cell_id(m, "unitree_g1_with_hands", "s0_100", 9, "id", "NONE", "NONE_W", 1),
            "within_arch",
            "none_repeat_diagnostic",
            id_n9,
            0,
            0,
            101,
            False,
            "Baseline NONE nondeterminism diagnostic on G1",
        )

    # Cross-model and controlled same-driver cross-arch edges (explicitly labeled cross_hardware_fixed_variant!)
    cross_pairs: tuple[tuple[Hpc3GpuModel, Hpc3GpuModel, StratumId], ...] = (
        ("A30", "A100", "same_arch_cross_model"),
        ("V100", "A30", "controlled_same_driver_cross_arch"),
        ("V100", "A100", "controlled_same_driver_cross_arch"),
        ("V100", "L40S", "controlled_same_driver_cross_arch"),
        ("A30", "L40S", "controlled_same_driver_cross_arch"),
        ("A100", "L40S", "controlled_same_driver_cross_arch"),
    )
    cross_anchors: tuple[tuple[SceneId, WindowId, int, int, Phase1VariantId], ...] = (
        ("sharpa_wave", "s0_600", 1, 601, "W_graph"),
        ("sharpa_wave", "s0_100", 9, 101, "PR_graph"),
        ("sharpa_wave", "t350_400_shared", 256, 51, "PR_graph"),
        ("unitree_g1_with_hands", "s0_100", 9, 101, "PR_graph"),
        ("unitree_g1_with_hands", "s0_50", 128, 51, "PR_graph"),
    )
    for ma, mb, stratum in cross_pairs:
        if ma not in models or mb not in models:
            continue
        for scene, win, nw, sc, var in cross_anchors:
            _add(
                f"cross__{ma}_vs_{mb}__{scene}_{win}_n{nw}_{var}",
                make_cell_id(ma, scene, win, nw, "id", "ALL", var, 0),
                make_cell_id(mb, scene, win, nw, "id", "ALL", var, 0),
                stratum,
                "cross_hardware_fixed_variant",
                tuple(range(nw)),
                0,
                0,
                sc,
                True,
                f"{stratum}: {ma} vs {mb} holding variant {var} fixed on {scene} {win} n={nw}",
            )

    validate_comparison_edge_graph(tuple(edges), cells)
    return tuple(edges)


def build_stage3a_archive_reference_edges(
    models: tuple[Hpc3GpuModel, ...] = BASELINE_EDGE_MODELS,
) -> tuple[Phase1ArchiveReferenceEdge, ...]:
    """Explicit cross-stack/cross-driver reference edges against frozen Stage 3A diphtheria anchors."""
    anchors: tuple[tuple[str, SceneId, WindowId, int, int, Phase1VariantId, str, str], ...] = (
        (
            "sharpa_n1_s0_600_W",
            "sharpa_wave",
            "s0_600",
            1,
            601,
            "W_graph",
            "raw_artifacts/preflight_v6_2/diphtheria/small/sharpa_wave_s0_600_ALL_W_n1_id_r0_trace.npz",
            "9e1a66c8803d539b80c255a0c7037d90057133538f85b0174c7acd4014b22cc0",
        ),
        (
            "sharpa_n9_s0_100_PR",
            "sharpa_wave",
            "s0_100",
            9,
            101,
            "PR_graph",
            "raw_artifacts/preflight_v6_2/diphtheria/small/sharpa_wave_s0_600_ALL_PR_n9_id_r0_trace.npz",
            "4fd6e0624f9b729346c96b8835ccb73786db57cd407acc6f00db58579424f111",
        ),
        (
            "sharpa_n256_t350_400_PR",
            "sharpa_wave",
            "t350_400_shared",
            256,
            51,
            "PR_graph",
            "raw_artifacts/phase_b_v7_1_stage1/diphtheria/preflight_large/sharpa_wave_t350_400_ALL_PR_n256_id_r0_trace.npz",
            "ced5b3eb962969d521c00e846ea88a8f4e468f83a79639d7bd0c7193cbef3f31",
        ),
        (
            "g1_n9_s0_100_PR",
            "unitree_g1_with_hands",
            "s0_100",
            9,
            101,
            "PR_graph",
            "raw_artifacts/preflight_v6_2/diphtheria/small/unitree_g1_with_hands_amp0.3_s0_100_ALL_PR_n9_id_r0_trace.npz",
            "724ca210d089625a706a740f4e4e40cb7a9f56022b914454a2777d117ce4c6fb",
        ),
        (
            "g1_n128_s0_50_PR",
            "unitree_g1_with_hands",
            "s0_50",
            128,
            51,
            "PR_graph",
            "raw_artifacts/phase_b_v7_1_stage1/diphtheria/preflight_large/unitree_g1_with_hands_amp0.3_s0_50_ALL_PR_n128_id_r0_trace.npz",
            "71b391d4956b1ff9f443a0195ffb00d9e8a3614f508256c7bdc2b6e2ed922a04",
        ),
    )
    out: list[Phase1ArchiveReferenceEdge] = []
    for m in models:
        for tag, scene, win, nw, sc, var, rel_p, sha in anchors:
            out.append(
                Phase1ArchiveReferenceEdge(
                    ref_edge_id=f"stage3a_ref__{m}_vs_diphtheria__{tag}",
                    hpc3_cell_id=make_cell_id(m, scene, win, nw, "id", "ALL", var, 0),
                    stage3a_host="diphtheria",
                    stage3a_arch="sm_86",
                    stage3a_driver="615.78.08",
                    stage3a_cuda_toolkit="13.4",
                    stage3a_archive_rel_path=rel_p,
                    stage3a_trace_sha256=sha,
                    shared_logical_env_ids=tuple(range(nw)),
                    compared_step_count=sc,
                    disclosure_note=(
                        "Joint cross-stack (cu128 vs cu134), cross-driver (580.82.07 vs 615.78.08), "
                        "and cross-hardware reference only; never conflated with same-driver cross-arch stratum."
                    ),
                )
            )
    return tuple(out)
