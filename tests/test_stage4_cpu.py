"""CPU-only counterexample and contract-invariant unit tests for Stage 4 (ZERO GPU/CUDA/Warp imports)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from navprobe_stage4.compare import (
    Float32Array,
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
    compute_float32_ulp_distance,
)
from navprobe_stage4.guards import (
    evaluate_dual_vram_guard,
    exclusive_gpu_lock,
    limits_for_host,
    parse_nvidia_smi_csv,
    validate_schedule_and_edges,
    verify_isolated_cell_caches,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    TRACKED_SEVEN_FIELDS,
    Stage4CellSpec,
    Stage4EdgeSpec,
)
from navprobe_stage4.witness import (
    KinematicWitnessArrays,
    compute_eleven_field_state_sha256,
    evaluate_physical_witness,
    expected_eleven_field_shapes,
    verify_eleven_field_restore_exact,
)


def _zero_trace(n_frames: int = 5, nworld: int = 2) -> dict[str, Float32Array]:
    dims = SCENE_FIELD_DIMS["unitree_g1_with_hands"]
    return {
        f: np.zeros((n_frames, nworld, dims[f]), dtype=np.dtype("<f4"))
        for f in TRACKED_SEVEN_FIELDS
    }


def _zero_eleven_state(nworld: int = 1) -> dict[str, Float32Array]:
    shapes = expected_eleven_field_shapes("unitree_g1_with_hands", nworld)
    return {k: np.zeros(sh, dtype=np.dtype("<f4")) for k, sh in shapes.items()}


def test_01_single_bit_mutation_detected() -> None:
    """Counterexample 1: flipping 1 LSB in one float32 word is caught and localized exactly."""
    a = _zero_trace(n_frames=4, nworld=2)
    b = _zero_trace(n_frames=4, nworld=2)
    a["qvel"][2, 1, 7] = np.float32(1.0)
    b["qvel"][2, 1, 7] = np.nextafter(np.float32(1.0), np.float32(2.0))

    v = compare_traces_raw_u32(
        fields_a=a, fields_b=b, logical_env_ids_a=(0, 1), logical_env_ids_b=(0, 1)
    )
    assert not v.exact_match
    assert v.unequal_float32_words == 1
    assert v.signed_zero_diff_count == 0
    assert v.max_ulp_distance == 1
    assert v.first_divergence is not None
    assert v.first_divergence.frame == 2
    assert v.first_divergence.field == "qvel"
    assert v.first_divergence.logical_world_id == 1
    assert v.first_divergence.component_index == 7
    assert v.first_divergence.u32_hex_a == "0x3f800000"
    assert v.first_divergence.u32_hex_b == "0x3f800001"


def test_02_signed_zero_plus_minus_detected_as_1_raw_bit_and_0_ulp() -> None:
    """Counterexample 2: +0.0 vs -0.0 MUST count as 1 raw-bit diff AND 0 ULP numerical distance."""
    a = _zero_trace(n_frames=3, nworld=1)
    b = _zero_trace(n_frames=3, nworld=1)
    a["qpos"][1, 0, 3] = np.float32(0.0)
    b["qpos"][1, 0, 3] = np.float32(-0.0)

    v = compare_traces_raw_u32(
        fields_a=a, fields_b=b, logical_env_ids_a=(0,), logical_env_ids_b=(0,)
    )
    assert not v.exact_match
    assert v.unequal_float32_words == 1
    assert v.signed_zero_diff_count == 1
    assert v.max_ulp_distance == 0
    assert v.max_abs_diff_f64 == 0.0
    assert v.first_divergence is not None
    assert v.first_divergence.u32_hex_a == "0x00000000"
    assert v.first_divergence.u32_hex_b == "0x80000000"


def test_03_nan_payload_and_nonfinite_detected() -> None:
    """Counterexample 3: distinct NaN bit payloads and Inf values are caught and counted."""
    a = _zero_trace(n_frames=2, nworld=1)
    b = _zero_trace(n_frames=2, nworld=1)
    nan1 = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]
    nan2 = np.array([0x7FC00002], dtype=np.uint32).view(np.float32)[0]
    a["qacc"][1, 0, 0] = nan1
    b["qacc"][1, 0, 0] = nan2
    b["qacc"][1, 0, 1] = np.float32(np.inf)

    v = compare_traces_raw_u32(
        fields_a=a, fields_b=b, logical_env_ids_a=(0,), logical_env_ids_b=(0,)
    )
    assert not v.exact_match
    assert v.unequal_float32_words == 2
    assert v.nonfinite_count_a == 1
    assert v.nonfinite_count_b == 2
    assert v.first_divergence is not None
    assert v.first_divergence.u32_hex_a == "0x7fc00001"
    assert v.first_divergence.u32_hex_b == "0x7fc00002"


def test_04_ulp_distance_boundary_verified() -> None:
    """Counterexample 4: subnormal zero-crossing ULP distance (-1e-45 to +1e-45 == 2 ULP) verified."""
    tiny_pos = np.array([0x00000001], dtype=np.uint32).view(np.float32)
    tiny_neg = np.array([0x80000001], dtype=np.uint32).view(np.float32)
    max_ulp, sz, nfa, nfb = compute_float32_ulp_distance(tiny_neg, tiny_pos)
    assert max_ulp == 2
    assert sz == 0
    assert nfa == 0 and nfb == 0

    one = np.array([1.0], dtype=np.float32)
    three_up = np.array([0x3F800003], dtype=np.uint32).view(np.float32)
    max_ulp2, _, _, _ = compute_float32_ulp_distance(one, three_up)
    assert max_ulp2 == 3


def test_05_world_permutation_alignment_verified() -> None:
    """Counterexample 5: permuted world slots match when aligned by logical_env_ids and fail when swapped."""
    a = _zero_trace(n_frames=3, nworld=3)
    b = _zero_trace(n_frames=3, nworld=3)
    for w in range(3):
        a["qpos"][:, w, 0] = np.float32(10.0 + w)
    # Permute b slots as logical IDs (2, 0, 1)
    perm = (2, 0, 1)
    for slot, eid in enumerate(perm):
        b["qpos"][:, slot, 0] = np.float32(10.0 + eid)

    v_ok = compare_traces_raw_u32(
        fields_a=a, fields_b=b, logical_env_ids_a=(0, 1, 2), logical_env_ids_b=perm
    )
    assert v_ok.exact_match

    v_bad = compare_traces_raw_u32(
        fields_a=a, fields_b=b, logical_env_ids_a=(0, 1, 2), logical_env_ids_b=(0, 1, 2)
    )
    assert not v_bad.exact_match
    assert v_bad.first_divergence is not None
    assert v_bad.first_divergence.logical_world_id == 0


def test_06_omitted_qacc_warmstart_restore_detected() -> None:
    """Counterexample 6: mutating or omitting qacc_warmstart in 11-field restore is rejected."""
    pre = _zero_eleven_state(nworld=1)
    post = _zero_eleven_state(nworld=1)
    assert len(CONTINUATION_ELEVEN_FIELDS) == 11
    post["qacc_warmstart"][0, 5] = np.float32(1e-6)

    matched, pre_sha, post_sha, diff_fields = verify_eleven_field_restore_exact(
        pre, post, scene="unitree_g1_with_hands", nworld=1
    )
    assert not matched
    assert pre_sha != post_sha
    assert diff_fields == ["qacc_warmstart"]

    incomplete = dict(pre)
    del incomplete["qacc_warmstart"]
    with pytest.raises(ValueError, match="missing=\\['qacc_warmstart'\\]"):
        compute_eleven_field_state_sha256(incomplete, scene="unitree_g1_with_hands", nworld=1)


def test_07_schedule_invariant_enforces_r2_drift_after_interventions() -> None:
    """Schedule validator rejects r2_drift before interventions and accepts canonical ordering."""
    sha = "a" * 64
    c_base = Stage4CellSpec(
        execution_order=0, execution_phase="phase1a_diphtheria_baseline",
        cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r0", stack_id="S0_BASE", host="diphtheria",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=300,
    )
    c_int = Stage4CellSpec(
        execution_order=1, execution_phase="phase1b_diphtheria_interventions",
        cell_id="S2_WARP119__g1_n9_s0_100__ALL_W__r0", stack_id="S2_WARP119", host="diphtheria",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=300,
    )
    c_drift = Stage4CellSpec(
        execution_order=2, execution_phase="phase1c_diphtheria_post_intervention_drift_screen",
        cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", stack_id="S0_BASE", host="diphtheria",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r2_drift",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=300,
    )
    e_drift = Stage4EdgeSpec(
        edge_id="baseline_drift__S0_BASE__g1_n9_s0_100__ALL_W__r0_vs_r2",
        stratum="within_stack_baseline_drift_screen",
        cell_a=c_base.cell_id, cell_b=c_drift.cell_id,
        expect_exact_match=True, triggers_stop_on_diff=True,
    )
    validate_schedule_and_edges([c_base, c_int, c_drift], [e_drift])

    # Swap order so r2_drift runs BEFORE S2_WARP119 -> MUST fail!
    bad_drift = c_drift.model_copy(update={"execution_order": 1})
    bad_int = c_int.model_copy(update={"execution_order": 2})
    with pytest.raises(ValueError, match="phase1b interventions"):
        validate_schedule_and_edges([c_base, bad_drift, bad_int], [e_drift])


def test_08_combined_factor_stratum_strictly_separated() -> None:
    """S1_CU13 MUST be rejected under single_factor_cross_version and accepted under combined_stack_cross_version."""
    with pytest.raises(ValidationError, match="combined_stack_cross_version"):
        Stage4EdgeSpec(
            edge_id="bad_s1_single",
            stratum="single_factor_cross_version",
            factor="factorA_combined_warp_cuda_stack",
            cell_a="S0_BASE__g1_n9_s0_100__ALL_W__r0",
            cell_b="S1_CU13__g1_n9_s0_100__ALL_W__r0",
            expect_exact_match=None,
            triggers_stop_on_diff=False,
        )
    ok = Stage4EdgeSpec(
        edge_id="good_s1_combined",
        stratum="combined_stack_cross_version",
        factor="factorA_combined_warp_cuda_stack",
        cell_a="S0_BASE__g1_n9_s0_100__ALL_W__r0",
        cell_b="S1_CU13__g1_n9_s0_100__ALL_W__r0",
        expect_exact_match=None,
        triggers_stop_on_diff=False,
    )
    assert ok.stratum == "combined_stack_cross_version"


def test_09_contact_csr_multiset_equality_and_diff() -> None:
    """Unordered contact pairs match regardless of pair order/swapped geom order, and fail on missing contact."""
    offs_a: Int32Array = np.array([0, 2, 3], dtype=np.dtype("<i4"))
    w_a: Int32Array = np.array([0, 1, 0], dtype=np.dtype("<i4"))
    g_a: Int32Array = np.array([[5, 2], [1, 8], [3, 4]], dtype=np.dtype("<i4"))

    # Reordered within step 0 and swapped (2,5) -> exact multiset match
    offs_b: Int32Array = np.array([0, 2, 3], dtype=np.dtype("<i4"))
    w_b: Int32Array = np.array([1, 0, 0], dtype=np.dtype("<i4"))
    g_b: Int32Array = np.array([[8, 1], [2, 5], [4, 3]], dtype=np.dtype("<i4"))

    ok = compare_contact_multisets_csr(
        scene="unitree_g1_with_hands",
        offsets_a=offs_a, worldid_flat_a=w_a, geom_flat_a=g_a,
        offsets_b=offs_b, worldid_flat_b=w_b, geom_flat_b=g_b,
        steps=2, logical_env_ids_a=(0, 1), logical_env_ids_b=(0, 1),
    )
    assert ok.matched and ok.differing_world_steps == 0

    g_bad: Int32Array = np.array([[8, 1], [2, 6], [4, 3]], dtype=np.dtype("<i4"))
    bad = compare_contact_multisets_csr(
        scene="unitree_g1_with_hands",
        offsets_a=offs_a, worldid_flat_a=w_a, geom_flat_a=g_a,
        offsets_b=offs_b, worldid_flat_b=w_b, geom_flat_b=g_bad,
        steps=2, logical_env_ids_a=(0, 1), logical_env_ids_b=(0, 1),
    )
    assert not bad.matched and bad.first_diff_step == 0 and bad.first_diff_world == 0


def test_10_physical_witness_rejects_floor_penetration_and_stale_arrays() -> None:
    """CPU physical witness rejects floor penetration, stale saved height arrays, and low Sharpa lift/taxels."""
    dims = SCENE_FIELD_DIMS["sharpa_wave"]
    nbody_m1 = SCENE_DIMS["sharpa_wave"]["nbody"] - 1
    fields = {f: np.zeros((3, 1, dims[f]), dtype=np.dtype("<f4")) for f in TRACKED_SEVEN_FIELDS}
    # Activate 250 distinct taxels in sensor 0 (channel 0)
    fields["sensordata"][1, 0, :250] = np.float32(0.5)

    adr = np.cumsum([0, *SHARPA_EXPECTED_TACTILE_SENSOR_DIMS[:-1]], dtype=np.dtype("<i4"))
    sdim = np.array(SHARPA_EXPECTED_TACTILE_SENSOR_DIMS, dtype=np.dtype("<i4"))
    scut = np.full((5,), 10.0, dtype=np.dtype("<f8"))

    bcom = np.full((3, 1, nbody_m1), 0.25, dtype=np.dtype("<f8"))
    mgeom = np.full((3, 1), 0.01, dtype=np.dtype("<f8"))
    mug = np.array([[0.0], [0.02], [0.055]], dtype=np.dtype("<f8"))
    recomp = KinematicWitnessArrays(
        body_com_z_kin=bcom, min_moving_coll_geom_z_tw=mgeom, mug_bottom_z_kin=mug,
        sensor_adr=adr, sensor_dim=sdim, sensor_cutoff=scut,
    )
    ok = evaluate_physical_witness(
        scene="sharpa_wave", witness_scope="full_grasp_lift_and_taxels", logical_env_ids=(0,),
        fields=fields, saved_bcom=bcom, saved_mgeom=mgeom, saved_mug_z=mug,
        recomputed=recomp, min_world_cum_contacts=10,
    )
    assert ok.passed

    # Stale saved mgeom + floor penetration in recomputed -> MUST fail!
    bad_mgeom = np.full((3, 1), -0.05, dtype=np.dtype("<f8"))
    recomp_bad = KinematicWitnessArrays(
        body_com_z_kin=bcom, min_moving_coll_geom_z_tw=bad_mgeom, mug_bottom_z_kin=mug,
        sensor_adr=adr, sensor_dim=sdim, sensor_cutoff=scut,
    )
    bad = evaluate_physical_witness(
        scene="sharpa_wave", witness_scope="full_grasp_lift_and_taxels", logical_env_ids=(0,),
        fields=fields, saved_bcom=bcom, saved_mgeom=mgeom, saved_mug_z=mug,
        recomputed=recomp_bad, min_world_cum_contacts=10,
    )
    assert not bad.passed
    assert any("saved_min_moving_coll_geom_z_tw_mismatch" in e for e in bad.errors)
    assert any("recomputed_moving_geom_z_below_floor" in e for e in bad.errors)


def test_11_dual_vram_guard_gpu_lock_and_cache_isolation(tmp_path: pathlib.Path) -> None:
    """Dual VRAM guard catches both total-device breach and pool breach; GPU lock blocks concurrent cell."""
    dem_lim = limits_for_host("demure")
    tel_ok = parse_nvidia_smi_csv(
        f"{dem_lim.gpu_uuid}, 1500, 9000, 45, 90.0, 10, 4000, 20000, 24576",
        dem_lim.gpu_uuid, "2026-12-13T00:00:00Z",
    )
    assert tel_ok.telemetry_ok
    v_ok = evaluate_dual_vram_guard(
        limits=dem_lim, phase="post_cell", telemetry=tel_ok,
        wp_pool_highwater_mib=1200.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
    )
    assert v_ok.passed

    # Breach demure 14 GiB total device cap even if Warp pool is tiny!
    tel_breach = parse_nvidia_smi_csv(
        f"{dem_lim.gpu_uuid}, 1500, 9000, 45, 90.0, 10, 15000, 9576, 24576",
        dem_lim.gpu_uuid, "2026-12-13T00:00:00Z",
    )
    v_bad = evaluate_dual_vram_guard(
        limits=dem_lim, phase="post_cell", telemetry=tel_breach,
        wp_pool_highwater_mib=500.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
    )
    assert not v_bad.passed
    assert any("total_device_used" in r for r in v_bad.reasons)

    # Exclusive GPU lock rejects concurrent cell
    with exclusive_gpu_lock(tmp_path / "locks", dem_lim.gpu_uuid):
        with pytest.raises(RuntimeError, match="already locked"):
            with exclusive_gpu_lock(tmp_path / "locks", dem_lim.gpu_uuid):
                pass

    # Isolated cache check requires empty dirs under scratch_root
    xdg = tmp_path / "c" / "xdg"
    cuda = tmp_path / "c" / "cuda"
    xdg.mkdir(parents=True)
    cuda.mkdir(parents=True)
    verify_isolated_cell_caches({"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)}, scratch_root=tmp_path)
    (xdg / "stale.bin").write_bytes(b"1")
    with pytest.raises(ValueError, match="must start empty"):
        verify_isolated_cell_caches({"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)}, scratch_root=tmp_path)


def test_12_zero_gpu_or_warp_modules_imported_during_cpu_tests() -> None:
    """Confirm CPU test suite never imported warp or mujoco_warp."""
    assert "warp" not in sys.modules
    assert "mujoco_warp" not in sys.modules


def test_13_real_cpu_mujoco_kinematics_and_scene_closure_if_staged() -> None:
    """Verify real 194-file scene closure, frozen input bundle, and CPU MuJoCo 4.1.0 kinematics when assets exist."""
    from navprobe_stage4.witness import (
        compute_cpu_kinematic_witnesses,
        verify_and_load_frozen_input_bundle,
        verify_scene_closure_manifest,
    )

    assets_root = pathlib.Path("/home/corvis/scratch/navprobe-stage4/assets")
    if not (assets_root / "scene_closure_manifest.json").is_file():
        pytest.skip("Staged assets not present on this host")
    c_sha, c_cnt = verify_scene_closure_manifest(
        assets_root / "scenes_root", assets_root / "scene_closure_manifest.json"
    )
    assert c_cnt == 194
    assert c_sha == "b2ccd181573732f23ed9677216593e82d9ff09383717d29995f5a9a9accbe4a4"

    inp = verify_and_load_frozen_input_bundle(
        assets_root / "frozen_inputs/sharpa_wave__s0_600__n1__s600__id.npz",
        "5bd64ab213c75ac010335b80e4f5d4899f06ce3541279721b54318972eb8da7f",
        scene="sharpa_wave", nworld=1, steps=600,
    )
    # Run 2-frame CPU MuJoCo 4.1.0 kinematics on frozen qpos0 (ZERO GPU!)
    qpos_2 = np.repeat(inp.qpos0[None, :, :], 2, axis=0)
    kin = compute_cpu_kinematic_witnesses(assets_root / "scenes_root", "sharpa_wave", qpos_2)
    assert kin.body_com_z_kin.shape == (2, 1, 26)
    assert kin.min_moving_coll_geom_z_tw.shape == (2, 1)
    assert kin.mug_bottom_z_kin is not None and kin.mug_bottom_z_kin.shape == (2, 1)
    assert float(np.min(kin.body_com_z_kin)) >= 0.0
    assert float(np.min(kin.min_moving_coll_geom_z_tw)) >= -0.025
    assert "warp" not in sys.modules
    assert "mujoco_warp" not in sys.modules


def test_14_contract_v2_json_validates_strictly_if_present() -> None:
    """Validate the generated Stage 4 Contract v2 JSON against all strict Pydantic cell/edge/DAG invariants."""
    import json

    cpath = pathlib.Path("/home/corvis/scratch/navprobe-stage4/assets/stage4_contract_v2.json")
    if not cpath.is_file():
        pytest.skip("stage4_contract_v2.json not staged on this host")
    raw = json.loads(cpath.read_text(encoding="utf-8"))
    cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    assert len(cells) == 112
    assert len(edges) == 119
    validate_schedule_and_edges(cells, edges)
    strata: dict[str, int] = {}
    for e in edges:
        strata[e.stratum] = strata.get(e.stratum, 0) + 1
    assert strata == {
        "within_stack_repeatability": 39,
        "within_stack_baseline_drift_screen": 6,
        "within_stack_w_vs_pr": 18,
        "combined_stack_cross_version": 6,
        "single_factor_cross_version": 18,
        "none_nondeterministic_control": 14,
        "observational_cross_driver_sku": 6,
        "observational_same_driver_cross_arch_cu12": 3,
        "observational_cross_driver_sku_vs_archived_hpc3": 9,
    }
