"""CPU-only counterexample and contract-invariant unit tests for Stage 4 (ZERO GPU/CUDA/Warp imports)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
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
from pydantic import ValidationError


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
        input_bundle_sha256=sha, watchdog_timeout_s=600,
        cache_cohort_id="S0_BASE", cache_role="cohort_first_empty",
    )
    c_int = Stage4CellSpec(
        execution_order=1, execution_phase="phase1b_diphtheria_interventions",
        cell_id="S2_WARP119__g1_n9_s0_100__ALL_W__r0", stack_id="S2_WARP119", host="diphtheria",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=600,
        cache_cohort_id="S2_WARP119", cache_role="cohort_first_empty",
    )
    c_drift = Stage4CellSpec(
        execution_order=2, execution_phase="phase1c_diphtheria_post_intervention_drift_screen",
        cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", stack_id="S0_BASE", host="diphtheria",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r2_drift",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=600,
        cache_cohort_id="S0_BASE_r2_drift", cache_role="cohort_first_empty",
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
        f"{dem_lim.gpu_uuid}, 1500, 9000, 45, 90.0, 10, 4000, 20126, 450, 24576",
        dem_lim.gpu_uuid, "2026-12-13T00:00:00Z",
    )
    assert tel_ok.telemetry_ok and tel_ok.mem_reserved_mib == 450.0
    v_ok = evaluate_dual_vram_guard(
        limits=dem_lim, phase="post_cell", telemetry=tel_ok,
        wp_pool_highwater_mib=1200.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
    )
    assert v_ok.passed

    # Breach demure 14 GiB total device cap even if Warp pool is tiny!
    tel_breach = parse_nvidia_smi_csv(
        f"{dem_lim.gpu_uuid}, 1500, 9000, 45, 90.0, 10, 15000, 9126, 450, 24576",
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

    # Isolated cache check requires run+host+cohort layout under scratch_root/caches and empty start on cohort_first_empty
    xdg = tmp_path / "caches" / "run1" / "demure" / "OBS_DEMURE_S0" / "xdg"
    cuda = tmp_path / "caches" / "run1" / "demure" / "OBS_DEMURE_S0" / "cuda"
    xdg.mkdir(parents=True)
    cuda.mkdir(parents=True)
    verify_isolated_cell_caches(
        {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
        scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
    )
    (xdg / "stale.bin").write_bytes(b"1")
    with pytest.raises(ValueError, match="must start empty"):
        verify_isolated_cell_caches(
            {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
            scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
        )
    # cohort_reuse accepts populated cohort dir and returns leaf count + canonical SHA-256
    _, _, xn, cn, xsha, _csha, rid = verify_isolated_cell_caches(
        {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
        scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_reuse",
    )
    assert xn == 1 and cn == 0 and len(xsha) == 64 and rid == "run1"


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


def test_14_contract_v5_2_3_json_validates_strictly_if_present() -> None:
    """Validate the generated Stage 4 Contract v5.2.3 JSON against all strict Pydantic cell/edge/DAG/cohort/stack-pin invariants."""
    import json

    from navprobe_stage4.preflight import extract_expected_stack_pins

    cpath = pathlib.Path("/home/corvis/scratch/navprobe-stage4/assets/stage4_contract_v5_2_3.json")
    if not cpath.is_file():
        pytest.skip("stage4_contract_v5_2_3.json not staged on this host")
    raw = json.loads(cpath.read_text(encoding="utf-8"))
    cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    assert len(cells) == 112
    assert len(edges) == 119
    validate_schedule_and_edges(cells, edges)
    cohorts = {c.cache_cohort_id for c in cells}
    assert cohorts == {
        "S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201", "S4_MJW401", "S0_BASE_r2_drift",
        "OBS_DEMURE_S0", "OBS_LAVENDER_S0",
    }
    assert all(c.watchdog_timeout_s == 600 for c in cells if c.scene_key == "g1_n9_s0_100")
    assert sum(1 for c in cells if c.cache_role == "cohort_first_empty") == 8
    for sid in ("S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201", "S4_MJW401", "OBS_DEMURE_S0", "OBS_LAVENDER_S0"):
        pins = extract_expected_stack_pins(raw, sid)
        assert pins.stack_id == sid
        assert len(pins.expected_distributions) >= 21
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


def test_15_real_warp_wheel_kernel_construction_without_gpu() -> None:
    """Real no-GPU Warp kernel construction across all 4 supported Warp venvs (CUDA_VISIBLE_DEVICES='', zero wp.init())."""
    import subprocess

    assert "warp" not in sys.modules
    assert "navprobe_stage4.wheel_kernel" not in sys.modules

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    venvs_root = pathlib.Path("/home/corvis/scratch/navprobe-stage4/venvs")
    if not (venvs_root / "S0_BASE/bin/python").is_file():
        pytest.skip("Isolated Warp venvs not present on this host")

    probe = (
        "import inspect, warp as wp; "
        "from warp._src import context as wp_ctx; "
        "from navprobe_stage4.wheel_kernel import accumulate_error_impl, accumulate_error_wp_kernel; "
        "assert wp_ctx.runtime is None, 'wp.init() must NOT be called'; "
        "assert isinstance(accumulate_error_wp_kernel, wp.Kernel); "
        "arg_types = accumulate_error_wp_kernel.adj.arg_types; "
        "assert set(arg_types.keys()) == {'ov_buf', 'step_err'}; "
        "assert 'int32' in str(arg_types['ov_buf']) and 'int32' in str(arg_types['step_err']); "
        "ann = inspect.get_annotations(accumulate_error_impl, eval_str=True); "
        "assert set(ann.keys()) == {'ov_buf', 'step_err', 'return'}; "
        "print('OK', wp.__version__)"
    )
    for sid in ("S0_BASE", "S1_CU13", "S2_WARP119", "S3_WARP1201"):
        py = venvs_root / sid / "bin" / "python"
        res = subprocess.run(
            [str(py), "-c", probe],
            env={"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(src_dir), "PATH": "/usr/bin:/bin"},
            capture_output=True, text=True, timeout=30, check=True,
        )
        assert res.stdout.strip().startswith("OK "), f"{sid}: unexpected output {res.stdout!r}"
    assert "warp" not in sys.modules


def test_16_shared_host_deadline_and_inflight_vram_termination(tmp_path: pathlib.Path) -> None:
    """Real subprocess tests for shared host wall-clock deadline clamping AND in-flight VRAM cap termination."""
    import time

    from navprobe_stage4.orchestrator import run_cell_with_guards
    from navprobe_stage4.schema import GpuTelemetrySnapshot

    sha = "b" * 64
    cell = Stage4CellSpec(
        execution_order=0, execution_phase="phase1a_diphtheria_baseline",
        cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r0", stack_id="S0_BASE", host="demure",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256=sha, watchdog_timeout_s=600,
        cache_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
    )
    limits = limits_for_host("demure")
    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=9000, temp_c=40, power_w=50.0, gpu_util_pct=5,
        mem_used_mib=2000.0, mem_free_mib=22000.0, mem_total_mib=24576.0, telemetry_ok=True,
    )
    out1 = tmp_path / "out_deadline"
    rc1, t_rec, v_rec = run_cell_with_guards(
        cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
        expected_harness_manifest_sha256="c" * 64,
        scratch_root=tmp_path / "scratch1", assets_root=tmp_path, out_dir=out1,
        cache_run_id="run_test16_a",
        host_deadline_monotonic=time.monotonic() + 0.4,
        poll_interval_s=0.05,
        telemetry_fn=lambda _u, _t: ok_tel,
        cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    assert rc1 != 0 and t_rec is not None and v_rec is None
    assert t_rec.timeout_reason == "host_wall_cap"
    assert t_rec.effective_timeout_s < 1.0
    assert (out1 / f"{cell.cell_id}_timeout_receipt.json").is_file()

    # In-flight VRAM cap breach terminates sleeping child and writes Stage4VramStopReceipt
    breach_tel = ok_tel.model_copy(update={"mem_used_mib": 15000.0, "mem_free_mib": 9576.0})
    out2 = tmp_path / "out_vram"
    rc2, t_rec2, v_rec2 = run_cell_with_guards(
        cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
        contract_path=tmp_path / "c.json", expected_contract_sha256=sha,
        harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
        expected_harness_manifest_sha256="c" * 64,
        scratch_root=tmp_path / "scratch2", assets_root=tmp_path, out_dir=out2,
        cache_run_id="run_test16_b",
        host_deadline_monotonic=time.monotonic() + 30.0,
        poll_interval_s=0.05,
        telemetry_fn=lambda _u, _t: breach_tel,
        cmd_override=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    assert rc2 != 0 and t_rec2 is None and v_rec2 is not None
    assert v_rec2.stop_reason == "vram_cap_exceeded"
    assert v_rec2.observed_mem_used_mib == 15000.0
    assert v_rec2.max_total_device_used_mib == 14336.0
    assert (out2 / f"{cell.cell_id}_vram_stop_receipt.json").is_file()


def test_17_strict_raw_dtype_no_float64_collapse_and_no_silent_id_intersection(tmp_path: pathlib.Path) -> None:
    """Codex counterexample: float64 1.0 vs 1+2^-30 MUST raise ValueError (no cast); mismatched logical IDs MUST raise."""
    from navprobe_stage4.compare import FloatInputArray
    from navprobe_stage4.preflight import load_trace_npz_strict

    a = _zero_trace(n_frames=3, nworld=2)
    b = _zero_trace(n_frames=3, nworld=2)
    # Distinct float64 values that would collapse to identical float32 if cast!
    f64_a = np.ones((3, 2, 50), dtype=np.float64)
    f64_b = np.full((3, 2, 50), 1.0 + (2.0 ** -30), dtype=np.float64)
    assert np.array_equal(f64_a.astype(np.float32), f64_b.astype(np.float32))
    bad_fields_a: dict[str, FloatInputArray] = dict(a)
    bad_fields_b: dict[str, FloatInputArray] = dict(b)
    bad_fields_a["qpos"] = f64_a
    bad_fields_b["qpos"] = f64_b
    with pytest.raises(ValueError, match="expected strict <f4"):
        compare_traces_raw_u32(
            fields_a=bad_fields_a, fields_b=bad_fields_b,
            logical_env_ids_a=(0, 1), logical_env_ids_b=(0, 1),
        )

    # Mismatched logical_env_ids MUST fail instead of silently intersecting
    with pytest.raises(ValueError, match="Mismatched logical_env_ids"):
        compare_traces_raw_u32(
            fields_a=a, fields_b=b, logical_env_ids_a=(0, 1), logical_env_ids_b=(0, 2)
        )

    # On-disk NPZ with float64 qpos or truncated frame count MUST be rejected by load_trace_npz_strict
    npz_bad_dtype = tmp_path / "bad_dtype.npz"
    dims = SCENE_DIMS["unitree_g1_with_hands"]
    np.savez(
        str(npz_bad_dtype),
        qpos=f64_a, qvel=a["qvel"], qacc=a["qacc"], qfrc_smooth=a["qfrc_smooth"],
        qfrc_constraint=a["qfrc_constraint"], qacc_warmstart=a["qacc_warmstart"], sensordata=a["sensordata"],
        logical_env_ids=np.array([0, 1], dtype=np.dtype("<i4")),
        applied_ctrl_seq=np.zeros((2, 2, dims["nu"]), dtype=np.dtype("<f4")),
        mj_overflow_per_step=np.zeros((2,), dtype=np.dtype("<i4")),
        warp_error_per_step=np.zeros((2,), dtype=np.dtype("<i4")),
        nefc_per_step=np.zeros((2, 2), dtype=np.dtype("<i4")),
        nacon_per_step=np.zeros((2,), dtype=np.dtype("<i4")),
        contact_offsets=np.array([0, 0, 0], dtype=np.dtype("<i4")),
        contact_worldid_flat=np.zeros((0,), dtype=np.dtype("<i4")),
        contact_geom_flat=np.zeros((0, 2), dtype=np.dtype("<i4")),
        body_com_z_kin=np.ones((3, 2, dims["nbody"] - 1), dtype=np.dtype("<f8")),
        min_moving_coll_geom_z_tw=np.ones((3, 2), dtype=np.dtype("<f8")),
    )
    with pytest.raises(ValueError, match="qpos bad dtype/shape"):
        load_trace_npz_strict(npz_bad_dtype, scene="unitree_g1_with_hands", expected_steps=2, expected_nworld=2)


def test_18_preflight_source_origin_and_runtime_assertions_fail_closed(tmp_path: pathlib.Path) -> None:
    """Modified source file, hijacked module origin, missing NVRTC, or wrong toolkit MUST fail closed."""
    import hashlib

    from navprobe_stage4.preflight import (
        verify_imported_module_under_root,
        verify_live_runtime_assertions,
        verify_staged_harness_manifest,
    )
    from navprobe_stage4.schema import ExpectedStackPins

    f = tmp_path / "src" / "a.py"
    f.parent.mkdir(parents=True)
    f.write_text("x = 1\n", encoding="utf-8")
    good_sha = hashlib.sha256(f.read_bytes()).hexdigest()
    man = tmp_path / "manifest.txt"
    man.write_text(f"{good_sha}  src/a.py\n", encoding="utf-8")
    verify_staged_harness_manifest(harness_root=tmp_path, manifest_path=man)

    f.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify_staged_harness_manifest(harness_root=tmp_path, manifest_path=man)

    with pytest.raises(RuntimeError, match="outside expected root"):
        verify_imported_module_under_root("/tmp/hijacked/navprobe_stage4/__init__.py", tmp_path / "src", "navprobe_stage4")

    pins = ExpectedStackPins(
        stack_id="S0_BASE", host="diphtheria", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
        gpu_arch="sm_86", driver_version="615.78.08", python_version="3.12.15",
        warp_version="1.20.0+cu12", warp_so_sha256="a" * 64, warp_clang_so_sha256="b" * 64,
        static_wp_cuda_toolkit_version=12090, mujoco_warp_version="4.1.0",
        mujoco_version="4.1.0", numpy_version="2.5.5", overlay_so_staged_rel=None,
        overlay_so_sha256=None, expected_installed_tree_sha256="c" * 64,
        expected_distributions={"warp-lang": "1.20.0+cu12"},
    )
    with pytest.raises(RuntimeError, match="NVRTC version unavailable"):
        verify_live_runtime_assertions(
            pins=pins, live_gpu_uuid=pins.gpu_uuid, live_gpu_arch="sm_86", live_driver_version="615.78.08",
            live_toolkit_version=12090, live_nvrtc_version="unavailable",
            loaded_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
        )
    with pytest.raises(RuntimeError, match="wp_cuda_toolkit_version"):
        verify_live_runtime_assertions(
            pins=pins, live_gpu_uuid=pins.gpu_uuid, live_gpu_arch="sm_86", live_driver_version="615.78.08",
            live_toolkit_version=13040, live_nvrtc_version="13.4",
            loaded_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
        )


def test_19_eval_matrix_real_disk_packets_and_nonzero_exit(tmp_path: pathlib.Path) -> None:
    """Real disk packets: valid packet exits 0; corrupted trace hash, failed witness, or stop-edge diff exits nonzero."""
    import hashlib
    import json

    from navprobe_stage4.eval_matrix import main as eval_main
    from navprobe_stage4.preflight import (
        extract_expected_stack_pins,
        verify_live_cell_record_and_artifacts,
    )
    from navprobe_stage4.schema import (
        EMPTY_CACHE_TREE_SHA256,
        PINNED_SCENE_CLOSURE_SHA256,
        CacheRoleId,
        ExecutionPhaseId,
        GpuTelemetrySnapshot,
        PhysicalWitnessVerdict,
        RepeatId,
        RuntimeProvenanceRecord,
        StackId,
        Stage4CellRecord,
        Stage4PreflightReceipt,
        VramGuardVerdict,
    )
    from navprobe_stage4.witness import (
        LoadedFrozenInputs,
        compute_final_seven_field_sha256,
    )

    dims = SCENE_DIMS["unitree_g1_with_hands"]
    steps, nworld = 100, 9
    assets = tmp_path / "assets"
    (assets / "frozen_inputs").mkdir(parents=True)
    bundle_p = assets / "frozen_inputs/g1.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bundle_p), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    bundle_sha = hashlib.sha256(bundle_p.read_bytes()).hexdigest()
    expected_inputs = LoadedFrozenInputs(
        qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq,
        logical_env_ids=tuple(range(nworld)), bundle_sha256=bundle_sha,
    )

    def _make_cell(
        order: int, phase: ExecutionPhaseId, cid: str, sid: StackId, rep: RepeatId, cohort: str, role: CacheRoleId
    ) -> Stage4CellSpec:
        return Stage4CellSpec(
            execution_order=order, execution_phase=phase,
            cell_id=cid, stack_id=sid,
            host="diphtheria", scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
            nworld=nworld, steps=steps, nconmax=128, njmax=512, variant="ALL_W", repeat=rep,
            witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id=cohort, cache_role=role,
        )

    c0 = _make_cell(0, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r0", "S0_BASE", "r0", "S0_BASE", "cohort_first_empty")
    c1 = _make_cell(1, "phase1a_diphtheria_baseline", "S0_BASE__g1_n9_s0_100__ALL_W__r1", "S0_BASE", "r1", "S0_BASE", "cohort_reuse")
    c2 = _make_cell(2, "phase1b_diphtheria_interventions", "S2_WARP119__g1_n9_s0_100__ALL_W__r0", "S2_WARP119", "r0", "S2_WARP119", "cohort_first_empty")
    c3 = _make_cell(3, "phase1c_diphtheria_post_intervention_drift_screen", "S0_BASE__g1_n9_s0_100__ALL_W__r2_drift", "S0_BASE", "r2_drift", "S0_BASE_r2_drift", "cohort_first_empty")
    edge_rep = Stage4EdgeSpec(
        edge_id="within_rep__S0_BASE__g1_n9_s0_100__ALL_W__r0_vs_r1",
        stratum="within_stack_repeatability", cell_a=c0.cell_id, cell_b=c1.cell_id,
        expect_exact_match=True, triggers_stop_on_diff=True,
    )

    def _stack_def(sid: str, wver: str) -> dict[str, object]:
        return {
            "stack_id": sid, "host": "diphtheria", "gpu_uuid": "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            "gpu_arch": "sm_86", "driver_version": "615.78.08", "python_version": "3.12.15",
            "warp_version": wver, "mujoco_warp_version": "4.1.0",
            "venv_installed_tree_sha256": "e" * 64, "overlay_so_staged_rel": None, "overlay_so_sha256": None,
            "warp_pins": {
                "warp_so_sha256": "f" * 64, "warp_clang_so_sha256": "1" * 64, "static_wp_cuda_toolkit_version": 12090,
            },
        }

    common_19 = [{"package": "mujoco", "version": "4.1.0"}, {"package": "numpy", "version": "2.5.5"}] + [
        {"package": f"dep-{i:02d}", "version": "1.0.0"} for i in range(17)
    ]
    contract_raw: dict[str, object] = {
        "common_transitive_wheels_19": common_19,
        "stacks": [_stack_def("S0_BASE", "1.20.0+cu12"), _stack_def("S2_WARP119", "1.19.0+cu12")],
        "planned_cells": [c.model_dump() for c in (c0, c1, c2, c3)],
        "planned_edges": [edge_rep.model_dump()],
    }
    contract_p = tmp_path / "contract.json"
    contract_p.write_text(json.dumps(contract_raw), encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()
    m_sha = "d" * 64

    run_dir = tmp_path / "runs" / "diphtheria"
    run_dir.mkdir(parents=True)
    st_11 = _zero_eleven_state(nworld=nworld)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="unitree_g1_with_hands", nworld=nworld)

    def _write_cell_artifacts(cell: Stage4CellSpec, qpos_bump: float = 0.0, phys_passed: bool = True) -> Stage4CellRecord:
        tr_fields = _zero_trace(n_frames=steps + 1, nworld=nworld)
        if qpos_bump != 0.0:
            tr_fields["qpos"][1, 0, 0] = np.float32(qpos_bump)
        tr_p = run_dir / f"{cell.cell_id}_trace.npz"
        np.savez(
            str(tr_p),
            qpos=tr_fields["qpos"], qvel=tr_fields["qvel"], qacc=tr_fields["qacc"],
            qfrc_smooth=tr_fields["qfrc_smooth"], qfrc_constraint=tr_fields["qfrc_constraint"],
            qacc_warmstart=tr_fields["qacc_warmstart"], sensordata=tr_fields["sensordata"],
            logical_env_ids=lids, applied_ctrl_seq=ctrl_seq,
            mj_overflow_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            warp_error_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            nefc_per_step=np.zeros((steps, nworld), dtype=np.dtype("<i4")),
            nacon_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
            contact_offsets=np.zeros((steps + 1,), dtype=np.dtype("<i4")),
            contact_worldid_flat=np.zeros((0,), dtype=np.dtype("<i4")),
            contact_geom_flat=np.zeros((0, 2), dtype=np.dtype("<i4")),
            body_com_z_kin=np.ones((steps + 1, nworld, dims["nbody"] - 1), dtype=np.dtype("<f8")),
            min_moving_coll_geom_z_tw=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
        )
        t0_p = run_dir / f"{cell.cell_id}_t0_state.npz"
        np.savez(
            str(t0_p),
            pre_qpos=st_11["qpos"], pre_qvel=st_11["qvel"], pre_qacc=st_11["qacc"],
            pre_qfrc_smooth=st_11["qfrc_smooth"], pre_qfrc_constraint=st_11["qfrc_constraint"],
            pre_qacc_warmstart=st_11["qacc_warmstart"], pre_ctrl=st_11["ctrl"],
            pre_time=st_11["time"], pre_qfrc_applied=st_11["qfrc_applied"],
            pre_xfrc_applied=st_11["xfrc_applied"], pre_sensordata=st_11["sensordata"],
            post_qpos=st_11["qpos"], post_qvel=st_11["qvel"], post_qacc=st_11["qacc"],
            post_qfrc_smooth=st_11["qfrc_smooth"], post_qfrc_constraint=st_11["qfrc_constraint"],
            post_qacc_warmstart=st_11["qacc_warmstart"], post_ctrl=st_11["ctrl"],
            post_time=st_11["time"], post_qfrc_applied=st_11["qfrc_applied"],
            post_xfrc_applied=st_11["xfrc_applied"], post_sensordata=st_11["sensordata"],
        )
        wver = "1.20.0+cu12" if cell.stack_id == "S0_BASE" else "1.19.0+cu12"
        pre_rec = Stage4PreflightReceipt(
            cell_id=cell.cell_id, stack_id=cell.stack_id, host=cell.host, contract_sha256=c_sha,
            harness_source_manifest_sha256=m_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
            python_version="3.12.15", python_executable="/venv/bin/python", installed_tree_sha256="e" * 64,
            installed_distribution_count=21, warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
            overlay_so_sha256=None, verified_utc_iso="2026-12-13T00:00:00Z",
        )
        pre_p = run_dir / f"{cell.cell_id}_preflight_receipt.json"
        pre_p.write_text(pre_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tel = GpuTelemetrySnapshot(
            captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
            mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
        )
        vg = VramGuardVerdict(
            passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
            total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
            wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
        )
        from navprobe_stage4.cache_audit import persist_cache_snapshot

        empty_dir = tmp_path / "empty_cache_dir"
        empty_dir.mkdir(exist_ok=True)
        pre_x = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_xdg_leaves.tsv")
        pre_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_cuda_leaves.tsv")
        post_x = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_xdg_leaves.tsv")
        post_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_cuda_leaves.tsv")
        persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_xdg_leaves.tsv")
        persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_cuda_leaves.tsv")
        rec = Stage4CellRecord(
            cell_id=cell.cell_id, execution_order=cell.execution_order, execution_phase=cell.execution_phase,
            stack_id=cell.stack_id, host=cell.host, scene_key=cell.scene_key, scene=cell.scene,
            window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant, repeat=cell.repeat,
            process_uuid="u", pid=123, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
            elapsed_wall_s=1.0, compile_and_capture_wall_s=0.5, rollout_wall_s=0.5,
            input_bundle_sha256=bundle_sha, scene_closure_sha256=PINNED_SCENE_CLOSURE_SHA256,
            contract_sha256=c_sha, harness_source_manifest_sha256=m_sha,
            preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=hashlib.sha256(pre_p.read_bytes()).hexdigest(),
            cache_run_id="run_diphtheria_test19", cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
            xdg_cache_home=f"/scratch/caches/run_diphtheria_test19/{cell.host}/{cell.cache_cohort_id}/xdg",
            cuda_cache_path=f"/scratch/caches/run_diphtheria_test19/{cell.host}/{cell.cache_cohort_id}/cuda",
            xdg_cache_init_entries=pre_x.entries, cuda_cache_init_entries=pre_c.entries,
            xdg_cache_pre_sha256=pre_x.tree_sha256, cuda_cache_pre_sha256=pre_c.tree_sha256,
            xdg_cache_pre_manifest_rel=pre_x.manifest_rel, cuda_cache_pre_manifest_rel=pre_c.manifest_rel,
            xdg_cache_post_entries=post_x.entries, cuda_cache_post_entries=post_c.entries,
            xdg_cache_post_sha256=post_x.tree_sha256, cuda_cache_post_sha256=post_c.tree_sha256,
            xdg_cache_post_manifest_rel=post_x.manifest_rel, cuda_cache_post_manifest_rel=post_c.manifest_rel,
            trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
            t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
            t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
            t0_restore_matched=True, final_seven_field_sha256=compute_final_seven_field_sha256(tr_fields),
            step_cursor=steps, mj_overflow_union=0, warp_error_union=0, all_finite=True,
            runtime_provenance=RuntimeProvenanceRecord(
                python_executable="/venv/bin/python", python_version="3.12.15", hostname="diphtheria",
                gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4", gpu_name="RTX A2000", gpu_arch="sm_86",
                driver_version="615.78.08", warp_version=wver, warp_cuda_toolkit_version=12090,
                warp_nvrtc_version="12.9", warp_config_mode="release", warp_config_enable_backward=False,
                warp_config_verify_cuda=False, mujoco_version="4.1.0", mujoco_warp_version="4.1.0",
                numpy_version="2.5.5", loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
                overlay_so_sha256=None, overlay_abi_version=None, effective_model_options_sha256="2" * 64,
                effective_model_options={"timestep": 0.002},
            ),
            physical_witness=PhysicalWitnessVerdict(
                passed=phys_passed, scene="unitree_g1_with_hands", witness_scope="floor_com_and_contact",
                all_finite=True, min_body_com_z_m=0.5, min_moving_coll_geom_z_m=0.01, min_world_cum_contacts=10,
                errors=() if phys_passed else ("floor_breach",),
            ),
            telemetry_pre=tel, telemetry_post=tel, vram_pre=vg, vram_post=vg,
            passed=phys_passed, failure_reason="" if phys_passed else "physical_witness_failed",
        )
        (run_dir / f"{cell.cell_id}_record.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return rec

    chain_rows = []
    for c in (c0, c1, c2, c3):
        _write_cell_artifacts(c)
        chain_rows.append({
            "execution_order": c.execution_order, "cell_id": c.cell_id, "cache_run_id": "run_diphtheria_test19",
            "cache_cohort_id": c.cache_cohort_id, "cache_role": c.cache_role,
            "pre_xdg_entries": 0, "pre_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "pre_xdg_manifest_rel": f"cache_manifests/{c.cell_id}_worker_pre_xdg_leaves.tsv",
            "pre_cuda_entries": 0, "pre_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "pre_cuda_manifest_rel": f"cache_manifests/{c.cell_id}_worker_pre_cuda_leaves.tsv",
            "post_exit_xdg_entries": 0, "post_exit_xdg_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_xdg_manifest_rel": f"cache_manifests/{c.cell_id}_orch_post_exit_xdg_leaves.tsv",
            "post_exit_cuda_entries": 0, "post_exit_cuda_sha256": EMPTY_CACHE_TREE_SHA256, "post_exit_cuda_manifest_rel": f"cache_manifests/{c.cell_id}_orch_post_exit_cuda_leaves.tsv",
        })
    (run_dir / "host_preflight_diphtheria.json").write_text(json.dumps({
        "host": "diphtheria", "contract_sha256": c_sha, "cache_run_id": "run_diphtheria_test19", "planned_cell_count": 4,
    }), encoding="utf-8")
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain_rows), encoding="utf-8")
    out_verdicts = tmp_path / "verdicts.json"
    eval_argv = [
        "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
        "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets), "--out", str(out_verdicts),
    ]
    assert eval_main(eval_argv) == 0

    # 1) Required within-stack repeatability diff -> CLI MUST return nonzero (2)!
    _write_cell_artifacts(c1, qpos_bump=1.0)
    assert eval_main(eval_argv) == 2

    pins_s0 = extract_expected_stack_pins(contract_raw, "S0_BASE")
    # 2) Failed physical witness on cell -> verify_live_cell_record_and_artifacts rejects!
    bad_rec = _write_cell_artifacts(c1, qpos_bump=0.0, phys_passed=False)
    with pytest.raises(ValueError, match="failed execution health gate"):
        verify_live_cell_record_and_artifacts(
            cell=c1, pins=pins_s0, expected_contract_sha256=c_sha, expected_harness_manifest_sha256=m_sha,
            record=bad_rec, cell_dir=run_dir, expected_inputs=expected_inputs,
        )

    # 3) Corrupted live trace digest on disk -> verify_live_cell_record_and_artifacts rejects!
    good_rec = _write_cell_artifacts(c1, qpos_bump=0.0, phys_passed=True)
    (run_dir / good_rec.trace_npz_rel).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Trace NPZ SHA-256 mismatch"):
        verify_live_cell_record_and_artifacts(
            cell=c1, pins=pins_s0, expected_contract_sha256=c_sha, expected_harness_manifest_sha256=m_sha,
            record=good_rec, cell_dir=run_dir, expected_inputs=expected_inputs,
        )
