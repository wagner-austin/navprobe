"""CPU-only counterexample and contract-invariant unit tests for Stage 4 (ZERO GPU/CUDA/Warp imports)."""

from __future__ import annotations

import pathlib
import signal
import sys

import numpy as np
import pytest
from navprobe_harness.cache_store import verify_isolated_caches
from navprobe_harness.gpu_host import exclusive_gpu_lock
from navprobe_stage4.compare import (
    Int32Array,
    compare_contact_multisets_csr,
    compare_traces_raw_u32,
    compute_float32_ulp_distance,
)
from navprobe_stage4.guards import (
    evaluate_dual_vram_guard,
    limits_for_host,
    parse_nvidia_smi_csv,
    validate_schedule_and_edges,
)
from navprobe_stage4.schema import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_DIMS,
    SCENE_FIELD_DIMS,
    SHARPA_EXPECTED_TACTILE_SENSOR_DIMS,
    TRACKED_SEVEN_FIELDS,
    GpuTelemetrySnapshot,
    HostVramLimits,
    Stage4CellSpec,
    Stage4EdgeSpec,
)
from navprobe_stage4.witness import (
    KinematicWitnessArrays,
    compute_eleven_field_state_sha256,
    evaluate_physical_witness,
    verify_eleven_field_restore_exact,
)
from process_group_fixtures import SurvivorProbe
from pydantic import ValidationError
from stage4_trace_fixtures import zero_eleven_state, zero_trace


def test_01_single_bit_mutation_detected() -> None:
    """Counterexample 1: flipping 1 LSB in one float32 word is caught and localized exactly."""
    a = zero_trace(n_frames=4, nworld=2)
    b = zero_trace(n_frames=4, nworld=2)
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
    a = zero_trace(n_frames=3, nworld=1)
    b = zero_trace(n_frames=3, nworld=1)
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
    a = zero_trace(n_frames=2, nworld=1)
    b = zero_trace(n_frames=2, nworld=1)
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
    a = zero_trace(n_frames=3, nworld=3)
    b = zero_trace(n_frames=3, nworld=3)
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
    pre = zero_eleven_state(nworld=1)
    post = zero_eleven_state(nworld=1)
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
    with (
        exclusive_gpu_lock(tmp_path / "locks", dem_lim.gpu_uuid),
        pytest.raises(RuntimeError, match="already locked"),
        exclusive_gpu_lock(tmp_path / "locks", dem_lim.gpu_uuid),
    ):
        pass

    # Isolated cache check requires run+host+cohort layout under scratch_root/caches and empty start on cohort_first_empty
    xdg = tmp_path / "caches" / "run1" / "demure" / "OBS_DEMURE_S0" / "xdg"
    cuda = tmp_path / "caches" / "run1" / "demure" / "OBS_DEMURE_S0" / "cuda"
    xdg.mkdir(parents=True)
    cuda.mkdir(parents=True)
    verify_isolated_caches(
        {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
        scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
    )
    (xdg / "stale.bin").write_bytes(b"1")
    with pytest.raises(ValueError, match="must start empty"):
        verify_isolated_caches(
            {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
            scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
        )
    # cohort_reuse accepts populated cohort dir and returns leaf count + canonical SHA-256
    _, _, xn, cn, xsha, _csha, rid = verify_isolated_caches(
        {"XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda)},
        scratch_root=tmp_path, expected_host="demure", expected_cohort_id="OBS_DEMURE_S0", cache_role="cohort_reuse",
    )
    assert xn == 1 and cn == 0 and len(xsha) == 64 and rid == "run1"


def test_12_zero_gpu_or_warp_modules_imported_during_cpu_tests() -> None:
    """Confirm CPU test suite never imported warp or mujoco_warp."""
    assert "warp" not in sys.modules
    assert "mujoco_warp" not in sys.modules


def test_13_scene_closure_frozen_inputs_and_cpu_kinematics_witness(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify scene closure, frozen input bundle loading, and CPU kinematic witness replay without staged host paths."""
    import hashlib
    import types

    from navprobe_harness.scene_closure import (
        SceneClosureManifest,
        SceneSourcePin,
        verify_scene_closure,
    )
    from navprobe_stage4.frozen_inputs import verify_and_load_frozen_input_bundle
    from navprobe_stage4.witness import (
        GEOM_BOX,
        GEOM_CAPSULE,
        GEOM_CYLINDER,
        GEOM_ELLIPSOID,
        GEOM_MESH,
        GEOM_PLANE,
        GEOM_SPHERE,
        SCENE_XML_REL,
        compute_cpu_kinematic_witnesses,
    )

    scenes_root = tmp_path / "scenes_root"
    xml_path = scenes_root / SCENE_XML_REL["sharpa_wave"]
    xml_path.parent.mkdir(parents=True)
    xml_path.write_text("<mujoco model='sharpa_stub'/>\n", encoding="utf-8")
    rel_under_scenes = SCENE_XML_REL["sharpa_wave"].removeprefix("scenes/")
    xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    manifest_p = tmp_path / "scene_closure_manifest.json"
    manifest = SceneClosureManifest(
        schema_version=1,
        generated_utc="2026-12-13T00:00:00Z",
        pins={"sharpa": SceneSourcePin(repo="sharpa_stub", commit="0" * 40, subtree="benchmarks/sharpa_wave")},
        file_count=1,
        files_sha256={rel_under_scenes: xml_sha},
    )
    manifest_p.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
    assert verify_scene_closure(scenes_root, manifest_p, expected_sha256=manifest_sha, expected_file_count=1) == (manifest_sha, 1)

    dims = SCENE_DIMS["sharpa_wave"]
    bundle_p = tmp_path / "sharpa_n1.npz"
    qpos0 = np.zeros((1, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((1, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((2, 1, dims["nu"]), dtype=np.dtype("<f4"))
    np.savez(str(bundle_p), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=np.array([0], dtype=np.dtype("<i4")))
    bundle_sha = hashlib.sha256(bundle_p.read_bytes()).hexdigest()
    inp = verify_and_load_frozen_input_bundle(bundle_p, bundle_sha, scene="sharpa_wave", nworld=1, steps=2)
    assert inp.bundle_sha256 == bundle_sha and inp.logical_env_ids == (0,)

    class _FakeMjModel:
        nq = dims["nq"]
        nbody = 3
        ngeom = 7
        nsensor = 5
        geom_bodyid = np.array([0, 1, 1, 1, 2, 2, 2], dtype=np.int32)
        geom_contype = np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.int32)
        geom_conaffinity = np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.int32)
        geom_type = np.array([GEOM_PLANE, GEOM_SPHERE, GEOM_CAPSULE, GEOM_BOX, GEOM_CYLINDER, GEOM_ELLIPSOID, GEOM_MESH], dtype=np.int32)
        geom_size = np.array(
            [[0, 0, 0], [0.02, 0, 0], [0.01, 0.03, 0], [0.02, 0.02, 0.02], [0.02, 0.04, 0], [0.01, 0.02, 0.03], [0, 0, 0]],
            dtype=np.float64,
        )
        geom_dataid = np.array([-1, -1, -1, -1, -1, -1, 0], dtype=np.int32)
        mesh_vert = np.array([[0.0, 0.0, -0.05], [0.0, 0.0, 0.05]], dtype=np.float64)
        mesh_vertadr = np.array([0], dtype=np.int32)
        mesh_vertnum = np.array([2], dtype=np.int32)
        sensor_adr = np.array([0, 2130, 4269, 6408, 8547], dtype=np.int32)
        sensor_dim = np.array([2130, 2139, 2139, 2139, 2139], dtype=np.int32)
        sensor_cutoff = np.full((5,), 10.0, dtype=np.float64)

        @staticmethod
        def from_xml_path(path: str) -> _FakeMjModel:
            assert pathlib.Path(path) == xml_path
            return _FakeMjModel()

    class _FakeMjData:
        def __init__(self, m: _FakeMjModel) -> None:
            self.qpos = np.zeros((m.nq,), dtype=np.float64)
            self.geom_xpos = np.zeros((m.ngeom, 3), dtype=np.float64)
            self.geom_xpos[:, 2] = 0.25
            self.geom_xmat = np.broadcast_to(np.eye(3, dtype=np.float64).reshape(1, 9), (m.ngeom, 9)).copy()
            self.xipos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.30], [0.0, 0.0, 0.25]], dtype=np.float64)

    class _FakeMujocoModule(types.ModuleType):
        MjModel = _FakeMjModel
        MjData = _FakeMjData
        mjtObj = types.SimpleNamespace(mjOBJ_BODY=1)

        @staticmethod
        def mj_kinematics(_m: object, _d: object) -> None:
            return None

        @staticmethod
        def mj_comPos(_m: object, _d: object) -> None:
            return None

        @staticmethod
        def mj_name2id(_m: object, _obj: object, name: str) -> int:
            return 2 if name == "mug" else -1

    monkeypatch.setitem(sys.modules, "mujoco", _FakeMujocoModule("mujoco"))

    qpos_2 = np.repeat(inp.qpos0[None, :, :], 2, axis=0)
    kin = compute_cpu_kinematic_witnesses(scenes_root, "sharpa_wave", qpos_2)
    assert kin.body_com_z_kin.shape == (2, 1, 2)
    assert kin.min_moving_coll_geom_z_tw.shape == (2, 1)
    assert kin.mug_bottom_z_kin is not None and kin.mug_bottom_z_kin.shape == (2, 1)
    assert float(np.min(kin.body_com_z_kin)) == pytest.approx(0.25)
    assert float(np.min(kin.mug_bottom_z_kin)) == pytest.approx(0.20)
    assert "warp" not in sys.modules and "mujoco_warp" not in sys.modules


def _guarded_cell() -> tuple[Stage4CellSpec, HostVramLimits, GpuTelemetrySnapshot]:
    """One demure cell, demure's VRAM limits, and a healthy telemetry reading well under the cap."""
    cell = Stage4CellSpec(
        execution_order=0, execution_phase="phase1a_diphtheria_baseline",
        cell_id="S0_BASE__g1_n9_s0_100__ALL_W__r0", stack_id="S0_BASE", host="demure",
        scene_key="g1_n9_s0_100", scene="unitree_g1_with_hands", window="s0_100",
        nworld=9, steps=100, nconmax=128, njmax=512, variant="ALL_W", repeat="r0",
        witness_scope="floor_com_and_contact", input_bundle_rel="frozen_inputs/g1.npz",
        input_bundle_sha256="b" * 64, watchdog_timeout_s=600,
        cache_cohort_id="OBS_DEMURE_S0", cache_role="cohort_first_empty",
    )
    limits = limits_for_host("demure")
    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=limits.gpu_uuid,
        sm_clock_mhz=1000, mem_clock_mhz=9000, temp_c=40, power_w=50.0, gpu_util_pct=5,
        mem_used_mib=2000.0, mem_free_mib=22000.0, mem_total_mib=24576.0, telemetry_ok=True,
    )
    return cell, limits, ok_tel


def test_16_shared_host_deadline_and_inflight_vram_termination(tmp_path: pathlib.Path) -> None:
    """Real subprocess tests for shared host wall-clock deadline clamping AND in-flight VRAM cap termination."""
    import time

    from navprobe_stage4.cell_launch import run_cell_with_guards

    sha = "b" * 64
    cell, limits, ok_tel = _guarded_cell()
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


@pytest.mark.parametrize("mode", ["exit", "hang"])
def test_16b_a_cell_ends_its_worker_whole_group_on_every_exit(tmp_path: pathlib.Path, mode: str) -> None:
    """A child the worker left running ignoring SIGTERM is killed whether the worker exits or the VRAM guard stops it.

    "exit": the worker exits 3 by itself; the cell returns 3 and writes no receipt.
    "hang": the in-flight VRAM cap stops the worker and the receipt records the status reaped.
    """
    import time

    from navprobe_stage4.cell_launch import run_cell_with_guards

    cell, limits, ok_tel = _guarded_cell()
    tel = ok_tel if mode == "exit" else ok_tel.model_copy(update={"mem_used_mib": 15000.0, "mem_free_mib": 9576.0})
    probe = SurvivorProbe(tmp_path)

    def _telemetry(_uuid: str, _timeout_s: float) -> GpuTelemetrySnapshot:
        if mode == "hang":
            probe.survivor_started()  # breach the cap only once the worker's child is running
        return tel

    gone = False
    try:
        rc, t_rec, v_rec = run_cell_with_guards(
            cell=cell, limits=limits, venv_python=pathlib.Path(sys.executable),
            contract_path=tmp_path / "c.json", expected_contract_sha256="b" * 64,
            harness_root=tmp_path, harness_manifest_path=tmp_path / "m.txt",
            expected_harness_manifest_sha256="c" * 64,
            scratch_root=tmp_path / "scratch", assets_root=tmp_path, out_dir=tmp_path / "out",
            cache_run_id=f"run_test16b_{mode}",
            host_deadline_monotonic=time.monotonic() + 60.0,
            poll_interval_s=0.01,
            telemetry_fn=_telemetry,
            cmd_override=probe.argv(mode),
        )
        probe.survivor_started()
        gone = probe.survivor_gone()
        assert gone, "the worker's SIGTERM-ignoring child outlived run_cell_with_guards"
        assert t_rec is None
        if mode == "exit":
            assert (rc, v_rec) == (3, None)
        else:
            assert v_rec is not None and v_rec.stop_reason == "vram_cap_exceeded"
            assert rc == v_rec.exit_code == -signal.SIGTERM
    finally:
        probe.close(survivor_gone=gone)


def test_17_strict_raw_dtype_no_float64_collapse_and_no_silent_id_intersection(tmp_path: pathlib.Path) -> None:
    """Codex counterexample: float64 1.0 vs 1+2^-30 MUST raise ValueError (no cast); mismatched logical IDs MUST raise."""
    from navprobe_stage4.compare import FloatInputArray
    from navprobe_stage4.rollout_io import load_trace_npz_strict

    a = zero_trace(n_frames=3, nworld=2)
    b = zero_trace(n_frames=3, nworld=2)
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


def test_18_preflight_runtime_assertions_fail_closed() -> None:
    """Missing NVRTC or a wrong toolkit MUST fail closed."""
    from navprobe_stage4.preflight import verify_live_runtime_assertions
    from navprobe_stage4.schema import ExpectedStackPins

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


