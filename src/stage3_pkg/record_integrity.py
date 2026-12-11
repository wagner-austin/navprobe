"""Strict fail-closed rollout record integrity validator (V4-1 / R1+R2 / v6)."""

from __future__ import annotations

import pathlib

import mujoco
import numpy as np

from stage3_pkg.artifact_schemas import (
    validate_continuation_npz,
    validate_ctrl_npy,
    validate_host_gpu_metadata,
    validate_seven_field_trace_npz,
)
from stage3_pkg.provenance import replay_isolated_cpu_kinematics, sha256_file
from stage3_pkg.scenes import SCENE_SPECS, TRACKED_SEVEN_FIELDS
from stage3_pkg.schema import (
    EXPECTED_SCENE_CLOSURE_FILE_COUNT,
    PINNED_CUDA_TOOLKIT_VERSION,
    PINNED_HOST_SO_SHA256,
    PINNED_MODEL_OPTIONS_SHA256,
    PINNED_SOFTWARE_STACK,
    REQUIRED_PACKAGES,
    SCENE_EXPECTED_SCHEMAS,
    SCHEMA_VERSION,
    SHARPA_DISTINCT_ACTIVE_TAXELS_MIN,
    SHARPA_MUG_DELTA_LIFT_MIN_M,
    SHARPA_MUG_FLOOR_THRESHOLD_M,
    ApprovedPackagePins,
    RolloutRecord,
)
from stage3_pkg.witnesses import (
    compute_body_bottom_z_series,
    compute_moving_coll_floor_witness,
    count_named_pair_contacts,
    evaluate_g1_witness,
    evaluate_sharpa_witness,
    evaluate_tactile_witness,
    hash_contact_pair_multiset,
    resolve_named_contact_groups,
)


def check_approved_pins_and_vram(
    harness_sha: str,
    contract_sha: str,
    pkg_sha: str,
    closure_sha: str,
    cuda_tk: str,
    vram_ok: bool,
    pins: ApprovedPackagePins,
    prefix: str,
) -> list[str]:
    errs: list[str] = []
    if harness_sha != pins.harness_source_sha256:
        errs.append(f"{prefix}:unapproved_harness_sha")
    if contract_sha != pins.contract_sha256:
        errs.append(f"{prefix}:unapproved_contract_sha")
    if pkg_sha != pins.package_manifest_sha256:
        errs.append(f"{prefix}:unapproved_package_manifest_sha")
    if closure_sha != pins.scene_closure_sha256:
        errs.append(f"{prefix}:unapproved_scene_closure_sha")
    if cuda_tk != PINNED_CUDA_TOOLKIT_VERSION:
        errs.append(f"{prefix}:unapproved_cuda_toolkit:{cuda_tk}")
    if not vram_ok:
        errs.append(f"{prefix}:vram_guard_failed")
    return errs


def verify_record_integrity(
    base_dir: pathlib.Path,
    rec: RolloutRecord,
    approved_pins: ApprovedPackagePins,
    root_dir: pathlib.Path | None = None,
    *,
    require_xml_recompute: bool = True,
) -> list[str]:
    """Strict v6 integrity audit: shared native schemas, pinned model options, CSR contacts, explicit missing-XML rejection."""
    errs: list[str] = []
    sc = SCENE_EXPECTED_SCHEMAS[rec.scene]
    host_short = rec.host.split(".")[0]

    if rec.schema_version != SCHEMA_VERSION:
        errs.append(f"rollout:unexpected_schema_version:{rec.schema_version}!={SCHEMA_VERSION}")
    errs.extend(
        check_approved_pins_and_vram(
            rec.harness_source_sha256,
            rec.contract_sha256,
            rec.package_manifest_sha256,
            rec.scene_closure_sha256,
            rec.cuda_toolkit_version,
            rec.vram_guard.telemetry_ok and rec.vram_guard.guard_passed,
            approved_pins,
            "rollout",
        )
    )
    errs.extend(
        validate_host_gpu_metadata(
            rec.host,
            rec.gpu_name,
            rec.active_gpu_uuid,
            rec.driver_version,
            rec.vram_guard,
            host_short,
            "rollout",
        )
    )
    if rec.scene_closure_verified_file_count != EXPECTED_SCENE_CLOSURE_FILE_COUNT:
        errs.append(f"unexpected_closure_count:{rec.scene_closure_verified_file_count}")
    if rec.xml_sha256 != sc.xml_sha256:
        errs.append("unapproved_xml_sha256")
    if rec.model_options_sha256 != PINNED_MODEL_OPTIONS_SHA256[rec.scene]:
        errs.append(f"unapproved_model_options_sha256:{rec.model_options_sha256}")
    if rec.nconmax != sc.nconmax or rec.njmax != sc.njmax:
        errs.append(f"unexpected_capacities:{rec.nconmax},{rec.njmax}")
    for req in REQUIRED_PACKAGES:
        if rec.installed_packages.get(req) != PINNED_SOFTWARE_STACK[req]:
            errs.append(f"unapproved_pkg_version:{req}:{rec.installed_packages.get(req)}")
    if rec.variant != "W":
        if rec.so_sha256 != PINNED_HOST_SO_SHA256.get(host_short):
            errs.append("unapproved_so_sha256")
    elif rec.so_sha256 is not None:
        errs.append("wheel_variant_should_not_load_so")
    if len(rec.logical_env_ids) != rec.nworld or len(set(rec.logical_env_ids)) != rec.nworld or any(x < 0 for x in rec.logical_env_ids):
        errs.append("invalid_record_logical_env_ids")

    t_path = base_dir / rec.trace_npz_rel
    i_path = base_dir / rec.inputs_npz_rel
    c_path = base_dir / rec.ctrl_npy_rel
    files_ok = True
    for label, p, exp in (("trace", t_path, rec.trace_npz_sha256), ("inputs", i_path, rec.inputs_npz_sha256), ("ctrl", c_path, rec.ctrl_npy_sha256)):
        if not p.exists():
            errs.append(f"missing_file:{label}:{p.name}")
            files_ok = False
        elif sha256_file(p) != exp:
            errs.append(f"sha_mismatch:{label}:{p.name}")
    if not files_ok:
        return errs

    tz = np.load(str(t_path))
    iz = np.load(str(i_path))
    cz = np.load(str(c_path))

    errs.extend(
        validate_continuation_npz(
            iz, rec.scene, rec.nworld, "rollout_inputs", require_logical_ids=True, expected_logical_ids=rec.logical_env_ids
        )
    )
    errs.extend(validate_ctrl_npy(cz, rec.scene, rec.steps, rec.nworld, "rollout_ctrl"))

    exp_t = rec.steps + 1
    tr_errs = validate_seven_field_trace_npz(
        tz, rec.scene, exp_t, rec.nworld, "rollout_trace", require_logical_ids=True, expected_logical_ids=rec.logical_env_ids
    )
    errs.extend(tr_errs)
    raw_all_fin = not any(("bad_trace_schema" in e or "missing_trace_field" in e or "nonfinite_trace_field" in e) for e in tr_errs)

    for mkey, rec_union, rec_nz in (
        ("mj_overflow_per_step", rec.mj_overflow_union, rec.mj_overflow_nonzero_steps),
        ("warp_error_per_step", rec.warp_error_union, rec.warp_error_nonzero_steps),
    ):
        if mkey not in tz or tz[mkey].dtype != np.int32 or tz[mkey].shape != (rec.steps,):
            errs.append(f"raw_mask_missing_or_bad_shape:{mkey}")
            continue
        u_raw = int(np.bitwise_or.reduce(tz[mkey]))
        nz_raw = int(np.sum(tz[mkey] != 0))
        if u_raw != rec_union or nz_raw != rec_nz:
            errs.append(f"raw_mask_recompute_mismatch:{mkey}")

    csr_ok = True
    for ck in ("contact_offsets", "contact_worldid_flat", "contact_geom_flat", "total_contacts_tw", "named_pair_contacts_tw", "contact_pair_hashes_tw"):
        if ck not in tz:
            errs.append(f"missing_contact_array:{ck}")
            csr_ok = False
    if csr_ok:
        offs = tz["contact_offsets"]
        wflat = tz["contact_worldid_flat"]
        gflat = tz["contact_geom_flat"]
        tot_tw = tz["total_contacts_tw"]
        named_tw = tz["named_pair_contacts_tw"]
        hash_tw = tz["contact_pair_hashes_tw"]
        if (
            offs.ndim != 1
            or offs.shape != (rec.steps + 1,)
            or not np.issubdtype(offs.dtype, np.integer)
            or int(offs[0]) != 0
            or not bool(np.all(np.diff(offs) >= 0))
            or wflat.shape != (int(offs[-1]),)
            or gflat.shape != (int(offs[-1]), 2)
            or tot_tw.shape != (rec.steps, rec.nworld)
            or named_tw.shape != (rec.steps, rec.nworld)
            or not np.issubdtype(named_tw.dtype, np.integer)
            or hash_tw.shape != (rec.steps, rec.nworld)
        ):
            errs.append("invalid_contact_csr_offsets_or_shapes")
            csr_ok = False
        elif bool(np.any(named_tw < 0)) or bool(np.any(named_tw > tot_tw)):
            errs.append("invalid_named_pair_contacts_bounds")
            csr_ok = False
        else:
            re_tot = np.zeros((rec.steps, rec.nworld), dtype=np.int64)
            re_hash = np.zeros((rec.steps, rec.nworld), dtype=np.uint64)
            try:
                for s in range(rec.steps):
                    a0, a1 = int(offs[s]), int(offs[s + 1])
                    tc, _pc, pw = count_named_pair_contacts(
                        wflat[a0:a1], gflat[a0:a1], a1 - a0, rec.nworld, frozenset({0}), frozenset({0}), ngeom=sc.ngeom
                    )
                    re_tot[s] = tc
                    re_hash[s] = np.array([hash_contact_pair_multiset(p) for p in pw], dtype=np.uint64)
                if not (np.array_equal(re_tot, tot_tw) and np.array_equal(re_hash, hash_tw)):
                    errs.append("contact_csr_recompute_mismatch")
            except ValueError as exc:
                errs.append(f"contact_csr_invalid_values:{exc}")

    if "body_com_z_kin" not in tz or tz["body_com_z_kin"].dtype != np.float64 or tz["body_com_z_kin"].shape != (exp_t, rec.nworld, sc.nbody - 1):
        errs.append("raw_body_com_z_kin_shape_mismatch")
    else:
        bcom = tz["body_com_z_kin"]
        if not bool(np.all(np.isfinite(bcom))):
            errs.append("nonfinite_body_com_z_kin")
        elif float(np.min(bcom)) < 0.0 and rec.floor_witness.all_envs_passed:
            errs.append("raw_body_com_z_negative_vs_claimed_pass")

    if rec.scene == "sharpa_wave":
        if "mug_bottom_z_kin" not in tz or tz["mug_bottom_z_kin"].dtype != np.float64 or tz["mug_bottom_z_kin"].shape != (exp_t, rec.nworld) or not bool(np.all(np.isfinite(tz["mug_bottom_z_kin"]))):
            errs.append("invalid_or_nonfinite_mug_bottom_z_kin")
        else:
            mb = tz["mug_bottom_z_kin"]
            if rec.sharpa_witness is not None and rec.sharpa_witness.passed_canonical_env0:
                w0 = rec.logical_env_ids.index(0) if 0 in rec.logical_env_ids else 0
                min_b = float(np.min(mb[:, w0]))
                delta_b = float(np.max(mb[:, w0]) - mb[0, w0])
                if min_b < SHARPA_MUG_FLOOR_THRESHOLD_M:
                    errs.append(f"raw_mug_floor_violation:min={min_b:.4f}")
                if rec.window_label == "s0_600" and delta_b < SHARPA_MUG_DELTA_LIFT_MIN_M:
                    errs.append(f"raw_mug_lift_violation:delta={delta_b:.4f}")
        if "sensordata" in tz and tz["sensordata"].dtype == np.float32 and tz["sensordata"].shape == (exp_t, rec.nworld, sc.nsensordata) and bool(np.all(np.isfinite(tz["sensordata"]))):
            sd = tz["sensordata"]
            if float(np.min(sd)) < 0.0:
                errs.append("raw_negative_tactile_sensordata")
            if rec.window_label == "s0_600" and rec.sharpa_witness is not None and rec.sharpa_witness.passed_canonical_env0:
                w0 = rec.logical_env_ids.index(0) if 0 in rec.logical_env_ids else 0
                adrs = (0, 2130, 4269, 6408, 8547)
                dims = (2130, 2139, 2139, 2139, 2139)
                d_act = np.zeros((exp_t,), dtype=np.int64)
                for a, dm in zip(adrs, dims, strict=True):
                    seg = sd[:, w0, a : a + dm].reshape(exp_t, 3, dm // 3)
                    d_act += np.sum(np.any(seg > 0.0, axis=1), axis=-1)
                if int(np.max(d_act)) < SHARPA_DISTINCT_ACTIVE_TAXELS_MIN:
                    errs.append(f"raw_tactile_distinct_below_200:{int(np.max(d_act))}")

    spec = SCENE_SPECS[rec.scene]
    xml_p = (root_dir / spec.xml_rel) if root_dir is not None else None
    if xml_p is None or not xml_p.exists():
        if require_xml_recompute:
            errs.append("missing_scene_xml_for_kinematics_recompute")
    elif not errs:
        mjm = mujoco.MjModel.from_xml_path(str(xml_p))
        group_a, group_b, mug_bid = resolve_named_contact_groups(mjm, rec.scene)
        offs, wflat, gflat = tz["contact_offsets"], tz["contact_worldid_flat"], tz["contact_geom_flat"]
        re_named = np.zeros((rec.steps, rec.nworld), dtype=np.int64)
        for s in range(rec.steps):
            a0, a1 = int(offs[s]), int(offs[s + 1])
            _tc, pc, _pw = count_named_pair_contacts(
                wflat[a0:a1], gflat[a0:a1], a1 - a0, rec.nworld, group_a, group_b, ngeom=int(mjm.ngeom)
            )
            re_named[s] = pc
        if not np.array_equal(re_named, tz["named_pair_contacts_tw"]):
            errs.append("recomputed_named_pair_contacts_mismatch")

        gx, gm, bcom_re, bxpos_re = replay_isolated_cpu_kinematics(mjm, tz["qpos"])
        if not np.allclose(bcom_re, tz["body_com_z_kin"], atol=1e-6):
            errs.append("recomputed_body_com_z_kin_mismatch")
        gnames = tuple(mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}" for g in range(int(mjm.ngeom)))
        fw_re = compute_moving_coll_floor_witness(
            np.asarray(mjm.geom_bodyid, dtype=np.int32), np.asarray(mjm.geom_contype, dtype=np.int32),
            np.asarray(mjm.geom_conaffinity, dtype=np.int32), np.asarray(mjm.geom_type, dtype=np.int32),
            np.asarray(mjm.geom_size, dtype=np.float64), np.asarray(mjm.geom_dataid, dtype=np.int32),
            gnames, np.asarray(mjm.mesh_vert, dtype=np.float64), np.asarray(mjm.mesh_vertadr, dtype=np.int32),
            np.asarray(mjm.mesh_vertnum, dtype=np.int32), gx, gm, bcom_re, np.asarray(rec.logical_env_ids, dtype=np.int32),
        )
        if fw_re.all_envs_passed != rec.floor_witness.all_envs_passed:
            errs.append("recomputed_floor_witness_mismatch")
        if rec.scene == "sharpa_wave":
            tw_re = evaluate_tactile_witness(
                np.asarray(mjm.sensor_adr, dtype=np.int32), np.asarray(mjm.sensor_dim, dtype=np.int32),
                np.asarray(mjm.sensor_cutoff, dtype=np.float64), tz["sensordata"],
            )
            mb_re = compute_body_bottom_z_series(mjm, gx, gm, mug_bid)
            if not np.allclose(mb_re, tz["mug_bottom_z_kin"], atol=1e-6):
                errs.append("recomputed_mug_bottom_z_kin_mismatch")
            wk = "timing_t350_400" if rec.window_label == "t350_400" else "canonical_s600"
            sw_re = evaluate_sharpa_witness(
                wk, np.asarray(rec.logical_env_ids, dtype=np.int32),
                tz["total_contacts_tw"], re_named, mb_re, bxpos_re[:, :, mug_bid],
                tw_re, fw_re.all_envs_passed, rec.mj_overflow_union,
            )
            if (fw_re.all_envs_passed and tw_re.passed and sw_re.passed) != rec.physical_witness_passed:
                errs.append("recomputed_sharpa_witness_mismatch")
        else:
            gw_re = evaluate_g1_witness(tz["total_contacts_tw"], re_named, fw_re.all_envs_passed, rec.mj_overflow_union)
            if (fw_re.all_envs_passed and gw_re.passed) != rec.physical_witness_passed:
                errs.append("recomputed_g1_witness_mismatch")

    if raw_all_fin != rec.all_fields_finite:
        errs.append(f"raw_finiteness_mismatch:raw={raw_all_fin}!=rec={rec.all_fields_finite}")
    derived_health = (
        raw_all_fin
        and rec.mj_overflow_union == 0
        and rec.warp_error_union == 0
        and rec.step_witness_cursor == rec.steps
        and rec.vram_guard.telemetry_ok
        and rec.vram_guard.guard_passed
    )
    if derived_health != rec.harness_health_ok or not derived_health:
        errs.append(f"health_failed_or_inconsistent:derived={derived_health},claimed={rec.harness_health_ok}")
    if rec.det_mode == "ALL" and not rec.physical_witness_passed:
        errs.append("primary_ALL_physical_witness_failed")
    _ = TRACKED_SEVEN_FIELDS
    return errs
