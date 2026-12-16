"""CPU orchestration, real writer->auditor trial audits (V7-1..V7-4), and child provenance binding tests for Phase 1 v8."""

from __future__ import annotations

import gzip
import hashlib
import math
import pathlib
import sys
import types
from typing import Literal

import numpy as np
import pytest

import navprobe_stage3b.phase1_audit_trials_obs as obs_aud_mod
import navprobe_stage3b.phase1_exec_track1_stage as track1_stage_mod
import navprobe_stage3b.phase1_inputs as inputs_mod
from navprobe_stage3b.phase0_schema import (
    COHORT_PACKAGE_PINS,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ImageRecord,
    OverlayBuildReceipt,
    SlurmNodeContext,
    WarpRuntimeProvenance,
)
from navprobe_stage3b.phase1_audit import compute_final_seven_field_sha256
from navprobe_stage3b.phase1_audit_trials import (
    audit_cupti_trial_from_disk,
    audit_observe_trial_from_disk,
    audit_timing_trial_from_disk,
)
from navprobe_stage3b.phase1_audit_trials_obs import verify_trial_initial_t0_binding
from navprobe_stage3b.phase1_cli import main as phase1_cli_main
from navprobe_stage3b.phase1_exec_track2_job import build_approved_cell_timing_pins_from_job_anchors
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    FrozenInputManifestEntry,
    compute_eleven_field_state_sha256,
    load_verified_input_manifest,
    save_t0_continuation_npz,
    validate_frozen_input_manifest_strict,
)
from navprobe_stage3b.phase1_preflight import (
    verify_allocated_node_preflight_strict,
    verify_child_worker_against_job_provenance,
)
from navprobe_stage3b.phase1_schema import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    Phase1CertifiedAnchorEntry,
    Phase1CertifiedJobAnchorsReceipt,
    Phase1CuptiTrialRecord,
    Phase1FrozenContract,
    Phase1NodeRunProvenance,
    Phase1ObserveTrialRecord,
    Phase1TimingTrialRecord,
    Phase1Track3b2TrialSpec,
    SceneId,
    SlurmRestartCountSource,
    TimingVariantId,
)
from navprobe_stage3b.phase1_stats import ApprovedCellTimingPins, CellTimingAggregateVerdict, Float32Array
from stage2_pkg.cupti_profiler import RawCuptiRecord, build_cupti_report_from_records
from stage2_pkg.overlay_abi import SiteMeta, summarize_observe_history
from stage2_pkg.schema import CuptiDropQueryResult, CuptiProfileReport
from test_phase1_runtime import (
    build_consistent_state_and_fields,
    make_healthy_telemetry,
    qpos_based_mock_kinematics,
    write_complete_rollout_fixture,
)


def make_job_provenance_fixture(
    *,
    gpu_model: Literal["V100", "A30"],
    arch: Literal["sm_70", "sm_80"],
    contract_path: pathlib.Path,
    contract_sha: str,
    input_man_path: pathlib.Path,
    input_man_sha: str,
    sif_path: pathlib.Path,
    sif_sha: str,
    so_path: pathlib.Path,
    so_sha: str,
    img_rec_path: pathlib.Path,
    img_rec_sha: str,
    ov_rec_path: pathlib.Path,
    ov_rec_sha: str,
    local_scenes_dir: pathlib.Path,
    tmpdir: pathlib.Path,
    xdg: pathlib.Path,
    cuda_c: pathlib.Path,
    slurm_restart_count_raw: str | None = "0",
    slurm_restart_count_source: SlurmRestartCountSource = "env_explicit",
) -> Phase1NodeRunProvenance:
    return Phase1NodeRunProvenance(
        slurm=SlurmNodeContext(
            hostname="hpc3-gpu-17-04", slurm_job_id="70001", slurm_partition="free-gpu",
            slurm_job_qos="free", slurm_job_qos_source="env", slurm_nodelist="hpc3-gpu-17-04",
            slurm_restart_count=0, cuda_visible_devices="0", tmpdir=str(tmpdir),
            warp_cache_dir=str(xdg / "warp"), container_image_path=str(sif_path),
            container_image_sha256=sif_sha, container_image_sha256_verified=True,
            apptainer_container_env=str(sif_path), apptainer_container_source="APPTAINER_CONTAINER",
            container_env_git_commit="a" * 40, image_record_path=str(img_rec_path),
            image_record_sha256=img_rec_sha, image_record_image_path=str(sif_path),
            image_record_image_sha256=sif_sha, image_record_git_commit="a" * 40,
            image_record_build_job_id="60488388",
        ),
        slurm_restart_count_raw=slurm_restart_count_raw,
        slurm_restart_count_source=slurm_restart_count_source,
        warp_runtime=WarpRuntimeProvenance(
            warp_package_version="1.20.0", warp_toolkit_version="12.9", warp_driver_version="13.0",
            cuda_driver_api_version=13000, nvrtc_version="12.9", nvrtc_source="warp_runtime_wp_nvrtc_version",
            nvrtc_supported_archs=[70, 80, 89], overlay_cudart_version=12080,
        ),
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: "1" * 64 for k in COHORT_PACKAGE_PINS["cu128"]},
        contract_path=str(contract_path.resolve()), contract_sha256=contract_sha,
        input_manifest_path=str(input_man_path.resolve()), input_manifest_sha256=input_man_sha,
        overlay_so_path=str(so_path.resolve()), overlay_so_sha256=so_sha,
        overlay_receipt_path=str(ov_rec_path.resolve()), overlay_receipt_sha256=ov_rec_sha,
        gpu_model=gpu_model, detected_gpu_name="Tesla V100-SXM2-16GB", detected_arch=arch,
        detected_sm_count=80, detected_gpu_uuid="GPU-fixture", detected_driver_version="580.82.07",
        same_driver_stratum_eligible=True, vram_profile_id="v100_16gb_phase1",
        xdg_cache_home=str(xdg), cuda_cache_path=str(cuda_c), xdg_cache_init_entries=0,
        cuda_cache_init_entries=0, local_scenes_dir=str(local_scenes_dir.resolve()),
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES, local_scenes_tar_sha256_verified=False,
    )


def write_complete_timing_trial_artifact(
    *,
    artifacts_root: pathlib.Path,
    trials_dir: pathlib.Path,
    spec: Phase1Track3b2TrialSpec,
    wall_ms_per_step: float,
    final_fields: dict[str, Float32Array],
    t0_state: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    input_sha: str,
    image_sha: str,
    overlay_sha: str,
    raw_warp_err_step: int | None = None,
) -> tuple[Phase1TimingTrialRecord, pathlib.Path, pathlib.Path]:
    mj_h = np.zeros((spec.steps,), dtype=np.dtype("<i4"))
    wp_h = np.zeros((spec.steps,), dtype=np.dtype("<i4"))
    if raw_warp_err_step is not None:
        wp_h[raw_warp_err_step] = 1
    wit_p = trials_dir / f"{spec.trial_spec_id}.witness.npz"
    wit_payload: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        "mj_overflow_per_step": mj_h, "warp_error_per_step": wp_h,
    }
    for f in TRACKED_SEVEN_FIELDS:
        wit_payload[f"final_{f}"] = np.ascontiguousarray(final_fields[f][-1], dtype=np.dtype("<f4"))
    np.savez(str(wit_p), allow_pickle=False, **wit_payload)
    wit_sha = hashlib.sha256(wit_p.read_bytes()).hexdigest()

    t0_p = trials_dir / f"{spec.trial_spec_id}.t0_state.npz"
    t0_sha = save_t0_continuation_npz(t0_p, pre_state=t0_state, post_state=t0_state)
    st_sha = compute_eleven_field_state_sha256(t0_state)
    fin_sha = compute_final_seven_field_sha256(final_fields)
    tel = make_healthy_telemetry("GPU-fixture")
    rec = Phase1TimingTrialRecord(
        trial_spec_id=spec.trial_spec_id, trial_uuid=f"u-{spec.trial_spec_id}", slurm_job_id="70001",
        pid=5000 + spec.block_id, start_utc_iso="2026-12-11T00:00:01Z", hostname="hpc3-gpu-17-04",
        gpu_model=spec.gpu_model, expected_arch="sm_70", detected_arch="sm_70", gpu_uuid="GPU-fixture",
        driver_version="580.82.07", input_bundle_sha256=input_sha, image_sha256=image_sha,
        overlay_so_sha256=overlay_sha, scene=spec.scene, window=spec.window, nworld=spec.nworld,
        steps=spec.steps, timing_variant=spec.timing_variant, block_id=spec.block_id,
        order_in_block=spec.order_in_block, schedule_seed=spec.schedule_seed,
        wall_ms_total=wall_ms_per_step * float(spec.steps), wall_ms_per_step=wall_ms_per_step,
        t0_state_npz_rel=str(t0_p.resolve().relative_to(artifacts_root.resolve())), t0_state_npz_sha256=t0_sha,
        t0_pre_capture_sha256=st_sha, t0_post_restore_sha256=st_sha, t0_restore_matched=True,
        final_seven_field_sha256=fin_sha,
        witness_npz_rel=str(wit_p.resolve().relative_to(artifacts_root.resolve())), witness_npz_sha256=wit_sha,
        preflight_final_parity_checked=(spec.timing_variant != "NONE_W"), preflight_final_unequal_words=0,
        final_state_all_finite=True, step_cursor=spec.steps, mj_overflow_union=0, warp_error_union=0,
        wp_pool_highwater_mib=256.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        vram_guard_passed=True, telemetry_pre=tel, telemetry_post=tel, trial_passed=True,
    )
    rec_p = trials_dir / f"{spec.trial_spec_id}.json"
    rec_p.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return rec, rec_p, wit_p


def test_v6_4_child_provenance_strict_binding_rejects_mismatched_inputs(tmp_path: pathlib.Path) -> None:
    xdg, cuda_c, scenes_d = tmp_path / "xdg", tmp_path / "cuda", tmp_path / "scenes"
    for d in (xdg, cuda_c, scenes_d):
        d.mkdir()
    (xdg / "warm.bin").write_bytes(b"warm-cache-ok")
    contract_p = tmp_path / "contract.json"
    contract_p.write_text('{"c":1}', encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()
    man_p = tmp_path / "manifest.json"
    man_p.write_text('{"m":1}', encoding="utf-8")
    m_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
    sif_p = tmp_path / "img.sif"
    sif_p.write_bytes(b"sif")
    so_p = tmp_path / "ov_sm70.so"
    so_p.write_bytes(b"so70")
    img_r, ov_r = tmp_path / "img_rec.json", tmp_path / "ov_rec.json"
    img_r.write_text("{}", encoding="utf-8")
    ov_r.write_text("{}", encoding="utf-8")
    prov = make_job_provenance_fixture(
        gpu_model="V100", arch="sm_70", contract_path=contract_p, contract_sha=c_sha,
        input_man_path=man_p, input_man_sha=m_sha, sif_path=sif_p, sif_sha=hashlib.sha256(sif_p.read_bytes()).hexdigest(),
        so_path=so_p, so_sha=hashlib.sha256(so_p.read_bytes()).hexdigest(), img_rec_path=img_r,
        img_rec_sha=hashlib.sha256(img_r.read_bytes()).hexdigest(), ov_rec_path=ov_r,
        ov_rec_sha=hashlib.sha256(ov_r.read_bytes()).hexdigest(), local_scenes_dir=scenes_d,
        tmpdir=tmp_path, xdg=xdg, cuda_c=cuda_c,
    )
    prov_p = tmp_path / "job_prov.json"
    prov_p.write_text(prov.model_dump_json(indent=2), encoding="utf-8")
    prov_sha = hashlib.sha256(prov_p.read_bytes()).hexdigest()
    env = {"TMPDIR": str(tmp_path), "XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda_c), "SLURM_JOB_ID": "70001", "SLURM_RESTART_COUNT": "0"}
    assert verify_child_worker_against_job_provenance(
        job_provenance_path=prov_p, expected_job_provenance_sha256=prov_sha, requested_gpu_model="V100",
        contract_path=contract_p, expected_contract_sha256=c_sha, input_manifest_path=man_p,
        expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
        env=env, detected_gpu_uuid="GPU-fixture", require_slurm=True,
    ).gpu_model == "V100"
    with pytest.raises(RuntimeError, match="gpu_model"):
        verify_child_worker_against_job_provenance(
            job_provenance_path=prov_p, expected_job_provenance_sha256=prov_sha, requested_gpu_model="A30",
            contract_path=contract_p, expected_contract_sha256=c_sha, input_manifest_path=man_p,
            expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
            env=env, detected_gpu_uuid="GPU-fixture", require_slurm=True,
        )


def test_v7_1_to_v7_4_real_writers_public_auditors_and_all_codex_counterexamples(tmp_path: pathlib.Path) -> None:
    """Real writers -> public auditors PASS; ALL 6 Codex v7 counterexamples + extra boundaries FAIL closed!"""
    c_path = tmp_path / "phase1_v8_contract.json"
    assert phase1_cli_main(["--mode", "export-contract", "--out", str(c_path)]) == 0
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
    contract = Phase1FrozenContract.model_validate_json(c_path.read_text(encoding="utf-8"))
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    v100_prof = next(p for p in contract.vram_guard_profiles if p.gpu_model == "V100")

    sif_file = tmp_path / "navprobe-cu128-v3-a1.sif"
    sif_file.write_bytes(b"sif-v3-a1")
    sif_sha = hashlib.sha256(sif_file.read_bytes()).hexdigest()
    so_file = tmp_path / "libwarp_det_overlay_sm_70.so"
    so_file.write_bytes(b"so-sm70")
    so_sha = hashlib.sha256(so_file.read_bytes()).hexdigest()
    img_rec_p = tmp_path / "image_record.json"
    img_rec_p.write_text(
        ImageRecord(
            project="navprobe-stage3b", image_name="navprobe-cu128-v3-a1", image_path=str(sif_file),
            image_sha256=sif_sha, git_commit="a" * 40, build_job_id="60488388", build_partition="free", build_qos="free",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    img_rec_sha = hashlib.sha256(img_rec_p.read_bytes()).hexdigest()
    ov_rec_p = tmp_path / "overlay_sm70.json"
    ov_rec_p.write_text(
        OverlayBuildReceipt(
            cohort="cu128", target_arch="sm_70", target_arch_int=70, compiled_arch_symbol=70,
            cudart_version_symbol=12080, warp_commit="a" * 40, cccl_commit="b" * 40,
            nvcc_path="/usr/local/cuda/bin/nvcc", nvcc_version="12.8.93", gxx_version="12.3.0",
            command=["nvcc"], dep_command=["nvcc", "-M"], inputs_sha256={"det_overlay.cu": "1" * 64},
            dep_raw_file="dep.d", dep_raw_sha256="2" * 64, included_header_count=10,
            included_closure_digest_sha256="3" * 64, header_closure_tar_file="headers.tar.gz",
            header_closure_tar_sha256="4" * 64, cuobjdump_elf_sections=[".text.sm_70"],
            output_so_name=so_file.name, output_so_sha256=so_sha, output_so_bytes=len(b"so-sm70"),
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    ov_rec_sha = hashlib.sha256(ov_rec_p.read_bytes()).hexdigest()

    specs_v100_n64 = tuple(
        s for s in contract.track3b2_trials
        if s.track == "timing" and s.gpu_model == "V100" and s.scene == "unitree_g1_with_hands" and s.nworld == 64
    )
    anchor_cells = tuple(
        cell_by_id[cid] for cid in sorted({s.preflight_cell_id for s in specs_v100_n64 if s.preflight_cell_id is not None})
    )
    out_dir = tmp_path / "rollouts"
    out_dir.mkdir()
    man_entries: dict[str, FrozenInputManifestEntry] = {}
    final_by_tv: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str] = {}
    t0_sha_by_tv: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str] = {}
    trace_sha_by_tv: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], str] = {}
    anchor_trace_by_tv: dict[Literal["ALL_W", "ALL_U", "ALL_PR"], pathlib.Path] = {}
    for c_anc in anchor_cells:
        r_anc, _, ent_anc = write_complete_rollout_fixture(
            artifacts_root=tmp_path, cell=c_anc, image_sha=sif_sha, overlay_sha=so_sha, process_uuid=f"anc-{c_anc.cell_id}"
        )
        man_entries[ent_anc.bundle_key] = ent_anc
        tv: Literal["ALL_W", "ALL_U", "ALL_PR"] = "ALL_W" if c_anc.variant == "W_graph" else ("ALL_U" if c_anc.variant == "U_graph" else "ALL_PR")
        final_by_tv[tv] = r_anc.final_seven_field_sha256
        t0_sha_by_tv[tv] = r_anc.t0_post_restore_sha256
        trace_sha_by_tv[tv] = r_anc.trace_npz_sha256
        anchor_trace_by_tv[tv] = tmp_path / r_anc.trace_npz_rel

    in_man_p = tmp_path / "input_manifest.json"
    in_man = FrozenInputManifest(scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256, entries=tuple(man_entries.values()))
    in_man_p.write_text(in_man.model_dump_json(indent=2), encoding="utf-8")
    in_man_sha = hashlib.sha256(in_man_p.read_bytes()).hexdigest()
    first_ent = next(iter(man_entries.values()))

    ref_fields, _ref_ctrl, ref_t0 = build_consistent_state_and_fields(cell=anchor_cells[0])
    pins_n64 = ApprovedCellTimingPins(
        approved_gpu_model="V100", approved_vram_profile=v100_prof, approved_image_sha256=sif_sha,
        approved_overlay_so_sha256=so_sha, approved_input_bundle_rel=first_ent.rel_path,
        approved_input_bundle_sha256=first_ent.sha256, approved_driver_version="580.82.07",
        approved_preflight_final_sha_by_variant=final_by_tv,
        approved_preflight_t0_eleven_field_sha_by_variant=t0_sha_by_tv,
        approved_preflight_trace_sha_by_variant=trace_sha_by_tv,
    )

    # 1. Full healthy 40-trial CLI timing audit PASSES!
    trials_dir = tmp_path / "timing_trials"
    trials_dir.mkdir()
    times: dict[TimingVariantId, float] = {"NONE_W": 1.0, "ALL_W": 20.0, "ALL_U": 20.0, "ALL_PR": 4.0}
    rec_by_tv: dict[TimingVariantId, Phase1TimingTrialRecord] = {}
    for sp in specs_v100_n64:
        r_t, _, _ = write_complete_timing_trial_artifact(
            artifacts_root=tmp_path, trials_dir=trials_dir, spec=sp, wall_ms_per_step=times[sp.timing_variant],
            final_fields=ref_fields, t0_state=ref_t0, input_sha=first_ent.sha256, image_sha=sif_sha, overlay_sha=so_sha,
        )
        rec_by_tv[sp.timing_variant] = r_t
    out_t = tmp_path / "timing_verdict.json"
    assert phase1_cli_main(
        [
            "--mode", "audit-cell-timing", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
            "--trials-dir", str(trials_dir), "--gpu-model", "V100", "--scene", "unitree_g1_with_hands", "--nworld", "64",
            "--image-record", str(img_rec_p), "--expected-image-record-sha256", img_rec_sha,
            "--overlay-receipt", str(ov_rec_p), "--expected-overlay-receipt-sha256", ov_rec_sha,
            "--input-manifest", str(in_man_p), "--expected-input-manifest-sha256", in_man_sha,
            "--prior-rollouts-dir", str(out_dir), "--artifacts-root", str(tmp_path), "--out", str(out_t),
        ],
        kinematic_recomputer=qpos_based_mock_kinematics,
    ) == 0
    ver = CellTimingAggregateVerdict.model_validate_json(out_t.read_text(encoding="utf-8"))
    assert ver.valid is True and math.isclose(ver.ratios["ALL_U_over_ALL_PR"].geom_mean, 5.0, rel_tol=1e-9)

    # 2. V7-3 CODEX COUNTEREXAMPLE: unrelated t0 (qpos=9.0 honestly rehashed) FAILS on ALL_W AND NONE_W!
    sp_allw = next(s for s in specs_v100_n64 if s.timing_variant == "ALL_W")
    sp_none = next(s for s in specs_v100_n64 if s.timing_variant == "NONE_W")
    bad_t0 = {k: v.copy() for k, v in ref_t0.items()}
    bad_t0["qpos"] = np.full_like(bad_t0["qpos"], np.float32(9.0))
    bad_t0_p = tmp_path / "unrelated_t0.npz"
    bad_t0_sha = save_t0_continuation_npz(bad_t0_p, pre_state=bad_t0, post_state=bad_t0)
    bad_st_sha = compute_eleven_field_state_sha256(bad_t0)
    rec_unrel_all = rec_by_tv["ALL_W"].model_copy(update={
        "trial_spec_id": sp_allw.trial_spec_id, "block_id": sp_allw.block_id, "order_in_block": sp_allw.order_in_block,
        "t0_state_npz_rel": bad_t0_p.name, "t0_state_npz_sha256": bad_t0_sha,
        "t0_pre_capture_sha256": bad_st_sha, "t0_post_restore_sha256": bad_st_sha,
    })
    aud_u_all = audit_timing_trial_from_disk(record=rec_unrel_all, spec=sp_allw, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert aud_u_all.passed is False and aud_u_all.initial_t0_bound is False
    # NONE_W with DIFFERENT auxiliary qacc (nondeterministic aux!) still PASSES; NONE_W with wrong qpos FAILS!
    none_aux_t0 = {k: v.copy() for k, v in ref_t0.items()}
    none_aux_t0["qacc"] = np.full_like(none_aux_t0["qacc"], np.float32(1.75))
    none_t0_p = tmp_path / "none_aux_t0.npz"
    none_t0_sha = save_t0_continuation_npz(none_t0_p, pre_state=none_aux_t0, post_state=none_aux_t0)
    none_st_sha = compute_eleven_field_state_sha256(none_aux_t0)
    rec_none_ok = rec_by_tv["NONE_W"].model_copy(update={
        "trial_spec_id": sp_none.trial_spec_id, "block_id": sp_none.block_id, "order_in_block": sp_none.order_in_block,
        "t0_state_npz_rel": none_t0_p.name, "t0_state_npz_sha256": none_t0_sha,
        "t0_pre_capture_sha256": none_st_sha, "t0_post_restore_sha256": none_st_sha,
    })
    assert audit_timing_trial_from_disk(record=rec_none_ok, spec=sp_none, artifacts_root=tmp_path, approved_pins=pins_n64).passed is True
    rec_none_bad = rec_none_ok.model_copy(update={
        "t0_state_npz_rel": bad_t0_p.name, "t0_state_npz_sha256": bad_t0_sha,
        "t0_pre_capture_sha256": bad_st_sha, "t0_post_restore_sha256": bad_st_sha,
    })
    assert audit_timing_trial_from_disk(record=rec_none_bad, spec=sp_none, artifacts_root=tmp_path, approved_pins=pins_n64).passed is False

    # 3. V7-4 CODEX COUNTEREXAMPLE: mem_free_mib=100, wp_pool_highwater_mib=99999 with clean boolean MUST FAIL!
    rec_bad_res = rec_by_tv["ALL_W"].model_copy(update={
        "trial_spec_id": sp_allw.trial_spec_id, "block_id": sp_allw.block_id, "order_in_block": sp_allw.order_in_block,
        "telemetry_pre": rec_by_tv["ALL_W"].telemetry_pre.model_copy(update={"mem_free_mib": 100.0}),
        "telemetry_post": rec_by_tv["ALL_W"].telemetry_post.model_copy(update={"mem_free_mib": 100.0}),
        "wp_pool_highwater_mib": 99999.0,
    })
    aud_bad_res = audit_timing_trial_from_disk(record=rec_bad_res, spec=sp_allw, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert aud_bad_res.passed is False and aud_bad_res.telemetry_and_pool_ok is False
    assert any("recomputed_prelaunch_vram_guard_failed" in e for e in aud_bad_res.audit_errors)
    assert any("recomputed_post_vram_guard_failed" in e for e in aud_bad_res.audit_errors)

    # 4. V7-1 REAL summarize_observe_history WRITER -> PUBLIC AUDITOR POSITIVE + ALL NEGATIVE COUNTEREXAMPLES!
    obs_sp = next(s for s in contract.track3b2_trials if s.track == "observe" and s.gpu_model == "V100" and s.scene == "unitree_g1_with_hands" and s.nworld == 64 and s.timing_variant == "ALL_PR")
    anc_tr = anchor_trace_by_tv["ALL_PR"]
    obs_dir = tmp_path / "obs_dir"
    obs_dir.mkdir()
    raw_ok_p = obs_dir / f"{obs_sp.trial_spec_id}.observe_raw.npz"
    n_st = obs_sp.steps
    real_obs_rep = summarize_observe_history(
        sites_meta=[SiteMeta(0, "k_physics", "qfrc_smooth", 1024, 64, (1024,))],
        cursor_total=n_st, max_entries=n_st,
        hist_site=np.zeros(n_st, dtype=np.int32), hist_step=np.arange(n_st, dtype=np.int32),
        hist_e=np.full(n_st, 64, dtype=np.int32), hist_cap=np.full(n_st, 1024, dtype=np.int32),
        hist_ov=np.zeros(n_st, dtype=np.int32), hist_sel_b=np.full(n_st, 1024, dtype=np.int32),
        raw_npz_path=raw_ok_p,
    )
    assert real_obs_rep.health_ok is True
    obs_rep_p = obs_dir / f"{obs_sp.trial_spec_id}.observe_report.json"
    obs_rep_p.write_text(real_obs_rep.model_dump_json(indent=2), encoding="utf-8")
    obs_tr_p = obs_dir / f"{obs_sp.trial_spec_id}.observe_trace.npz"
    obs_tr_p.write_bytes(anc_tr.read_bytes())
    ref_t = rec_by_tv["ALL_PR"]
    tel = make_healthy_telemetry("GPU-fixture")
    expected_obs_words = (50 + 1) * 64 * sum(SCENE_FIELD_DIMS["unitree_g1_with_hands"].values())
    obs_rec_ok = Phase1ObserveTrialRecord(
        trial_spec_id=obs_sp.trial_spec_id, trial_uuid="u-obs-ok", slurm_job_id="70001", pid=6100,
        start_utc_iso="2026-12-11T00:00:01Z", gpu_model="V100", expected_arch="sm_70", detected_arch="sm_70",
        gpu_uuid="GPU-fixture", driver_version="580.82.07", input_bundle_sha256=first_ent.sha256,
        image_sha256=sif_sha, overlay_so_sha256=so_sha, scene="unitree_g1_with_hands", window="s0_50",
        nworld=64, steps=50, timing_variant="ALL_PR", observed_event_count=n_st, truncated_event_count=0,
        sum_emitted_e=64 * n_st, sum_selected_b=1024 * n_st, sum_capacity_c=1024 * n_st,
        observe_trace_npz_rel=str(obs_tr_p.resolve().relative_to(tmp_path.resolve())),
        observe_trace_npz_sha256=hashlib.sha256(obs_tr_p.read_bytes()).hexdigest(),
        observe_raw_npz_rel=str(raw_ok_p.resolve().relative_to(tmp_path.resolve())),
        observe_raw_npz_sha256=hashlib.sha256(raw_ok_p.read_bytes()).hexdigest(),
        observe_report_json_rel=str(obs_rep_p.resolve().relative_to(tmp_path.resolve())),
        observe_report_json_sha256=hashlib.sha256(obs_rep_p.read_bytes()).hexdigest(),
        t0_state_npz_rel=ref_t.t0_state_npz_rel, t0_state_npz_sha256=ref_t.t0_state_npz_sha256,
        t0_pre_capture_sha256=ref_t.t0_pre_capture_sha256, t0_post_restore_sha256=ref_t.t0_post_restore_sha256,
        t0_restore_matched=True, final_seven_field_sha256=ref_t.final_seven_field_sha256, final_state_all_finite=True,
        step_cursor=50, wp_pool_highwater_mib=256.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        telemetry_pre=tel, telemetry_post=tel, vram_guard_passed=True, full_trace_parity_checked=True,
        full_trace_compared_words=expected_obs_words, full_trace_unequal_words=0, contacts_multiset_matched=True,
        witness_inherited_from_certified_anchor=True, mj_overflow_union=0, warp_error_union=0, trial_passed=True,
    )
    oa_ok = audit_observe_trial_from_disk(record=obs_rec_ok, spec=obs_sp, artifacts_root=tmp_path, approved_pins=pins_n64, anchor_trace_path=anc_tr)
    assert oa_ok.passed is True, oa_ok.audit_errors
    oa_bad_words = audit_observe_trial_from_disk(
        record=obs_rec_ok.model_copy(update={"full_trace_compared_words": 1}),
        spec=obs_sp, artifacts_root=tmp_path, approved_pins=pins_n64, anchor_trace_path=anc_tr,
    )
    assert oa_bad_words.passed is False and any("compared_words" in e for e in oa_bad_words.audit_errors)

    # V7-1 negatives: E=999999>C, B=-8, float64 qpos + int64 2**32 warp error mask MUST ALL FAIL!
    bad_ec_p = obs_dir / "bad_ec.npz"
    np.savez(
        str(bad_ec_p), cursor_total=np.array([n_st], dtype=np.int32), max_entries=np.array([n_st], dtype=np.int32),
        site_id=np.zeros(n_st, dtype=np.int32), step_id=np.arange(n_st, dtype=np.int32),
        e_counter=np.full(n_st, 999999, dtype=np.int32), capacity=np.full(n_st, 1024, dtype=np.int32),
        overflow=np.zeros(n_st, dtype=np.int32), selected_b=np.full(n_st, -8, dtype=np.int32),
    )
    bad_ec_sha = hashlib.sha256(bad_ec_p.read_bytes()).hexdigest()
    bad_ec_rep = obs_dir / "bad_ec_rep.json"
    bad_ec_rep.write_text(real_obs_rep.model_copy(update={"raw_history_sha256": bad_ec_sha}).model_dump_json(), encoding="utf-8")
    rec_bad_ec = obs_rec_ok.model_copy(update={
        "observe_raw_npz_rel": str(bad_ec_p.resolve().relative_to(tmp_path.resolve())), "observe_raw_npz_sha256": bad_ec_sha,
        "observe_report_json_rel": str(bad_ec_rep.resolve().relative_to(tmp_path.resolve())),
        "observe_report_json_sha256": hashlib.sha256(bad_ec_rep.read_bytes()).hexdigest(),
    })
    oa_ec = audit_observe_trial_from_disk(record=rec_bad_ec, spec=obs_sp, artifacts_root=tmp_path, approved_pins=pins_n64, anchor_trace_path=anc_tr)
    assert oa_ec.passed is False and any("observe_raw_invalid_e_counter" in e for e in oa_ec.audit_errors)

    # V7-1 Codex counterexample: float64 qpos + int64 warp_error_per_step = 2**32 MUST FAIL BEFORE CAST!
    with np.load(str(anc_tr), allow_pickle=False) as z:
        mal_p = {k: z[k].copy() for k in z.files}
    mal_p["warp_error_per_step"] = np.full(obs_sp.steps, 2**32, dtype=np.int64)
    mal_p["qpos"] = mal_p["qpos"].astype(np.float64)
    mal_tr_p = obs_dir / "malformed_trace.npz"
    np.savez(str(mal_tr_p), allow_pickle=False, **mal_p)
    rec_mal_tr = obs_rec_ok.model_copy(update={
        "observe_trace_npz_rel": str(mal_tr_p.resolve().relative_to(tmp_path.resolve())),
        "observe_trace_npz_sha256": hashlib.sha256(mal_tr_p.read_bytes()).hexdigest(),
    })
    oa_mal = audit_observe_trial_from_disk(record=rec_mal_tr, spec=obs_sp, artifacts_root=tmp_path, approved_pins=pins_n64, anchor_trace_path=anc_tr)
    assert oa_mal.passed is False
    assert any("observe_trace_bad_mask_native:warp_error_per_step" in e for e in oa_mal.audit_errors)
    assert any("observe_trace_bad_field_native:qpos" in e for e in oa_mal.audit_errors)

    # 5. V7-2 REAL build_cupti_report_from_records WRITER -> PUBLIC AUDITOR POSITIVE + ALL CODEX COUNTEREXAMPLES!
    cupti_sp = next(s for s in contract.track3b2_trials if s.track == "cupti" and s.gpu_model == "V100" and s.scene == "unitree_g1_with_hands" and s.nworld == 64 and s.timing_variant == "ALL_PR")
    c_dir = tmp_path / "cupti_dir"
    c_dir.mkdir()
    ev_gz = c_dir / f"{cupti_sp.trial_spec_id}.cupti_raw.jsonl.gz"
    raw_recs = [
        RawCuptiRecord(kind=10, event="10|_kinematics_k", start_ns=1_000_000, end_ns=1_500_000, context_id=2, stream_id=14),
        RawCuptiRecord(kind=3, event="10|_solve_k", start_ns=1_400_000, end_ns=2_200_000, context_id=2, stream_id=14),
        RawCuptiRecord(kind=2, event="2|0", start_ns=2_300_000, end_ns=2_400_000, context_id=2, stream_id=20),
        RawCuptiRecord(kind=1, event="1|1", start_ns=2_500_000, end_ns=2_600_000, context_id=2, stream_id=20),
    ]
    real_crep = build_cupti_report_from_records(
        records=raw_recs, invalid_timestamp_count=0,
        warmup_drop_queries=[
            CuptiDropQueryResult(phase="warmup", context_id=0, context_handle_hex="0x0", stream_id=0, ok=True, dropped=0),
            CuptiDropQueryResult(phase="warmup", context_id=2, context_handle_hex="0x3ff7e60", stream_id=14, ok=True, dropped=0),
        ],
        measured_drop_queries=[
            CuptiDropQueryResult(phase="measured", context_id=0, context_handle_hex="0x0", stream_id=0, ok=True, dropped=0),
            CuptiDropQueryResult(phase="measured", context_id=2, context_handle_hex="0x3ff7e60", stream_id=14, ok=True, dropped=0),
            CuptiDropQueryResult(phase="measured", context_id=2, context_handle_hex="0x3ff7e60", stream_id=20, ok=True, dropped=0),
        ],
        wall_ms=3.0, steps=cupti_sp.steps, raw_out_path=ev_gz, mapped_context_handles={"2": "0x3ff7e60"},
    )
    crep_p = c_dir / f"{cupti_sp.trial_spec_id}.cupti_report.json"
    crep_p.write_text(real_crep.model_dump_json(indent=2), encoding="utf-8")
    cupti_rec_ok = Phase1CuptiTrialRecord(
        trial_spec_id=cupti_sp.trial_spec_id, trial_uuid="u-c-ok", slurm_job_id="70001", pid=6200,
        start_utc_iso="2026-12-11T00:00:01Z", gpu_model="V100", expected_arch="sm_70", detected_arch="sm_70",
        gpu_uuid="GPU-fixture", driver_version="580.82.07", input_bundle_sha256=first_ent.sha256,
        image_sha256=sif_sha, overlay_so_sha256=so_sha, scene="unitree_g1_with_hands", window="s0_50",
        nworld=64, steps=50, timing_variant="ALL_PR", rep_idx=cupti_sp.block_id,
        record_count=real_crep.record_count, kernel_record_count=real_crep.kernel_record_count,
        memset_record_count=real_crep.memset_record_count, memcpy_record_count=real_crep.memcpy_record_count,
        invalid_timestamp_count=0, context_count_mapped=1, drop_query_count=5, all_drop_queries_ok_zero=True,
        gpu_interval_union_ms_per_step=real_crep.gpu_union_ms_per_step, gpu_kernel_sum_ms_per_step=real_crep.gpu_sum_ms_per_step,
        raw_events_rel=str(ev_gz.resolve().relative_to(tmp_path.resolve())), raw_events_sha256=real_crep.raw_events_sha256,
        cupti_report_json_rel=str(crep_p.resolve().relative_to(tmp_path.resolve())),
        cupti_report_json_sha256=hashlib.sha256(crep_p.read_bytes()).hexdigest(),
        witness_npz_rel=ref_t.witness_npz_rel, witness_npz_sha256=ref_t.witness_npz_sha256,
        t0_state_npz_rel=ref_t.t0_state_npz_rel, t0_state_npz_sha256=ref_t.t0_state_npz_sha256,
        t0_pre_capture_sha256=ref_t.t0_pre_capture_sha256, t0_post_restore_sha256=ref_t.t0_post_restore_sha256,
        t0_restore_matched=True, final_seven_field_sha256=ref_t.final_seven_field_sha256, final_state_all_finite=True,
        step_cursor=50, wp_pool_highwater_mib=256.0, wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        telemetry_pre=tel, telemetry_post=tel, cupti_health_ok=True, vram_guard_passed=True,
        preflight_final_unequal_words=0, mj_overflow_union=0, warp_error_union=0, trial_passed=True,
    )
    ca_ok = audit_cupti_trial_from_disk(record=cupti_rec_ok, spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert ca_ok.passed is True and ca_ok.recomputed_record_count == 4 and ca_ok.recomputed_kernel_record_count == 2

    # V7-2 CODEX COUNTEREXAMPLE: non-JSON gzip + honestly rehashed summary claiming 123 kernels MUST FAIL!
    bad_ev = c_dir / "non_json.jsonl.gz"
    with gzip.open(bad_ev, "wt", encoding="utf-8") as gz:
        gz.write("this is not JSON or a CUPTI activity\n")
    bad_ev_sha = hashlib.sha256(bad_ev.read_bytes()).hexdigest()
    bad_crep_p = c_dir / "non_json_rep.json"
    bad_crep_p.write_text(
        real_crep.model_copy(update={"raw_events_sha256": bad_ev_sha, "record_count": 123, "kernel_record_count": 123}).model_dump_json(),
        encoding="utf-8",
    )
    cupti_non_json = cupti_rec_ok.model_copy(update={
        "raw_events_rel": str(bad_ev.resolve().relative_to(tmp_path.resolve())), "raw_events_sha256": bad_ev_sha,
        "cupti_report_json_rel": str(bad_crep_p.resolve().relative_to(tmp_path.resolve())),
        "cupti_report_json_sha256": hashlib.sha256(bad_crep_p.read_bytes()).hexdigest(),
        "record_count": 123, "kernel_record_count": 123,
    })
    ca_nj = audit_cupti_trial_from_disk(record=cupti_non_json, spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert ca_nj.passed is False and ca_nj.recomputed_record_count == 0
    assert any("cupti_raw_event_json_invalid" in e for e in ca_nj.audit_errors)

    # V7-2 negative: reversed timestamps (end_ns < start_ns) MUST FAIL!
    rev_ev = c_dir / "reversed.jsonl.gz"
    with gzip.open(rev_ev, "wt", encoding="utf-8") as gz:
        gz.write('{"kind":10,"event":"10|k","start_ns":2000,"end_ns":1000,"context_id":2,"stream_id":14}\n')
    rev_sha = hashlib.sha256(rev_ev.read_bytes()).hexdigest()
    rev_rep_p = c_dir / "rev_rep.json"
    rev_rep_p.write_text(real_crep.model_copy(update={"raw_events_sha256": rev_sha}).model_dump_json(), encoding="utf-8")
    cupti_rev = cupti_rec_ok.model_copy(update={
        "raw_events_rel": str(rev_ev.resolve().relative_to(tmp_path.resolve())), "raw_events_sha256": rev_sha,
        "cupti_report_json_rel": str(rev_rep_p.resolve().relative_to(tmp_path.resolve())),
        "cupti_report_json_sha256": hashlib.sha256(rev_rep_p.read_bytes()).hexdigest(),
    })
    ca_rev = audit_cupti_trial_from_disk(record=cupti_rev, spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert ca_rev.passed is False and any("cupti_raw_event_invalid_timestamps" in e for e in ca_rev.audit_errors)

    # V7-2 negative: missing per-stream drop query MUST FAIL!
    miss_q_rep_p = c_dir / "miss_q_rep.json"
    miss_q_rep_p.write_text(
        real_crep.model_copy(update={"measured_drop_queries": [real_crep.measured_drop_queries[0]]}).model_dump_json(),
        encoding="utf-8",
    )
    cupti_mq = cupti_rec_ok.model_copy(update={
        "cupti_report_json_rel": str(miss_q_rep_p.resolve().relative_to(tmp_path.resolve())),
        "cupti_report_json_sha256": hashlib.sha256(miss_q_rep_p.read_bytes()).hexdigest(),
        "drop_query_count": 3,
    })
    ca_mq = audit_cupti_trial_from_disk(record=cupti_mq, spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64)
    assert ca_mq.passed is False and any("cupti_missing_per_stream_drop_queries" in e for e in ca_mq.audit_errors)

    # V8-2 CODEX COUNTEREXAMPLE: non-global query handles changed from mapped 0x3ff7e60 to 0xdeadbeef MUST FAIL!
    bad_hdl_rep = real_crep.model_copy(update={
        "warmup_drop_queries": [
            q.model_copy(update={"context_handle_hex": "0xdeadbeef"}) if q.context_id else q
            for q in real_crep.warmup_drop_queries
        ],
        "measured_drop_queries": [
            q.model_copy(update={"context_handle_hex": "0xdeadbeef"}) if q.context_id else q
            for q in real_crep.measured_drop_queries
        ],
    })
    bad_hdl_p = c_dir / "bad_ctx_hdl.json"
    bad_hdl_p.write_text(bad_hdl_rep.model_dump_json(), encoding="utf-8")
    ca_bh = audit_cupti_trial_from_disk(
        record=cupti_rec_ok.model_copy(update={
            "cupti_report_json_rel": str(bad_hdl_p.resolve().relative_to(tmp_path.resolve())),
            "cupti_report_json_sha256": hashlib.sha256(bad_hdl_p.read_bytes()).hexdigest(),
        }),
        spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64,
    )
    assert ca_bh.passed is False and any("cupti_drop_query_handle_mismatch" in e for e in ca_bh.audit_errors)

    # V8-2 negative: global (0,0) handle != 0x0, wrong phase in warmup list, malformed handle & contradictory error MUST FAIL!
    bad_g_rep = real_crep.model_copy(update={
        "warmup_drop_queries": [
            real_crep.warmup_drop_queries[0].model_copy(update={"context_handle_hex": "0x3ff7e60", "phase": "measured", "error": "warn"}),
            real_crep.warmup_drop_queries[1].model_copy(update={"context_handle_hex": "unmapped"}),
        ],
    })
    bad_g_p = c_dir / "bad_global_phase.json"
    bad_g_p.write_text(bad_g_rep.model_dump_json(), encoding="utf-8")
    ca_gp = audit_cupti_trial_from_disk(
        record=cupti_rec_ok.model_copy(update={
            "cupti_report_json_rel": str(bad_g_p.resolve().relative_to(tmp_path.resolve())),
            "cupti_report_json_sha256": hashlib.sha256(bad_g_p.read_bytes()).hexdigest(),
        }),
        spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64,
    )
    assert ca_gp.passed is False
    assert any("cupti_drop_query_wrong_phase" in e for e in ca_gp.audit_errors)
    assert any("cupti_global_drop_query_bad_handle_or_stream" in e for e in ca_gp.audit_errors)
    assert any("cupti_drop_query_malformed_handle" in e for e in ca_gp.audit_errors)
    assert any("cupti_drop_query_failed_or_error_present" in e for e in ca_gp.audit_errors)

    # V8-2 negative: arbitrary numeric kind=999 with "10|k" prefix OR context_id=0 activity MUST FAIL!
    bad_kind_ev = c_dir / "bad_kind.jsonl.gz"
    with gzip.open(bad_kind_ev, "wt", encoding="utf-8") as gz:
        gz.write('{"kind":999,"event":"10|_k","start_ns":1000,"end_ns":2000,"context_id":2,"stream_id":14}\n')
    bk_sha = hashlib.sha256(bad_kind_ev.read_bytes()).hexdigest()
    bk_rep = c_dir / "bad_kind_rep.json"
    bk_rep.write_text(real_crep.model_copy(update={"raw_events_sha256": bk_sha}).model_dump_json(), encoding="utf-8")
    ca_bk = audit_cupti_trial_from_disk(
        record=cupti_rec_ok.model_copy(update={
            "raw_events_rel": str(bad_kind_ev.resolve().relative_to(tmp_path.resolve())), "raw_events_sha256": bk_sha,
            "cupti_report_json_rel": str(bk_rep.resolve().relative_to(tmp_path.resolve())),
            "cupti_report_json_sha256": hashlib.sha256(bk_rep.read_bytes()).hexdigest(),
        }),
        spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64,
    )
    assert ca_bk.passed is False and any("cupti_raw_event_kind_prefix_mismatch" in e for e in ca_bk.audit_errors)

    bad_cid_ev = c_dir / "bad_cid.jsonl.gz"
    with gzip.open(bad_cid_ev, "wt", encoding="utf-8") as gz:
        gz.write('{"kind":10,"event":"10|_k","start_ns":1000,"end_ns":2000,"context_id":0,"stream_id":14}\n')
    bc_sha = hashlib.sha256(bad_cid_ev.read_bytes()).hexdigest()
    bc_rep = c_dir / "bad_cid_rep.json"
    bc_rep.write_text(real_crep.model_copy(update={"raw_events_sha256": bc_sha}).model_dump_json(), encoding="utf-8")
    ca_bc = audit_cupti_trial_from_disk(
        record=cupti_rec_ok.model_copy(update={
            "raw_events_rel": str(bad_cid_ev.resolve().relative_to(tmp_path.resolve())), "raw_events_sha256": bc_sha,
            "cupti_report_json_rel": str(bc_rep.resolve().relative_to(tmp_path.resolve())),
            "cupti_report_json_sha256": hashlib.sha256(bc_rep.read_bytes()).hexdigest(),
        }),
        spec=cupti_sp, artifacts_root=tmp_path, approved_pins=pins_n64,
    )
    assert ca_bc.passed is False and any("cupti_raw_event_invalid_ctx_or_stream" in e for e in ca_bc.audit_errors)


def test_v8_1_freeze_cli_shared_checkpoint_to_production_pins_and_none_binder(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V8-1: real freeze-inputs CLI -> preserved checkpoint -> production pins builder -> NONE_W binder + negatives."""
    c_path = tmp_path / "phase1_v9_contract.json"
    assert phase1_cli_main(["--mode", "export-contract", "--out", str(c_path)]) == 0
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
    contract = Phase1FrozenContract.model_validate_json(c_path.read_text(encoding="utf-8"))

    # Build a valid 11-field native <f4 sharpa_wave n=1 checkpoint fixture and pin its SHA across the 3 modules.
    sh_n1 = next(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.scene == "sharpa_wave" and c.nworld == 1 and c.window == "t350_400_self")
    _, _, ckpt_state_n1 = build_consistent_state_and_fields(cell=sh_n1)
    src_ckpt_p = tmp_path / "staged_sharpa_t350_ckpt.npz"
    np.savez(str(src_ckpt_p), allow_pickle=False, **{k: np.ascontiguousarray(ckpt_state_n1[k], dtype=np.dtype("<f4")) for k in CONTINUATION_ELEVEN_FIELDS})
    ckpt_sha = hashlib.sha256(src_ckpt_p.read_bytes()).hexdigest()
    monkeypatch.setattr(track1_stage_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)
    monkeypatch.setattr(inputs_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)
    monkeypatch.setattr(obs_aud_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)

    # Stub ONLY mujoco/stage3_pkg.scenes scene loading & closure verification; exercise REAL CLI + freezer + pins + binder!
    scenes_stub = types.ModuleType("stage3_pkg.scenes")

    def _load_scene(_root: pathlib.Path, scene: str) -> tuple[str, str, None]:
        return scene, "fixture.xml", None

    def _build_inputs(
        _root: pathlib.Path,
        _model: object,
        scene: SceneId,
        nw: int,
        steps: int,
        _amp: float,
        *,
        perm: tuple[int, ...] | None = None,
        start_ctrl_idx: int = 0,
    ) -> tuple[Float32Array, Float32Array, Float32Array, np.ndarray[tuple[int, ...], np.dtype[np.int32]]]:
        _ = start_ctrl_idx
        dims = SCENE_FIELD_DIMS[scene]
        nu = 28 if scene == "sharpa_wave" else 43
        return (
            np.zeros((nw, dims["qpos"]), dtype=np.dtype("<f4")),
            np.zeros((nw, dims["qvel"]), dtype=np.dtype("<f4")),
            np.zeros((steps, nw, nu), dtype=np.dtype("<f4")),
            np.array(perm if perm is not None else tuple(range(nw)), dtype=np.dtype("<i4")),
        )

    setattr(scenes_stub, "load_scene_mjmodel", _load_scene)
    setattr(scenes_stub, "build_frozen_inputs", _build_inputs)
    monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    monkeypatch.setitem(sys.modules, "stage3_pkg.scenes", scenes_stub)
    monkeypatch.setattr(track1_stage_mod, "verify_scene_closure_manifest", lambda *_a: (PINNED_STAGE3A_SCENE_CLOSURE_SHA256, 194))

    out_dir = tmp_path / "frozen_out"
    # Negative 1: wrong-SHA checkpoint MUST fail closed at freeze-inputs!
    bad_ckpt = tmp_path / "wrong_ckpt.npz"
    bad_ckpt.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        phase1_cli_main([
            "--mode", "freeze-inputs", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
            "--local-scenes-dir", str(tmp_path), "--scene-manifest", str(tmp_path / "m.json"),
            "--stage3a-t350-ckpt", str(bad_ckpt), "--out", str(out_dir),
        ])

    # Positive: real freeze-inputs CLI preserves checkpoint under out_dir and populates ONLY t350_400_shared entries!
    rc = phase1_cli_main([
        "--mode", "freeze-inputs", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
        "--local-scenes-dir", str(tmp_path), "--scene-manifest", str(tmp_path / "m.json"),
        "--stage3a-t350-ckpt", str(src_ckpt_p), "--out", str(out_dir),
    ])
    assert rc == 0
    man_p = out_dir / "input_manifest.json"
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
    man, _ = load_verified_input_manifest(man_p, man_sha, artifacts_root=out_dir)
    shared_ents = [e for e in man.entries if e.window == "t350_400_shared"]
    self_ents = [e for e in man.entries if e.window == "t350_400_self"]
    assert len(shared_ents) == 2 and len(self_ents) == 1
    assert all(e.checkpoint_rel_path == "frozen_inputs/stage3a_ac59348e_sharpa_t350_ckpt.npz" and e.checkpoint_sha256 == ckpt_sha for e in shared_ents)
    assert all(e.checkpoint_rel_path == "" and e.checkpoint_sha256 == "" for e in self_ents)
    assert (out_dir / shared_ents[0].checkpoint_rel_path).is_file()

    # Pass frozen manifest through PRODUCTION build_approved_cell_timing_pins_from_job_anchors -> NONE_W binder!
    sh_job = next(j for j in contract.track3b2_jobs if j.gpu_model == "V100" and j.scene == "sharpa_wave")
    sh_vram = next(p for p in contract.vram_guard_profiles if p.gpu_model == "V100")
    fake_ancs: list[Phase1CertifiedAnchorEntry] = []
    for nw in sh_job.nworlds:
        in_e = next(e for e in shared_ents if e.nworld == nw)
        for tv_a in ("ALL_W", "ALL_U", "ALL_PR"):
            tv_lit: Literal["ALL_W", "ALL_U", "ALL_PR"] = tv_a
            fake_ancs.append(Phase1CertifiedAnchorEntry(
                preflight_cell_id=f"pf_{nw}_{tv_a}", scene="sharpa_wave", window="t350_400_shared", nworld=nw,
                timing_variant=tv_lit, approved_input_bundle_sha256=in_e.sha256,
                verified_trace_npz_rel=f"rollouts/pf_{nw}_{tv_a}.npz", verified_trace_npz_sha256="a" * 64,
                verified_final_seven_field_sha256="b" * 64, verified_t0_state_npz_sha256="c" * 64,
                verified_t0_eleven_field_sha256="d" * 64,
            ))
    anc_rec = Phase1CertifiedJobAnchorsReceipt(
        job_id_logical=sh_job.job_id_logical, gpu_model="V100", expected_arch="sm_70", scene="sharpa_wave",
        contract_sha256=c_sha, input_manifest_sha256=man_sha, image_sha256="1" * 64,
        overlay_so_sha256="2" * 64, driver_version="580.82.07", anchors=tuple(fake_ancs),
    )
    prod_pins_by_nw = build_approved_cell_timing_pins_from_job_anchors(
        job=sh_job, vram_profile=sh_vram, anchors_rec=anc_rec, input_manifest=man,
    )
    sh_none_spec = next(
        s for s in contract.track3b2_trials
        if s.track == "timing" and s.gpu_model == "V100" and s.scene == "sharpa_wave" and s.nworld == 64 and s.timing_variant == "NONE_W"
    )
    # Broadcast n=1 checkpoint to n=64 (matching live sharpa_wave shared t350 init) -> NONE_W binder MUST PASS!
    t0_n64 = {
        k: np.ascontiguousarray(np.tile(ckpt_state_n1[k], (64,) + (1,) * (ckpt_state_n1[k].ndim - 1)), dtype=np.dtype("<f4"))
        for k in CONTINUATION_ELEVEN_FIELDS
    }
    ok_b, errs_b = verify_trial_initial_t0_binding(
        spec=sh_none_spec, timing_variant="NONE_W", approved_pins=prod_pins_by_nw[64],
        artifacts_root=out_dir, t0_pre=t0_n64, t0_post=t0_n64,
    )
    assert ok_b is True and errs_b == []

    # Negative 2 (binder not weakened): drifted qpos MUST FAIL NONE_W shared checkpoint binding!
    t0_bad = {k: v.copy() for k, v in t0_n64.items()}
    t0_bad["qpos"][0, 0] = np.float32(float(t0_bad["qpos"][0, 0]) + 1.0)
    ok_d, errs_d = verify_trial_initial_t0_binding(
        spec=sh_none_spec, timing_variant="NONE_W", approved_pins=prod_pins_by_nw[64],
        artifacts_root=out_dir, t0_pre=t0_bad, t0_post=t0_bad,
    )
    assert ok_d is False and any("checkpoint_vs_t0_bitwise_mismatch" in e for e in errs_d)

    # Negative 3: empty/traversal checkpoint_rel_path on shared OR stray checkpoint on self MUST FAIL manifest validation!
    bad_empty = man.model_copy(update={"entries": tuple(
        e.model_copy(update={"checkpoint_rel_path": ""}) if e.window == "t350_400_shared" else e for e in man.entries
    )})
    with pytest.raises(ValueError, match="invalid checkpoint_rel_path"):
        validate_frozen_input_manifest_strict(bad_empty)
    bad_self = man.model_copy(update={"entries": tuple(
        e.model_copy(update={"checkpoint_rel_path": "frozen_inputs/x.npz", "checkpoint_sha256": ckpt_sha}) if e.window == "t350_400_self" else e for e in man.entries
    )})
    with pytest.raises(ValueError, match="must not carry shared Stage 3A checkpoint"):
        validate_frozen_input_manifest_strict(bad_self)

    # Negative 4: missing preserved checkpoint file under artifacts_root MUST FAIL pre-launch manifest load!
    (out_dir / shared_ents[0].checkpoint_rel_path).unlink()
    with pytest.raises(ValueError, match="Shared checkpoint file missing"):
        load_verified_input_manifest(man_p, man_sha, artifacts_root=out_dir)


def test_option_b_slurm_restart_count_parent_preflight_and_child_provenance(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option B: absent SLURM_RESTART_COUNT allowed ONLY with validated Slurm job context; parent/child provenance bound."""
    import navprobe_stage3b.phase1_preflight as pf_mod

    c_path = tmp_path / "phase1_v9_contract.json"
    assert phase1_cli_main(["--mode", "export-contract", "--out", str(c_path)]) == 0
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
    man_p = tmp_path / "input_manifest.json"
    man_p.write_text(
        FrozenInputManifest(scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256, entries=()).model_dump_json(indent=2),
        encoding="utf-8",
    )
    m_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

    xdg, cuda_c, scenes_d = tmp_path / "xdg", tmp_path / "cuda", tmp_path / "scenes"
    for d in (xdg, cuda_c, scenes_d):
        d.mkdir()
    sif_p = tmp_path / "navprobe-cu128.sif"
    sif_p.write_bytes(b"sif-v3-a2")
    sif_sha = hashlib.sha256(sif_p.read_bytes()).hexdigest()
    so_p = tmp_path / "libwarp_det_overlay_cu128_sm_80.so"
    so_p.write_bytes(b"so-sm80")
    so_sha = hashlib.sha256(so_p.read_bytes()).hexdigest()
    img_rec_p = tmp_path / "image_record.json"
    img_rec_p.write_text(
        ImageRecord(
            project="navprobe-stage3b", image_name="navprobe-cu128.sif", image_path=str(sif_p),
            image_sha256=sif_sha, git_commit="b" * 40, build_job_id="60521000", build_partition="free", build_qos="low",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    img_rec_sha = hashlib.sha256(img_rec_p.read_bytes()).hexdigest()
    ov_rec_p = tmp_path / "overlay_sm80.json"
    ov_rec_p.write_text(
        OverlayBuildReceipt(
            cohort="cu128", target_arch="sm_80", target_arch_int=80, compiled_arch_symbol=80,
            cudart_version_symbol=12080, warp_commit="a" * 40, cccl_commit="b" * 40,
            nvcc_path="/usr/local/cuda/bin/nvcc", nvcc_version="12.8.93", gxx_version="12.3.0",
            command=["nvcc"], dep_command=["nvcc", "-M"], inputs_sha256={"det_overlay.cu": "1" * 64},
            dep_raw_file="dep.d", dep_raw_sha256="2" * 64, included_header_count=10,
            included_closure_digest_sha256="3" * 64, header_closure_tar_file="headers.tar.gz",
            header_closure_tar_sha256="4" * 64, cuobjdump_elf_sections=[".text.sm_80"],
            output_so_name=so_p.name, output_so_sha256=so_sha, output_so_bytes=len(b"so-sm80"),
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    ov_rec_sha = hashlib.sha256(ov_rec_p.read_bytes()).hexdigest()
    monkeypatch.setattr(pf_mod, "verify_scene_closure_manifest", lambda *_a: (PINNED_STAGE3A_SCENE_CLOSURE_SHA256, PINNED_STAGE3A_SCENE_CLOSURE_FILES))

    wp_rt = WarpRuntimeProvenance(
        warp_package_version="1.20.0", warp_toolkit_version="12.9", warp_driver_version="13.0",
        cuda_driver_api_version=13000, nvrtc_version="12.9", nvrtc_source="warp_runtime_wp_nvrtc_version",
        nvrtc_supported_archs=[70, 80, 89], overlay_cudart_version=12080,
    )
    tel_a30 = make_healthy_telemetry("GPU-a30-fixture", free_mib=23500.0, total_mib=24576.0)
    base_slurm_env: dict[str, str] = {
        "TMPDIR": str(tmp_path), "XDG_CACHE_HOME": str(xdg), "CUDA_CACHE_PATH": str(cuda_c),
        "SLURM_JOB_ID": "60520636", "SLURM_JOB_PARTITION": "free-gpu", "SLURM_JOB_QOS": "low",
        "SLURM_NODELIST": "hpc3-gpu-24-08", "CUDA_VISIBLE_DEVICES": "0", "APPTAINER_CONTAINER": str(sif_p),
    }

    def _run_parent(env: dict[str, str]) -> Phase1NodeRunProvenance:
        _rec, prov = verify_allocated_node_preflight_strict(
            contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
            expected_input_manifest_sha256=m_sha, gpu_model="A30", detected_arch="sm_80",
            detected_sm_count=56, detected_gpu_name="NVIDIA A30", detected_gpu_uuid="GPU-a30-fixture",
            detected_driver_version="580.82.07", telemetry=tel_a30, warp_runtime=wp_rt,
            installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
            installed_package_record_sha256={k: "1" * 64 for k in COHORT_PACKAGE_PINS["cu128"]},
            env=env, local_scenes_dir=scenes_d, scene_manifest=tmp_path / "m.json",
            image_record_path=img_rec_p, expected_image_record_sha256=img_rec_sha,
            container_env_git_commit="b" * 40, overlay_so_path=so_p, overlay_receipt_path=ov_rec_p,
            expected_overlay_receipt_sha256=ov_rec_sha, overlay_abi_version=2, overlay_compiled_arch=80,
            overlay_cudart_version=12080, prior_rollouts_dir=None, artifacts_root=tmp_path,
            target_ladder_stage="ladder_n1", require_slurm=True, require_initial_empty_cache=True,
        )
        return prov

    # 1. Positive: realistic HPC3 absent SLURM_RESTART_COUNT passes parent preflight AND child binding!
    prov_absent = _run_parent(dict(base_slurm_env))
    assert prov_absent.slurm.slurm_restart_count == 0
    assert prov_absent.slurm_restart_count_raw is None
    assert prov_absent.slurm_restart_count_source == "absent_in_slurm_env_verify_via_sacct"
    prov_abs_p = tmp_path / "prov_absent.json"
    prov_abs_p.write_text(prov_absent.model_dump_json(indent=2), encoding="utf-8")
    prov_abs_sha = hashlib.sha256(prov_abs_p.read_bytes()).hexdigest()
    child_abs = verify_child_worker_against_job_provenance(
        job_provenance_path=prov_abs_p, expected_job_provenance_sha256=prov_abs_sha, requested_gpu_model="A30",
        contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
        expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
        env=dict(base_slurm_env), detected_gpu_uuid="GPU-a30-fixture", require_slurm=True,
    )
    assert child_abs.slurm_restart_count_raw is None and child_abs.slurm_restart_count_source == "absent_in_slurm_env_verify_via_sacct"

    # 2. Positive: explicit SLURM_RESTART_COUNT="0" passes parent preflight AND child binding!
    env_explicit = {**base_slurm_env, "SLURM_RESTART_COUNT": "0"}
    prov_exp = _run_parent(env_explicit)
    assert prov_exp.slurm.slurm_restart_count == 0
    assert prov_exp.slurm_restart_count_raw == "0"
    assert prov_exp.slurm_restart_count_source == "env_explicit"
    prov_exp_p = tmp_path / "prov_exp.json"
    prov_exp_p.write_text(prov_exp.model_dump_json(indent=2), encoding="utf-8")
    prov_exp_sha = hashlib.sha256(prov_exp_p.read_bytes()).hexdigest()
    assert verify_child_worker_against_job_provenance(
        job_provenance_path=prov_exp_p, expected_job_provenance_sha256=prov_exp_sha, requested_gpu_model="A30",
        contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
        expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
        env=env_explicit, detected_gpu_uuid="GPU-a30-fixture", require_slurm=True,
    ).slurm_restart_count_source == "env_explicit"

    # 3. Negatives: empty, whitespace, malformed, nonzero SLURM_RESTART_COUNT MUST FAIL in parent & child!
    for bad_val, pat in (("", "Empty or whitespace"), ("   ", "Empty or whitespace"), ("abc", "Malformed"), ("1", "nonzero")):
        with pytest.raises(RuntimeError, match=pat):
            _run_parent({**base_slurm_env, "SLURM_RESTART_COUNT": bad_val})
        with pytest.raises(RuntimeError, match=pat):
            verify_child_worker_against_job_provenance(
                job_provenance_path=prov_abs_p, expected_job_provenance_sha256=prov_abs_sha, requested_gpu_model="A30",
                contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
                expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
                env={**base_slurm_env, "SLURM_RESTART_COUNT": bad_val}, detected_gpu_uuid="GPU-a30-fixture", require_slurm=True,
            )

    # 4. Negatives: absent SLURM_RESTART_COUNT with missing/invalid Slurm job context MUST FAIL!
    for bad_env in (
        {k: v for k, v in base_slurm_env.items() if k != "SLURM_JOB_ID"},
        {k: v for k, v in base_slurm_env.items() if k != "SLURM_JOB_PARTITION"},
        {**base_slurm_env, "SLURM_JOB_PARTITION": "standard"},
        {k: v for k, v in base_slurm_env.items() if k != "SLURM_NODELIST"},
    ):
        with pytest.raises(RuntimeError, match="without validated Slurm context"):
            _run_parent(bad_env)

    # 5. Negatives: child vs parent restart-count provenance mismatch MUST FAIL both ways!
    with pytest.raises(RuntimeError, match="SLURM_RESTART_COUNT provenance mismatch"):
        verify_child_worker_against_job_provenance(
            job_provenance_path=prov_abs_p, expected_job_provenance_sha256=prov_abs_sha, requested_gpu_model="A30",
            contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
            expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
            env=env_explicit, detected_gpu_uuid="GPU-a30-fixture", require_slurm=True,
        )
    with pytest.raises(RuntimeError, match="SLURM_RESTART_COUNT provenance mismatch"):
        verify_child_worker_against_job_provenance(
            job_provenance_path=prov_exp_p, expected_job_provenance_sha256=prov_exp_sha, requested_gpu_model="A30",
            contract_path=c_path, expected_contract_sha256=c_sha, input_manifest_path=man_p,
            expected_input_manifest_sha256=m_sha, local_scenes_dir=scenes_d, overlay_so_path=so_p,
            env=dict(base_slurm_env), detected_gpu_uuid="GPU-a30-fixture", require_slurm=True,
        )
