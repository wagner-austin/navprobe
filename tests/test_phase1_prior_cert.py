"""Counterexample and invariant tests for v3-a4 in-process receipt reuse, CPU prior-stage certification, image bridge, and TOCTOU snapshot safety."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from test_phase1_runtime import (
    qpos_based_mock_kinematics,
    write_complete_rollout_fixture,
)

from navprobe_stage3b.phase0_constants import (
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ArchSm,
)
from navprobe_stage3b.phase0_host_schema import ImageRecord
from navprobe_stage3b.phase0_schema import OverlayBuildReceipt
from navprobe_stage3b.phase1_audit import resolve_cell_endpoint_pins
from navprobe_stage3b.phase1_audit_csr import BaseHardwarePins, EndpointProvenancePins
from navprobe_stage3b.phase1_audit_edges import (
    audit_frozen_comparison_edge_from_disk,
    certify_completed_ladder_stages_from_disk,
)
from navprobe_stage3b.phase1_inputs import FrozenInputManifest, FrozenInputManifestEntry
from navprobe_stage3b.phase1_physical_witness import KinematicWitnessArrays
from navprobe_stage3b.phase1_plan import build_phase1_frozen_contract
from navprobe_stage3b.phase1_prior_cert import (
    make_preverified_rollout_entry,
    verify_and_materialize_prior_cert_receipt,
)
from navprobe_stage3b.phase1_prior_cert_cpu import (
    build_input_bundle_sha_by_cell,
    certify_prior_stages_cpu,
)
from navprobe_stage3b.phase1_prior_cert_schema import (
    PriorCertBridgeOptions,
    PriorLadderCertificationReceipt,
    ReviewedImageBridge,
    image_pair_explicitly_bridged,
)
from navprobe_stage3b.phase1_schema import Phase1FrozenContract, Phase1RolloutRecord
from navprobe_stage3b.phase1_slurm_wrappers import (
    Phase1PinnedRemotePaths,
    render_certify_prior_stages_cpu_spec,
    render_track3b1_single_stage_spec,
    render_track3b2_job_spec,
)

SRC_IMG = "1" * 64
PROD_IMG = "2" * 64
THIRD_IMG = "3" * 64
OV_SHA = "4" * 64
DRIVER = "580.82.07"


def _write_fake_scene_closure(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, str]:
    root_dir = tmp_path / "scene_root"
    (root_dir / "scenes").mkdir(parents=True, exist_ok=True)
    f = root_dir / "scenes" / "dummy.xml"
    f.write_text("<mujoco/>", encoding="utf-8")
    fsha = hashlib.sha256(f.read_bytes()).hexdigest()
    manifest_p = root_dir / "scene_closure_manifest.json"
    manifest_p.write_text(
        json.dumps({"schema_version": 1, "generated_utc": "2026-12-11", "pins": {}, "file_count": 1, "files_sha256": {"dummy.xml": fsha}}),
        encoding="utf-8",
    )
    from navprobe_stage3b.phase0_compare import verify_scene_closure_manifest

    csha, _ = verify_scene_closure_manifest(root_dir, manifest_p)
    return root_dir, manifest_p, csha


def _build_ladder_n1_fixture(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gpu_model: Literal["V100", "A30"] = "V100",
    source_img: str = SRC_IMG,
    producer_img: str = PROD_IMG,
    overlay_sha: str = OV_SHA,
) -> tuple[
    Phase1FrozenContract,
    pathlib.Path,
    str,
    pathlib.Path,
    str,
    pathlib.Path,
    pathlib.Path,
    str,
    pathlib.Path,
    str,
    pathlib.Path,
    str,
    pathlib.Path,
    pathlib.Path,
    FrozenInputManifest,
    dict[str, Phase1RolloutRecord],
]:
    contract = build_phase1_frozen_contract()
    art_root = tmp_path / "artifacts"
    prior_dir = art_root / f"track3b1_{gpu_model}_60525518"
    prior_dir.mkdir(parents=True, exist_ok=True)

    n1_cells = [c for c in contract.track3b1_cells if c.gpu_model == gpu_model and c.ladder_stage == "ladder_n1"]
    entries_by_key: dict[str, FrozenInputManifestEntry] = {}
    records_by_id: dict[str, Phase1RolloutRecord] = {}
    for cell in n1_cells:
        rec, _npz, ent = write_complete_rollout_fixture(
            artifacts_root=art_root,
            cell=cell,
            image_sha=source_img,
            overlay_sha=overlay_sha,
            driver_version=DRIVER,
        )
        # Relocate trace/t0/ckpt into immutable prior_dir while keeping record consistent!
        new_trace_rel = f"{prior_dir.name}/{cell.cell_id}_trace.npz"
        new_t0_rel = f"{prior_dir.name}/{cell.cell_id}_t0_state.npz"
        (art_root / new_trace_rel).write_bytes((art_root / rec.trace_npz_rel).read_bytes())
        (art_root / new_t0_rel).write_bytes((art_root / rec.t0_state_npz_rel).read_bytes())
        if cell.saves_self_t350_ckpt:
            src_ck = art_root / f"rollouts/{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
            dst_ck = prior_dir / f"{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
            dst_ck.write_bytes(src_ck.read_bytes())
        upd_ckpt_rel = (
            f"{prior_dir.name}/{cell.gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
            if cell.checkpoint_source == "self_n1_t350"
            else rec.checkpoint_npz_rel
        )
        rec2 = rec.model_copy(
            update={
                "trace_npz_rel": new_trace_rel,
                "t0_state_npz_rel": new_t0_rel,
                "checkpoint_npz_rel": upd_ckpt_rel,
                "slurm_job_id": "60525518",
            }
        )
        (prior_dir / f"{cell.cell_id}_record.json").write_text(
            rec2.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        records_by_id[cell.cell_id] = rec2
        entries_by_key[ent.bundle_key] = ent

    # Add lightweight manifest entries for non-n1 unique bundle keys (no giant 256-world NPZ traces needed)
    import navprobe_stage3b.phase1_inputs as inputs_mod
    from navprobe_stage3b.phase1_inputs import make_input_bundle_key

    shared_ck_rel = "frozen_inputs/sharpa_t350_ckpt.npz"
    shared_ck_p = art_root / shared_ck_rel
    shared_ck_p.parent.mkdir(parents=True, exist_ok=True)
    shared_ck_p.write_bytes(b"synthetic-shared-t350-ckpt")
    shared_ck_sha = hashlib.sha256(shared_ck_p.read_bytes()).hexdigest()
    monkeypatch.setattr(inputs_mod, "STAGE3A_T350_CKPT_SHA256", shared_ck_sha)

    for cell in contract.track3b1_cells:
        if cell.gpu_model != gpu_model or cell.ladder_stage == "ladder_n1":
            continue
        bkey = make_input_bundle_key(
            scene=cell.scene, window=cell.window, nworld=cell.nworld,
            steps=cell.steps, logical_env_ids=cell.logical_env_ids,
        )
        if bkey in entries_by_key:
            continue
        in_rel = f"frozen_inputs/{bkey}.npz"
        in_p = art_root / in_rel
        in_p.parent.mkdir(parents=True, exist_ok=True)
        in_p.write_bytes(b"stub-bundle-" + bkey.encode("utf-8"))
        ck_rel = shared_ck_rel if cell.window == "t350_400_shared" else ""
        ck_sha = shared_ck_sha if cell.window == "t350_400_shared" else ""
        entries_by_key[bkey] = FrozenInputManifestEntry(
            bundle_key=bkey, scene=cell.scene, window=cell.window, nworld=cell.nworld, steps=cell.steps,
            logical_env_ids=cell.logical_env_ids, rel_path=in_rel,
            sha256=hashlib.sha256(in_p.read_bytes()).hexdigest(),
            checkpoint_rel_path=ck_rel, checkpoint_sha256=ck_sha,
        )

    # Build manifest
    man = FrozenInputManifest(
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        entries=tuple(entries_by_key[k] for k in sorted(entries_by_key)),
    )
    man_p = art_root / "input_manifest.json"
    man_p.write_text(man.model_dump_json(indent=2) + "\n", encoding="utf-8")
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

    contract_p = tmp_path / "phase1_contract.json"
    contract_p.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    contract_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()

    scenes_dir, scene_manifest, scene_sha = _write_fake_scene_closure(tmp_path)

    img_rec = ImageRecord(
        project="navprobe-stage3b",
        image_name="navprobe-cu128-v3-a4",
        image_path="/pub/wagnera3/images/navprobe-cu128-v3-a4/navprobe-cu128.sif",
        image_sha256=producer_img,
        git_commit="a" * 40,
        build_job_id="60599999",
        build_partition="free",
        build_qos="low",
    )
    img_rec_p = tmp_path / "image_record_v3_a4.json"
    img_rec_p.write_text(img_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    img_rec_sha = hashlib.sha256(img_rec_p.read_bytes()).hexdigest()

    arch: ArchSm = "sm_70" if gpu_model == "V100" else "sm_80"
    arch_int = 70 if arch == "sm_70" else 80
    ov_rec = OverlayBuildReceipt(
        cohort="cu128",
        target_arch=arch,
        target_arch_int=arch_int,
        compiled_arch_symbol=arch_int,
        cudart_version_symbol=12080,
        warp_commit="40c0224dcff24eddfdccfc0dd74eaa04ef69c8e9",
        cccl_commit="5fb1013e3c6f72877a2ebd30f54fe5158d64eec4",
        nvcc_path="/usr/local/cuda/bin/nvcc",
        nvcc_version="Cuda compilation tools, release 12.8",
        gxx_version="g++ 13.3.0",
        command=["nvcc"],
        dep_command=["nvcc", "-M"],
        inputs_sha256={"det_overlay.cu": "c" * 64},
        dep_raw_file=f"deps_{arch}.d",
        dep_raw_sha256="d" * 64,
        included_header_count=1,
        included_closure_digest_sha256="e" * 64,
        header_closure_tar_file=f"headers_{arch}.tar.gz",
        header_closure_tar_sha256="f" * 64,
        cuobjdump_elf_sections=[f".text.sm_{arch_int}"],
        output_so_name=f"libwarp_det_overlay_cu128_{arch}.so",
        output_so_sha256=overlay_sha,
        output_so_bytes=4096,
    )
    ov_rec_p = tmp_path / f"overlay_receipt_{arch}.json"
    ov_rec_p.write_text(ov_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    ov_rec_sha = hashlib.sha256(ov_rec_p.read_bytes()).hexdigest()

    return (
        contract, contract_p, contract_sha, man_p, man_sha,
        scenes_dir, scene_manifest, scene_sha,
        img_rec_p, img_rec_sha, ov_rec_p, ov_rec_sha,
        art_root, prior_dir, man, records_by_id,
    )


def test_in_process_receipt_reuse_runs_oracle_once_per_cell_and_rejects_mismatches(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        contract, _cp, _csha, _mp, _msha,
        _sdir, _sman, _ssha, _irp, _irsha, _ovp, _ovsha,
        art_root, _pdir, man, recs_by_id,
    ) = _build_ladder_n1_fixture(tmp_path, monkeypatch)

    call_count = 0

    def counting_oracle(
        scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
        qpos: npt.NDArray[np.float32],
        env_ids: tuple[int, ...],
    ) -> KinematicWitnessArrays:
        nonlocal call_count
        call_count += 1
        return qpos_based_mock_kinematics(scene, qpos, env_ids)

    base_pins = BaseHardwarePins(
        approved_image_sha256=SRC_IMG,
        approved_overlay_so_sha256=OV_SHA,
        approved_driver_version=DRIVER,
    )
    certified, cell_auds, edge_auds = certify_completed_ladder_stages_from_disk(
        rollout_records=tuple(recs_by_id.values()),
        planned_cells=contract.track3b1_cells,
        planned_edges=contract.track3b1_edges,
        artifacts_root=art_root,
        gpu_model="V100",
        base_pins=base_pins,
        input_manifest=man,
        kinematic_recomputer=counting_oracle,
    )
    assert certified == {"ladder_n1"}
    assert len(cell_auds) == 7
    assert len(edge_auds) == 5
    # Exact 1x per cell (NOT 7 + 2*5 = 17!)
    assert call_count == 7

    # Counterexample: mismatched preverified receipt (mutated pins, mutated record, wrong root) MUST fail loudly!
    edge = next(e for e in contract.track3b1_edges if e.stratum == "within_arch" and e.cell_a_id in recs_by_id and e.cell_b_id in recs_by_id)
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    ca, cb = cell_by_id[edge.cell_a_id], cell_by_id[edge.cell_b_id]
    ra, rb = recs_by_id[edge.cell_a_id], recs_by_id[edge.cell_b_id]
    aud_a = next(a for a in cell_auds if a.cell_id == ca.cell_id)
    pins_a = resolve_cell_endpoint_pins(base_pins=base_pins, cell=ca, input_manifest=man)
    pins_b = resolve_cell_endpoint_pins(base_pins=base_pins, cell=cb, input_manifest=man)
    pv_a = make_preverified_rollout_entry(record=ra, artifacts_root=art_root, pins=pins_a, receipt=aud_a)

    wrong_pins_a = EndpointProvenancePins(
        approved_image_sha256=PROD_IMG,
        approved_overlay_so_sha256=pins_a.approved_overlay_so_sha256,
        approved_driver_version=pins_a.approved_driver_version,
        approved_input_bundle_sha256=pins_a.approved_input_bundle_sha256,
        approved_checkpoint_sha256=pins_a.approved_checkpoint_sha256,
    )
    with pytest.raises(ValueError, match="PreverifiedRolloutEntry binding mismatch"):
        audit_frozen_comparison_edge_from_disk(
            edge=edge, cell_a=ca, cell_b=cb, record_a=ra, record_b=rb,
            artifacts_root=art_root, pins_a=wrong_pins_a, pins_b=pins_b,
            kinematic_recomputer=counting_oracle, preverified_a=pv_a,
        )

    mutated_ra = ra.model_copy(update={"slurm_job_id": "99999999"})
    with pytest.raises(ValueError, match="PreverifiedRolloutEntry binding mismatch"):
        audit_frozen_comparison_edge_from_disk(
            edge=edge, cell_a=ca, cell_b=cb, record_a=mutated_ra, record_b=rb,
            artifacts_root=art_root, pins_a=pins_a, pins_b=pins_b,
            kinematic_recomputer=counting_oracle, preverified_a=pv_a,
        )

    failed_aud = aud_a.model_copy(update={"passed": False})
    with pytest.raises(ValueError, match="Refusing PreverifiedRolloutEntry"):
        make_preverified_rollout_entry(record=ra, artifacts_root=art_root, pins=pins_a, receipt=failed_aud)


def test_cpu_prior_cert_image_separation_counterexamples_and_toctou_snapshot(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        contract, cp, csha, mp, msha,
        sdir, sman, ssha, irp, irsha, ovp, ovsha,
        art_root, pdir, man, _recs_by_id,
    ) = _build_ladder_n1_fixture(tmp_path, monkeypatch)

    bridge = ReviewedImageBridge(
        source_image_sha256=SRC_IMG,
        consumer_image_sha256=PROD_IMG,
        bridge_reason="v3-a4 changes certification orchestration only; zero simulator/kernel/control/wheel diffs",
    )
    assert image_pair_explicitly_bridged(SRC_IMG, PROD_IMG, bridge)
    assert not image_pair_explicitly_bridged(SRC_IMG, PROD_IMG, None)
    assert not image_pair_explicitly_bridged(THIRD_IMG, PROD_IMG, bridge)

    out_cert = tmp_path / "v100_prior_cert.json"
    receipt, cert_sha = certify_prior_stages_cpu(
        contract_path=cp, expected_contract_sha256=csha,
        input_manifest_path=mp, expected_input_manifest_sha256=msha,
        gpu_model="V100", local_scenes_dir=sdir, scene_manifest=sman,
        image_record_path=irp, expected_image_record_sha256=irsha,
        overlay_receipt_path=ovp, expected_overlay_receipt_sha256=ovsha,
        expected_source_image_sha256=SRC_IMG, approved_driver_version=DRIVER,
        prior_rollouts_dirs=(pdir,), artifacts_root=art_root,
        expected_certified_stages=("ladder_n1",), out_path=out_cert,
        kinematic_recomputer=qpos_based_mock_kinematics,
    )
    # Three-way separation: producer=v3-a4 (PROD_IMG), source=v3-a3 (SRC_IMG); never relabeled!
    assert receipt.producer_image_sha256 == PROD_IMG
    assert receipt.source_image_sha256 == SRC_IMG
    assert all(c.source_image_sha256 == SRC_IMG for c in receipt.verified_cells)

    in_map = build_input_bundle_sha_by_cell(contract, "V100", man)

    # 1. Unbridged source!=consumer MUST fail closed!
    with pytest.raises(RuntimeError, match="Unbridged prior source image"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=out_cert, expected_receipt_sha256=cert_sha, reviewed_image_bridge=None),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_unbridged",
        )

    # 2. Wrong receipt SHA -> rejected
    with pytest.raises(RuntimeError, match="Prior certification receipt SHA-256 mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=out_cert, expected_receipt_sha256="0" * 64, reviewed_image_bridge=bridge),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_badsha",
        )

    # 3. Wrong driver / wrong gpu_model / wrong overlay -> rejected
    opts_ok = PriorCertBridgeOptions(receipt_path=out_cert, expected_receipt_sha256=cert_sha, reviewed_image_bridge=bridge)
    with pytest.raises(RuntimeError, match="driver_version mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=opts_ok, contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version="595.71.05", live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_drv",
        )
    with pytest.raises(RuntimeError, match="gpu_model mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=opts_ok, contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="A30", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_gpu",
        )
    with pytest.raises(RuntimeError, match="overlay_so_sha256 mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=opts_ok, contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256="9" * 64, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_ov",
        )

    # 4. Incomplete cell set, duplicate cell, non-contiguous stages, path traversal -> rejected
    incomplete = receipt.model_copy(update={"verified_cells": receipt.verified_cells[:-1]})
    inc_p = tmp_path / "inc.json"
    inc_p.write_text(incomplete.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cell coverage mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=inc_p, expected_receipt_sha256=hashlib.sha256(inc_p.read_bytes()).hexdigest(), reviewed_image_bridge=bridge),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_inc",
        )

    dup_rec = receipt.model_copy(update={"verified_cells": receipt.verified_cells + (receipt.verified_cells[0],)})
    dup_p = tmp_path / "dup.json"
    dup_p.write_text(dup_rec.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Duplicate cell_ids"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=dup_p, expected_receipt_sha256=hashlib.sha256(dup_p.read_bytes()).hexdigest(), reviewed_image_bridge=bridge),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_dup",
        )

    non_contig = receipt.model_copy(update={"certified_stages": ("ladder_n1", "ladder_n64")})
    nc_p = tmp_path / "nc.json"
    nc_p.write_text(non_contig.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous prefix"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=nc_p, expected_receipt_sha256=hashlib.sha256(nc_p.read_bytes()).hexdigest(), reviewed_image_bridge=bridge),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_nc",
        )

    bad_path_dict = json.loads(out_cert.read_text(encoding="utf-8"))
    bad_path_dict["verified_cells"][0]["trace_rel"] = "../outside.npz"
    with pytest.raises(ValueError, match="Path traversal rejected"):
        PriorLadderCertificationReceipt.model_validate_json(json.dumps(bad_path_dict))

    # 5. Valid explicit bridge materializes TOCTOU-safe snapshot; subsequent source corruption cannot poison snapshot!
    snap = verify_and_materialize_prior_cert_receipt(
        options=PriorCertBridgeOptions(receipt_path=out_cert, expected_receipt_sha256=cert_sha, reviewed_image_bridge=bridge),
        contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
        expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
        live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
        input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_good",
    )
    assert snap.certified_stages == {"ladder_n1"}
    assert len(snap.records_by_cell) == 7
    first_snap = receipt.verified_cells[0]
    orig_trace = art_root / first_snap.trace_rel
    orig_bytes = orig_trace.read_bytes()

    # Corrupt original on disk -> fresh verification MUST fail, while materialized snapshot remains intact!
    orig_trace.write_bytes(b"corrupted-after-check")
    with pytest.raises(RuntimeError, match="Prior artifact SHA-256 mismatch"):
        verify_and_materialize_prior_cert_receipt(
            options=PriorCertBridgeOptions(receipt_path=out_cert, expected_receipt_sha256=cert_sha, reviewed_image_bridge=bridge),
            contract=contract, expected_contract_sha256=csha, expected_input_manifest_sha256=msha,
            expected_scene_closure_sha256=ssha, gpu_model="V100", consumer_image_sha256=PROD_IMG,
            live_driver_version=DRIVER, live_overlay_so_sha256=OV_SHA, artifacts_root=art_root,
            input_manifest_bundle_sha_by_cell=in_map, default_snapshot_root=tmp_path / "snap_corrupt",
        )
    assert (snap.snapshot_root / first_snap.trace_rel).read_bytes() == orig_bytes

    # 6. Bridged cross-image edge comparison reading endpoint A from TOCTOU snapshot (after source corruption!) vs endpoint B stamped PROD_IMG
    edge_b = next(
        e for e in contract.track3b1_edges
        if e.stratum == "within_arch" and e.cell_a_id in snap.records_by_cell and e.cell_b_id in snap.records_by_cell
    )
    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells}
    ca, cb = cell_by_id[edge_b.cell_a_id], cell_by_id[edge_b.cell_b_id]
    ra = snap.records_by_cell[ca.cell_id]
    rb_prod = snap.records_by_cell[cb.cell_id].model_copy(update={"image_sha256": PROD_IMG})
    base_src = BaseHardwarePins(approved_image_sha256=SRC_IMG, approved_overlay_so_sha256=OV_SHA, approved_driver_version=DRIVER)
    base_prod = BaseHardwarePins(approved_image_sha256=PROD_IMG, approved_overlay_so_sha256=OV_SHA, approved_driver_version=DRIVER)
    pins_a = resolve_cell_endpoint_pins(base_pins=base_src, cell=ca, input_manifest=man)
    pins_b = resolve_cell_endpoint_pins(base_pins=base_prod, cell=cb, input_manifest=man)
    # Without bridge -> MUST fail closed with within_arch_image_mismatch
    unbridged_aud = audit_frozen_comparison_edge_from_disk(
        edge=edge_b, cell_a=ca, cell_b=cb, record_a=ra, record_b=rb_prod,
        artifacts_root=art_root, artifacts_root_a=snap.snapshot_root, artifacts_root_b=snap.snapshot_root,
        pins_a=pins_a, pins_b=pins_b, kinematic_recomputer=qpos_based_mock_kinematics,
    )
    assert not unbridged_aud.edge_passed
    assert "within_arch_image_pin_mismatch" in unbridged_aud.rejection_reasons

    # With explicit bridge -> passes using TOCTOU snapshot even though orig_trace was corrupted!
    edge_aud = audit_frozen_comparison_edge_from_disk(
        edge=edge_b, cell_a=ca, cell_b=cb, record_a=ra, record_b=rb_prod,
        artifacts_root=art_root, artifacts_root_a=snap.snapshot_root, artifacts_root_b=snap.snapshot_root,
        pins_a=pins_a, pins_b=pins_b, kinematic_recomputer=qpos_based_mock_kinematics,
        reviewed_image_bridge=bridge,
    )
    assert edge_aud.edge_passed
    assert edge_aud.trace_verdict is not None and edge_aud.trace_verdict.unequal_float32_words == 0


def test_v3_a4_slurm_wrapper_renderers_bind_pins_and_zero_gpu_for_cpu_cert() -> None:
    contract = build_phase1_frozen_contract()
    pins = Phase1PinnedRemotePaths(
        contract_remote_path="/pub/wagnera3/navprobe-stage3b/staging/phase1_v9_contract.json",
        contract_sha256="a" * 64,
        input_manifest_remote_path="/pub/wagnera3/navprobe-stage3b/phase1_runs/input_manifest.json",
        input_manifest_sha256="b" * 64,
        image_record_remote_path="/pub/wagnera3/navprobe-stage3b/staging/image_record_v3_a4.json",
        image_record_sha256="c" * 64,
        overlay_dir_remote="/pub/wagnera3/navprobe-stage3b/attempts/phase0a_overlay_build_60488518",
        overlay_receipt_sha256_by_arch={"sm_70": "d" * 64, "sm_80": "e" * 64},
        overlay_so_sha256_by_arch={"sm_70": "f" * 64, "sm_80": "0" * 64},
    )
    cpu_sp = render_certify_prior_stages_cpu_spec(
        name="phase1-certify-v100-prefix-cpu",
        gpu_model="V100",
        pins=pins,
        expected_source_image_sha256=SRC_IMG,
        approved_driver_version=DRIVER,
        prior_rollouts_dirs_remote=("/pub/wagnera3/navprobe-stage3b/phase1_runs/track3b1_V100_60525518",),
        expected_certified_stages=("ladder_n1", "ladder_n9", "ladder_n64"),
        out_receipt_remote_path="/pub/wagnera3/navprobe-stage3b/phase1_runs/prior_certs/v100_prefix_cert.json",
    )
    assert cpu_sp.partition == "free" and cpu_sp.gpu_count == 0 and cpu_sp.gpu_model is None
    assert "--mode certify-prior-stages-cpu" in cpu_sp.command

    gpu_sp = render_track3b1_single_stage_spec(
        name="phase1-track3b1-V100-large-only",
        gpu_model="V100",
        target_ladder_stage="ladder_large",
        pins=pins,
        prior_cert_receipt_remote_path="/pub/wagnera3/navprobe-stage3b/phase1_runs/prior_certs/v100_prefix_cert.json",
        expected_prior_cert_receipt_sha256="1" * 64,
        bridge_source_image_sha256=SRC_IMG,
        bridge_reason="v3-a4 certification-only bridge",
        wall_minutes=25,
    )
    assert gpu_sp.partition == "free-gpu" and gpu_sp.gpu_model == "V100" and gpu_sp.minutes == 25
    assert "track3b1_V100_large_${SLURM_JOB_ID}" in gpu_sp.command
    assert "--prior-cert-receipt" in gpu_sp.command and "--bridge-source-image-sha256" in gpu_sp.command

    t2_sp = render_track3b2_job_spec(
        contract=contract,
        job_id_logical="t3b2__A30__sharpa_wave__n64_256",
        pins=pins,
        preflight_rollouts_dir_remote="/pub/wagnera3/navprobe-stage3b/phase1_runs/track3b1_A30_60524975",
        prior_cert_receipt_remote_path="/pub/wagnera3/navprobe-stage3b/phase1_runs/prior_certs/a30_full_cert.json",
        expected_prior_cert_receipt_sha256="2" * 64,
        bridge_source_image_sha256=SRC_IMG,
        bridge_reason="v3-a4 certification-only bridge",
    )
    assert "--prior-cert-receipt" in t2_sp.command and "track3b1_A30_60524975" in t2_sp.command
