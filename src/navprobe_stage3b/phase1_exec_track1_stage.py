"""Allocated-node Stage 3B Phase 1 frozen-input builder and Track 3B-1 stage orchestrator (V6-2, V6-4, V6-5)."""

from __future__ import annotations

import pathlib
import subprocess
import sys
from collections.abc import Callable
from typing import Literal

import numpy as np

from navprobe_stage3b.phase0_compare import verify_scene_closure_manifest
from navprobe_stage3b.phase0_schema import Hpc3GpuModel
from navprobe_stage3b.phase1_audit import (
    BaseHardwarePins,
    KinematicRecomputeFn,
    VerifiedEdgeAuditReceipt,
    VerifiedRolloutArtifactReceipt,
    audit_frozen_comparison_edge_from_disk,
    certify_completed_ladder_stages_from_disk,
    resolve_cell_endpoint_pins,
)
from navprobe_stage3b.phase1_inputs import (
    FrozenInputManifest,
    FrozenInputManifestEntry,
    expected_continuation_shape,
    load_verified_input_manifest,
    make_input_bundle_key,
    validate_frozen_input_manifest_strict,
)
from navprobe_stage3b.phase1_preflight import load_and_verify_frozen_contract, sha256_file_bytes
from navprobe_stage3b.phase1_runner import enforce_execution_ladder
from navprobe_stage3b.phase1_schema import (
    CONTINUATION_ELEVEN_FIELDS,
    STAGE3A_T350_CKPT_SHA256,
    Phase1FrozenContract,
    Phase1NodeRunProvenance,
    Phase1RolloutRecord,
)

SHARED_STAGE3A_CKPT_REL: str = "frozen_inputs/stage3a_ac59348e_sharpa_t350_ckpt.npz"

SubprocessExecFn = Callable[[list[str]], int]


def _verify_and_preserve_shared_stage3a_ckpt(
    *,
    stage3a_t350_ckpt_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> str:
    """Hash-verify pinned Stage 3A t350 checkpoint, check 11 native <f4 fields, and preserve under out_dir (V8-1)."""
    if not stage3a_t350_ckpt_path.is_file():
        raise FileNotFoundError(f"Pinned Stage 3A t350 checkpoint missing: {stage3a_t350_ckpt_path}")
    src_bytes = stage3a_t350_ckpt_path.read_bytes()
    actual_sha = sha256_file_bytes(stage3a_t350_ckpt_path)
    if actual_sha != STAGE3A_T350_CKPT_SHA256:
        raise RuntimeError(
            f"Pinned Stage 3A t350 checkpoint SHA-256 mismatch: {actual_sha} != {STAGE3A_T350_CKPT_SHA256}"
        )
    with np.load(str(stage3a_t350_ckpt_path), allow_pickle=False) as cz:
        for fld in CONTINUATION_ELEVEN_FIELDS:
            if fld not in cz.files:
                raise ValueError(f"Stage 3A t350 checkpoint missing field: {fld}")
            arr = cz[fld]
            exp_one = expected_continuation_shape("sharpa_wave", 1, fld)
            if arr.dtype != np.dtype("<f4") or arr.shape != exp_one or not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Stage 3A t350 checkpoint bad field {fld}: {arr.shape}/{arr.dtype}")
    dst_path = out_dir / SHARED_STAGE3A_CKPT_REL
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(src_bytes)
    if sha256_file_bytes(dst_path) != STAGE3A_T350_CKPT_SHA256:
        raise RuntimeError(f"Preserved Stage 3A t350 checkpoint SHA-256 verification failed: {dst_path}")
    return SHARED_STAGE3A_CKPT_REL


def freeze_phase1_inputs_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[FrozenInputManifest, str]:
    """Freeze ALL unique raw float32 input bundles & pinned shared checkpoint ONCE into an immutable manifest (V8-1)."""
    import mujoco

    from stage3_pkg.scenes import build_frozen_inputs, load_scene_mjmodel

    contract, _ = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    c_sha, _c_cnt = verify_scene_closure_manifest(local_scenes_dir, scene_manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    preserved_ckpt_rel = _verify_and_preserve_shared_stage3a_ckpt(
        stage3a_t350_ckpt_path=stage3a_t350_ckpt_path, out_dir=out_dir
    )
    seen: dict[str, FrozenInputManifestEntry] = {}
    models_cache: dict[str, mujoco.MjModel] = {}

    for cell in contract.track3b1_cells:
        bkey = make_input_bundle_key(
            scene=cell.scene, window=cell.window, nworld=cell.nworld,
            steps=cell.steps, logical_env_ids=cell.logical_env_ids,
        )
        if bkey in seen:
            continue
        if cell.scene not in models_cache:
            mjm, _xml, _sp = load_scene_mjmodel(local_scenes_dir, cell.scene)
            models_cache[cell.scene] = mjm
        mjm = models_cache[cell.scene]
        perm_arg: tuple[int, ...] | None = (
            cell.logical_env_ids if cell.logical_env_ids != tuple(range(cell.nworld)) else None
        )
        qpos0, qvel0, ctrl_seq, logical_ids = build_frozen_inputs(
            local_scenes_dir, mjm, cell.scene, cell.nworld, cell.steps, cell.amp,
            perm=perm_arg, start_ctrl_idx=cell.start_step,
        )
        bundle_rel = f"frozen_inputs/{bkey}.npz"
        bundle_path = out_dir / bundle_rel
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(bundle_path),
            qpos0=np.ascontiguousarray(qpos0, dtype=np.dtype("<f4")),
            qvel0=np.ascontiguousarray(qvel0, dtype=np.dtype("<f4")),
            ctrl_seq=np.ascontiguousarray(ctrl_seq, dtype=np.dtype("<f4")),
            logical_env_ids=np.ascontiguousarray(logical_ids, dtype=np.dtype("<i4")),
        )
        b_sha = sha256_file_bytes(bundle_path)
        is_shared = cell.checkpoint_source == "stage3a_ac59348e"
        ckpt_rel = preserved_ckpt_rel if is_shared else ""
        ckpt_sha = STAGE3A_T350_CKPT_SHA256 if is_shared else ""
        seen[bkey] = FrozenInputManifestEntry(
            bundle_key=bkey, scene=cell.scene, window=cell.window, nworld=cell.nworld,
            steps=cell.steps, logical_env_ids=cell.logical_env_ids, rel_path=bundle_rel,
            sha256=b_sha, checkpoint_rel_path=ckpt_rel, checkpoint_sha256=ckpt_sha,
        )

    man = FrozenInputManifest(scene_closure_sha256=c_sha, entries=tuple(seen[k] for k in sorted(seen.keys())))
    validate_frozen_input_manifest_strict(man, artifacts_root=out_dir)
    man_path = out_dir / "input_manifest.json"
    man_path.write_text(man.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return man, sha256_file_bytes(man_path)


def _default_subprocess_exec(cmd: list[str]) -> int:
    return int(subprocess.run(cmd, check=False).returncode)


def execute_track3b1_ladder_stage_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    gpu_model: Hpc3GpuModel,
    target_ladder_stage: Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"],
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    scene_manifest: pathlib.Path,
    image_record_path: pathlib.Path,
    expected_image_record_sha256: str,
    overlay_so_path: pathlib.Path,
    overlay_receipt_path: pathlib.Path,
    expected_overlay_receipt_sha256: str,
    stage3a_t350_ckpt_path: pathlib.Path,
    out_dir: pathlib.Path,
    artifacts_root: pathlib.Path,
    job_provenance_path: pathlib.Path | None = None,
    local_scenes_tar_path: pathlib.Path | None = None,
    require_slurm: bool = True,
    allow_unprobed_vram_profile: bool = False,
    subprocess_exec: SubprocessExecFn | None = None,
    kinematic_recomputer: KinematicRecomputeFn | None = None,
) -> tuple[bool, tuple[VerifiedRolloutArtifactReceipt, ...], tuple[VerifiedEdgeAuditReceipt, ...]]:
    """Run Track 3B-1 stage spawning a fresh subprocess per cell and auditing every cell/edge against frozen manifest (V6-2)."""
    contract: Phase1FrozenContract
    contract, _ = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    input_manifest, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    runner = _default_subprocess_exec if subprocess_exec is None else subprocess_exec
    out_dir.mkdir(parents=True, exist_ok=True)
    prov_path = job_provenance_path or (out_dir / f"{gpu_model}_job_provenance.json")

    if not prov_path.is_file():
        pf_cmd = [
            sys.executable, "-m", "navprobe_stage3b.phase1_cli", "--mode", "preflight-node-check",
            "--frozen-contract-json", str(contract_path), "--expected-contract-sha256", expected_contract_sha256,
            "--gpu-model", gpu_model, "--target-ladder-stage", target_ladder_stage,
            "--local-scenes-dir", str(local_scenes_dir), "--scene-manifest", str(scene_manifest),
            "--image-record", str(image_record_path), "--expected-image-record-sha256", expected_image_record_sha256,
            "--overlay-so", str(overlay_so_path), "--overlay-receipt", str(overlay_receipt_path),
            "--expected-overlay-receipt-sha256", expected_overlay_receipt_sha256,
            "--input-manifest", str(input_manifest_path), "--expected-input-manifest-sha256", expected_input_manifest_sha256,
            "--prior-rollouts-dir", str(out_dir), "--artifacts-root", str(artifacts_root),
            "--out", str(prov_path),
        ]
        if local_scenes_tar_path is not None:
            pf_cmd.extend(["--local-scenes-tar", str(local_scenes_tar_path)])
        if not require_slurm:
            pf_cmd.append("--no-require-slurm")
        if allow_unprobed_vram_profile:
            pf_cmd.append("--allow-unprobed-vram-profile")
        if runner(pf_cmd) != 0 or not prov_path.is_file():
            return False, (), ()

    prov_sha = sha256_file_bytes(prov_path)
    job_prov = Phase1NodeRunProvenance.model_validate_json(prov_path.read_text(encoding="utf-8"))
    base_pins = BaseHardwarePins(
        approved_image_sha256=job_prov.slurm.container_image_sha256,
        approved_overlay_so_sha256=job_prov.overlay_so_sha256,
        approved_driver_version=job_prov.detected_driver_version,
    )
    prior_recs = tuple(
        Phase1RolloutRecord.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("*_record.json"))
    )
    certified, _, _ = certify_completed_ladder_stages_from_disk(
        rollout_records=prior_recs, planned_cells=contract.track3b1_cells, planned_edges=contract.track3b1_edges,
        artifacts_root=artifacts_root, gpu_model=gpu_model, base_pins=base_pins, input_manifest=input_manifest,
        scene_root_dir=local_scenes_dir, scene_manifest_path=scene_manifest, kinematic_recomputer=kinematic_recomputer,
    )
    enforce_execution_ladder(certified, target_ladder_stage)

    stage_cells = [c for c in contract.track3b1_cells if c.gpu_model == gpu_model and c.ladder_stage == target_ladder_stage]
    cell_receipts: list[VerifiedRolloutArtifactReceipt] = []
    for cell in stage_cells:
        cmd = [
            sys.executable, "-m", "navprobe_stage3b.phase1_cli", "--mode", "run-track3b1-single-cell",
            "--frozen-contract-json", str(contract_path), "--expected-contract-sha256", expected_contract_sha256,
            "--cell-id", cell.cell_id, "--job-provenance-json", str(prov_path),
            "--expected-job-provenance-sha256", prov_sha,
            "--input-manifest", str(input_manifest_path), "--expected-input-manifest-sha256", expected_input_manifest_sha256,
            "--local-scenes-dir", str(local_scenes_dir), "--scene-manifest", str(scene_manifest),
            "--overlay-so", str(overlay_so_path), "--stage3a-t350-ckpt", str(stage3a_t350_ckpt_path),
            "--artifacts-root", str(artifacts_root), "--out", str(out_dir),
        ]
        if not require_slurm:
            cmd.append("--no-require-slurm")
        if runner(cmd) != 0:
            return False, tuple(cell_receipts), ()
        receipt_p = out_dir / f"{cell.cell_id}_audit_receipt.json"
        if not receipt_p.is_file():
            return False, tuple(cell_receipts), ()
        c_rec = VerifiedRolloutArtifactReceipt.model_validate_json(receipt_p.read_text(encoding="utf-8"))
        cell_receipts.append(c_rec)
        if not c_rec.passed:
            return False, tuple(cell_receipts), ()

    cell_by_id = {c.cell_id: c for c in contract.track3b1_cells if c.gpu_model == gpu_model}
    rec_by_id = {
        r.cell_id: r
        for r in (Phase1RolloutRecord.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("*_record.json")))
    }
    self_ckpt_p = out_dir / f"{gpu_model}__sharpa_wave__self_n1_t350_ckpt.npz"
    self_ckpt_sha = sha256_file_bytes(self_ckpt_p) if self_ckpt_p.is_file() else None
    edge_receipts: list[VerifiedEdgeAuditReceipt] = []
    all_edges_ok = True
    for edge in contract.track3b1_edges:
        if edge.stratum != "within_arch" or edge.cell_a_id not in rec_by_id or edge.cell_b_id not in rec_by_id:
            continue
        if cell_by_id[edge.cell_a_id].ladder_stage != target_ladder_stage and cell_by_id[edge.cell_b_id].ladder_stage != target_ladder_stage:
            continue
        pins_a = resolve_cell_endpoint_pins(
            base_pins=base_pins, cell=cell_by_id[edge.cell_a_id], input_manifest=input_manifest,
            approved_self_t350_ckpt_sha256=self_ckpt_sha,
        )
        pins_b = resolve_cell_endpoint_pins(
            base_pins=base_pins, cell=cell_by_id[edge.cell_b_id], input_manifest=input_manifest,
            approved_self_t350_ckpt_sha256=self_ckpt_sha,
        )
        ev = audit_frozen_comparison_edge_from_disk(
            edge=edge, cell_a=cell_by_id[edge.cell_a_id], cell_b=cell_by_id[edge.cell_b_id],
            record_a=rec_by_id[edge.cell_a_id], record_b=rec_by_id[edge.cell_b_id],
            artifacts_root=artifacts_root, pins_a=pins_a, pins_b=pins_b,
            scene_root_dir=local_scenes_dir, scene_manifest_path=scene_manifest, kinematic_recomputer=kinematic_recomputer,
        )
        edge_receipts.append(ev)
        (out_dir / f"edge_{edge.edge_id}_receipt.json").write_text(ev.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if not ev.edge_passed:
            all_edges_ok = False
    return all_edges_ok, tuple(cell_receipts), tuple(edge_receipts)
