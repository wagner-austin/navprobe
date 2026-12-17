"""Track 3B-2 prewarm parent: one fresh child interpreter per unit, each receipt verified before the next."""

from __future__ import annotations

import math
import os
import pathlib
import platform
import sys
import time

from navprobe_stage3b.phase1_child_process import SubprocessExecFn, run_child_process
from navprobe_stage3b.phase1_inputs import (
    load_verified_input_manifest,
    resolve_approved_input_entry,
)
from navprobe_stage3b.phase1_preflight import (
    load_and_verify_frozen_contract,
    sha256_file_bytes,
)
from navprobe_stage3b.phase1_prewarm_schema import (
    PROCESS_LIFETIME_NOTE,
    Phase1CacheWarmupIsolationManifest,
    Phase1CacheWarmupManifestEntry,
    Phase1CacheWarmupUnitReceipt,
    build_frozen_prewarm_unit_sequence,
    validate_child_unit_outcome,
    validate_child_unit_provenance,
)
from navprobe_stage3b.phase1_runner import (
    inventory_directory,
    parse_strict_slurm_restart_count,
    verify_effective_env_cache_isolation,
)
from navprobe_stage3b.phase1_schema import (
    Phase1CacheWarmupRecord,
    Phase1NodeRunProvenance,
)
from navprobe_stage3b.phase1_types import (
    PHASE1_TIMING_STEPS,
    WindowId,
)


def orchestrate_track3b2_prewarm_isolated(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    job_id_logical: str,
    job_provenance_path: pathlib.Path,
    expected_job_provenance_sha256: str,
    input_manifest_path: pathlib.Path,
    expected_input_manifest_sha256: str,
    local_scenes_dir: pathlib.Path,
    overlay_so_path: pathlib.Path,
    stage3a_t350_ckpt_path: pathlib.Path,
    artifacts_root: pathlib.Path,
    out_path: pathlib.Path,
    require_slurm: bool = True,
    subprocess_exec: SubprocessExecFn | None = None,
) -> tuple[Phase1CacheWarmupRecord, Phase1CacheWarmupIsolationManifest]:
    """CUDA-free parent orchestrating exact frozen warmup units in sequential fresh child processes."""
    contract, contract_sha = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    j_matches = [j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical]
    if len(j_matches) != 1:
        raise ValueError(f"Unknown job_id_logical: {job_id_logical!r}")
    job = j_matches[0]
    if sha256_file_bytes(job_provenance_path) != expected_job_provenance_sha256:
        raise RuntimeError(f"Job provenance SHA-256 mismatch: {job_provenance_path}")
    job_prov = Phase1NodeRunProvenance.model_validate_json(job_provenance_path.read_text(encoding="utf-8"))
    if job.gpu_model != job_prov.gpu_model:
        raise RuntimeError(f"Job gpu_model {job.gpu_model!r} != job provenance {job_prov.gpu_model!r}")
    _, rc_raw, rc_src = parse_strict_slurm_restart_count(os.environ, require_slurm=require_slurm)
    if rc_raw != job_prov.slurm_restart_count_raw or rc_src != job_prov.slurm_restart_count_source:
        raise RuntimeError("Parent SLURM_RESTART_COUNT provenance mismatch")
    if require_slurm and os.environ.get("SLURM_JOB_ID", "").strip() != job_prov.slurm.slurm_job_id:
        raise RuntimeError(f"Parent SLURM_JOB_ID mismatch vs job provenance {job_prov.slurm.slurm_job_id}")
    verify_effective_env_cache_isolation(
        env=os.environ,
        expected_xdg_cache_home=pathlib.Path(job_prov.xdg_cache_home),
        expected_cuda_cache_path=pathlib.Path(job_prov.cuda_cache_path),
        require_initial_empty=False,
    )
    input_manifest, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    seq = build_frozen_prewarm_unit_sequence(job.scene, job.nworlds, job.prewarm_specs)
    win: WindowId = "t350_400_shared" if job.scene == "sharpa_wave" else "s0_50"
    runner = run_child_process if subprocess_exec is None else subprocess_exec
    parent_pid = os.getpid()

    units_dir = out_path.parent / f"{out_path.stem}_units"
    units_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    completed_units = 0
    passed_units = 0
    max_pool_mib = 0.0
    max_pool_src = "prelaunch_zero"
    have_valid_pool = False
    failure_reason = ""
    manifest_entries: list[Phase1CacheWarmupManifestEntry] = []
    seen_pids: list[int] = []
    seen_uuids: set[str] = set()
    ordered_uuids: list[str] = []

    for unit_index, nw, tv, unit_spec_id in seq:
        ent = resolve_approved_input_entry(
            input_manifest, scene=job.scene, window=win, nworld=nw,
            steps=PHASE1_TIMING_STEPS, logical_env_ids=tuple(range(nw)),
        )
        unit_out = units_dir / f"u{unit_index:02d}_{unit_spec_id}.json"
        unit_rel = unit_out.relative_to(out_path.parent).as_posix()
        cmd = [
            sys.executable, "-m", "navprobe_stage3b.phase1_prewarm_isolated",
            "--frozen-contract-json", str(contract_path),
            "--expected-contract-sha256", expected_contract_sha256,
            "--job-id-logical", job.job_id_logical,
            "--unit-index", str(unit_index),
            "--nworld", str(nw),
            "--timing-variant", tv,
            "--unit-spec-id", unit_spec_id,
            "--job-provenance-json", str(job_provenance_path),
            "--expected-job-provenance-sha256", expected_job_provenance_sha256,
            "--input-manifest", str(input_manifest_path),
            "--expected-input-manifest-sha256", expected_input_manifest_sha256,
            "--local-scenes-dir", str(local_scenes_dir),
            "--overlay-so", str(overlay_so_path),
            "--stage3a-t350-ckpt", str(stage3a_t350_ckpt_path),
            "--artifacts-root", str(artifacts_root),
            "--out", str(unit_out),
        ]
        if not require_slurm:
            cmd.append("--no-require-slurm")

        rc = runner(cmd)
        if not unit_out.is_file():
            failure_reason = f"prewarm_child_missing_receipt:u{unit_index:02d}_{unit_spec_id}:rc={rc}"
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=None, subprocess_returncode=rc, child_pid=None,
                    child_process_uuid=None, unit_executed=False, passed=False, failure_reason=failure_reason,
                )
            )
            break

        unit_sha = sha256_file_bytes(unit_out)
        try:
            u_rec = Phase1CacheWarmupUnitReceipt.model_validate_json(unit_out.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # unreadable, or pydantic.ValidationError (a ValueError)
            failure_reason = f"prewarm_child_malformed_receipt:u{unit_index:02d}_{unit_spec_id}:{type(exc).__name__}"
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=None,
                    child_process_uuid=None, unit_executed=False, passed=False, failure_reason=failure_reason,
                )
            )
            break

        prov_err = validate_child_unit_provenance(
            receipt=u_rec, unit_index=unit_index, unit_spec_id=unit_spec_id,
            job_id_logical=job.job_id_logical, scene=job.scene, nworld=nw, timing_variant=tv,
            job_prov=job_prov, contract_sha=contract_sha,
            expected_job_provenance_sha256=expected_job_provenance_sha256,
            expected_input_manifest_sha256=expected_input_manifest_sha256,
            expected_input_bundle_sha256=ent.sha256, parent_pid=parent_pid, seen_process_uuids=seen_uuids,
        )
        if prov_err is not None:
            failure_reason = prov_err
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=u_rec.child_pid,
                    child_process_uuid=u_rec.child_process_uuid, unit_executed=u_rec.unit_executed,
                    passed=False, failure_reason=failure_reason,
                )
            )
            break

        # Provenance & identity verified: preserve executed-unit count and aggregate valid finite pool highwaters
        # even when a unit executed and then failed its post-cell guard (never hide a failing highwater!).
        if u_rec.unit_executed:
            completed_units += 1
        if (
            u_rec.post_pool_highwater_mib is not None
            and math.isfinite(u_rec.post_pool_highwater_mib)
            and u_rec.post_pool_highwater_mib >= 0.0
            and u_rec.post_pool_highwater_source not in ("", "unavailable")
            and (not have_valid_pool or u_rec.post_pool_highwater_mib > max_pool_mib)
        ):
            max_pool_mib = u_rec.post_pool_highwater_mib
            max_pool_src = u_rec.post_pool_highwater_source
            have_valid_pool = True

        outcome_err = validate_child_unit_outcome(u_rec, unit_spec_id)
        if outcome_err is None and rc != 0:
            outcome_err = f"prewarm_child_nonzero_exit:u{unit_index:02d}_{unit_spec_id}:rc={rc}"

        if outcome_err is not None:
            failure_reason = outcome_err
            seen_pids.append(u_rec.child_pid)
            seen_uuids.add(u_rec.child_process_uuid)
            ordered_uuids.append(u_rec.child_process_uuid)
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=u_rec.child_pid,
                    child_process_uuid=u_rec.child_process_uuid, unit_executed=u_rec.unit_executed,
                    passed=False, failure_reason=failure_reason,
                )
            )
            break

        passed_units += 1
        seen_pids.append(u_rec.child_pid)
        seen_uuids.add(u_rec.child_process_uuid)
        ordered_uuids.append(u_rec.child_process_uuid)
        manifest_entries.append(
            Phase1CacheWarmupManifestEntry(
                unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=u_rec.child_pid,
                child_process_uuid=u_rec.child_process_uuid, unit_executed=u_rec.unit_executed,
                passed=True, failure_reason="",
            )
        )

    elapsed = time.perf_counter() - t0
    xdg_files, _ = inventory_directory(pathlib.Path(job_prov.xdg_cache_home))
    cuda_files, cuda_bytes = inventory_directory(pathlib.Path(job_prov.cuda_cache_path))
    all_passed = failure_reason == "" and passed_units == len(seq) and completed_units == len(seq)
    wrec = Phase1CacheWarmupRecord(
        slurm_job_id=job_prov.slurm.slurm_job_id,
        hostname=platform.node(),
        gpu_model=job.gpu_model,
        gpu_uuid=job_prov.detected_gpu_uuid,
        xdg_cache_home=job_prov.xdg_cache_home,
        cuda_cache_path=job_prov.cuda_cache_path,
        xdg_cache_init_entries=job_prov.xdg_cache_init_entries,
        cuda_cache_init_entries=job_prov.cuda_cache_init_entries,
        warmup_elapsed_s=round(elapsed, 4),
        covered_specs=job.prewarm_specs,
        completed_unit_count=completed_units,
        post_warmup_xdg_files=xdg_files,
        post_warmup_cuda_cache_files=cuda_files,
        post_warmup_cuda_cache_bytes=cuda_bytes,
        max_wp_pool_highwater_mib=max_pool_mib,
        wp_pool_highwater_source=max_pool_src,
        passed=all_passed,
        failure_reason=failure_reason,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(wrec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    wrec_sha = sha256_file_bytes(out_path)

    manifest = Phase1CacheWarmupIsolationManifest(
        process_lifetime_note=PROCESS_LIFETIME_NOTE,
        parent_pid=parent_pid,
        job_id_logical=job.job_id_logical,
        slurm_job_id=job_prov.slurm.slurm_job_id,
        gpu_model=job.gpu_model,
        gpu_uuid=job_prov.detected_gpu_uuid,
        contract_sha256=contract_sha,
        job_provenance_sha256=expected_job_provenance_sha256,
        warmup_record_rel_path=out_path.name,
        warmup_record_sha256=wrec_sha,
        intended_unit_count=len(seq),
        completed_unit_count=completed_units,
        distinct_child_pids=tuple(seen_pids),
        distinct_child_process_uuids=tuple(ordered_uuids),
        max_wp_pool_highwater_mib=max_pool_mib,
        max_wp_pool_highwater_source=max_pool_src,
        passed=all_passed,
        failure_reason=failure_reason,
        units=tuple(manifest_entries),
    )
    manifest_path = out_path.with_name(f"{out_path.stem}_isolation_manifest.json")
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return wrec, manifest
