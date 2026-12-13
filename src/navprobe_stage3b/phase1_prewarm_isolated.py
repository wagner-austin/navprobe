"""Sequential fresh-subprocess-per-unit Track 3B-2 cache prewarm orchestration and child worker (v3-a5).

Each frozen (nworld, timing_variant) warmup unit executes inside its own fresh executable Python
interpreter process, exits, and is reaped before the next unit begins. The coordinating parent never
initializes CUDA/Warp, shares the job-local XDG/CUDA disk caches across children without clearing them,
preserves Phase1CacheWarmupRecord's frozen schema unchanged, and binds per-unit receipts via a sibling
isolation manifest.
"""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from navprobe_stage3b.phase1_exec_track2_job import Track2PrewarmHooks

from navprobe_stage3b.phase1_inputs import load_verified_input_manifest, resolve_approved_input_entry
from navprobe_stage3b.phase1_preflight import (
    load_and_verify_frozen_contract,
    sha256_file_bytes,
    verify_child_worker_against_job_provenance,
)
from navprobe_stage3b.phase1_prewarm_schema import (
    PROCESS_LIFETIME_NOTE,
    Phase1CacheWarmupIsolationManifest,
    Phase1CacheWarmupManifestEntry,
    Phase1CacheWarmupUnitReceipt,
)
from navprobe_stage3b.phase1_runner import (
    evaluate_phase1_vram_guard,
    inventory_directory,
    parse_strict_slurm_restart_count,
    select_vram_profile_for_node,
    verify_effective_env_cache_isolation,
)
from navprobe_stage3b.phase1_schema import (
    PHASE1_TIMING_STEPS,
    Phase1CacheWarmupRecord,
    Phase1GpuTelemetrySnapshot,
    Phase1NodeRunProvenance,
    SceneId,
    TimingVariantId,
    WindowId,
)

SubprocessExecFn = Callable[[list[str]], int]
_VARIANTS_ORDER: tuple[TimingVariantId, ...] = ("NONE_W", "ALL_W", "ALL_U", "ALL_PR")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_variant(raw: str) -> TimingVariantId:
    if raw == "NONE_W":
        return "NONE_W"
    if raw == "ALL_W":
        return "ALL_W"
    if raw == "ALL_U":
        return "ALL_U"
    if raw == "ALL_PR":
        return "ALL_PR"
    raise ValueError(f"Unsupported timing variant: {raw!r}")


def _default_subprocess_exec(cmd: list[str]) -> int:
    return int(subprocess.run(cmd, check=False).returncode)


def build_frozen_prewarm_unit_sequence(
    scene: SceneId,
    nworlds: tuple[int, ...],
    expected_prewarm_specs: tuple[str, ...],
) -> tuple[tuple[int, int, TimingVariantId, str], ...]:
    """Return exact frozen (unit_index, nworld, variant, unit_spec_id) order matching job.prewarm_specs."""
    seq: list[tuple[int, int, TimingVariantId, str]] = []
    idx = 0
    for nw in nworlds:
        for tv in _VARIANTS_ORDER:
            seq.append((idx, nw, tv, f"{scene}__n{nw}__{tv}"))
            idx += 1
    got_specs = tuple(item[3] for item in seq)
    if got_specs != expected_prewarm_specs:
        raise RuntimeError(f"Frozen prewarm unit order mismatch: {got_specs} != {expected_prewarm_specs}")
    return tuple(seq)


def run_track3b2_prewarm_unit_live(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    job_id_logical: str,
    unit_index: int,
    nworld: int,
    timing_variant: TimingVariantId,
    expected_unit_spec_id: str,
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
    hooks: Track2PrewarmHooks | None = None,
) -> Phase1CacheWarmupUnitReceipt:
    """Fresh child worker executing ONE frozen prewarm unit with strict pre/post VRAM & pool guards."""
    from navprobe_stage3b.phase1_exec_track2_job import build_live_prewarm_hooks

    hk = (
        build_live_prewarm_hooks(
            local_scenes_dir=local_scenes_dir,
            overlay_so_path=overlay_so_path,
            stage3a_t350_ckpt_path=stage3a_t350_ckpt_path,
        )
        if hooks is None
        else hooks
    )

    started_utc = _utc_now_iso()
    t0 = time.perf_counter()
    proc_uuid = str(uuid.uuid4())
    contract, contract_sha = load_and_verify_frozen_contract(contract_path, expected_contract_sha256)
    j_matches = [j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical]
    if len(j_matches) != 1:
        raise ValueError(f"Unknown job_id_logical: {job_id_logical!r}")
    job = j_matches[0]
    seq = build_frozen_prewarm_unit_sequence(job.scene, job.nworlds, job.prewarm_specs)
    if unit_index < 0 or unit_index >= len(seq):
        raise ValueError(f"unit_index {unit_index} out of range for {job_id_logical} ({len(seq)} units)")
    exp_idx, exp_nw, exp_tv, exp_spec_id = seq[unit_index]
    if exp_idx != unit_index or exp_nw != nworld or exp_tv != timing_variant or exp_spec_id != expected_unit_spec_id:
        raise RuntimeError(
            f"Prewarm unit identity mismatch: got ({unit_index}, n{nworld}, {timing_variant}, {expected_unit_spec_id}) "
            f"!= frozen ({exp_idx}, n{exp_nw}, {exp_tv}, {exp_spec_id})"
        )

    gpu_uuid = hk.init_gpu_uuid()
    job_prov = verify_child_worker_against_job_provenance(
        job_provenance_path=job_provenance_path,
        expected_job_provenance_sha256=expected_job_provenance_sha256,
        requested_gpu_model=job.gpu_model,
        contract_path=contract_path,
        expected_contract_sha256=expected_contract_sha256,
        input_manifest_path=input_manifest_path,
        expected_input_manifest_sha256=expected_input_manifest_sha256,
        local_scenes_dir=local_scenes_dir,
        overlay_so_path=overlay_so_path,
        env=os.environ,
        detected_gpu_uuid=gpu_uuid,
        require_slurm=require_slurm,
    )
    input_manifest, _ = load_verified_input_manifest(
        input_manifest_path, expected_input_manifest_sha256, artifacts_root=artifacts_root
    )
    input_manifest_sha = sha256_file_bytes(input_manifest_path)
    win: WindowId = "t350_400_shared" if job.scene == "sharpa_wave" else "s0_50"
    ent = resolve_approved_input_entry(
        input_manifest, scene=job.scene, window=win, nworld=nworld,
        steps=PHASE1_TIMING_STEPS, logical_env_ids=tuple(range(nworld)),
    )
    in_path = (artifacts_root / ent.rel_path).resolve()

    pre_tel = hk.query_telemetry(gpu_uuid)
    pre_pool_mib, pre_pool_src = hk.query_pool_highwater()
    pre_guard_passed = False
    pre_guard_reasons: tuple[str, ...] = ()
    unit_executed = False
    post_tel: Phase1GpuTelemetrySnapshot | None = None
    post_pool_mib: float | None = None
    post_pool_src = pre_pool_src
    post_guard_passed = False
    post_guard_reasons: tuple[str, ...] = ()
    failure_reason = ""

    if not pre_tel.telemetry_ok or pre_tel.mem_total_mib is None or pre_tel.mem_free_mib is None:
        failure_reason = f"prewarm_pre_telemetry_failed:n{nworld}_{timing_variant}:{pre_tel.error}"
        pre_guard_reasons = (failure_reason,)
    else:
        vram_profile = select_vram_profile_for_node(job.gpu_model, pre_tel.mem_total_mib, contract.vram_guard_profiles)
        if vram_profile.profile_id != job_prov.vram_profile_id:
            failure_reason = (
                f"prewarm_vram_profile_mismatch:n{nworld}_{timing_variant}:"
                f"{vram_profile.profile_id}!={job_prov.vram_profile_id}"
            )
            pre_guard_reasons = (failure_reason,)
        else:
            pre_v = evaluate_phase1_vram_guard(
                profile=vram_profile,
                phase="prelaunch",
                free_mib=pre_tel.mem_free_mib,
                pool_highwater_mib=pre_pool_mib,
                pool_highwater_source=pre_pool_src,
            )
            pre_guard_passed = pre_v.passed
            pre_guard_reasons = pre_v.reasons
            if not pre_v.passed:
                failure_reason = f"prewarm_pre_guard_failed:n{nworld}_{timing_variant}:{';'.join(pre_v.reasons)}"
            else:
                hk.run_prewarm_unit(job.scene, nworld, timing_variant, in_path, ent.sha256)
                unit_executed = True
                post_tel = hk.query_telemetry(gpu_uuid)
                post_pool_mib, post_pool_src = hk.query_pool_highwater()
                post_v = evaluate_phase1_vram_guard(
                    profile=vram_profile,
                    phase="post_cell",
                    free_mib=(post_tel.mem_free_mib if post_tel.mem_free_mib is not None else -1.0),
                    pool_highwater_mib=post_pool_mib,
                    pool_highwater_source=post_pool_src,
                )
                post_guard_reasons = post_v.reasons
                if not post_tel.telemetry_ok or post_tel.mem_free_mib is None:
                    post_guard_passed = False
                    failure_reason = f"prewarm_post_telemetry_failed:n{nworld}_{timing_variant}:{post_tel.error}"
                elif not post_v.passed:
                    post_guard_passed = False
                    failure_reason = f"prewarm_post_guard_failed:n{nworld}_{timing_variant}:{';'.join(post_v.reasons)}"
                else:
                    post_guard_passed = True

    elapsed = time.perf_counter() - t0
    finished_utc = _utc_now_iso()
    xdg_files, _ = inventory_directory(pathlib.Path(job_prov.xdg_cache_home))
    cuda_files, cuda_bytes = inventory_directory(pathlib.Path(job_prov.cuda_cache_path))
    rec = Phase1CacheWarmupUnitReceipt(
        unit_index=unit_index,
        unit_spec_id=exp_spec_id,
        job_id_logical=job.job_id_logical,
        slurm_job_id=job_prov.slurm.slurm_job_id,
        hostname=platform.node(),
        gpu_model=job.gpu_model,
        gpu_uuid=gpu_uuid,
        scene=job.scene,
        nworld=nworld,
        timing_variant=timing_variant,
        child_pid=os.getpid(),
        child_process_uuid=proc_uuid,
        contract_sha256=contract_sha,
        job_provenance_sha256=expected_job_provenance_sha256,
        input_manifest_sha256=input_manifest_sha,
        input_bundle_rel=ent.rel_path,
        input_bundle_sha256=ent.sha256,
        image_sha256=job_prov.slurm.container_image_sha256,
        overlay_so_sha256=job_prov.overlay_so_sha256,
        xdg_cache_home=job_prov.xdg_cache_home,
        cuda_cache_path=job_prov.cuda_cache_path,
        started_utc=started_utc,
        finished_utc=finished_utc,
        elapsed_s=round(elapsed, 4),
        pre_telemetry=pre_tel,
        pre_pool_highwater_mib=pre_pool_mib,
        pre_pool_highwater_source=pre_pool_src,
        pre_guard_passed=pre_guard_passed,
        pre_guard_reasons=pre_guard_reasons,
        unit_executed=unit_executed,
        post_telemetry=post_tel,
        post_pool_highwater_mib=post_pool_mib,
        post_pool_highwater_source=post_pool_src,
        post_guard_passed=post_guard_passed,
        post_guard_reasons=post_guard_reasons,
        post_unit_xdg_files=xdg_files,
        post_unit_cuda_cache_files=cuda_files,
        post_unit_cuda_cache_bytes=cuda_bytes,
        passed=(failure_reason == "" and pre_guard_passed and unit_executed and post_guard_passed),
        failure_reason=failure_reason,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return rec


def _validate_child_unit_receipt(
    *,
    receipt: Phase1CacheWarmupUnitReceipt,
    unit_index: int,
    unit_spec_id: str,
    job_id_logical: str,
    scene: SceneId,
    nworld: int,
    timing_variant: TimingVariantId,
    job_prov: Phase1NodeRunProvenance,
    contract_sha: str,
    expected_job_provenance_sha256: str,
    expected_input_manifest_sha256: str,
    expected_input_bundle_sha256: str,
    parent_pid: int,
    seen_process_uuids: set[str],
) -> str | None:
    """Strictly verify every identity, provenance, and guard invariant on one child receipt."""
    if receipt.unit_index != unit_index or receipt.unit_spec_id != unit_spec_id:
        return f"child_unit_identity_mismatch:{unit_spec_id}"
    if receipt.job_id_logical != job_id_logical or receipt.scene != scene or receipt.nworld != nworld:
        return f"child_job_scene_nworld_mismatch:{unit_spec_id}"
    if receipt.timing_variant != timing_variant:
        return f"child_variant_mismatch:{unit_spec_id}"
    if receipt.slurm_job_id != job_prov.slurm.slurm_job_id or receipt.gpu_model != job_prov.gpu_model:
        return f"child_slurm_or_model_mismatch:{unit_spec_id}"
    if receipt.gpu_uuid != job_prov.detected_gpu_uuid:
        return f"child_gpu_uuid_mismatch:{unit_spec_id}"
    if (
        receipt.contract_sha256 != contract_sha
        or receipt.job_provenance_sha256 != expected_job_provenance_sha256
        or receipt.input_manifest_sha256 != expected_input_manifest_sha256
        or receipt.input_bundle_sha256 != expected_input_bundle_sha256
        or receipt.image_sha256 != job_prov.slurm.container_image_sha256
        or receipt.overlay_so_sha256 != job_prov.overlay_so_sha256
    ):
        return f"child_provenance_hash_mismatch:{unit_spec_id}"
    if (
        os.path.realpath(receipt.xdg_cache_home) != os.path.realpath(job_prov.xdg_cache_home)
        or os.path.realpath(receipt.cuda_cache_path) != os.path.realpath(job_prov.cuda_cache_path)
    ):
        return f"child_cache_dir_mismatch:{unit_spec_id}"
    if receipt.child_pid == parent_pid:
        return f"child_pid_equals_parent_pid:{unit_spec_id}"
    if receipt.child_process_uuid in seen_process_uuids:
        return f"child_process_uuid_reused:{unit_spec_id}"
    if not receipt.passed:
        return receipt.failure_reason or f"child_unit_failed:{unit_spec_id}"
    if not (receipt.pre_guard_passed and receipt.unit_executed and receipt.post_guard_passed):
        return f"child_incomplete_guards_or_exec:{unit_spec_id}"
    if receipt.post_pool_highwater_mib is None or receipt.post_telemetry is None or not receipt.post_telemetry.telemetry_ok:
        return f"child_missing_post_telemetry_or_pool:{unit_spec_id}"
    return None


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
    runner = _default_subprocess_exec if subprocess_exec is None else subprocess_exec
    parent_pid = os.getpid()

    units_dir = out_path.parent / f"{out_path.stem}_units"
    units_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    completed_units = 0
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
        except Exception as exc:
            failure_reason = f"prewarm_child_malformed_receipt:u{unit_index:02d}_{unit_spec_id}:{type(exc).__name__}"
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=None,
                    child_process_uuid=None, unit_executed=False, passed=False, failure_reason=failure_reason,
                )
            )
            break

        err = _validate_child_unit_receipt(
            receipt=u_rec, unit_index=unit_index, unit_spec_id=unit_spec_id,
            job_id_logical=job.job_id_logical, scene=job.scene, nworld=nw, timing_variant=tv,
            job_prov=job_prov, contract_sha=contract_sha,
            expected_job_provenance_sha256=expected_job_provenance_sha256,
            expected_input_manifest_sha256=expected_input_manifest_sha256,
            expected_input_bundle_sha256=ent.sha256, parent_pid=parent_pid, seen_process_uuids=seen_uuids,
        )
        if err is None and rc != 0:
            err = f"prewarm_child_nonzero_exit:u{unit_index:02d}_{unit_spec_id}:rc={rc}"

        if err is not None:
            failure_reason = err
            manifest_entries.append(
                Phase1CacheWarmupManifestEntry(
                    unit_index=unit_index, unit_spec_id=unit_spec_id, receipt_rel_path=unit_rel,
                    receipt_sha256=unit_sha, subprocess_returncode=rc, child_pid=u_rec.child_pid,
                    child_process_uuid=u_rec.child_process_uuid, unit_executed=u_rec.unit_executed,
                    passed=False, failure_reason=failure_reason,
                )
            )
            break

        assert u_rec.post_pool_highwater_mib is not None
        if not have_valid_pool or u_rec.post_pool_highwater_mib > max_pool_mib:
            max_pool_mib = u_rec.post_pool_highwater_mib
            max_pool_src = u_rec.post_pool_highwater_source
            have_valid_pool = True
        completed_units += 1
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
    all_passed = failure_reason == "" and completed_units == len(seq)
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


def _build_unit_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="navprobe-phase1-prewarm-unit")
    p.add_argument("--frozen-contract-json", required=True)
    p.add_argument("--expected-contract-sha256", required=True)
    p.add_argument("--job-id-logical", required=True)
    p.add_argument("--unit-index", type=int, required=True)
    p.add_argument("--nworld", type=int, required=True)
    p.add_argument("--timing-variant", required=True)
    p.add_argument("--unit-spec-id", required=True)
    p.add_argument("--job-provenance-json", required=True)
    p.add_argument("--expected-job-provenance-sha256", required=True)
    p.add_argument("--input-manifest", required=True)
    p.add_argument("--expected-input-manifest-sha256", required=True)
    p.add_argument("--local-scenes-dir", required=True)
    p.add_argument("--overlay-so", required=True)
    p.add_argument("--stage3a-t350-ckpt", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-require-slurm", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_unit_parser().parse_args(argv)
    rec = run_track3b2_prewarm_unit_live(
        contract_path=pathlib.Path(args.frozen_contract_json),
        expected_contract_sha256=str(args.expected_contract_sha256),
        job_id_logical=str(args.job_id_logical),
        unit_index=int(args.unit_index),
        nworld=int(args.nworld),
        timing_variant=_parse_variant(str(args.timing_variant)),
        expected_unit_spec_id=str(args.unit_spec_id),
        job_provenance_path=pathlib.Path(args.job_provenance_json),
        expected_job_provenance_sha256=str(args.expected_job_provenance_sha256),
        input_manifest_path=pathlib.Path(args.input_manifest),
        expected_input_manifest_sha256=str(args.expected_input_manifest_sha256),
        local_scenes_dir=pathlib.Path(args.local_scenes_dir),
        overlay_so_path=pathlib.Path(args.overlay_so),
        stage3a_t350_ckpt_path=pathlib.Path(args.stage3a_t350_ckpt),
        artifacts_root=pathlib.Path(args.artifacts_root),
        out_path=pathlib.Path(args.out),
        require_slurm=(not bool(args.no_require_slurm)),
    )
    print(f"TRACK3B2_PREWARM_UNIT idx={rec.unit_index} spec={rec.unit_spec_id} passed={rec.passed} pid={rec.child_pid}")
    return 0 if rec.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
