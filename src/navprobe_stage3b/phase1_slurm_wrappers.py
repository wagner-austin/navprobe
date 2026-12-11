"""Frozen Phase 1 local-staging & 4-stage Slurm job command renderer compatible with hpc3-submit (closing V6-5)."""

from __future__ import annotations

import json
import pathlib
from typing import Literal

from pydantic import Field

from navprobe_stage3b.phase0_schema import GPU_MODEL_EXPECTED_ARCH, Hpc3GpuModel
from navprobe_stage3b.phase1_capacity import MODEL_SLURM_PARTITION
from navprobe_stage3b.phase1_schema import (
    SCENE_TAR_SHA256,
    STAGE3A_T350_CKPT_SHA256,
    Phase1FrozenContract,
    StrictPhase1Model,
)


class Phase1SlurmJobSpec(StrictPhase1Model):
    """Exact hpc3-submit-compatible Phase 1 Slurm run spec with local staging, single provenance, and fail-stop."""

    project: Literal["navprobe-stage3b"] = "navprobe-stage3b"
    name: str = Field(min_length=1)
    partition: Literal["free", "free-gpu", "free-gpu32"]
    gpu_model: Hpc3GpuModel | None = None
    gpu_count: int = Field(ge=0)
    gpu_pinned_because: str = ""
    cpus: int = Field(gt=0)
    mem_gb: int = Field(gt=0)
    minutes: int = Field(gt=0)
    command: str = Field(min_length=1)
    stage_kind: Literal["freeze_inputs_cpu", "track3b1_4stage_ladder", "track3b2_job"]


class Phase1PinnedRemotePaths(StrictPhase1Model):
    """Pinned remote HPC3 read-only source paths and SHA-256 digests staged into $TMPDIR before Python runs."""

    contract_remote_path: str
    contract_sha256: str = Field(min_length=64, max_length=64)
    input_manifest_remote_path: str
    input_manifest_sha256: str = Field(min_length=64, max_length=64)
    image_record_remote_path: str
    image_record_sha256: str = Field(min_length=64, max_length=64)
    overlay_dir_remote: str
    overlay_receipt_sha256_by_arch: dict[str, str]
    overlay_so_sha256_by_arch: dict[str, str]
    scenes_tar_remote_path: str = "/pub/wagnera3/navprobe-stage3b/staging/stage3a_scenes_194.tar.gz"
    stage3a_t350_ckpt_remote_path: str = "/pub/wagnera3/navprobe-stage3b/staging/sharpa_t350_ckpt.npz"
    artifacts_root_remote: str = "/pub/wagnera3/navprobe-stage3b/phase1_runs"


def _common_prelude_lines() -> list[str]:
    return [
        "set -euo pipefail",
        'if [ "${SLURM_RESTART_COUNT:-0}" != "0" ]; then echo "REFUSING_RESTARTED_ATTEMPT:${SLURM_RESTART_COUNT}" >&2; exit 3; fi',
        "export PYTHONUNBUFFERED=1",
        'export XDG_CACHE_HOME="$TMPDIR/xdg_cache"; rm -rf "$XDG_CACHE_HOME"; mkdir -p "$XDG_CACHE_HOME"',
        'export CUDA_CACHE_PATH="$TMPDIR/nv_compute_cache"; rm -rf "$CUDA_CACHE_PATH"; mkdir -p "$CUDA_CACHE_PATH"',
        'export WARP_CACHE_DIR="$TMPDIR/warp_cache"; rm -rf "$WARP_CACHE_DIR"; mkdir -p "$WARP_CACHE_DIR"',
        'test "$(ls -A "$XDG_CACHE_HOME" | wc -l)" = "0"',
        'test "$(ls -A "$CUDA_CACHE_PATH" | wc -l)" = "0"',
        'STAGE_DIR="$TMPDIR/pinned_stage"; rm -rf "$STAGE_DIR"; mkdir -p "$STAGE_DIR"',
    ]


def _stage_common_pinned_files_lines(
    *,
    pins: Phase1PinnedRemotePaths,
    arch: str | None,
    include_input_manifest: bool,
) -> list[str]:
    lines = [
        f'cp "{pins.contract_remote_path}" "$STAGE_DIR/phase1_contract.json"',
        f'echo "{pins.contract_sha256}  $STAGE_DIR/phase1_contract.json" | sha256sum -c -',
        f'cp "{pins.scenes_tar_remote_path}" "$STAGE_DIR/stage3a_scenes_194.tar.gz"',
        f'echo "{SCENE_TAR_SHA256}  $STAGE_DIR/stage3a_scenes_194.tar.gz" | sha256sum -c -',
        'LOCAL_SCENES="$TMPDIR/stage3a_scenes"; rm -rf "$LOCAL_SCENES"; mkdir -p "$LOCAL_SCENES"',
        'tar -xzf "$STAGE_DIR/stage3a_scenes_194.tar.gz" -C "$LOCAL_SCENES"',
        f'cp "{pins.stage3a_t350_ckpt_remote_path}" "$STAGE_DIR/sharpa_t350_ckpt.npz"',
        f'echo "{STAGE3A_T350_CKPT_SHA256}  $STAGE_DIR/sharpa_t350_ckpt.npz" | sha256sum -c -',
    ]
    if include_input_manifest:
        lines.extend([
            f'cp "{pins.input_manifest_remote_path}" "$STAGE_DIR/input_manifest.json"',
            f'echo "{pins.input_manifest_sha256}  $STAGE_DIR/input_manifest.json" | sha256sum -c -',
        ])
    if arch is not None:
        so_name = f"libwarp_det_overlay_cu128_{arch}.so"
        rec_name = f"overlay_build_manifest_cu128_{arch}.json"
        so_sha = pins.overlay_so_sha256_by_arch[arch]
        rec_sha = pins.overlay_receipt_sha256_by_arch[arch]
        lines.extend([
            f'cp "{pins.image_record_remote_path}" "$STAGE_DIR/image_record.json"',
            f'echo "{pins.image_record_sha256}  $STAGE_DIR/image_record.json" | sha256sum -c -',
            f'cp "{pins.overlay_dir_remote}/{so_name}" "$STAGE_DIR/{so_name}"',
            f'echo "{so_sha}  $STAGE_DIR/{so_name}" | sha256sum -c -',
            f'cp "{pins.overlay_dir_remote}/{rec_name}" "$STAGE_DIR/{rec_name}"',
            f'echo "{rec_sha}  $STAGE_DIR/{rec_name}" | sha256sum -c -',
        ])
    return lines


def render_freeze_inputs_cpu_spec(pins: Phase1PinnedRemotePaths) -> Phase1SlurmJobSpec:
    """Render CPU-only free-partition input-freezing spec (0.0 GPU-h, 0.0 SU)."""
    lines = _common_prelude_lines() + _stage_common_pinned_files_lines(pins=pins, arch=None, include_input_manifest=False)
    lines.extend([
        f'OUT_DIR="{pins.artifacts_root_remote}"',
        'mkdir -p "$OUT_DIR"',
        (
            '/opt/env/bin/python -m navprobe_stage3b.phase1_cli --mode freeze-inputs '
            '--frozen-contract-json "$STAGE_DIR/phase1_contract.json" '
            f'--expected-contract-sha256 "{pins.contract_sha256}" '
            '--local-scenes-dir "$LOCAL_SCENES" '
            '--scene-manifest "$LOCAL_SCENES/scene_closure_manifest.json" '
            '--stage3a-t350-ckpt "$STAGE_DIR/sharpa_t350_ckpt.npz" '
            '--out "$OUT_DIR"'
        ),
    ])
    return Phase1SlurmJobSpec(
        name="phase1-freeze-inputs-cpu",
        partition="free",
        gpu_model=None,
        gpu_count=0,
        cpus=4,
        mem_gb=16,
        minutes=20,
        command="bash -c '" + "; ".join(lines) + "'",
        stage_kind="freeze_inputs_cpu",
    )


def render_track3b1_4stage_ladder_spec(
    *,
    gpu_model: Hpc3GpuModel,
    pins: Phase1PinnedRemotePaths,
    wall_minutes: int = 35,
) -> Phase1SlurmJobSpec:
    """Render ONE 4-stage Track 3B-1 job reusing ONE job_provenance.json across ladder_n1..ladder_large (V6-5)."""
    arch = GPU_MODEL_EXPECTED_ARCH[gpu_model]
    part = MODEL_SLURM_PARTITION[gpu_model]
    so_name = f"libwarp_det_overlay_cu128_{arch}.so"
    rec_name = f"overlay_build_manifest_cu128_{arch}.json"
    rec_sha = pins.overlay_receipt_sha256_by_arch[arch]

    lines = _common_prelude_lines() + _stage_common_pinned_files_lines(pins=pins, arch=arch, include_input_manifest=True)
    lines.extend([
        f'ART_ROOT="{pins.artifacts_root_remote}"',
        f'OUT_DIR="$ART_ROOT/track3b1_{gpu_model}_${{SLURM_JOB_ID}}"',
        'mkdir -p "$OUT_DIR"',
        f'JOB_PROV="$OUT_DIR/{gpu_model}_job_provenance.json"',
        (
            '/opt/env/bin/python -m navprobe_stage3b.phase1_cli --mode preflight-node-check '
            '--frozen-contract-json "$STAGE_DIR/phase1_contract.json" '
            f'--expected-contract-sha256 "{pins.contract_sha256}" '
            f'--gpu-model "{gpu_model}" --target-ladder-stage ladder_n1 '
            '--local-scenes-dir "$LOCAL_SCENES" --scene-manifest "$LOCAL_SCENES/scene_closure_manifest.json" '
            '--local-scenes-tar "$STAGE_DIR/stage3a_scenes_194.tar.gz" '
            '--image-record "$STAGE_DIR/image_record.json" '
            f'--expected-image-record-sha256 "{pins.image_record_sha256}" '
            f'--overlay-so "$STAGE_DIR/{so_name}" --overlay-receipt "$STAGE_DIR/{rec_name}" '
            f'--expected-overlay-receipt-sha256 "{rec_sha}" '
            '--input-manifest "$STAGE_DIR/input_manifest.json" '
            f'--expected-input-manifest-sha256 "{pins.input_manifest_sha256}" '
            '--prior-rollouts-dir "$OUT_DIR" --artifacts-root "$ART_ROOT" --out "$JOB_PROV"'
        ),
    ])
    for stage in ("ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"):
        lines.append(
            '/opt/env/bin/python -m navprobe_stage3b.phase1_cli --mode run-track3b1-stage '
            '--frozen-contract-json "$STAGE_DIR/phase1_contract.json" '
            f'--expected-contract-sha256 "{pins.contract_sha256}" '
            f'--gpu-model "{gpu_model}" --target-ladder-stage "{stage}" '
            '--job-provenance-json "$JOB_PROV" '
            '--input-manifest "$STAGE_DIR/input_manifest.json" '
            f'--expected-input-manifest-sha256 "{pins.input_manifest_sha256}" '
            '--local-scenes-dir "$LOCAL_SCENES" --scene-manifest "$LOCAL_SCENES/scene_closure_manifest.json" '
            '--local-scenes-tar "$STAGE_DIR/stage3a_scenes_194.tar.gz" '
            '--image-record "$STAGE_DIR/image_record.json" '
            f'--expected-image-record-sha256 "{pins.image_record_sha256}" '
            f'--overlay-so "$STAGE_DIR/{so_name}" --overlay-receipt "$STAGE_DIR/{rec_name}" '
            f'--expected-overlay-receipt-sha256 "{rec_sha}" '
            '--stage3a-t350-ckpt "$STAGE_DIR/sharpa_t350_ckpt.npz" '
            '--artifacts-root "$ART_ROOT" --out "$OUT_DIR"'
        )
    return Phase1SlurmJobSpec(
        name=f"phase1-track3b1-{gpu_model}",
        partition=part,
        gpu_model=gpu_model,
        gpu_count=1,
        gpu_pinned_because=f"Stage 3B Phase 1 Track 3B-1 4-stage determinism ladder on {gpu_model} ({arch})",
        cpus=4,
        mem_gb=24,
        minutes=wall_minutes,
        command="bash -c '" + "; ".join(lines) + "'",
        stage_kind="track3b1_4stage_ladder",
    )


def render_track3b2_job_spec(
    *,
    contract: Phase1FrozenContract,
    job_id_logical: str,
    pins: Phase1PinnedRemotePaths,
    preflight_rollouts_dir_remote: str,
) -> Phase1SlurmJobSpec:
    """Render ONE Track 3B-2 timing/CUPTI/observe job spec with local staging & single-provenance orchestration (V6-5)."""
    job = next(j for j in contract.track3b2_jobs if j.job_id_logical == job_id_logical)
    arch = GPU_MODEL_EXPECTED_ARCH[job.gpu_model]
    so_name = f"libwarp_det_overlay_cu128_{arch}.so"
    rec_name = f"overlay_build_manifest_cu128_{arch}.json"
    rec_sha = pins.overlay_receipt_sha256_by_arch[arch]

    lines = _common_prelude_lines() + _stage_common_pinned_files_lines(pins=pins, arch=arch, include_input_manifest=True)
    lines.extend([
        f'ART_ROOT="{pins.artifacts_root_remote}"',
        f'OUT_DIR="$ART_ROOT/{job.job_id_logical}_${{SLURM_JOB_ID}}"',
        'mkdir -p "$OUT_DIR"',
        (
            '/opt/env/bin/python -m navprobe_stage3b.phase1_cli --mode run-track3b2-job '
            '--frozen-contract-json "$STAGE_DIR/phase1_contract.json" '
            f'--expected-contract-sha256 "{pins.contract_sha256}" '
            f'--job-id-logical "{job.job_id_logical}" '
            '--input-manifest "$STAGE_DIR/input_manifest.json" '
            f'--expected-input-manifest-sha256 "{pins.input_manifest_sha256}" '
            '--local-scenes-dir "$LOCAL_SCENES" --scene-manifest "$LOCAL_SCENES/scene_closure_manifest.json" '
            '--local-scenes-tar "$STAGE_DIR/stage3a_scenes_194.tar.gz" '
            '--image-record "$STAGE_DIR/image_record.json" '
            f'--expected-image-record-sha256 "{pins.image_record_sha256}" '
            f'--overlay-so "$STAGE_DIR/{so_name}" --overlay-receipt "$STAGE_DIR/{rec_name}" '
            f'--expected-overlay-receipt-sha256 "{rec_sha}" '
            '--stage3a-t350-ckpt "$STAGE_DIR/sharpa_t350_ckpt.npz" '
            f'--prior-rollouts-dir "{preflight_rollouts_dir_remote}" '
            '--artifacts-root "$ART_ROOT" --out "$OUT_DIR"'
        ),
    ])
    return Phase1SlurmJobSpec(
        name=f"phase1-{job.job_id_logical}",
        partition=job.partition,
        gpu_model=job.gpu_model,
        gpu_count=1,
        gpu_pinned_because=f"Stage 3B Phase 1 Track 3B-2 {job.job_id_logical} ({arch})",
        cpus=4,
        mem_gb=24,
        minutes=job.wall_minutes,
        command="bash -c '" + "; ".join(lines) + "'",
        stage_kind="track3b2_job",
    )


def render_all_phase1_slurm_specs(
    *,
    contract: Phase1FrozenContract,
    pins: Phase1PinnedRemotePaths,
    preflight_rollouts_dir_by_model: dict[Hpc3GpuModel, str],
) -> tuple[Phase1SlurmJobSpec, ...]:
    """Render exact budgeted Phase 1 Slurm specs: 1 CPU input freeze + 4 Track 3B-1 + 8 Track 3B-2 (zero unbudgeted jobs)."""
    specs: list[Phase1SlurmJobSpec] = [render_freeze_inputs_cpu_spec(pins)]
    for model in contract.planned_baseline_models:
        specs.append(render_track3b1_4stage_ladder_spec(gpu_model=model, pins=pins))
    for job in contract.track3b2_jobs:
        specs.append(
            render_track3b2_job_spec(
                contract=contract, job_id_logical=job.job_id_logical, pins=pins,
                preflight_rollouts_dir_remote=preflight_rollouts_dir_by_model[job.gpu_model],
            )
        )
    return tuple(specs)


def export_hpc3_submit_json(spec: Phase1SlurmJobSpec, out_path: pathlib.Path) -> pathlib.Path:
    """Serialize one Phase1SlurmJobSpec into exact hpc3-submit run JSON format."""
    payload: dict[str, object] = {
        "project": spec.project,
        "name": spec.name,
        "partition": spec.partition,
        "gpu": None if spec.gpu_model is None else {"model": spec.gpu_model, "count": spec.gpu_count},
        "cpus": spec.cpus,
        "mem_gb": spec.mem_gb,
        "minutes": spec.minutes,
        "command": spec.command,
        "artifact": None,
        "experiment": {"stage": "phase1_v9", "stage_kind": spec.stage_kind},
    }
    if spec.gpu_pinned_because:
        payload["gpu_pinned_because"] = spec.gpu_pinned_because
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
