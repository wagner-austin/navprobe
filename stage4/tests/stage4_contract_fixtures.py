"""Contract parts and host receipts in the full shapes the sealed Stage 4 archives hold, for tests to write.

Each is built through the model main reads it with, so a test contract or receipt holds every
field a real one does and cannot drift from what a run writes. Pins a verifier compares are
fixed here (tree "e" * 64, warp "f" * 64, warp-clang "1" * 64, CUDA toolkit 12090, no overlay).
"""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Sequence

from navprobe_harness.sha256sums import Sha256SumsEntry, render_sha256sums
from navprobe_stage4.contract_parts import (
    CellArchiveBinding,
    ContinuationSegment,
    ContractStack,
    ContractWheel,
    WarpPins,
)
from navprobe_stage4.guards import limits_for_host
from navprobe_stage4.receipts import (
    ArchivedA30CellRecord,
    ArchivedCellTelemetry,
    HostPreflight,
    Stage4HostPreflight,
    Stage4SegmentPreflight,
    Stage4SegmentRunSummary,
    write_receipt,
)
from navprobe_stage4.schema import (
    ExecutionPhaseId,
    GpuTelemetrySnapshot,
    HostId,
    SceneId,
    StackId,
)

SEAL_NAME = "SHA256SUMS.txt"

# The v5.2 continuation segments, as (segment id, execution phase).
P1C_SEGMENT: tuple[str, ExecutionPhaseId] = ("diphtheria_phase1c", "phase1c_diphtheria_post_intervention_drift_screen")
DEMURE_SEGMENT: tuple[str, ExecutionPhaseId] = ("demure", "phase2_demure_observational")
LAVENDER_SEGMENT: tuple[str, ExecutionPhaseId] = ("lavender", "phase3_lavender_observational")


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_seal(root: pathlib.Path) -> str:
    """Seal every file under root in root/SHA256SUMS.txt, as an archive is sealed; return the seal's SHA-256."""
    entries = [
        Sha256SumsEntry(sha256=sha256_file(p), rel=p.relative_to(root).as_posix())
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != SEAL_NAME
    ]
    (root / SEAL_NAME).write_bytes(render_sha256sums(entries))
    return sha256_file(root / SEAL_NAME)


def common_wheels_19() -> list[dict[str, object]]:
    """mujoco 4.1.0, numpy 2.5.5 and 17 other wheels, every one with its file, size, hash and source."""
    pins = [("mujoco", "4.1.0"), ("numpy", "2.5.5"), *((f"dep-{i:02d}", "1.0.0") for i in range(17))]
    return [
        ContractWheel(
            package=name, version=version, filename=f"{name.replace('-', '_')}-{version}-py3-none-any.whl",
            bytes=1024, sha256=hashlib.sha256(name.encode()).hexdigest(),
            source_url=f"https://files.example.invalid/{name}-{version}.whl",
        ).model_dump(mode="json")
        for name, version in pins
    ]


def stack_def(
    stack_id: StackId,
    *,
    host: HostId = "diphtheria",
    warp_version: str = "1.20.0+cu12",
    mujoco_warp_version: str = "4.1.0",
    driver_version: str = "615.78.08",
    gpu_arch: str = "sm_86",
    python_version: str = "3.12.15",
) -> dict[str, object]:
    """A stack entry on host's pinned GPU, with no overlay."""
    return ContractStack(
        stack_id=stack_id, role="test_stack", factor_changed_vs_S0="test fixture", host=host,
        gpu_name="test GPU", gpu_arch=gpu_arch, gpu_uuid=limits_for_host(host).gpu_uuid,
        driver_version=driver_version, python_version=python_version,
        python_base_executable="/usr/bin/python3.12", warp_version=warp_version,
        warp_pins=WarpPins(
            commit="0" * 40, wheel_sha256="a" * 64, static_wp_cuda_toolkit_version=12090,
            static_elf_rodata_compiler_string="clang", provenance_note="test fixture",
            warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
            deterministic_py_sha256="2" * 64, deterministic_cpp_sha256="3" * 64, deterministic_cu_sha256="4" * 64,
            deterministic_h_sha256="5" * 64, warp_h_sha256="6" * 64, cuda_util_h_sha256="7" * 64,
        ),
        mujoco_warp_version=mujoco_warp_version, mujoco_warp_commit="0" * 40, mujoco_warp_wheel_sha256="8" * 64,
        overlay_so_staged_rel=None, overlay_so_sha256=None, overlay_build_manifest_sha256=None,
        venv_manifest_rel=f"venv_manifests/{stack_id}_manifest.json", venv_manifest_sha256="9" * 64,
        venv_installed_tree_sha256="e" * 64, venv_distribution_count=21, venv_installed_files_count=7077,
        venv_uv_pip_check_rc=0, variants=("ALL_W", "ALL_PR", "NONE_W"), includes_post_run_drift_r2=False,
        venv_files_tsv_rel=f"venv_manifests/{stack_id}_files_sha256.tsv", venv_files_tsv_sha256="e" * 64,
        venv_files_leaf_count=7077,
    ).model_dump(mode="json")


def continuation_segment(
    host: HostId, execution_phase: ExecutionPhaseId, cap_minutes: int, execution_orders: Sequence[int]
) -> dict[str, object]:
    """A v5.2 continuation segment: one host's cells in one phase, under a wall cap."""
    return ContinuationSegment(
        host=host, execution_phase=execution_phase, cache_cohort_id=f"{host}_cohort",
        host_wall_cap_minutes=cap_minutes, host_wall_cap_s=cap_minutes * 60,
        execution_orders=tuple(execution_orders), online_drift_gate_against_run3_required=False,
    ).model_dump(mode="json")


def write_host_preflight(
    path: pathlib.Path,
    *,
    host: HostId,
    contract_sha256: str,
    cache_run_id: str,
    planned_cell_count: int,
    segment: tuple[str, ExecutionPhaseId] | None = None,
) -> None:
    """A full host run's preflight, or a continuation segment's when segment names its id and phase."""
    limits = limits_for_host(host)
    captured = "2026-12-13T00:00:00+00:00"
    telemetry = GpuTelemetrySnapshot(
        captured_utc_iso=captured, gpu_uuid=limits.gpu_uuid, sm_clock_mhz=210, mem_clock_mhz=405, temp_c=41,
        power_w=10.0, gpu_util_pct=0, mem_used_mib=1.0, mem_free_mib=11957.0, mem_total_mib=12282.0,
        telemetry_ok=True,
    )
    preflight: HostPreflight
    if segment is None:
        preflight = Stage4HostPreflight(
            host=host, gpu_uuid=limits.gpu_uuid, cache_run_id=cache_run_id, contract_sha256=contract_sha256,
            captured_utc_iso=captured, resident_compute_apps=(), telemetry=telemetry,
            planned_cell_count=planned_cell_count, host_wall_cap_minutes=limits.host_wall_cap_minutes,
            max_total_device_used_mib=limits.max_total_device_used_mib, vram_poll_interval_s=1.0, max_retries=0,
            vram_monitor_scope_note="test fixture", cache_policy="test fixture",
        )
    else:
        preflight = Stage4SegmentPreflight(
            host=host, gpu_uuid=limits.gpu_uuid, cache_run_id=cache_run_id, contract_sha256=contract_sha256,
            captured_utc_iso=captured, resident_compute_apps=(), telemetry=telemetry,
            planned_cell_count=planned_cell_count, host_wall_cap_minutes=limits.host_wall_cap_minutes,
            max_total_device_used_mib=limits.max_total_device_used_mib, vram_poll_interval_s=1.0, max_retries=0,
            segment_id=segment[0], execution_phase=segment[1],
        )
    write_receipt(path, preflight)


def write_segment_run_summary(
    path: pathlib.Path,
    *,
    segment_id: str,
    host: HostId,
    execution_phase: ExecutionPhaseId,
    cache_run_id: str,
    cell_count: int,
    stop_edge_ids: Sequence[str],
) -> None:
    """The run summary of a segment that completed every cell and passed every stop edge."""
    write_receipt(path, Stage4SegmentRunSummary(
        segment_id=segment_id, host=host, execution_phase=execution_phase, cache_run_id=cache_run_id,
        completed_cells=cell_count, planned_cells=cell_count, elapsed_wall_s=1.0, host_wall_cap_s=1200.0,
        online_stop_edges_evaluated=len(stop_edge_ids), online_stop_edges_passed=len(stop_edge_ids),
        expected_online_stop_edge_ids=tuple(sorted(stop_edge_ids)),
        evaluated_online_stop_edge_ids=tuple(sorted(stop_edge_ids)), all_completed=True,
    ))


def archive_bindings(
    root: pathlib.Path,
    *,
    host: HostId,
    cell_ids_by_order: Sequence[tuple[int, str]],
    old_contract_sha256: str,
    old_harness_manifest_sha256: str,
    expected_cache_run_id: str,
    subdir: str | None = None,
) -> dict[str, object]:
    """Seal a finished archive and bind it as a later contract does: its seal, host receipts and cells' files.

    A segment archive (subdir given) holds its files in root/subdir and also binds its run summary.
    """
    seal = write_seal(root)
    seg = root / subdir if subdir is not None else root
    bindings: dict[str, object] = {
        "archive_dir": root.name, "sha256sums_sha256": seal,
        "old_contract_sha256": old_contract_sha256, "old_harness_manifest_sha256": old_harness_manifest_sha256,
        "expected_cache_run_id": expected_cache_run_id,
        "execution_orders": [order for order, _ in cell_ids_by_order],
        "host_preflight_sha256": sha256_file(seg / f"host_preflight_{host}.json"),
        "host_cache_chain_sha256": sha256_file(seg / f"host_cache_chain_{host}.json"),
        "host_within_edges_sha256": sha256_file(seg / f"host_within_edges_{host}.json"),
        "launch_and_exit_receipt_sha256": sha256_file(seg / f"launch_and_exit_receipt_{host}.txt"),
        "cell_bindings": {
            cid: CellArchiveBinding(
                record_sha256=sha256_file(seg / f"{cid}_record.json"),
                trace_npz_sha256=sha256_file(seg / f"{cid}_trace.npz"),
                t0_state_npz_sha256=sha256_file(seg / f"{cid}_t0_state.npz"),
                preflight_receipt_sha256=sha256_file(seg / f"{cid}_preflight_receipt.json"),
            ).model_dump(mode="json")
            for _, cid in cell_ids_by_order
        },
        "policy": "test fixture archive",
    }
    if subdir is not None:
        bindings["subdir"] = subdir
        bindings["host_run_summary_sha256"] = sha256_file(seg / f"host_run_summary_{host}.json")
    return bindings


def archived_a30_record(
    *,
    cell_id: str,
    scene: SceneId,
    nworld: int,
    steps: int,
    trace_npz_rel: str,
    trace_npz_sha256: str,
    t0_post_restore_sha256: str,
    input_bundle_rel: str = "frozen_inputs/g1.npz",
    input_bundle_sha256: str = "a" * 64,
    passed: bool = True,
) -> ArchivedA30CellRecord:
    """Strict archived Stage 3B A30 cell record built through ArchivedA30CellRecord."""
    tel = ArchivedCellTelemetry(
        captured_utc_iso="2026-12-12T17:08:59+00:00",
        gpu_uuid="GPU-9a4bf41d-83d9-dabc-b8c5-932596c2487d",
        sm_clock_mhz=1155,
        mem_clock_mhz=1215,
        temp_c=29,
        power_w=34.78,
        gpu_util_pct=5,
        mem_used_mib=4.0,
        mem_free_mib=24161.0,
        mem_total_mib=24576.0,
        telemetry_ok=True,
        unavailable_fields=(),
        missing_optional_policy="test fixture",
        error="",
    )
    return ArchivedA30CellRecord(
        cell_id=cell_id,
        process_uuid="84357f94-3df7-4e02-9f85-babe6fa3848b",
        pid=556990,
        start_utc_iso="2026-12-12T17:08:59+00:00",
        slurm_job_id="60524975",
        hostname="hpc3-gpu-k54-01",
        gpu_model="A30",
        expected_arch="sm_80",
        detected_arch="sm_80",
        gpu_uuid="GPU-9a4bf41d-83d9-dabc-b8c5-932596c2487d",
        driver_version="580.82.07",
        image_sha256="b" * 64,
        overlay_so_sha256="c" * 64,
        input_bundle_rel=input_bundle_rel,
        input_bundle_sha256=input_bundle_sha256,
        checkpoint_source="none",
        checkpoint_npz_rel="",
        checkpoint_sha256="",
        ladder_stage="ladder_n9" if nworld == 9 else "ladder_n1",
        scene=scene,
        window="s0_600" if steps == 600 else "s0_100",
        nworld=nworld,
        steps=steps,
        variant="W_graph",
        trace_npz_rel=trace_npz_rel,
        trace_npz_sha256=trace_npz_sha256,
        t0_state_npz_rel="archived_t0_state.npz",
        t0_state_npz_sha256="d" * 64,
        final_seven_field_sha256="e" * 64,
        t0_pre_capture_sha256=t0_post_restore_sha256,
        t0_post_restore_sha256=t0_post_restore_sha256,
        t0_restore_matched=True,
        step_cursor=steps,
        mj_overflow_union=0,
        warp_error_union=0,
        all_finite=True,
        physical_witness_passed=True,
        wp_pool_highwater_mib=275.0,
        wp_pool_highwater_source="wp.get_mempool_used_mem_high",
        telemetry_pre=tel,
        telemetry_post=tel,
        vram_guard_passed=True,
        passed=passed,
        failure_reason="" if passed else "test_failure",
    )
