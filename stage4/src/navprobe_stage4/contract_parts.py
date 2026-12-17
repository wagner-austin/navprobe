"""The parts of a sealed Stage 4 contract the harness reads, each parsed once by a strict model.

A contract is pinned by its SHA-256 before any part of it is read. Its stacks, the 19 common
wheels every stack installs and the immutable bindings of the earlier runs' archives are read
through contract_part, so a missing or malformed part is refused with the part's name.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated

from pydantic import Field, TypeAdapter

from navprobe_stage4.schema import (
    ExecutionPhaseId,
    HostId,
    Sha256Hex,
    StackId,
    Stage4CellSpec,
    Stage4EdgeSpec,
    StrictStage4Model,
    VariantId,
)


class ContractWheel(StrictStage4Model):
    """One wheel of the frozen wheelhouse every stack installs."""

    package: str
    version: str
    filename: str
    bytes: int = Field(gt=0)
    sha256: Sha256Hex
    source_url: str


class WarpPins(StrictStage4Model):
    """The Warp build a stack pins: its wheel and commit, and hashes of the native files the determinism study depends on."""

    commit: str
    wheel_sha256: Sha256Hex
    static_wp_cuda_toolkit_version: int
    static_elf_rodata_compiler_string: str
    provenance_note: str
    warp_so_sha256: Sha256Hex
    warp_clang_so_sha256: Sha256Hex
    deterministic_py_sha256: Sha256Hex
    deterministic_cpp_sha256: Sha256Hex
    deterministic_cu_sha256: Sha256Hex
    deterministic_h_sha256: Sha256Hex
    warp_h_sha256: Sha256Hex
    cuda_util_h_sha256: Sha256Hex


class ContractStack(StrictStage4Model):
    """One version stack of the matrix: its host and GPU, Python, Warp and MuJoCo-Warp pins, and its frozen environment."""

    stack_id: StackId
    role: str
    factor_changed_vs_S0: str
    host: HostId
    gpu_name: str
    gpu_arch: str
    gpu_uuid: str
    driver_version: str
    python_version: str
    python_base_executable: str
    warp_version: str
    warp_pins: WarpPins
    mujoco_warp_version: str
    mujoco_warp_commit: str
    mujoco_warp_wheel_sha256: Sha256Hex
    overlay_so_staged_rel: str | None  # None on the stacks that run no overlay variant
    overlay_so_sha256: Sha256Hex | None
    overlay_build_manifest_sha256: Sha256Hex | None
    venv_manifest_rel: str
    venv_manifest_sha256: Sha256Hex
    venv_installed_tree_sha256: Sha256Hex
    venv_distribution_count: int = Field(gt=0)
    venv_installed_files_count: int = Field(gt=0)
    venv_uv_pip_check_rc: int
    variants: tuple[VariantId, ...]
    includes_post_run_drift_r2: bool
    venv_files_tsv_rel: str
    venv_files_tsv_sha256: Sha256Hex
    venv_files_leaf_count: int = Field(gt=0)


class CellArchiveBinding(StrictStage4Model):
    """The sealed hashes of one cell's four files in an earlier run's archive."""

    record_sha256: Sha256Hex
    trace_npz_sha256: Sha256Hex
    t0_state_npz_sha256: Sha256Hex
    preflight_receipt_sha256: Sha256Hex


class ArchiveBindings(StrictStage4Model):
    """What a contract binds of an earlier run's sealed archive: its seal, authority, host receipts and cells."""

    archive_dir: str
    sha256sums_sha256: Sha256Hex
    old_contract_sha256: Sha256Hex
    old_harness_manifest_sha256: Sha256Hex
    expected_cache_run_id: str = Field(min_length=1)
    execution_orders: tuple[int, ...]
    host_preflight_sha256: Sha256Hex
    host_cache_chain_sha256: Sha256Hex
    host_within_edges_sha256: Sha256Hex
    launch_and_exit_receipt_sha256: Sha256Hex
    cell_bindings: dict[str, CellArchiveBinding]
    policy: str

    def rel(self, leaf: str) -> str:
        """The path under the archive of a file the host wrote."""
        return leaf

    def host_receipts(self, host: HostId) -> list[tuple[str, str]]:
        """Each bound host receipt's path under the archive, with its bound SHA-256."""
        return [
            (self.rel(f"host_preflight_{host}.json"), self.host_preflight_sha256),
            (self.rel(f"host_cache_chain_{host}.json"), self.host_cache_chain_sha256),
            (self.rel(f"host_within_edges_{host}.json"), self.host_within_edges_sha256),
            (self.rel(f"launch_and_exit_receipt_{host}.txt"), self.launch_and_exit_receipt_sha256),
        ]

    def cell_files(self, cell_id: str) -> list[tuple[str, str]]:
        """Each of a bound cell's four files' path under the archive, with its bound SHA-256."""
        cb = self.cell_bindings.get(cell_id)
        if cb is None:
            raise ValueError(f"Missing immutable archive binding for {cell_id}")
        return [
            (self.rel(f"{cell_id}_record.json"), cb.record_sha256),
            (self.rel(f"{cell_id}_trace.npz"), cb.trace_npz_sha256),
            (self.rel(f"{cell_id}_t0_state.npz"), cb.t0_state_npz_sha256),
            (self.rel(f"{cell_id}_preflight_receipt.json"), cb.preflight_receipt_sha256),
        ]


class Run3Bindings(ArchiveBindings):
    """immutable_run3_bindings: the v5.1 diphtheria run, stopped after a required edge failed."""

    original_planned_cell_count: int = Field(gt=0)
    completed_cell_count: int = Field(gt=0)
    terminal_orchestrator_exit_code: int
    known_failed_required_stop_edge: str


class SegmentArchiveBindings(ArchiveBindings):
    """An archive of continuation segments, whose bound segment ran to its end in its own subdirectory."""

    subdir: str
    host_run_summary_sha256: Sha256Hex

    def rel(self, leaf: str) -> str:
        return f"{self.subdir}/{leaf}" if self.subdir else leaf

    def host_receipts(self, host: HostId) -> list[tuple[str, str]]:
        return [
            *super().host_receipts(host),
            (self.rel(f"host_run_summary_{host}.json"), self.host_run_summary_sha256),
        ]


class Run4Phase1cBindings(SegmentArchiveBindings):
    """immutable_run4_phase1c_bindings: the v5.2.1 diphtheria post-intervention drift screen."""

    expected_drift_edge_ids: tuple[str, ...]
    elapsed_gap_after_run3_s: int = Field(ge=0)
    elapsed_gap_after_run3_note: str


class Run5DemureBindings(SegmentArchiveBindings):
    """immutable_run5_demure_bindings: the v5.2.2 demure observational segment."""

    expected_required_edge_ids: tuple[str, ...]
    shared_host_disclosure: str


class ContinuationSegment(StrictStage4Model):
    """One v5.2 continuation segment: the cells one host runs in one execution phase, under one cache cohort and wall cap."""

    host: HostId
    execution_phase: ExecutionPhaseId
    cache_cohort_id: str
    host_wall_cap_minutes: int = Field(gt=0)
    host_wall_cap_s: int = Field(gt=0)
    execution_orders: tuple[int, ...] = Field(min_length=1)
    online_drift_gate_against_run3_required: bool
    endpoint_label: str | None = None  # only the diphtheria drift screen names its endpoint


PLANNED_CELLS = TypeAdapter(list[Stage4CellSpec])
PLANNED_EDGES = TypeAdapter(list[Stage4EdgeSpec])
STACKS = TypeAdapter(tuple[ContractStack, ...])
CONTINUATION_SEGMENTS = TypeAdapter(dict[str, ContinuationSegment])
HALTED_S4_EXECUTION_ORDERS = TypeAdapter(tuple[int, ...])
COMMON_WHEELS = TypeAdapter(Annotated[tuple[ContractWheel, ...], Field(min_length=19, max_length=19)])
RUN3_BINDINGS = TypeAdapter(Run3Bindings)
RUN4_PHASE1C_BINDINGS = TypeAdapter(Run4Phase1cBindings)
RUN5_DEMURE_BINDINGS = TypeAdapter(Run5DemureBindings)


def contract_part[T](contract_raw: Mapping[str, object], key: str, part: TypeAdapter[T]) -> T:
    """The contract's `key`, parsed strictly; a contract without it is refused."""
    if key not in contract_raw:
        raise ValueError(f"Contract missing {key}")
    return part.validate_json(json.dumps(contract_raw[key]))
