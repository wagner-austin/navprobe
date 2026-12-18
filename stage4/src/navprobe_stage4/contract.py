"""Strict whole-file Stage 4 contract model parsed once at each entrypoint boundary.

Every Stage 4 entrypoint verifies the contract file's SHA-256 and parses it once into a frozen
Stage4Contract with strict=True and extra="forbid", then passes the typed model everywhere inside
the package without raw JSON dicts or piecemeal part parsing.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Annotated, Literal

from pydantic import Field, model_validator

from navprobe_stage4.codegen_schema import CudaOutputPathSpec
from navprobe_stage4.contract_parts import (
    ContinuationSegment,
    ContractStack,
    ContractWheel,
    Run3Bindings,
    Run4Phase1cBindings,
    Run5DemureBindings,
)
from navprobe_stage4.schema import (
    ExecutionPhaseId,
    HostId,
    SceneId,
    SceneKeyId,
    Sha256Hex,
    StackId,
    Stage4CellSpec,
    Stage4EdgeSpec,
    StrictStage4Model,
    WitnessScopeId,
)

JsonScalar = str | int | float | bool
AccountingMap = dict[str, JsonScalar | dict[str, JsonScalar | dict[str, JsonScalar]]]


class FactorWheel(StrictStage4Model):
    """One factor wheel swapped across Stage 4 version stacks."""

    package: str
    version: str
    filename: str
    source_inspection_file: str
    bytes: int = Field(gt=0)
    sha256: Sha256Hex


class OverlayHeaderDiff(StrictStage4Model):
    """Source-diff record between Warp 1.19 and 1.20 deterministic headers and Python glue."""

    deterministic_cpp_cu_h_diff_lines: int = Field(ge=0)
    deterministic_py_diff_lines: int = Field(ge=0)
    cuda_util_h_diff: str
    warp_h_diff: str


class OverlayAbiProvenance(StrictStage4Model):
    """Pinned ABI v2 overlay binary hashes and ELF dependency disclosures."""

    diphtheria_overlay_so_sha256: Sha256Hex
    diphtheria_overlay_build_manifest_sha256: Sha256Hex
    demure_overlay_so_sha256: Sha256Hex
    demure_overlay_build_manifest_sha256: Sha256Hex
    compiler_and_static_cudart: str
    elf_needed_libraries: tuple[str, ...]
    dynamically_links_warp_so: bool
    dynamically_links_libcudart: bool
    abi_version_required: int = Field(gt=0)
    compatibility_failure_policy: str
    warp_1_19_vs_1_20_header_and_python_diff: OverlayHeaderDiff
    warp_1_20_0_vs_1_20_1_deterministic_py_diff: str


class HostLoaderVramSpec(StrictStage4Model):
    """Per-host kernel, native loader, and VRAM/wall-clock caps recorded in the contract."""

    kernel: str
    nix_ld: str
    nix_ld_library_path: str
    max_total_device_used_mib: float = Field(gt=0.0)
    preflight_min_free_mib: float = Field(gt=0.0)
    post_cell_min_free_mib: float = Field(gt=0.0)
    post_cell_max_pool_mib: float = Field(gt=0.0)
    host_wall_cap_minutes: int = Field(gt=0)
    live_resident_service_check_required: bool | None = None


class ScopeCausalBoundaries(StrictStage4Model):
    """Explicit epistemic and causal scope boundaries recorded in the contract."""

    small_batch_sensitivity_screen: str
    no_timing_speedup_inference: bool
    causal_driver_only_status: str
    causal_driver_only_reason: str
    archived_hpc3_edge_count_clarification: str
    cpu_oracle_role: str
    drift_screen_role: str


class FrozenCompilerOptions(StrictStage4Model):
    """Frozen Warp and MuJoCo-Warp compiler and precision options."""

    wp_config_mode: str = Field(alias="wp.config.mode")
    wp_config_enable_backward: bool = Field(alias="wp.config.enable_backward")
    wp_config_verify_cuda: bool = Field(alias="wp.config.verify_cuda")
    mjm_opt_jacobian: str = Field(alias="mjm.opt.jacobian")


class ExecutionInvariants(StrictStage4Model):
    """Process-isolation, locking, cache, and wall-cap invariants pinned by the contract."""

    fresh_process_per_cell: bool
    one_cell_per_physical_gpu_lock: str
    isolated_empty_caches_per_cell: str
    compiler_and_precision_options_frozen: FrozenCompilerOptions
    state_restore_policy: str
    max_retries: int = Field(ge=0)
    host_wall_cap_includes_cold_compile_capture_rollout_witness_io: bool
    total_local_gpu_wall_cap_minutes: int = Field(gt=0)
    total_local_gpu_wall_cap_hours: float = Field(gt=0.0)
    slurm_gpu_hours: float = Field(ge=0.0)
    paid_service_units: float = Field(ge=0.0)
    partial_run_policy: str
    scratch_cleanup_required_hosts: tuple[HostId, ...]


class TransitiveStage3bMatch(StrictStage4Model):
    """One audited Stage 3B reference trace transitively equal to the primary archived A30 trace."""

    producer: str
    trace_rel_from_archives: str
    trace_sha256: Sha256Hex
    record_rel_from_archives: str
    record_sha256: Sha256Hex


class PrimaryHpc3Ref(StrictStage4Model):
    """Archived primary Stage 3B A30 trace and record bindings for one scene."""

    producer: str
    slurm_job_id: str
    hostname: str
    gpu_model: str
    detected_arch: str
    gpu_uuid: str
    driver_version: str
    image_sha256: Sha256Hex
    overlay_so_sha256: Sha256Hex
    variant: str
    input_bundle_rel: str
    input_bundle_sha256: Sha256Hex
    trace_rel_from_archives: str
    trace_sha256: Sha256Hex
    record_rel_from_archives: str
    record_sha256: Sha256Hex
    t0_state_npz_sha256: Sha256Hex
    t0_post_restore_sha256: Sha256Hex
    final_seven_field_sha256: Sha256Hex
    transitive_stage3b_audited_matches: tuple[TransitiveStage3bMatch, ...]


class SceneWitnessThresholds(StrictStage4Model):
    """Per-scene physical witness thresholds pinned in the contract."""

    all_finite: bool
    body_com_z_min_m: float
    moving_coll_geom_z_min_m: float
    min_world_cum_contacts_gt: int = Field(ge=0)
    sharpa_tactile_sensor_count: int | None = None
    sharpa_tactile_taxel_count: int | None = None
    sharpa_tactile_sensor_dims: tuple[int, ...] | None = None
    sharpa_tactile_nonnegative_and_within_cutoff: bool | None = None
    env0_mug_bottom_z_min_m: float | None = None
    env0_mug_lift_delta_min_m: float | None = None
    env0_distinct_active_taxels_min: int | None = None


class ContractSceneSpec(StrictStage4Model):
    """One benchmark scene specification with frozen input bundle and archived reference bindings."""

    scene_key: SceneKeyId
    scene: SceneId
    window: Literal["s0_600", "s0_100"]
    nworld: int = Field(gt=0)
    steps: int = Field(gt=0)
    frames_inclusive: tuple[int, int]
    nconmax: int = Field(gt=0)
    njmax: int = Field(gt=0)
    witness_scope: WitnessScopeId
    watchdog_timeout_s: int = Field(gt=0)
    input_bundle_rel: str
    input_bundle_sha256: Sha256Hex
    has_none_control: bool
    eleven_field_shapes_f32: dict[str, tuple[int, ...]]
    physical_witness_thresholds: SceneWitnessThresholds
    primary_hpc3_ref: PrimaryHpc3Ref


class MonitorGraceDisclosures(StrictStage4Model):
    """In-flight monitor cadence, grace window, and telemetry-timeout disclosures."""

    run_loop_wall_allowance_min: int = Field(gt=0)
    termination_grace_s_separate_from_run_allowance: float = Field(ge=0.0)
    termination_grace_policy: str
    telemetry_timeout_policy: str
    hard_kill_unsaved_memory_disclosure: str
    package_payload_parity_scope_narrowed: str
    polling_cadence_and_pr_partial_addendum_incorporated: str


class CacheCohortEntry(StrictStage4Model):
    """One isolated Option A cache cohort and its ordered cells."""

    cache_cohort_id: str
    host: HostId
    stack_id: StackId
    execution_phase: ExecutionPhaseId
    first_empty_cell_id: str
    first_empty_execution_order: int = Field(ge=0)
    reuse_cell_ids: tuple[str, ...]
    total_cells: int = Field(gt=0)


class CacheCohortPolicy(StrictStage4Model):
    """Option A run+host+cohort cache isolation policy pinned in v5 contracts."""

    policy_name: str
    amended_endpoint_statement: str
    cache_directory_layout: str
    total_cohorts: int = Field(gt=0)
    cohorts: tuple[CacheCohortEntry, ...]
    prohibitions: tuple[str, ...]


class MemoryReservedTelemetryFix(StrictStage4Model):
    """v5.2.3 10-column memory.reserved telemetry amendment record."""

    mechanism: str
    primary_source_reference: str
    historical_schema_compat_only: str
    diagnosis_evidence_file: str
    device_and_pool_caps_unchanged: bool


class Stage4Contract(StrictStage4Model):
    """Strict whole-file Stage 4 contract model covering v5.1 through v5.2.3."""

    schema_version: str = Field(min_length=1)
    common_transitive_wheels_19: Annotated[tuple[ContractWheel, ...], Field(min_length=19, max_length=19)]
    stacks: tuple[ContractStack, ...] = Field(min_length=1)
    planned_cells: tuple[Stage4CellSpec, ...] = Field(min_length=1)
    planned_edges: tuple[Stage4EdgeSpec, ...]

    # Continuation bindings and segments (present in v5.2..v5.2.3 contracts)
    immutable_run3_bindings: Run3Bindings | None = None
    halted_s4_execution_orders: tuple[int, ...] | None = None
    v5_2_continuation_segments: dict[str, ContinuationSegment] | None = None
    immutable_run4_phase1c_bindings: Run4Phase1cBindings | None = None
    immutable_run5_demure_bindings: Run5DemureBindings | None = None
    cuda_output_path_experiment: CudaOutputPathSpec | None = None

    # Sealed provenance, audit chain, and static disclosures
    created_utc: str | None = None
    supersedes_draft_v1_preserved_immutable_sha256: Sha256Hex | None = None
    codex_cpu_prep_review_sha256: Sha256Hex | None = None
    executor_task_id: str | None = None
    auditor_gate_task_id: str | None = None
    goal_id: str | None = None
    harness_repo_path: str | None = None
    harness_git_commit: str | None = None
    scene_closure_sha256: Sha256Hex | None = None
    scene_closure_file_count: int | None = None
    scene_tar_sha256: Sha256Hex | None = None
    input_manifest_sha256: Sha256Hex | None = None
    wheelhouse_manifest_rel: str | None = None
    wheelhouse_manifest_sha256: Sha256Hex | None = None
    factor_wheels_6: tuple[FactorWheel, ...] | None = None
    overlay_abi_and_build_provenance: OverlayAbiProvenance | None = None
    host_native_loader_and_vram_limits: dict[HostId, HostLoaderVramSpec] | None = None
    scope_and_causal_boundaries: ScopeCausalBoundaries | None = None
    execution_invariants: ExecutionInvariants | None = None
    scenes: tuple[ContractSceneSpec, ...] | None = None
    planned_cell_count: int | None = None
    planned_edge_count: int | None = None
    supersedes_contract_v2_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v2_review_sha256: Sha256Hex | None = None
    full_payload_parity_report_rel: str | None = None
    full_payload_parity_report_sha256: Sha256Hex | None = None
    canonical_venv_tree_hash_algorithm: str | None = None
    v3_repairs_closing_contract_v2_review: dict[str, str] | None = None
    supersedes_contract_v3_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v3_review_sha256: Sha256Hex | None = None
    v4_monitor_and_grace_disclosures: MonitorGraceDisclosures | None = None
    v4_repairs_closing_contract_v3_review: dict[str, str] | None = None
    supersedes_contract_v4_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v4_scoped_go_sha256: Sha256Hex | None = None
    codex_v4_1_retry_go_sha256: Sha256Hex | None = None
    codex_run2_audit_and_option_a_cpu_go_sha256: Sha256Hex | None = None
    preserved_run1_preflight_failure_seal_sha256: Sha256Hex | None = None
    preserved_run2_cold_cache_supplemental_seal_sha256: Sha256Hex | None = None
    option_a_cache_cohort_policy: CacheCohortPolicy | None = None
    v5_timing_budget_and_cumulative_accounting: AccountingMap | None = None
    supersedes_contract_v5_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v5_review_sha256: Sha256Hex | None = None
    v5_1_repairs_closing_contract_v5_review: dict[str, str] | None = None
    supersedes_contract_v5_1_preserved_immutable_sha256: Sha256Hex | None = None
    supersedes_contract_v5_2_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v5_1_scoped_go_sha256: Sha256Hex | None = None
    codex_run3_audit_and_continuation_ruling_sha256: Sha256Hex | None = None
    codex_run3_raw_audit_json_sha256: Sha256Hex | None = None
    codex_v5_2_review_sha256: Sha256Hex | None = None
    v5_2_cumulative_wall_time_accounting: AccountingMap | None = None
    v5_2_scientific_disclosures: dict[str, str] | None = None
    supersedes_contract_v5_2_1_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v5_2_1_scoped_go_sha256: Sha256Hex | None = None
    codex_run4_audit_and_v5_2_2_cpu_go_sha256: Sha256Hex | None = None
    v5_2_2_worker_cuda_loader_fix: dict[str, str] | None = None
    supersedes_contract_v5_2_2_preserved_immutable_sha256: Sha256Hex | None = None
    codex_v5_2_2_scoped_go_sha256: Sha256Hex | None = None
    codex_run5_audit_and_v5_2_3_cpu_go_sha256: Sha256Hex | None = None
    v5_2_3_memory_reserved_telemetry_fix: MemoryReservedTelemetryFix | None = None

    @model_validator(mode="after")
    def _check_cuda_output_path_experiment(self) -> Stage4Contract:
        exp = self.cuda_output_path_experiment
        if exp is None:
            return self
        cell_ids = {c.cell_id for c in self.planned_cells}
        if set(exp.cell_arms.keys()) != cell_ids:
            missing = sorted(cell_ids - set(exp.cell_arms.keys()))
            extra = sorted(set(exp.cell_arms.keys()) - cell_ids)
            raise ValueError(f"cuda_output_path_experiment.cell_arms mismatch: missing={missing}, extra={extra}")
        seen_cohorts: set[str] = set()
        for c in self.planned_cells:
            arm_id = exp.cell_arms[c.cell_id]
            arm = exp.arms[arm_id]
            if c.variant != "ALL_W":
                raise ValueError(f"{c.cell_id}: CUDA output-path experiment requires native ALL_W (no overlay), got {c.variant!r}")
            if c.cache_role != "cohort_first_empty":
                raise ValueError(f"{c.cell_id}: CUDA output-path experiment requires per-cell empty cache (cohort_first_empty)")
            if c.cache_cohort_id in seen_cohorts:
                raise ValueError(f"{c.cell_id}: duplicate cache_cohort_id {c.cache_cohort_id!r} violates per-cell empty cache")
            seen_cohorts.add(c.cache_cohort_id)
            if c.cuda_output != arm.cuda_output or c.ptx_target_arch != arm.ptx_target_arch:
                raise ValueError(
                    f"{c.cell_id}: cell (cuda_output={c.cuda_output!r}, ptx_target_arch={c.ptx_target_arch!r}) "
                    f"!= arm {arm_id!r} ({arm.cuda_output!r}, {arm.ptx_target_arch!r})"
                )
        repeat_covered_by_arm: dict[str, set[str]] = {"arm_a_ptx": set(), "arm_b_cubin": set()}
        cross_path_count = 0
        for e in self.planned_edges:
            if e.cell_b is None:
                raise ValueError(f"{e.edge_id}: CUDA output-path experiment forbids archived edges (cell_b is None)")
            if e.cell_a == e.cell_b:
                raise ValueError(f"{e.edge_id}: self-comparison edge ({e.cell_a!r} vs itself) is forbidden")
            if e.cell_a not in exp.cell_arms or e.cell_b not in exp.cell_arms:
                raise ValueError(f"{e.edge_id}: edge endpoint missing from cuda_output_path_experiment.cell_arms")
            arm_a, arm_b = exp.cell_arms[e.cell_a], exp.cell_arms[e.cell_b]
            if e.stratum == "within_stack_repeatability":
                if arm_a != arm_b or e.expect_exact_match is not True or not e.triggers_stop_on_diff:
                    raise ValueError(
                        f"{e.edge_id}: within-arm repeat edge must pair distinct cells in the same arm with expect_exact_match=True and triggers_stop_on_diff=True"
                    )
                repeat_covered_by_arm[arm_a].add(e.cell_a)
                repeat_covered_by_arm[arm_a].add(e.cell_b)
            elif e.stratum == "cross_path_cuda_output_observational":
                if arm_a == arm_b or e.expect_exact_match is not None or e.triggers_stop_on_diff:
                    raise ValueError(
                        f"{e.edge_id}: cross_path_cuda_output_observational must pair different arms with expect_exact_match=None and triggers_stop_on_diff=False"
                    )
                cross_path_count += 1
            else:
                raise ValueError(
                    f"{e.edge_id}: unsupported stratum {e.stratum!r} for CUDA output-path experiment"
                )
        for arm_name in ("arm_a_ptx", "arm_b_cubin"):
            arm_cells = {cid for cid, aid in exp.cell_arms.items() if aid == arm_name}
            if len(arm_cells) < 2:
                raise ValueError(f"CUDA output-path arm {arm_name!r} requires at least 2 distinct repeat cells")
            uncovered = sorted(arm_cells - repeat_covered_by_arm[arm_name])
            if uncovered:
                raise ValueError(
                    f"CUDA output-path arm {arm_name!r} has cells uncovered by distinct within-arm repeat edges: {uncovered}"
                )
        if cross_path_count < 1:
            raise ValueError("CUDA output-path experiment requires at least one cross_path_cuda_output_observational edge")
        return self


def load_stage4_contract(
    contract_path: pathlib.Path,
    *,
    expected_sha256: str | None = None,
) -> Stage4Contract:
    """Verify the contract file's SHA-256 (when pinned) and parse it once into Stage4Contract."""
    if not contract_path.is_file():
        raise FileNotFoundError(f"Expected file missing: {contract_path}")
    raw_bytes = contract_path.read_bytes()
    if expected_sha256 is not None:
        got_sha = hashlib.sha256(raw_bytes).hexdigest()
        if got_sha != expected_sha256:
            raise ValueError(f"Authoritative contract SHA-256 mismatch: {got_sha} != {expected_sha256}")
    return Stage4Contract.model_validate_json(raw_bytes)
