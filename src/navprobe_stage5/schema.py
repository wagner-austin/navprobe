"""Strict Pydantic v2 schemas for NavProbe Stage 5 RL seed-reproducibility study."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EMPTY_CACHE_TREE_SHA256: str = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)


class StrictModel(BaseModel):
    """Frozen, strict, extra-forbid base model for external contract/receipt edges."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


VariantId = Literal["NONE_W", "ALL_W", "ALL_PR"]
RepeatId = Literal["r0", "r1"]
CacheRoleId = Literal["cohort_first_empty", "cohort_reuse"]
SegmentId = Literal["seg1_none_and_pr", "seg2_all_w", "seg3_heldout_eval"]


class RewardConfig(StrictModel):
    alive_bonus: float = 1.0
    height_weight: float = 1.0
    height_low_m: float = 0.85
    height_span_m: float = 0.45
    upright_weight: float = 0.5
    ctrl_cost_weight: float = 0.05
    qvel_cost_weight: float = 0.001
    terminate_z_low_m: float = 0.85
    terminate_z_high_m: float = 2.10


class PpoConfig(StrictModel):
    obs_dim: int = 53
    act_dim: int = 21
    hidden_dim: int = 64
    init_log_std: float = -0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    adam_eps: float = 1e-5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    normalize_advantages: bool = True
    torch_num_threads: int = 1
    torch_num_interop_threads: int = 1
    torch_deterministic_algorithms: bool = True


class EnvConfig(StrictModel):
    scene_name: str = "humanoid"
    scene_xml_rel_in_wheel: str = "mujoco_warp/test_data/humanoid/humanoid.xml"
    scene_xml_sha256: str
    jacobian_mode: Literal["SPARSE"] = "SPARSE"
    nworld: int = 64
    nconmax: int = 64
    njmax: int = 256
    frame_skip: int = 4
    max_episode_steps: int = 128
    rollout_steps_per_update: int = 64
    num_updates: int = 32
    reset_noise_scale: float = 0.01
    checkpoint_updates: tuple[int, ...] = (0, 1, 16, 32)
    eval_seed: int = 90001
    eval_nworld: int = 64
    eval_horizon_steps: int = 128
    eval_frozen_init_rel: str
    eval_frozen_init_sha256: str
    eval_checkpoint_updates: tuple[int, ...] = (0, 16, 32)


class HostLimits(StrictModel):
    host: str = "diphtheria"
    gpu_name: str = "NVIDIA RTX A2000 12GB"
    gpu_arch: str = "sm_86"
    gpu_uuid: str = "GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4"
    driver_version: str = "615.78.08"
    python_version: str = "3.12.15"
    max_total_device_used_mib: float = 10240.0
    preflight_min_free_mib: float = 9500.0
    post_run_min_free_mib: float = 1800.0
    post_run_max_pool_mib: float = 7500.0
    mem_accounting_tolerance_mib: float = 16.0
    per_run_watchdog_s: int = 600
    per_eval_watchdog_s: int = 180
    segment_wall_caps_minutes: dict[str, int]
    max_retries: int = 0


class PlannedTrainRun(StrictModel):
    run_order: int
    run_id: str
    segment: Literal["seg1_none_and_pr", "seg2_all_w"]
    variant: VariantId
    seed: int
    repeat: RepeatId
    cache_cohort_id: str
    cache_role: CacheRoleId


class PlannedEvalRun(StrictModel):
    eval_order: int
    eval_id: str
    segment: Literal["seg3_heldout_eval"] = "seg3_heldout_eval"
    source_run_id: str
    source_variant: VariantId
    source_seed: int
    source_repeat: RepeatId
    checkpoint_update: int
    eval_variant: Literal["ALL_W"] = "ALL_W"
    cache_cohort_id: str = "EVAL_ALL_W"
    cache_role: CacheRoleId


class Stage5Contract(StrictModel):
    schema_version: Literal["stage5_rl_repro_contract_v1"] = "stage5_rl_repro_contract_v1"
    created_utc: str
    executor_task_id: str = "ee2bcd60-5577-4a63-91ba-db2677d2362d"
    auditor_gate_task_id: str = "044187d6-5d1e-40b9-a0b6-e69198b0903a"
    goal_id: str = "e3511441-4ca9-4032-86b2-c0aeee585228"
    harness_repo_path: str = "/home/corvis/PROJECTS/navprobe-stage5"
    harness_git_commit: str
    harness_source_manifest_sha256: str
    wheelhouse_sha256sums_sha256: str
    wheelhouse_wheel_count: int = 29
    venv_manifest_rel: str
    venv_manifest_sha256: str
    venv_files_tsv_rel: str
    venv_files_tsv_sha256: str
    venv_installed_tree_sha256: str
    developmental_calibration_rel: str
    developmental_calibration_sha256: str
    developmental_calibration_seed: int = 101
    overlay_so_rel: str = "overlays/diphtheria_libwarp_det_overlay.so"
    overlay_so_sha256: str = "70b90b45159d610306832557240962547d2a48456cf6c16d5c0209f4477c60dc"
    overlay_abi_version: int = 2
    training_seeds: tuple[int, ...] = (1001, 2002, 3003, 4004, 5005)
    repeats: tuple[RepeatId, ...] = ("r0", "r1")
    variants: tuple[VariantId, ...] = ("NONE_W", "ALL_W", "ALL_PR")
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 20261213
    env: EnvConfig
    reward: RewardConfig
    ppo: PpoConfig
    host_limits: HostLimits
    planned_train_runs: tuple[PlannedTrainRun, ...]
    planned_eval_runs: tuple[PlannedEvalRun, ...]
    scientific_scope_and_disclosures: tuple[str, ...]


class ResidentComputeProcess(StrictModel):
    pid: int
    process_name: str
    used_memory_mib: float | None


class GpuTelemetrySnapshot(StrictModel):
    captured_utc_iso: str
    gpu_uuid: str
    sm_clock_mhz: int | None
    mem_clock_mhz: int | None
    temp_c: int | None
    power_w: float | None
    gpu_util_pct: int | None
    mem_used_mib: float | None
    mem_free_mib: float | None
    mem_reserved_mib: float | None
    mem_total_mib: float | None
    accounting_residual_mib: float | None
    telemetry_ok: bool
    unavailable_fields: tuple[str, ...]
    error: str = ""


class VramGuardVerdict(StrictModel):
    passed: bool
    host: str
    phase: Literal["prelaunch", "post_run"]
    total_device_used_mib: float
    total_device_free_mib: float
    wp_pool_highwater_mib: float
    wp_pool_highwater_source: str
    reasons: tuple[str, ...]


class RuntimeProvenanceRecord(StrictModel):
    python_executable: str
    python_version: str
    hostname: str
    gpu_uuid: str
    gpu_name: str
    gpu_arch: str
    driver_version: str
    warp_version: str
    warp_cuda_toolkit_version: int
    warp_nvrtc_version: str
    mujoco_version: str
    mujoco_warp_version: str
    torch_version: str
    torch_cuda_available: bool
    torch_num_threads: int
    torch_num_interop_threads: int
    torch_deterministic_algorithms: bool
    numpy_version: str
    loaded_cuda_nvrtc_maps: tuple[str, ...]
    overlay_so_sha256: str | None
    overlay_abi_version: int | None
    effective_model_options_sha256: str


class TimingDecomposition(StrictModel):
    compile_and_capture_wall_s: float
    sim_step_wall_s: float
    sim_reset_wall_s: float
    policy_infer_wall_s: float
    ppo_update_wall_s: float
    io_checkpoint_wall_s: float
    total_train_wall_s: float
    env_steps_total: int
    sim_substeps_total: int
    env_steps_per_sec: float


class UpdateMetricSummary(StrictModel):
    update_idx: int
    completed_episodes: int
    mean_episode_return: float | None
    mean_episode_length: float | None
    mean_step_reward: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    grad_norm_mean: float
    cumulative_train_wall_s: float


class TrainRunRecord(StrictModel):
    schema_version: Literal["stage5_train_run_record_v1"] = "stage5_train_run_record_v1"
    run_id: str
    run_order: int
    segment: str
    variant: VariantId
    seed: int
    repeat: RepeatId
    process_uuid: str
    pid: int
    start_utc_iso: str
    end_utc_iso: str
    contract_sha256: str
    harness_source_manifest_sha256: str
    preflight_receipt_rel: str
    preflight_receipt_sha256: str
    cache_run_id: str
    cache_cohort_id: str
    cache_role: CacheRoleId
    xdg_cache_init_entries: int
    cuda_cache_init_entries: int
    xdg_cache_pre_sha256: str
    cuda_cache_pre_sha256: str
    xdg_cache_pre_manifest_rel: str
    cuda_cache_pre_manifest_rel: str
    xdg_cache_post_entries: int
    cuda_cache_post_entries: int
    xdg_cache_post_sha256: str
    cuda_cache_post_sha256: str
    xdg_cache_post_manifest_rel: str
    cuda_cache_post_manifest_rel: str
    rollouts_npz_rel: str
    rollouts_npz_sha256: str
    metrics_npz_rel: str
    metrics_npz_sha256: str
    checkpoint_rels: dict[str, str]
    checkpoint_sha256s: dict[str, str]
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    total_resets: int
    final_episode_indices: tuple[int, ...]
    timing: TimingDecomposition
    update_summaries: tuple[UpdateMetricSummary, ...]
    runtime_provenance: RuntimeProvenanceRecord
    telemetry_pre: GpuTelemetrySnapshot
    telemetry_post: GpuTelemetrySnapshot
    vram_guard_post: VramGuardVerdict
    wp_pool_highwater_mib: float
    passed: bool
    failure_reason: str | None = None


class EvalRunRecord(StrictModel):
    schema_version: Literal["stage5_eval_run_record_v1"] = "stage5_eval_run_record_v1"
    eval_id: str
    eval_order: int
    source_run_id: str
    source_variant: VariantId
    source_seed: int
    source_repeat: RepeatId
    checkpoint_update: int
    checkpoint_sha256: str
    eval_variant: Literal["ALL_W"] = "ALL_W"
    process_uuid: str
    pid: int
    start_utc_iso: str
    end_utc_iso: str
    contract_sha256: str
    harness_source_manifest_sha256: str
    preflight_receipt_rel: str
    preflight_receipt_sha256: str
    eval_frozen_init_sha256: str
    cache_run_id: str
    cache_cohort_id: str
    cache_role: CacheRoleId
    xdg_cache_init_entries: int
    cuda_cache_init_entries: int
    xdg_cache_pre_sha256: str
    cuda_cache_pre_sha256: str
    xdg_cache_pre_manifest_rel: str
    cuda_cache_pre_manifest_rel: str
    xdg_cache_post_entries: int
    cuda_cache_post_entries: int
    xdg_cache_post_sha256: str
    cuda_cache_post_sha256: str
    xdg_cache_post_manifest_rel: str
    cuda_cache_post_manifest_rel: str
    eval_trace_npz_rel: str
    eval_trace_npz_sha256: str
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    mean_return: float
    median_return: float
    std_return: float
    mean_episode_length: float
    terminated_fraction: float
    eval_wall_s: float
    runtime_provenance: RuntimeProvenanceRecord
    telemetry_pre: GpuTelemetrySnapshot
    telemetry_post: GpuTelemetrySnapshot
    vram_guard_post: VramGuardVerdict
    wp_pool_highwater_mib: float
    passed: bool
    failure_reason: str | None = None


class FirstArrayDivergence(StrictModel):
    array_key: str
    flat_index: int
    coord: tuple[int, ...]
    dtype: str
    u32_hex_a: str | None
    u32_hex_b: str | None
    val_a: float
    val_b: float


class ArraySetComparison(StrictModel):
    exact_match: bool
    compared_arrays: int
    compared_words: int
    unequal_words: int
    signed_zero_diff_count: int
    max_abs_diff_f64: float
    l2_diff_f64: float
    max_ulp_distance: int
    first_divergence: FirstArrayDivergence | None


class PairwiseRlComparison(StrictModel):
    comparison_id: str
    category: Literal[
        "within_seed_repeat_ALL_W",
        "within_seed_repeat_ALL_PR",
        "within_seed_repeat_NONE_W",
        "cross_variant_ALL_W_vs_ALL_PR",
    ]
    run_a: str
    run_b: str
    seed: int
    expect_exact_match: bool
    init_checkpoint_cmp: ArraySetComparison
    update1_checkpoint_cmp: ArraySetComparison
    final_checkpoint_cmp: ArraySetComparison
    rollouts_cmp: ArraySetComparison
    final_eval_trace_cmp: ArraySetComparison
    final_eval_return_a: float
    final_eval_return_b: float
    final_eval_abs_return_gap: float
    exact_end_to_end: bool
    passed: bool


class BootstrapInterval(StrictModel):
    estimate: float
    ci_low_95: float
    ci_high_95: float


class VariantSeedStatistics(StrictModel):
    variant: VariantId
    n_independent_seeds: int
    r0_final_eval_returns: tuple[float, ...]
    r1_final_eval_returns: tuple[float, ...]
    within_seed_abs_return_gaps: tuple[float, ...]
    within_seed_max_abs_gap: float
    within_seed_mean_abs_gap: float
    between_seed_mean: BootstrapInterval
    between_seed_median: BootstrapInterval
    between_seed_iqm: BootstrapInterval
    between_seed_sample_sd: float
    between_seed_iqr: float
    median_train_wall_s: float
    median_sim_step_wall_s: float
    median_ppo_update_wall_s: float
    median_env_steps_per_sec: float


class PairedSeedContrast(StrictModel):
    contrast_id: str
    variant_a: VariantId
    variant_b: VariantId
    per_seed_diffs_r0: tuple[float, ...]
    mean_diff: BootstrapInterval
    median_diff: BootstrapInterval


class FixedWallProductivitySummary(StrictModel):
    """Strictly separate fixed-wall productivity readout (NOT a fixed-update exactness criterion)."""

    separate_from_fixed_update_exactness: Literal[True] = True
    wall_budget_s: float
    median_updates_completed_by_variant: dict[VariantId, float]
    median_train_return_at_budget_by_variant: dict[VariantId, float | None]


class Stage5VerdictsSummary(StrictModel):
    schema_version: Literal["stage5_verdicts_v1"] = "stage5_verdicts_v1"
    contract_sha256: str
    harness_source_manifest_sha256: str
    train_runs_expected: int
    train_runs_executed: int
    train_runs_passed: int
    eval_runs_expected: int
    eval_runs_executed: int
    eval_runs_passed: int
    all_w_repeat_exact_count: int
    all_pr_repeat_exact_count: int
    all_w_vs_all_pr_exact_count: int
    none_w_repeat_exact_count: int
    none_w_repeat_diverged_count: int
    required_exactness_all_passed: bool
    variant_stats: dict[VariantId, VariantSeedStatistics]
    paired_seed_contrasts: tuple[PairedSeedContrast, ...]
    fixed_wall_productivity: FixedWallProductivitySummary
    speedup_all_w_over_all_pr_sim_step: float
    speedup_all_w_over_all_pr_total_train: float
    overhead_all_w_over_none_w_total_train: float
    overhead_all_pr_over_none_w_total_train: float
    pairwise_comparisons: tuple[PairwiseRlComparison, ...] = Field(default_factory=tuple)
