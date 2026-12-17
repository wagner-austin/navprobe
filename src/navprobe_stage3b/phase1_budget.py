"""The Phase 1 HPC3 budget amendment: the live run config it supersedes and the Phase 0 GPU time already spent."""

from __future__ import annotations

from navprobe_stage3b.phase1_schema import (
    Phase1BudgetAmendment,
    Phase1BudgetRow,
)

LIVE_CONFIG_PATH: str = "/home/corvis/PROJECTS/API/tools/hpc3/runs/hpc3-navprobe-stage3b.json"
LIVE_CONFIG_OLD_SHA256: str = "c3a27a28c9f64d3e6bbc8cc351c8a2d52867607dbcb42ffdfefdd910ccbf2e27"
# Split actual Phase 0B consumed max(parent,batch) seconds strictly by partition:
# free-gpu: 60488592 (402s) + 60488868 (920s) + 60489011 (1072s) + 60489273 (72s) = 2466s
# free-gpu32: 60489701 (922s)
PHASE0_CONSUMED_FREE_GPU_SECONDS: int = 2466
PHASE0_CONSUMED_FREE_GPU32_SECONDS: int = 922


def build_phase1_budget_amendment(
    l40s_phase0_hours: float = round(699.0 / 3600.0, 6),
    a100_phase0_hours: float = 0.300000,
) -> Phase1BudgetAmendment:
    """Derive exact per-partition GPU-hour budget amendment (zero mixed-partition rows)."""
    rows: tuple[Phase1BudgetRow, ...] = (
        Phase1BudgetRow(
            component_id="phase0b_consumed_free_gpu",
            gpu_models=("V100", "A30"),
            partition="free-gpu",
            job_count=4,
            wall_minutes_per_job=0,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=round(PHASE0_CONSUMED_FREE_GPU_SECONDS / 3600.0, 6),
            notes="Actual max(parent,batch) on free-gpu: 60488592(402s)+60488868(920s)+60489011(1072s)+60489273(72s)=2466s; 60489483=0s",
        ),
        Phase1BudgetRow(
            component_id="phase0b_consumed_free_gpu32",
            gpu_models=("RTX6000",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=0,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=round(PHASE0_CONSUMED_FREE_GPU32_SECONDS / 3600.0, 6),
            notes="Actual max(parent,batch) on free-gpu32: 60489701(922s)",
        ),
        Phase1BudgetRow(
            component_id="phase0b_remaining_l40s",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=15,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(l40s_phase0_hours, 6),
            notes="Completed job 60489947 on free-gpu32: native sacct max(parent,batch)=699s (0.194167 GPU-h, extern=700s, audited PASS 0d81a1c9)",
        ),
        Phase1BudgetRow(
            component_id="phase0b_remaining_a100",
            gpu_models=("A100",),
            partition="free-gpu",
            job_count=1,
            wall_minutes_per_job=15,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(a100_phase0_hours, 6),
            notes="Job 60496211 queued on free-gpu (15m + 3m reserve); replace with native sacct actual before cap mutation",
        ),
        Phase1BudgetRow(
            component_id="phase1_cpu_image_build_v3_a1",
            gpu_models=(),
            partition="free",
            job_count=1,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=0,
            conservative_gpu_hours=0.0,
            notes="CPU-only build navprobe-cu128-v3-a1 on free partition; reuses audited 60488518 overlays",
        ),
        Phase1BudgetRow(
            component_id="track3b3_deferred_rtx6000_phase0b",
            gpu_models=("RTX6000",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=75,
            teardown_minutes_per_job=5,
            conservative_gpu_hours=round(80.0 / 60.0, 6),
            notes="Bounded 75m proposal on free-gpu32 (not proven completion bound); resolved to audited v3-a1 SIF SHA",
        ),
        Phase1BudgetRow(
            component_id="track3b1_portability_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 48.0 / 60.0, 6),
            notes="3 free-gpu models x 41 rollouts/model (123 rollouts) + compile + witnesses",
        ),
        Phase1BudgetRow(
            component_id="track3b1_portability_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(48.0 / 60.0, 6),
            notes="L40S on free-gpu32 x 41 rollouts + compile + witnesses",
        ),
        Phase1BudgetRow(
            component_id="track3b2_sharpa_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 33.0 / 60.0, 6),
            notes="3 free-gpu models x sharpa n={64,256} (80 timing + 8 CUPTI + 4 observe/model)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_sharpa_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=30,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(33.0 / 60.0, 6),
            notes="L40S on free-gpu32 x sharpa n={64,256} (80 timing + 8 CUPTI + 4 observe)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_g1_free_gpu",
            gpu_models=("V100", "A30", "A100"),
            partition="free-gpu",
            job_count=3,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(3 * 48.0 / 60.0, 6),
            notes="3 free-gpu models x G1 n={64,128} (80 timing + 8 CUPTI + 4 observe/model)",
        ),
        Phase1BudgetRow(
            component_id="track3b2_g1_free_gpu32",
            gpu_models=("L40S",),
            partition="free-gpu32",
            job_count=1,
            wall_minutes_per_job=45,
            teardown_minutes_per_job=3,
            conservative_gpu_hours=round(48.0 / 60.0, 6),
            notes="L40S on free-gpu32 x G1 n={64,128} (80 timing + 8 CUPTI + 4 observe)",
        ),
    )
    total = round(sum(r.conservative_gpu_hours for r in rows), 6)
    proposed_cap = 12.0
    headroom = round(proposed_cap - total, 6)
    if headroom < 0.0:
        raise ValueError(f"Derived conservative total {total} exceeds proposed cap {proposed_cap}")
    return Phase1BudgetAmendment(
        old_config_path=LIVE_CONFIG_PATH,
        old_config_sha256=LIVE_CONFIG_OLD_SHA256,
        old_cap_gpu_hours=1.5,
        proposed_cap_gpu_hours=proposed_cap,
        derived_conservative_total_gpu_hours=total,
        headroom_gpu_hours=headroom,
        target_image_build_name="navprobe-cu128-v3-a1",
        sif_pin_resolution_policy=(
            "navprobe-cu128-v3-a1 is a target build name only; immutable image_record.json, git commit, "
            "and 64-hex SIF SHA-256 must be audited and pinned before any Phase 1 or Blackwell GPU job."
        ),
        rows=rows,
    )
