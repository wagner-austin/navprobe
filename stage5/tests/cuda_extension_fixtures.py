"""Shared test fixtures for Stage 5 explicit CUDA learner extension tests."""

from __future__ import annotations

import pathlib
import sys
from typing import Literal

import numpy as np
import torch
from cpu_backend import CpuMujocoBackend
from navprobe_harness.cache_store import CacheRoleId
from navprobe_stage5.cuda_extension_schema import Stage5CudaLearnerExtension
from navprobe_stage5.cuda_orchestrator import compute_venv_tree_sha256
from navprobe_stage5.env_spec import generate_batch_reset_states
from navprobe_stage5.io_utils import save_deterministic_npz, sha256_file
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    ResumableCheckpointEnvState,
    export_checkpoint_arrays,
)
from navprobe_stage5.receipts import Stage5SegmentPreflight, render_segment_preflight
from navprobe_stage5.schema import (
    EnvConfig,
    HostLimits,
    PlannedTrainRun,
    PpoConfig,
    RewardConfig,
    Stage5Contract,
    VramGuardVerdict,
)
from navprobe_stage5.sim_backend import resolve_wheel_scene_xml
from stage5_receipt_fixtures import clean_telemetry


def small_contract_and_u00(
    tmp_path: pathlib.Path,
    *,
    num_updates: int = 2,
) -> tuple[pathlib.Path, Stage5Contract, pathlib.Path, str, pathlib.Path, str]:
    tmp_env = EnvConfig(
        scene_xml_sha256="",
        nworld=4,
        rollout_steps_per_update=4,
        num_updates=num_updates,
        checkpoint_updates=(0, 1, 2),
        eval_nworld=4,
        eval_horizon_steps=6,
        eval_frozen_init_rel="eval_init.npz",
        eval_frozen_init_sha256="b" * 64,
        eval_checkpoint_updates=(0, 2),
    )
    xml_p = resolve_wheel_scene_xml(tmp_env)
    xml_sha = sha256_file(xml_p)
    env_cfg = tmp_env.model_copy(update={"scene_xml_sha256": xml_sha})
    ppo_cfg = PpoConfig(minibatch_size=8, ppo_epochs=2)
    reward_cfg = RewardConfig()

    b_init = CpuMujocoBackend(xml_p, nworld=4)
    ep_idx = np.zeros((4,), dtype=np.int64)
    qp0, qv0 = generate_batch_reset_states(
        qpos0=b_init.qpos0,
        nv=b_init.nv,
        seed=1001,
        episode_indices=ep_idx,
        noise_scale=env_cfg.reset_noise_scale,
    )
    b_init.reset_all(qp0, qv0)
    sim_snap = b_init.snapshot_resumable_state()
    gen = torch.Generator(device="cpu").manual_seed(1001)
    model = ActorCriticMlp(ppo_cfg, init_gen=gen)
    opt = torch.optim.Adam(model.parameters(), lr=ppo_cfg.learning_rate, eps=ppo_cfg.adam_eps)
    u00_arrs = export_checkpoint_arrays(
        model,
        opt,
        gen,
        ResumableCheckpointEnvState(
            episode_indices=ep_idx,
            episode_lengths=np.zeros((4,), dtype=np.int32),
            episode_returns=np.zeros((4,), dtype=np.float64),
            total_resets=0,
            sim_qpos=sim_snap.qpos,
            sim_qvel=sim_snap.qvel,
            sim_qacc_warmstart=sim_snap.qacc_warmstart,
            sim_time=sim_snap.time,
        ),
        None,
    )
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    u00_dst = assets_dir / "ckpt_u00.npz"
    save_deterministic_npz(u00_dst, {k: v for k, v in u00_arrs.items()})
    u00_sha = sha256_file(u00_dst)

    planned = (
        PlannedTrainRun(
            run_order=0,
            run_id="ALL_PR_s1001_r0",
            segment="seg1_none_and_pr",
            variant="ALL_PR",
            seed=1001,
            repeat="r0",
            cache_cohort_id="ALL_PR_DEFAULT",
            cache_role="cohort_first_empty",
        ),
    )
    contract = Stage5Contract(
        created_utc="2026-12-17T00:00:00Z",
        supersedes_contract_v1_sha256="0" * 64,
        supersedes_contract_v2_sha256="0" * 64,
        supersedes_contract_v3_sha256="0" * 64,
        supersedes_contract_v4_sha256="0" * 64,
        v4_halt_archive_sha256="0" * 64,
        harness_git_commit="a" * 40,
        harness_source_manifest_sha256="f" * 64,
        wheelhouse_sha256sums_sha256="1" * 64,
        venv_manifest_rel="v.json",
        venv_manifest_sha256="2" * 64,
        venv_files_tsv_rel="v.tsv",
        venv_files_tsv_sha256="3" * 64,
        venv_installed_tree_sha256="4" * 64,
        developmental_calibration_rel="d.json",
        developmental_calibration_sha256="5" * 64,
        training_seeds=(1001,),
        env=env_cfg,
        reward=reward_cfg,
        ppo=ppo_cfg,
        host_limits=HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 10}),
        planned_train_runs=planned,
        planned_eval_runs=(),
        scientific_scope_and_disclosures=("test",),
    )
    c_path = tmp_path / "stage5_contract_v6.json"
    c_path.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return xml_p, contract, c_path, sha256_file(c_path), u00_dst, u00_sha


def write_extension_preflight(
    *,
    out_dir: pathlib.Path,
    contract: Stage5Contract,
    contract_sha: str,
    ext: Stage5CudaLearnerExtension,
) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = f"host_preflight_{contract.host_limits.host}_{ext.segment}.json"
    pre = Stage5SegmentPreflight(
        schema_version="stage5_segment_preflight_v2",
        captured_utc_iso="2026-12-17T00:00:00Z",
        host=contract.host_limits.host,
        gpu_uuid=contract.host_limits.gpu_uuid,
        segment=ext.segment,
        cache_run_id="ext-run-001",
        contract_sha256=contract_sha,
        harness_source_manifest_sha256=ext.harness_source_manifest_sha256,
        venv_root="/tmp/test-venv",
        venv_leaf_count=1,
        venv_installed_tree_sha256=ext.venv_installed_tree_sha256,
        planned_item_count=1,
        resident_compute_apps=(),
        telemetry_pre=clean_telemetry(),
        vram_pre=VramGuardVerdict(
            passed=True,
            host=contract.host_limits.host,
            phase="prelaunch",
            total_device_used_mib=100.0,
            total_device_free_mib=11000.0,
            wp_pool_highwater_mib=0.0,
            wp_pool_highwater_source="prelaunch_zero",
            reasons=(),
        ),
    )
    p = out_dir / rel
    p.write_bytes(render_segment_preflight(pre))
    return rel, sha256_file(p)


def make_measured_test_venv(tmp_path: pathlib.Path, *, name: str = "test_venv") -> tuple[pathlib.Path, pathlib.Path, str]:
    """Create a small venv layout whose lib/ tree is hashed by compute_venv_tree_sha256."""
    venv_root = tmp_path / name
    bin_dir = venv_root / "bin"
    lib_dir = venv_root / "lib" / "python3.12" / "site-packages"
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "pinned_dist_marker.py").write_text("PINNED = '2.9.1'\n", encoding="utf-8")
    py_link = bin_dir / "python"
    if not py_link.exists():
        py_link.symlink_to(pathlib.Path(sys.executable))
    _, tree_sha = compute_venv_tree_sha256(venv_root)
    return venv_root, py_link, tree_sha


def make_extension(
    *,
    contract: Stage5Contract,
    contract_sha: str,
    harness_sha: str,
    u00_sha: str,
    learner_device: Literal["cpu", "cuda"],
    run_id: str,
    repeat: Literal["r0", "r1"] = "r0",
    variant: Literal["NONE_W", "ALL_W", "ALL_PR"] = "ALL_PR",
    cache_role: CacheRoleId = "cohort_first_empty",
    venv_sha: str = "9" * 64,
) -> Stage5CudaLearnerExtension:
    if learner_device == "cuda":
        return Stage5CudaLearnerExtension(
            base_contract_sha256=contract_sha,
            harness_source_manifest_sha256=harness_sha,
            venv_installed_tree_sha256=venv_sha,
            segment="cuda_closed_loop",
            run_id=run_id,
            variant=variant,
            seed=1001,
            repeat=repeat,
            cache_cohort_id="CUDA_CLOSED_LOOP",
            cache_role=cache_role,
            learner_device="cuda",
            torch_version="2.9.1+cu126",
            torch_cuda_version="12.6",
            cublas_workspace_config=":4096:8",
            cuda_memory_fraction=0.25,
            num_updates=2,
            checkpoint_updates=(0, 1, 2),
            initial_checkpoint_rel="ckpt_u00.npz",
            initial_checkpoint_sha256=u00_sha,
            expected_scene_xml_sha256=contract.env.scene_xml_sha256,
            expected_overlay_so_sha256=contract.overlay_so_sha256 if variant == "ALL_PR" else None,
        )
    return Stage5CudaLearnerExtension(
        base_contract_sha256=contract_sha,
        harness_source_manifest_sha256=harness_sha,
        venv_installed_tree_sha256=venv_sha,
        segment="cuda_closed_loop",
        run_id=run_id,
        variant=variant,
        seed=1001,
        repeat=repeat,
        cache_cohort_id="CUDA_CLOSED_LOOP",
        cache_role=cache_role,
        learner_device="cpu",
        torch_version=str(torch.__version__),
        torch_cuda_version=None,
        cublas_workspace_config=None,
        cuda_memory_fraction=None,
        num_updates=2,
        checkpoint_updates=(0, 1, 2),
        initial_checkpoint_rel="ckpt_u00.npz",
        initial_checkpoint_sha256=u00_sha,
        expected_scene_xml_sha256=contract.env.scene_xml_sha256,
        expected_overlay_so_sha256=contract.overlay_so_sha256 if variant == "ALL_PR" else None,
    )


def setup_isolated_cache_env(
    scratch_root: pathlib.Path, host: str, cohort: str
) -> dict[str, str]:
    xdg_dir = scratch_root / "caches" / "ext-run-001" / host / cohort / "xdg"
    cuda_dir = scratch_root / "caches" / "ext-run-001" / host / cohort / "cuda"
    xdg_dir.mkdir(parents=True, exist_ok=True)
    cuda_dir.mkdir(parents=True, exist_ok=True)
    return {
        "XDG_CACHE_HOME": str(xdg_dir),
        "CUDA_CACHE_PATH": str(cuda_dir),
        "CUDA_CACHE_DISABLE": "0",
    }
