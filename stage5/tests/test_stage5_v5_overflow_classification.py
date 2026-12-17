"""Stage 5 v5 delivered-path CPU tests: fail-closed OverflowType classification, abort/pass gates, exact ALL mismatch, and tamper rejection."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from cpu_backend import CpuMujocoBackend
from navprobe_harness.cache_store import EMPTY_CACHE_TREE_SHA256
from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.env_spec import generate_reset_state
from navprobe_stage5.eval_loop import execute_eval_loop
from navprobe_stage5.io_utils import (
    HealthAbortError,
    save_deterministic_npz,
    sha256_file,
)
from navprobe_stage5.loops import execute_train_loop
from navprobe_stage5.online_gates import (
    validate_completed_eval_online,
    validate_completed_train_online,
)
from navprobe_stage5.overflow import (
    DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK,
    FATAL_KNOWN_MJ_OVERFLOW_MASK,
    KNOWN_MJ_OVERFLOW_MASK,
    PINNED_MJ_OVERFLOW_ENUM,
    PINNED_WARN_OVERFLOW_MASK,
    is_fatal_or_invalid_mj_overflow_mask,
    overflow_errors_from_summary,
    step_arrays_have_fatal_or_invalid_mj_overflow,
    summarize_mj_overflow_arrays,
    validate_pinned_mujoco_warp_overflow_enum,
)
from navprobe_stage5.provenance_audit import verify_runtime_provenance_pins
from navprobe_stage5.schema import (
    EnvConfig,
    EvalRunRecord,
    GpuTelemetrySnapshot,
    HostLimits,
    PlannedEvalRun,
    PlannedTrainRun,
    PpoConfig,
    RewardConfig,
    RuntimeProvenanceRecord,
    Stage5Contract,
    TrainRunRecord,
    VramGuardVerdict,
)
from navprobe_stage5.sim_backend import (
    ResumableSimState,
    StepResult,
    resolve_wheel_scene_xml,
)
from numpy.typing import NDArray


def _small_cfg() -> tuple[pathlib.Path, EnvConfig, PpoConfig, RewardConfig]:
    tmp = EnvConfig(
        scene_xml_sha256="",
        nworld=4,
        rollout_steps_per_update=6,
        num_updates=2,
        checkpoint_updates=(0, 1, 2),
        eval_nworld=4,
        eval_horizon_steps=6,
        eval_frozen_init_rel="eval_init.npz",
        eval_frozen_init_sha256="b" * 64,
        eval_checkpoint_updates=(2,),
        train_contact_witness_cadence=1,
        eval_contact_witness_cadence=1,
    )
    xml_p = resolve_wheel_scene_xml(tmp)
    return (
        xml_p,
        tmp.model_copy(update={"scene_xml_sha256": sha256_file(xml_p)}),
        PpoConfig(minibatch_size=12, ppo_epochs=2),
        RewardConfig(),
    )


class _InjectOverflowBackend:
    """Thin CPU backend wrapper injecting exact per-world/substep overflow masks on a chosen step."""

    def __init__(self, inner: CpuMujocoBackend, *, inject_step: int, inject_mask: int) -> None:
        self._inner = inner
        self._inject_step = inject_step
        self._inject_mask = inject_mask
        self.calls = 0

    @property
    def qpos0(self) -> NDArray[np.float64]:
        return self._inner.qpos0

    @property
    def nq(self) -> int:
        return self._inner.nq

    @property
    def nv(self) -> int:
        return self._inner.nv

    @property
    def nu(self) -> int:
        return self._inner.nu

    @property
    def nworld(self) -> int:
        return self._inner.nworld

    @property
    def compile_and_capture_wall_s(self) -> float:
        return 0.0

    @property
    def effective_model_options_sha256(self) -> str:
        return self._inner.effective_model_options_sha256

    def reset_all(
        self, qpos: NDArray[np.float32], qvel: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return self._inner.reset_all(qpos, qvel)

    def reset_worlds(
        self, mask: NDArray[np.bool_], qpos_reset: NDArray[np.float32], qvel_reset: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return self._inner.reset_worlds(mask, qpos_reset, qvel_reset)

    def snapshot_resumable_state(self) -> ResumableSimState:
        return self._inner.snapshot_resumable_state()

    def restore_resumable_state(
        self, state: ResumableSimState
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        return self._inner.restore_resumable_state(state)

    def step(self, ctrl: NDArray[np.float32], frame_skip: int) -> StepResult:
        r = self._inner.step(ctrl, frame_skip)
        idx = self.calls
        self.calls += 1
        if idx != self._inject_step:
            return r
        pw = np.zeros((self._inner.nworld,), dtype=np.int32)
        sub = np.zeros((frame_skip,), dtype=np.int32)
        pw[0] = np.int32(self._inject_mask)
        sub[0] = np.int32(self._inject_mask)
        return StepResult(
            qpos=r.qpos,
            qvel=r.qvel,
            qacc=r.qacc,
            qpos_coll=r.qpos_coll,
            nefc=r.nefc,
            nacon=r.nacon,
            contact_worldid=r.contact_worldid,
            contact_geom=r.contact_geom,
            per_world_ncon=r.per_world_ncon,
            per_world_mj_overflow=pw,
            substep_mj_overflow_or=sub,
            substep_warp_error_or=r.substep_warp_error_or,
            mj_overflow_mask=self._inject_mask,
            warp_error_mask=0,
        )

    def wp_pool_highwater_mib(self) -> tuple[float, str]:
        return 0.0, "cpu_inject"

    def runtime_provenance(self, ppo_cfg: PpoConfig) -> RuntimeProvenanceRecord:
        return self._inner.runtime_provenance(ppo_cfg)

    def close(self) -> None:
        return None


def test_pinned_mujoco_warp_overflow_enum_and_fail_closed_flag_table() -> None:
    """Validate live pinned OverflowType enum and verify pure diagnostic, every fatal bit, mixed, unknown, and negative masks."""
    validate_pinned_mujoco_warp_overflow_enum()
    assert KNOWN_MJ_OVERFLOW_MASK == 0x1FFF
    assert DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK == 0x0600
    assert FATAL_KNOWN_MJ_OVERFLOW_MASK == 0x19FF
    assert PINNED_WARN_OVERFLOW_MASK == 0x19FF

    # 1. Pure diagnostic convergence masks (0, ITERATIONS, LS_ITERATIONS, both) are non-fatal
    for diag in (0, 512, 1024, 1536):
        assert is_fatal_or_invalid_mj_overflow_mask(diag) is False
        pw = np.asarray([[diag, 0], [0, 0]], dtype=np.int32)
        sub = np.asarray([[diag, 0]], dtype=np.int32)
        assert step_arrays_have_fatal_or_invalid_mj_overflow(pw, sub, diag) is False
        s = summarize_mj_overflow_arrays(pw, sub)
        assert s.raw_union == diag and s.fatal_known_union == 0 and s.unknown_bits_union == 0
        assert s.has_negative_mask is False and s.has_fatal_or_unknown_or_negative is False
        assert s.world_transition_denominator == 4 and s.vector_substep_denominator == 2
        assert s.iterations_world_transition_hits == (1 if (diag & 512) else 0)
        assert s.ls_iterations_world_transition_hits == (1 if (diag & 1024) else 0)
        assert overflow_errors_from_summary(s) == []

    # 2. Every single fatal known flag (all 11 bits in 0x19FF) individually AND mixed with 0x0600 MUST fail closed
    fatal_names = [
        k for k, v in PINNED_MJ_OVERFLOW_ENUM.items()
        if v not in (0, KNOWN_MJ_OVERFLOW_MASK) and (v & DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK) == 0
    ]
    assert len(fatal_names) == 11
    for name in fatal_names:
        bit = PINNED_MJ_OVERFLOW_ENUM[name]
        for mask in (bit, bit | DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK):
            assert is_fatal_or_invalid_mj_overflow_mask(mask) is True
            pw_f = np.asarray([mask, 0], dtype=np.int32)
            sub_f = np.asarray([mask], dtype=np.int32)
            assert step_arrays_have_fatal_or_invalid_mj_overflow(pw_f, sub_f, mask) is True
            s = summarize_mj_overflow_arrays(pw_f, sub_f)
            assert s.fatal_known_union == bit and s.has_fatal_or_unknown_or_negative is True
            assert s.fatal_or_unknown_world_transition_hits == 1
            assert s.fatal_or_unknown_vector_substep_hits == 1
            assert any("fatal_mj_overflow_union=" in e for e in overflow_errors_from_summary(s))

    # 3. Unknown future bits (> 0x1FFF) and invalid negative int32 masks MUST fail closed
    for unk in (1 << 13, 1 << 20, (1 << 14) | DIAGNOSTIC_CONVERGENCE_OVERFLOW_MASK):
        assert is_fatal_or_invalid_mj_overflow_mask(unk) is True
        pw_u = np.asarray([unk, 0], dtype=np.int32)
        sub_u = np.asarray([unk], dtype=np.int32)
        s = summarize_mj_overflow_arrays(pw_u, sub_u)
        assert s.unknown_bits_union == (unk & ~KNOWN_MJ_OVERFLOW_MASK)
        assert s.has_fatal_or_unknown_or_negative is True
        assert any("unknown_mj_overflow_bits=" in e for e in overflow_errors_from_summary(s))

    for neg in (-1, -512, -2147483648):
        assert is_fatal_or_invalid_mj_overflow_mask(neg) is True
        pw_n = np.asarray([neg, 512], dtype=np.int32)
        sub_n = np.asarray([0, neg], dtype=np.int32)
        assert step_arrays_have_fatal_or_invalid_mj_overflow(pw_n, sub_n, 0) is True
        s = summarize_mj_overflow_arrays(pw_n, sub_n)
        assert s.has_negative_mask is True and s.negative_entry_count == 2
        assert s.has_fatal_or_unknown_or_negative is True
        assert any("negative_mj_overflow_mask" in e for e in overflow_errors_from_summary(s))


def test_delivered_train_eval_diagnostic_pass_fatal_abort_exact_all_mismatch_and_tamper(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise train/eval loops, raw mask retention, ALL mismatch on diagnostic bits, and online/provenance tamper gates."""
    xml_p, env_cfg, ppo_cfg, reward_cfg = _small_cfg()

    # 1. Pure diagnostic (0x0600) in train with fail_fast_on_health=True completes cleanly & retains raw bits!
    b_clean = CpuMujocoBackend(xml_p, nworld=4)
    res_clean = execute_train_loop(
        backend=b_clean, run_id="tr_clean", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path
    )
    b_diag = _InjectOverflowBackend(CpuMujocoBackend(xml_p, nworld=4), inject_step=2, inject_mask=0x0600)
    res_diag = execute_train_loop(
        backend=b_diag, run_id="tr_diag", seed=1001, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        out_dir=tmp_path, fail_fast_on_health=True,
    )
    assert b_diag.calls == 12  # Full 2 updates * 6 steps completed without aborting!
    assert res_diag.physical_witness.passed is True
    assert res_diag.mj_overflow_union == 0x0600
    d_sum = res_diag.physical_witness.mj_overflow_summary
    assert d_sum.raw_union == 0x0600 and d_sum.diagnostic_convergence_union == 0x0600
    assert d_sum.has_fatal_or_unknown_or_negative is False
    assert d_sum.world_transition_denominator == 48 and d_sum.vector_substep_denominator == 48
    assert d_sum.iterations_world_transition_hits == 1 and d_sum.ls_iterations_world_transition_hits == 1
    assert d_sum.iterations_vector_substep_hits == 1 and d_sum.ls_iterations_vector_substep_hits == 1

    # 2. Exact ALL comparison STILL rejects a single diagnostic-bit difference (0 vs 0x0600) in rollouts.npz!
    cmp_diag = compare_array_sets(
        load_npz_arrays(str(tmp_path / res_clean.rollouts_npz_rel)),
        load_npz_arrays(str(tmp_path / res_diag.rollouts_npz_rel)),
    )
    assert cmp_diag.exact_match is False and cmp_diag.unequal_words == 2

    # 3. Eval with pure diagnostic (0x0600) completes cleanly; eval & train abort immediately on mixed/unknown/negative!
    iqp = np.stack([generate_reset_state(b_clean.qpos0, b_clean.nv, 90001, w, 0, 0.01)[0] for w in range(4)], axis=0)
    iqv = np.stack([generate_reset_state(b_clean.qpos0, b_clean.nv, 90001, w, 0, 0.01)[1] for w in range(4)], axis=0)
    ev_diag_b = _InjectOverflowBackend(CpuMujocoBackend(xml_p, nworld=4), inject_step=2, inject_mask=0x0600)
    ev_diag = execute_eval_loop(
        backend=ev_diag_b, eval_id="ev_diag", checkpoint_path=tmp_path / res_clean.checkpoint_rels["u02"],
        init_qpos=iqp, init_qvel=iqv, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        out_dir=tmp_path, fail_fast_on_health=True,
    )
    assert ev_diag_b.calls == 6 and ev_diag.physical_witness.passed is True
    assert ev_diag.mj_overflow_union == 0x0600 and ev_diag.physical_witness.mj_overflow_summary.iterations_world_transition_hits == 1

    for tag, bad_mask in (("mixed_fatal", 0x0600 | 1), ("unknown_bit", 1 << 13), ("negative", -1)):
        tb = _InjectOverflowBackend(CpuMujocoBackend(xml_p, nworld=4), inject_step=2, inject_mask=bad_mask)
        with pytest.raises(HealthAbortError, match="health_abort_u0_t2"):
            execute_train_loop(
                backend=tb, run_id=f"tr_abort_{tag}", seed=1001, env_cfg=env_cfg,
                reward_cfg=reward_cfg, ppo_cfg=ppo_cfg, out_dir=tmp_path, fail_fast_on_health=True,
            )
        assert tb.calls == 3  # Halted on step 2; steps 3..11 NEVER executed!

        eb = _InjectOverflowBackend(CpuMujocoBackend(xml_p, nworld=4), inject_step=2, inject_mask=bad_mask)
        with pytest.raises(HealthAbortError, match="eval_health_abort_t2"):
            execute_eval_loop(
                backend=eb, eval_id=f"ev_abort_{tag}", checkpoint_path=tmp_path / res_clean.checkpoint_rels["u02"],
                init_qpos=iqp, init_qvel=iqv, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
                out_dir=tmp_path, fail_fast_on_health=True,
            )
        assert eb.calls == 3

    # 4. Online pre-expansion gate accepts genuine diagnostic summary AND rejects forged summary or wrong warn_overflow pin!
    lim = HostLimits(segment_wall_caps_minutes={"seg1_none_and_pr": 30})
    plan = PlannedTrainRun(
        run_order=0, run_id="tr_diag", segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r0",
        cache_cohort_id="ALL_PR", cache_role="cohort_first_empty",
    )
    contract = Stage5Contract(
        created_utc="2026-12-13T00:00:00Z", supersedes_contract_v1_sha256="0" * 64,
        supersedes_contract_v2_sha256="9" * 64, supersedes_contract_v3_sha256="8" * 64,
        supersedes_contract_v4_sha256="7" * 64, v4_halt_archive_sha256="6" * 64,
        harness_git_commit="t", harness_source_manifest_sha256="a" * 64,
        wheelhouse_sha256sums_sha256="b" * 64, venv_manifest_rel="v", venv_manifest_sha256="c" * 64,
        venv_files_tsv_rel="t", venv_files_tsv_sha256="d" * 64, venv_installed_tree_sha256="e" * 64,
        developmental_calibration_rel="d", developmental_calibration_sha256="f" * 64,
        training_seeds=(1001,), env=env_cfg, reward=reward_cfg, ppo=ppo_cfg, host_limits=lim,
        planned_train_runs=(plan,), planned_eval_runs=(), scientific_scope_and_disclosures=("t",),
    )
    tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-13T00:00:00Z", gpu_uuid=lim.gpu_uuid, sm_clock_mhz=1200, mem_clock_mhz=6000,
        temp_c=40, power_w=20.0, gpu_util_pct=0, mem_used_mib=100.0, mem_free_mib=11000.0, mem_reserved_mib=900.0,
        mem_total_mib=12000.0, accounting_residual_mib=0.0, telemetry_ok=True, unavailable_fields=(),
    )
    vg = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_run", total_device_used_mib=100.0,
        total_device_free_mib=11000.0, wp_pool_highwater_mib=10.0, wp_pool_highwater_source="cpu", reasons=(),
    )
    rec_diag = TrainRunRecord(
        run_id="tr_diag", run_order=0, segment="seg1_none_and_pr", variant="ALL_PR", seed=1001, repeat="r0",
        process_uuid="p", pid=1, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
        contract_sha256="0" * 64, harness_source_manifest_sha256="a" * 64,
        preflight_receipt_rel="p.json", preflight_receipt_sha256="0" * 64, cache_run_id="r",
        cache_cohort_id="ALL_PR", cache_role="cohort_first_empty",
        xdg_cache_init_entries=0, cuda_cache_init_entries=0,
        xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_pre_manifest_rel="m", cuda_cache_pre_manifest_rel="m",
        xdg_cache_post_entries=0, cuda_cache_post_entries=0,
        xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_post_manifest_rel="m", cuda_cache_post_manifest_rel="m",
        rollouts_npz_rel=res_diag.rollouts_npz_rel, rollouts_npz_sha256=res_diag.rollouts_npz_sha256,
        metrics_npz_rel=res_diag.metrics_npz_rel, metrics_npz_sha256=res_diag.metrics_npz_sha256,
        checkpoint_rels=res_diag.checkpoint_rels, checkpoint_sha256s=res_diag.checkpoint_sha256s,
        mj_overflow_union=0x0600, mj_fatal_or_unknown_overflow_union=0, mj_overflow_summary=d_sum,
        warp_error_union=0, all_finite=True, physical_witness=res_diag.physical_witness,
        total_resets=res_diag.total_resets, final_episode_indices=res_diag.final_episode_indices,
        timing=res_diag.timing, update_summaries=res_diag.update_summaries,
        runtime_provenance=b_clean.runtime_provenance(ppo_cfg), telemetry_pre=tel, telemetry_post=tel,
        vram_guard_post=vg, wp_pool_highwater_mib=10.0, passed=True,
    )
    validate_completed_train_online(
        plan=plan, rec=rec_diag, contract=contract, out_dir=tmp_path, check_gpu_uuid=False
    )
    forged_rec = rec_diag.model_copy(
        update={"mj_overflow_summary": d_sum.model_copy(update={"ls_iterations_world_transition_hits": 0})}
    )
    with pytest.raises(RuntimeError, match="Online pre-expansion health/schema check failed"):
        validate_completed_train_online(
            plan=plan, rec=forged_rec, contract=contract, out_dir=tmp_path, check_gpu_uuid=False
        )

    # Pin check on mj_warn_overflow_mask in provenance_audit
    bad_prov = b_clean.runtime_provenance(ppo_cfg).model_copy(
        update={
            "gpu_uuid": lim.gpu_uuid,
            "gpu_arch": lim.gpu_arch,
            "driver_version": lim.driver_version,
            "warp_version": contract.runtime_pins.warp_version,
            "mujoco_warp_version": contract.runtime_pins.mujoco_warp_version,
            "warp_cuda_toolkit_version": contract.runtime_pins.warp_cuda_toolkit_version,
            "warp_nvrtc_version": contract.runtime_pins.warp_nvrtc_version,
            "loaded_cuda_nvrtc_maps": ("/usr/lib/libcuda.so.1",),
            "mj_warn_overflow_mask": 0x1FFF,  # Wrong mask! Expected 0x19FF!
        }
    )
    with pytest.raises(ValueError, match="mj_warn_overflow_mask"):
        verify_runtime_provenance_pins(
            label="bad_warn_mask", prov=bad_prov, variant="ALL_W", contract=contract, check_gpu_pins=True
        )
    # Also exercise validate_completed_eval_online on real 0x0600 diagnostic eval trace (pass + forged summary rejection)
    init_p = tmp_path / "eval_init.npz"
    save_deterministic_npz(init_p, {"qpos": iqp, "qvel": iqv})
    e_plan = PlannedEvalRun(
        eval_order=0, eval_id="ev_diag", source_run_id="tr_diag", source_variant="ALL_PR",
        source_seed=1001, source_repeat="r0", checkpoint_update=2, cache_role="cohort_first_empty",
    )
    e_sum = ev_diag.physical_witness.mj_overflow_summary
    erec_diag = EvalRunRecord(
        eval_id="ev_diag", eval_order=0, source_run_id="tr_diag", source_variant="ALL_PR",
        source_seed=1001, source_repeat="r0", checkpoint_update=2, checkpoint_sha256="a" * 64,
        process_uuid="p", pid=1, start_utc_iso="2026-12-13T00:00:00Z", end_utc_iso="2026-12-13T00:00:01Z",
        contract_sha256="0" * 64, harness_source_manifest_sha256="a" * 64,
        preflight_receipt_rel="p.json", preflight_receipt_sha256="0" * 64,
        eval_frozen_init_sha256=sha256_file(init_p), cache_run_id="r",
        cache_cohort_id="EVAL_ALL_W", cache_role="cohort_first_empty",
        xdg_cache_init_entries=0, cuda_cache_init_entries=0,
        xdg_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_pre_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_pre_manifest_rel="m", cuda_cache_pre_manifest_rel="m",
        xdg_cache_post_entries=0, cuda_cache_post_entries=0,
        xdg_cache_post_sha256=EMPTY_CACHE_TREE_SHA256, cuda_cache_post_sha256=EMPTY_CACHE_TREE_SHA256,
        xdg_cache_post_manifest_rel="m", cuda_cache_post_manifest_rel="m",
        eval_trace_npz_rel=ev_diag.eval_trace_npz_rel, eval_trace_npz_sha256=ev_diag.eval_trace_npz_sha256,
        mj_overflow_union=0x0600, mj_fatal_or_unknown_overflow_union=0, mj_overflow_summary=e_sum,
        warp_error_union=0, all_finite=True, physical_witness=ev_diag.physical_witness,
        mean_return=ev_diag.mean_return, median_return=ev_diag.median_return, std_return=ev_diag.std_return,
        mean_episode_length=ev_diag.mean_episode_length, terminated_fraction=ev_diag.terminated_fraction,
        eval_wall_s=ev_diag.eval_wall_s, runtime_provenance=b_clean.runtime_provenance(ppo_cfg),
        telemetry_pre=tel, telemetry_post=tel, vram_guard_post=vg, wp_pool_highwater_mib=10.0, passed=True,
    )
    validate_completed_eval_online(
        plan=e_plan, rec=erec_diag, contract=contract, assets_root=tmp_path, out_dir=tmp_path, check_gpu_uuid=False
    )
    forged_erec = erec_diag.model_copy(
        update={"mj_overflow_summary": e_sum.model_copy(update={"iterations_world_transition_hits": 0})}
    )
    with pytest.raises(RuntimeError, match="Online pre-expansion eval check failed"):
        validate_completed_eval_online(
            plan=e_plan, rec=forged_erec, contract=contract, assets_root=tmp_path, out_dir=tmp_path, check_gpu_uuid=False
        )
