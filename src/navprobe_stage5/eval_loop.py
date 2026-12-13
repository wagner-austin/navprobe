"""Greedy held-out evaluation loop with contact CSR, fail-fast health abort, complete prefixes, and SIGTERM safety."""

from __future__ import annotations

import datetime
import pathlib
import signal
import time
import types
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import torch

from navprobe_stage5.env_spec import compute_humanoid_reward_and_done, extract_humanoid_obs
from navprobe_stage5.io_utils import HealthAbortError, NpzArray, save_deterministic_npz, sha256_file
from navprobe_stage5.ppo import (
    ActorCriticMlp,
    configure_deterministic_cpu_torch,
    load_policy_weights_from_npz,
)
from navprobe_stage5.schema import (
    EnvConfig,
    FailureReceipt,
    PhysicalWitnessVerdict,
    PpoConfig,
    RewardConfig,
)
from navprobe_stage5.sim_backend import VectorSimBackend, resolve_wheel_scene_xml
from navprobe_stage5.eval_witness import verify_eval_trace_physical_witness


@dataclass(frozen=True)
class EvalExecutionResult:
    eval_trace_npz_rel: str
    eval_trace_npz_sha256: str
    mj_overflow_union: int
    warp_error_union: int
    all_finite: bool
    physical_witness: PhysicalWitnessVerdict
    mean_return: float
    median_return: float
    std_return: float
    mean_episode_length: float
    terminated_fraction: float
    eval_wall_s: float


def execute_eval_loop(
    *,
    backend: VectorSimBackend,
    eval_id: str,
    checkpoint_path: pathlib.Path,
    init_qpos: NDArray[np.float32],
    init_qvel: NDArray[np.float32],
    env_cfg: EnvConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PpoConfig,
    out_dir: pathlib.Path,
    xml_path: pathlib.Path | None = None,
    fail_fast_on_health: bool = True,
    prefix_cadence_steps: int = 32,
) -> EvalExecutionResult:
    """Evaluate a frozen checkpoint greedily with native + contact CSR retention and fail-fast health aborts."""
    configure_deterministic_cpu_torch(ppo_cfg)
    resolved_xml = xml_path if xml_path is not None else resolve_wheel_scene_xml(env_cfg)
    eval_dir = out_dir / "evals" / eval_id
    prefix_dir = eval_dir / "prefixes"
    prefix_dir.mkdir(parents=True, exist_ok=True)

    dummy_gen = torch.Generator(device="cpu")
    dummy_gen.manual_seed(0)
    model = ActorCriticMlp(ppo_cfg, init_gen=dummy_gen)
    load_policy_weights_from_npz(model, str(checkpoint_path))
    model.eval()

    nworld = backend.nworld
    horizon = env_cfg.eval_horizon_steps
    fskip = env_cfg.frame_skip
    qpos_cur, qvel_cur = backend.reset_all(init_qpos, init_qvel)
    obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)

    active = np.ones((nworld,), dtype=np.bool_)
    ep_ret = np.zeros((nworld,), dtype=np.float64)
    ep_len = np.zeros((nworld,), dtype=np.int32)
    ever_terminated = np.zeros((nworld,), dtype=np.bool_)
    term_or_final_qpos = np.zeros((nworld, 28), dtype=np.float32)
    term_or_final_qvel = np.zeros((nworld, 27), dtype=np.float32)

    qpos_pre_all = np.zeros((horizon, nworld, 28), dtype=np.float32)
    qvel_pre_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    qpos_next_all = np.zeros((horizon, nworld, 28), dtype=np.float32)
    qvel_next_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    qacc_next_all = np.zeros((horizon, nworld, 27), dtype=np.float32)
    qpos_coll_all = np.zeros((horizon, nworld, 28), dtype=np.float32)
    nefc_all = np.zeros((horizon, nworld), dtype=np.int32)
    nacon_all = np.zeros((horizon,), dtype=np.int32)
    pw_ncon_all = np.zeros((horizon, nworld), dtype=np.int32)
    pw_ov_all = np.zeros((horizon, nworld), dtype=np.int32)
    sub_mj_ov_all = np.zeros((horizon, fskip), dtype=np.int32)
    sub_wp_err_all = np.zeros((horizon, fskip), dtype=np.int32)
    step_rewards = np.zeros((horizon, nworld), dtype=np.float32)
    step_active = np.zeros((horizon, nworld), dtype=np.bool_)
    step_term = np.zeros((horizon, nworld), dtype=np.bool_)
    step_ctrl = np.zeros((horizon, nworld, ppo_cfg.act_dim), dtype=np.float32)

    c_offsets: list[int] = [0]
    c_wids: list[NDArray[np.int32]] = []
    c_geoms: list[NDArray[np.int32]] = []

    mj_overflow_union = 0
    warp_error_union = 0
    all_finite = True

    def _build_trace_slice(steps_done: int) -> dict[str, NpzArray]:
        cw = np.concatenate(c_wids, axis=0) if c_wids else np.zeros((0,), dtype=np.int32)
        cg = np.concatenate(c_geoms, axis=0) if c_geoms else np.zeros((0, 2), dtype=np.int32)
        return {
            "qpos_pre": qpos_pre_all[:steps_done],
            "qvel_pre": qvel_pre_all[:steps_done],
            "qpos_next": qpos_next_all[:steps_done],
            "qvel_next": qvel_next_all[:steps_done],
            "qacc_next": qacc_next_all[:steps_done],
            "qpos_coll": qpos_coll_all[:steps_done],
            "terminal_or_final_qpos": term_or_final_qpos,
            "terminal_or_final_qvel": term_or_final_qvel,
            "nefc_next": nefc_all[:steps_done],
            "nacon_next": nacon_all[:steps_done],
            "per_world_ncon": pw_ncon_all[:steps_done],
            "contact_offsets": np.asarray(c_offsets, dtype=np.int32),
            "contact_worldid_flat": cw,
            "contact_geom_flat": cg,
            "per_world_mj_overflow": pw_ov_all[:steps_done],
            "substep_mj_overflow_or": sub_mj_ov_all[:steps_done],
            "substep_warp_error_or": sub_wp_err_all[:steps_done],
            "episode_returns_f64": ep_ret.astype(np.float64),
            "episode_lengths": ep_len.astype(np.int32),
            "terminated_mask": ever_terminated.astype(np.bool_),
            "step_rewards": step_rewards[:steps_done],
            "step_active": step_active[:steps_done],
            "step_terminated": step_term[:steps_done],
            "step_ctrl": step_ctrl[:steps_done],
        }

    def _persist_eval_prefix(steps_done: int, tag: str) -> str:
        p = prefix_dir / f"{tag}.npz"
        save_deterministic_npz(p, _build_trace_slice(steps_done))
        return p.relative_to(out_dir).as_posix()

    def _write_eval_abort_receipt(phase: str, reason: str, pref_rel: str, steps_done: int) -> None:
        rec = FailureReceipt(
            utc_iso=datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            segment="eval_loop",
            item_id=eval_id,
            failed_phase=phase,
            reason=reason,
            partial_prefix_rel=pref_rel,
            partial_updates_completed=0,
            partial_steps_completed=steps_done,
        )
        (eval_dir / "failure_receipt.json").write_text(
            rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    sigterm_flag = [False]
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum: int, _frame: types.FrameType | None) -> None:
        sigterm_flag[0] = True

    signal.signal(signal.SIGTERM, _on_sigterm)
    steps_completed = 0
    t0 = time.monotonic()
    try:
        for t in range(horizon):
            if sigterm_flag[0]:
                pref_rel = _persist_eval_prefix(steps_completed, f"eval_partial_sigterm_t{steps_completed:03d}")
                reason = f"eval_sigterm_received_before_t{t}"
                _write_eval_abort_receipt(f"eval_step_{t}", reason, pref_rel, steps_completed)
                raise HealthAbortError(reason, pref_rel, 0, steps_completed)

            qpos_pre_all[t] = qpos_cur
            qvel_pre_all[t] = qvel_cur
            with torch.no_grad():
                mean_t = model.actor_mean(torch.from_numpy(obs_cur))
                ctrl_raw = np.clip(mean_t.numpy(), np.float32(-1.0), np.float32(1.0)).astype(
                    np.float32
                )
            ctrl_np = np.ascontiguousarray(
                np.where(active[:, None], ctrl_raw, np.float32(0.0)), dtype=np.float32
            )
            step_ctrl[t] = ctrl_np
            step_active[t] = active

            sres = backend.step(ctrl_np, fskip)
            qpos_next_all[t] = sres.qpos
            qvel_next_all[t] = sres.qvel
            qacc_next_all[t] = sres.qacc
            qpos_coll_all[t] = sres.qpos_coll
            nefc_all[t] = sres.nefc
            nacon_all[t] = sres.nacon
            pw_ncon_all[t] = sres.per_world_ncon
            pw_ov_all[t] = sres.per_world_mj_overflow
            sub_mj_ov_all[t] = sres.substep_mj_overflow_or
            sub_wp_err_all[t] = sres.substep_warp_error_or
            c_offsets.append(c_offsets[-1] + sres.nacon)
            c_wids.append(sres.contact_worldid)
            c_geoms.append(sres.contact_geom)

            mj_overflow_union |= sres.mj_overflow_mask
            warp_error_union |= sres.warp_error_mask
            step_finite = (
                bool(np.all(np.isfinite(sres.qpos)))
                and bool(np.all(np.isfinite(sres.qvel)))
                and bool(np.all(np.isfinite(sres.qacc)))
            )
            if not step_finite:
                all_finite = False

            ep_len_probe = ep_len + active.astype(np.int32)
            rew_np, term_mask, _ = compute_humanoid_reward_and_done(
                qpos_next=sres.qpos, qvel_next=sres.qvel, ctrl=ctrl_np,
                ep_len_after_step=ep_len_probe, max_episode_steps=horizon, cfg=reward_cfg,
            )
            masked_rew = np.where(active, rew_np, np.float32(0.0)).astype(np.float32)
            newly_term = active & term_mask
            step_rewards[t] = masked_rew
            step_term[t] = newly_term
            ep_ret += masked_rew.astype(np.float64)
            ep_len = np.where(active, ep_len + 1, ep_len)
            term_or_final_qpos = np.where(active[:, None], sres.qpos, term_or_final_qpos).astype(np.float32)
            term_or_final_qvel = np.where(active[:, None], sres.qvel, term_or_final_qvel).astype(np.float32)

            ever_terminated |= newly_term
            active = active & (~term_mask)
            qpos_cur, qvel_cur = sres.qpos, sres.qvel
            obs_cur = extract_humanoid_obs(qpos_cur, qvel_cur)
            steps_completed = t + 1

            if fail_fast_on_health and (
                sres.mj_overflow_mask != 0 or sres.warp_error_mask != 0 or not step_finite
            ):
                pref_rel = _persist_eval_prefix(steps_completed, f"eval_partial_abort_t{t:03d}")
                reason = (
                    f"eval_health_abort_t{t}:mj_ov={sres.mj_overflow_mask},"
                    f"wp_err={sres.warp_error_mask},finite={step_finite}"
                )
                _write_eval_abort_receipt(f"eval_step_{t}", reason, pref_rel, steps_completed)
                raise HealthAbortError(reason, pref_rel, 0, steps_completed)

            if prefix_cadence_steps > 0 and steps_completed % prefix_cadence_steps == 0 and steps_completed < horizon:
                _persist_eval_prefix(steps_completed, f"eval_prefix_t{steps_completed:03d}")
    except HealthAbortError:
        raise
    except Exception as exc:
        pref_rel = _persist_eval_prefix(steps_completed, f"eval_partial_exc_t{steps_completed:03d}")
        _write_eval_abort_receipt(
            f"eval_exception_t{steps_completed}", f"{type(exc).__name__}:{exc}", pref_rel, steps_completed
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    eval_wall_s = time.monotonic() - t0
    trace_map = _build_trace_slice(horizon)
    trace_path = eval_dir / "eval_trace.npz"
    save_deterministic_npz(trace_path, trace_map)
    for pref in prefix_dir.glob("eval_prefix_*.npz"):
        pref.unlink()
    if prefix_dir.is_dir() and not any(prefix_dir.iterdir()):
        prefix_dir.rmdir()

    phys, mean_r, med_r, std_r, mean_l, term_f = verify_eval_trace_physical_witness(
        arrays=trace_map, env_cfg=env_cfg, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg,
        nworld=nworld, xml_path=resolved_xml,
        expected_init_qpos=init_qpos, expected_init_qvel=init_qvel,
    )
    return EvalExecutionResult(
        eval_trace_npz_rel=trace_path.relative_to(out_dir).as_posix(),
        eval_trace_npz_sha256=sha256_file(trace_path),
        mj_overflow_union=mj_overflow_union,
        warp_error_union=warp_error_union,
        all_finite=all_finite,
        physical_witness=phys,
        mean_return=mean_r,
        median_return=med_r,
        std_return=std_r,
        mean_episode_length=mean_l,
        terminated_fraction=term_f,
        eval_wall_s=eval_wall_s,
    )
