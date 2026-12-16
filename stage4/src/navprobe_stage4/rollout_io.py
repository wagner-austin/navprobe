"""Durable raw rollout, partial-prefix, t0_state, trace, and typed failure-receipt I/O for Stage 4."""

from __future__ import annotations

import datetime
import json
import pathlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

TPost = TypeVar("TPost")

from navprobe_stage4.compare import Float32Array, Int32Array
from navprobe_stage4.schema import (
    TRACKED_SEVEN_FIELDS,
    Stage4CellSpec,
    Stage4FailureReceipt,
)
from navprobe_stage4.witness import Float64Array, KinematicWitnessArrays


def save_t0_state_npz(
    t0_path: pathlib.Path,
    pre_state: Mapping[str, Float32Array],
    post_state: Mapping[str, Float32Array],
) -> None:
    """Durably write all 11 pre-capture and 11 post-restore continuation arrays."""
    t0_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(t0_path),
        pre_qpos=pre_state["qpos"], pre_qvel=pre_state["qvel"], pre_qacc=pre_state["qacc"],
        pre_qfrc_smooth=pre_state["qfrc_smooth"], pre_qfrc_constraint=pre_state["qfrc_constraint"],
        pre_qacc_warmstart=pre_state["qacc_warmstart"], pre_ctrl=pre_state["ctrl"],
        pre_time=pre_state["time"], pre_qfrc_applied=pre_state["qfrc_applied"],
        pre_xfrc_applied=pre_state["xfrc_applied"], pre_sensordata=pre_state["sensordata"],
        post_qpos=post_state["qpos"], post_qvel=post_state["qvel"], post_qacc=post_state["qacc"],
        post_qfrc_smooth=post_state["qfrc_smooth"], post_qfrc_constraint=post_state["qfrc_constraint"],
        post_qacc_warmstart=post_state["qacc_warmstart"], post_ctrl=post_state["ctrl"],
        post_time=post_state["time"], post_qfrc_applied=post_state["qfrc_applied"],
        post_xfrc_applied=post_state["xfrc_applied"], post_sensordata=post_state["sensordata"],
    )


@dataclass(frozen=True)
class RawRolloutBundle:
    """Completed or partial raw rollout arrays captured directly from simulation buffers."""

    trace_np: dict[str, Float32Array]
    logical_env_ids: Int32Array
    applied_ctrl_seq: Float32Array
    mj_overflow_per_step: Int32Array
    warp_error_per_step: Int32Array
    nefc_per_step: Int32Array
    nacon_per_step: Int32Array
    contact_offsets: Int32Array
    contact_worldid_flat: Int32Array
    contact_geom_flat: Int32Array


def save_raw_rollout_npz(out_path: pathlib.Path, bundle: RawRolloutBundle) -> None:
    """Durably persist raw rollout (or completed partial prefix) BEFORE any post-cell telemetry or witness work."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        qpos=bundle.trace_np["qpos"], qvel=bundle.trace_np["qvel"], qacc=bundle.trace_np["qacc"],
        qfrc_smooth=bundle.trace_np["qfrc_smooth"], qfrc_constraint=bundle.trace_np["qfrc_constraint"],
        qacc_warmstart=bundle.trace_np["qacc_warmstart"], sensordata=bundle.trace_np["sensordata"],
        logical_env_ids=bundle.logical_env_ids, applied_ctrl_seq=bundle.applied_ctrl_seq,
        mj_overflow_per_step=bundle.mj_overflow_per_step, warp_error_per_step=bundle.warp_error_per_step,
        nefc_per_step=bundle.nefc_per_step, nacon_per_step=bundle.nacon_per_step,
        contact_offsets=bundle.contact_offsets, contact_worldid_flat=bundle.contact_worldid_flat,
        contact_geom_flat=bundle.contact_geom_flat,
    )


def save_complete_trace_npz(
    trace_path: pathlib.Path,
    bundle: RawRolloutBundle,
    kin: KinematicWitnessArrays,
) -> None:
    """Write complete raw + CPU kinematic witness trace NPZ."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if kin.mug_bottom_z_kin is not None:
        np.savez(
            str(trace_path),
            qpos=bundle.trace_np["qpos"], qvel=bundle.trace_np["qvel"], qacc=bundle.trace_np["qacc"],
            qfrc_smooth=bundle.trace_np["qfrc_smooth"], qfrc_constraint=bundle.trace_np["qfrc_constraint"],
            qacc_warmstart=bundle.trace_np["qacc_warmstart"], sensordata=bundle.trace_np["sensordata"],
            logical_env_ids=bundle.logical_env_ids, applied_ctrl_seq=bundle.applied_ctrl_seq,
            mj_overflow_per_step=bundle.mj_overflow_per_step, warp_error_per_step=bundle.warp_error_per_step,
            nefc_per_step=bundle.nefc_per_step, nacon_per_step=bundle.nacon_per_step,
            contact_offsets=bundle.contact_offsets, contact_worldid_flat=bundle.contact_worldid_flat,
            contact_geom_flat=bundle.contact_geom_flat,
            body_com_z_kin=kin.body_com_z_kin, min_moving_coll_geom_z_tw=kin.min_moving_coll_geom_z_tw,
            mug_bottom_z_kin=kin.mug_bottom_z_kin,
        )
    else:
        np.savez(
            str(trace_path),
            qpos=bundle.trace_np["qpos"], qvel=bundle.trace_np["qvel"], qacc=bundle.trace_np["qacc"],
            qfrc_smooth=bundle.trace_np["qfrc_smooth"], qfrc_constraint=bundle.trace_np["qfrc_constraint"],
            qacc_warmstart=bundle.trace_np["qacc_warmstart"], sensordata=bundle.trace_np["sensordata"],
            logical_env_ids=bundle.logical_env_ids, applied_ctrl_seq=bundle.applied_ctrl_seq,
            mj_overflow_per_step=bundle.mj_overflow_per_step, warp_error_per_step=bundle.warp_error_per_step,
            nefc_per_step=bundle.nefc_per_step, nacon_per_step=bundle.nacon_per_step,
            contact_offsets=bundle.contact_offsets, contact_worldid_flat=bundle.contact_worldid_flat,
            contact_geom_flat=bundle.contact_geom_flat,
            body_com_z_kin=kin.body_com_z_kin, min_moving_coll_geom_z_tw=kin.min_moving_coll_geom_z_tw,
        )


def build_partial_bundle(
    *,
    completed_steps: int,
    trace_lists: Mapping[str, list[Float32Array]],
    applied_ctrls: list[Float32Array],
    mj_host: Int32Array,
    wp_host: Int32Array,
    nefc_per_step: Int32Array,
    nacon_per_step: Int32Array,
    contact_offsets: list[int],
    contact_wids: list[Int32Array],
    contact_geoms: list[Int32Array],
    lids_arr: Int32Array,
) -> RawRolloutBundle:
    """Slice completed rollout prefix [0..completed_steps] cleanly into a RawRolloutBundle."""
    n_f = completed_steps + 1
    w_slice = contact_wids[:completed_steps]
    g_slice = contact_geoms[:completed_steps]
    return RawRolloutBundle(
        trace_np={f: np.stack(trace_lists[f][:n_f], axis=0) for f in TRACKED_SEVEN_FIELDS},
        logical_env_ids=lids_arr,
        applied_ctrl_seq=np.stack(applied_ctrls[:completed_steps], axis=0),
        mj_overflow_per_step=mj_host[:completed_steps].copy(),
        warp_error_per_step=wp_host[:completed_steps].copy(),
        nefc_per_step=nefc_per_step[:completed_steps].copy(),
        nacon_per_step=nacon_per_step[:completed_steps].copy(),
        contact_offsets=np.asarray(contact_offsets[:n_f], dtype=np.dtype("<i4")),
        contact_worldid_flat=np.concatenate(w_slice, axis=0) if w_slice else np.zeros((0,), dtype=np.dtype("<i4")),
        contact_geom_flat=np.concatenate(g_slice, axis=0) if g_slice else np.zeros((0, 2), dtype=np.dtype("<i4")),
    )


def write_failure_receipt(
    *,
    out_dir: pathlib.Path,
    cell: Stage4CellSpec,
    failed_phase: str,
    completed_steps: int,
    raw_rollout_npz_rel: str | None,
    t0_state_npz_rel: str | None,
    exc: Exception,
) -> Stage4FailureReceipt:
    """Persist typed Stage4FailureReceipt pointing only to actually existing raw/t0 files."""
    valid_phases = ("preflight", "gpu_init", "capture_restore", "rollout", "post_telemetry", "cpu_witness", "save_record")
    f_phase = failed_phase if failed_phase in valid_phases else "preflight"
    raw_checked = raw_rollout_npz_rel if (raw_rollout_npz_rel and (out_dir / raw_rollout_npz_rel).is_file()) else None
    t0_checked = t0_state_npz_rel if (t0_state_npz_rel and (out_dir / t0_state_npz_rel).is_file()) else None
    rec = Stage4FailureReceipt.model_validate_json(json.dumps({
        "cell_id": cell.cell_id,
        "execution_order": cell.execution_order,
        "host": cell.host,
        "stack_id": cell.stack_id,
        "failed_phase": f_phase,
        "completed_steps": completed_steps,
        "raw_rollout_npz_rel": raw_checked,
        "t0_state_npz_rel": t0_checked,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "failed_utc_iso": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
    }))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{cell.cell_id}_failure_receipt.json").write_text(
        rec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return rec


def persist_and_finalize_rollout(
    *,
    cell: Stage4CellSpec,
    out_dir: pathlib.Path,
    t0_rel_saved: str | None,
    rollout_fn: Callable[[], tuple[RawRolloutBundle, int]],
    partial_builder_fn: Callable[[], tuple[RawRolloutBundle | None, int]],
    post_telemetry_fn: Callable[[], TPost],
    cpu_witness_fn: Callable[[RawRolloutBundle], KinematicWitnessArrays],
) -> tuple[RawRolloutBundle, TPost, KinematicWitnessArrays, pathlib.Path]:
    """Delivered-path preservation boundary: saves raw rollout BEFORE post-cell telemetry & CPU witness, or partial prefix on mid-rollout crash."""
    phase = "rollout"
    completed_steps = 0
    raw_rel: str | None = None
    try:
        bundle, completed_steps = rollout_fn()
        raw_path = out_dir / f"{cell.cell_id}_raw_rollout.npz"
        save_raw_rollout_npz(raw_path, bundle)
        raw_rel = raw_path.name

        phase = "post_telemetry"
        post_data = post_telemetry_fn()

        phase = "cpu_witness"
        kin = cpu_witness_fn(bundle)
        return bundle, post_data, kin, raw_path
    except Exception as exc:
        if raw_rel is None:
            p_bundle, p_steps = partial_builder_fn()
            completed_steps = p_steps
            if p_bundle is not None and p_steps > 0:
                p_path = out_dir / f"{cell.cell_id}_partial_rollout.npz"
                save_raw_rollout_npz(p_path, p_bundle)
                raw_rel = p_path.name
        write_failure_receipt(
            out_dir=out_dir, cell=cell, failed_phase=phase, completed_steps=completed_steps,
            raw_rollout_npz_rel=raw_rel, t0_state_npz_rel=t0_rel_saved, exc=exc,
        )
        raise


__all__ = [
    "Float64Array",
    "RawRolloutBundle",
    "build_partial_bundle",
    "persist_and_finalize_rollout",
    "save_complete_trace_npz",
    "save_raw_rollout_npz",
    "save_t0_state_npz",
    "write_failure_receipt",
]
