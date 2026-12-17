"""Bind a Track 3B-2 trial's 11-field t0 state to its certified anchor or NONE checkpoint (V7-3)."""

from __future__ import annotations

import pathlib

import numpy as np

from navprobe_stage3b.phase0_constants import is_hex64
from navprobe_stage3b.phase1_audit import resolve_contained_path
from navprobe_stage3b.phase1_inputs import (
    StateArrayView,
    compute_eleven_field_state_sha256,
    verify_checkpoint_matches_t0_state,
)
from navprobe_stage3b.phase1_runner import verify_frozen_input_bundle
from navprobe_stage3b.phase1_schema import Phase1Track3b2TrialSpec
from navprobe_stage3b.phase1_timing_stats import ApprovedCellTimingPins
from navprobe_stage3b.phase1_types import STAGE3A_T350_CKPT_SHA256, TimingVariantId


def verify_trial_initial_t0_binding(
    *,
    spec: Phase1Track3b2TrialSpec,
    timing_variant: TimingVariantId,
    approved_pins: ApprovedCellTimingPins,
    artifacts_root: pathlib.Path,
    t0_pre: StateArrayView,
    t0_post: StateArrayView,
) -> tuple[bool, list[str]]:
    """Bind trial 11-field t0 state to certified deterministic anchor OR NONE input/checkpoint semantics (V7-3)."""
    errs: list[str] = []
    if not t0_pre or not t0_post:
        return False, ["missing_t0_state_arrays_for_initial_binding"]
    re_pre_sha = compute_eleven_field_state_sha256(t0_pre)
    re_post_sha = compute_eleven_field_state_sha256(t0_post)
    if re_pre_sha != re_post_sha:
        errs.append("t0_pre_vs_post_hash_mismatch")

    if timing_variant != "NONE_W":
        exp_t0_sha = approved_pins.approved_preflight_t0_eleven_field_sha_by_variant.get(timing_variant)
        if exp_t0_sha is None or not is_hex64(exp_t0_sha):
            errs.append(f"missing_approved_anchor_t0_sha:{timing_variant}")
        elif re_post_sha != exp_t0_sha:
            errs.append(f"trial_t0_vs_certified_anchor_t0_mismatch:{re_post_sha}!={exp_t0_sha}")
        return len(errs) == 0, errs

    # NONE_W semantics: do NOT require nondeterministic auxiliary fields to match ALL; bind qpos/qvel/ctrl or shared ckpt!
    if spec.window == "t350_400_shared":
        ckpt_sha = approved_pins.approved_checkpoint_sha256 or STAGE3A_T350_CKPT_SHA256
        ckpt_p = resolve_contained_path(artifacts_root, approved_pins.approved_checkpoint_rel)
        if ckpt_p is None:
            errs.append(f"none_w_missing_approved_checkpoint_rel:{approved_pins.approved_checkpoint_rel!r}")
        else:
            ck_ok, ck_errs = verify_checkpoint_matches_t0_state(
                ckpt_path=ckpt_p, expected_ckpt_sha256=ckpt_sha, scene=spec.scene,
                nworld=spec.nworld, allow_env0_broadcast=True, t0_pre_state=t0_pre,
            )
            if not ck_ok:
                errs.extend(ck_errs)
    else:
        in_p = resolve_contained_path(artifacts_root, approved_pins.approved_input_bundle_rel)
        if in_p is None:
            errs.append(f"none_w_invalid_approved_input_bundle_rel:{approved_pins.approved_input_bundle_rel!r}")
        else:
            try:
                verify_frozen_input_bundle(
                    in_p, approved_pins.approved_input_bundle_sha256, scene=spec.scene,
                    nworld=spec.nworld, steps=spec.steps, expected_logical_env_ids=tuple(range(spec.nworld)),
                )
                with np.load(str(in_p), allow_pickle=False) as iz:
                    qpos0 = np.ascontiguousarray(iz["qpos0"], dtype=np.dtype("<f4"))
                    qvel0 = np.ascontiguousarray(iz["qvel0"], dtype=np.dtype("<f4"))
                    ctrl0 = np.ascontiguousarray(iz["ctrl_seq"][0], dtype=np.dtype("<f4"))
                for name, t0_a, in_a in (("qpos", t0_post["qpos"], qpos0), ("qvel", t0_post["qvel"], qvel0), ("ctrl", t0_post["ctrl"], ctrl0)):
                    ta = np.ascontiguousarray(t0_a, dtype=np.dtype("<f4"))
                    if ta.shape != in_a.shape or int(np.count_nonzero(ta.view(np.uint32) != in_a.view(np.uint32))) != 0:
                        errs.append(f"none_w_t0_{name}_vs_input_bundle_mismatch")
            except (OSError, ValueError) as exc:
                errs.append(f"none_w_input_bundle_check_failed:{exc}")
    return len(errs) == 0, errs
