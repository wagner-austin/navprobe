"""Counterexample tests for narrow CPU-only ragged CSR comparator repair (NONE_W only, strict ALL unchanged)."""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest
from navprobe_stage5.compare import compare_array_sets, load_npz_arrays
from navprobe_stage5.schema import EvalRunRecord, TrainRunRecord
from navprobe_stage5.stats_summary import (
    _RAGGED_CSR_CONTACT_KEYS,
    compare_train_eval_pair,
)


def _make_pair(len_a: int, len_b: int, *, same_qpos: bool = True) -> tuple[
    dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
    dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]],
]:
    qpos_a: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = np.array([[1.0, 2.0]], dtype=np.float32)
    qpos_b: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = (
        qpos_a.copy() if same_qpos else np.array([[1.0, 2.5]], dtype=np.float32)
    )
    geom_a: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = np.zeros((len_a, 2), dtype=np.int32)
    geom_b: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = np.zeros((len_b, 2), dtype=np.int32)
    wid_a: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = np.zeros((len_a,), dtype=np.int32)
    wid_b: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = np.zeros((len_b,), dtype=np.int32)
    return (
        {"qpos": qpos_a, "contact_geom_flat": geom_a, "contact_worldid_flat": wid_a},
        {"qpos": qpos_b, "contact_geom_flat": geom_b, "contact_worldid_flat": wid_b},
    )


def test_strict_default_raises_on_ragged_csr_shape_mismatch() -> None:
    """Strict default (used by ALL_W, ALL_PR, cross-variant, and all checkpoints) MUST fail closed."""
    a, b = _make_pair(10, 12, same_qpos=True)
    with pytest.raises(ValueError, match="Shape mismatch for contact_geom_flat"):
        compare_array_sets(a, b)


def test_ragged_csr_only_still_forces_exact_match_false() -> None:
    """Even if fixed-shape arrays match bit-for-bit, ragged CSR mismatch MUST return exact_match=False."""
    a, b = _make_pair(10, 12, same_qpos=True)
    res = compare_array_sets(a, b, allow_ragged_axis0_keys=_RAGGED_CSR_CONTACT_KEYS)
    assert res.exact_match is False
    assert res.compared_arrays == 1
    assert res.unequal_words == 0
    assert res.ragged_shape_mismatches == {
        "contact_geom_flat": ((10, 2), (12, 2)),
        "contact_worldid_flat": ((10,), (12,)),
    }


def test_non_csr_key_or_trailing_dim_mismatch_still_raises() -> None:
    """Ragged allowance MUST NOT mask non-CSR key mismatches, trailing-dim mismatches, or dtype mismatches."""
    a, b = _make_pair(10, 12, same_qpos=False)
    b["qpos"] = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Shape mismatch for qpos"):
        compare_array_sets(a, b, allow_ragged_axis0_keys=_RAGGED_CSR_CONTACT_KEYS)

    a2, b2 = _make_pair(10, 12, same_qpos=True)
    b2["contact_geom_flat"] = np.zeros((12, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="Shape mismatch for contact_geom_flat"):
        compare_array_sets(a2, b2, allow_ragged_axis0_keys=_RAGGED_CSR_CONTACT_KEYS)

    a3, b3 = _make_pair(10, 12, same_qpos=True)
    b3["contact_worldid_flat"] = np.zeros((12,), dtype=np.int64)
    with pytest.raises(ValueError, match="Dtype mismatch for contact_worldid_flat"):
        compare_array_sets(a3, b3, allow_ragged_axis0_keys=_RAGGED_CSR_CONTACT_KEYS)


def test_real_archived_v6_pairs_counterexample() -> None:
    """Real archived v6 counterexamples: ragged NONE_W diverges cleanly while strict ALL_W/ALL_PR stays fail-closed."""
    archive_env = os.environ.get("STAGE5_V6_ARCHIVE_DIR")
    if not archive_env:
        pytest.skip("Set STAGE5_V6_ARCHIVE_DIR to run real archived-pair counterexamples")
        return
    root = pathlib.Path(archive_env)

    # 1. Real diverged NONE_W_s1001_r0 vs r1 rollouts: strict fails closed; NONE_W ragged records divergence.
    none_r0 = load_npz_arrays(str(root / "runs" / "NONE_W_s1001_r0" / "rollouts.npz"))
    none_r1 = load_npz_arrays(str(root / "runs" / "NONE_W_s1001_r1" / "rollouts.npz"))
    with pytest.raises(ValueError, match="Shape mismatch for contact_geom_flat"):
        compare_array_sets(none_r0, none_r1)
    none_cmp = compare_array_sets(none_r0, none_r1, allow_ragged_axis0_keys=_RAGGED_CSR_CONTACT_KEYS)
    assert none_cmp.exact_match is False
    assert set(none_cmp.ragged_shape_mismatches.keys()) == _RAGGED_CSR_CONTACT_KEYS
    assert none_cmp.unequal_words > 0
    assert none_cmp.first_divergence is not None

    # 2. Real exact ALL_W_s1001_r0 vs ALL_PR_s1001_r0 rollouts: strict passes bit-exact; 1-row tamper raises!
    allw_r0 = load_npz_arrays(str(root / "runs" / "ALL_W_s1001_r0" / "rollouts.npz"))
    allpr_r0 = load_npz_arrays(str(root / "runs" / "ALL_PR_s1001_r0" / "rollouts.npz"))
    exact_cmp = compare_array_sets(allw_r0, allpr_r0)
    assert exact_cmp.exact_match is True
    assert exact_cmp.unequal_words == 0
    assert exact_cmp.ragged_shape_mismatches == {}

    tampered = dict(allpr_r0)
    tampered["contact_geom_flat"] = allpr_r0["contact_geom_flat"][:-1].copy()
    with pytest.raises(ValueError, match="Shape mismatch for contact_geom_flat"):
        compare_array_sets(allw_r0, tampered)

    # 3. Real delivered-path compare_train_eval_pair on archived NONE_W_s1001_r0 vs r1 AND ALL_W vs ALL_PR!
    eval_records: dict[str, EvalRunRecord] = {}
    recomputed_means: dict[str, float] = {}
    for erp in sorted((root / "evals").glob("*/eval_record.json")):
        erec = EvalRunRecord.model_validate_json(erp.read_text(encoding="utf-8"))
        eval_records[erec.eval_id] = erec
        recomputed_means[erec.eval_id] = erec.mean_return

    rec_none_0 = TrainRunRecord.model_validate_json(
        (root / "runs" / "NONE_W_s1001_r0" / "run_record.json").read_text(encoding="utf-8")
    )
    rec_none_1 = TrainRunRecord.model_validate_json(
        (root / "runs" / "NONE_W_s1001_r1" / "run_record.json").read_text(encoding="utf-8")
    )
    none_pair = compare_train_eval_pair(
        comparison_id="NONE_W_s1001_r0_vs_r1",
        category="within_seed_repeat_NONE_W",
        rec_a=rec_none_0,
        rec_b=rec_none_1,
        eval_records=eval_records,
        recomputed_eval_means=recomputed_means,
        out_dir=root,
        checkpoint_updates=(0, 1, 16, 32),
        eval_updates=(0, 16, 32),
        final_upd=32,
        expect_exact=False,
    )
    assert none_pair.exact_end_to_end is False
    assert none_pair.passed is True
    assert set(none_pair.rollouts_cmp.ragged_shape_mismatches.keys()) == _RAGGED_CSR_CONTACT_KEYS
    assert none_pair.final_eval_abs_return_gap > 0.0

    # Strict category guard: passing the same diverged NONE_W records with expect_exact=True MUST raise!
    with pytest.raises(ValueError, match="Shape mismatch for contact_geom_flat"):
        compare_train_eval_pair(
            comparison_id="FORCED_STRICT_FAIL",
            category="within_seed_repeat_ALL_W",
            rec_a=rec_none_0,
            rec_b=rec_none_1,
            eval_records=eval_records,
            recomputed_eval_means=recomputed_means,
            out_dir=root,
            checkpoint_updates=(0, 1, 16, 32),
            eval_updates=(0, 16, 32),
            final_upd=32,
            expect_exact=True,
        )

    rec_w0 = TrainRunRecord.model_validate_json(
        (root / "runs" / "ALL_W_s1001_r0" / "run_record.json").read_text(encoding="utf-8")
    )
    rec_pr0 = TrainRunRecord.model_validate_json(
        (root / "runs" / "ALL_PR_s1001_r0" / "run_record.json").read_text(encoding="utf-8")
    )
    exact_pair = compare_train_eval_pair(
        comparison_id="ALL_W_vs_ALL_PR_s1001_r0",
        category="cross_variant_ALL_W_vs_ALL_PR",
        rec_a=rec_w0,
        rec_b=rec_pr0,
        eval_records=eval_records,
        recomputed_eval_means=recomputed_means,
        out_dir=root,
        checkpoint_updates=(0, 1, 16, 32),
        eval_updates=(0, 16, 32),
        final_upd=32,
        expect_exact=True,
    )
    assert exact_pair.exact_end_to_end is True
    assert exact_pair.passed is True
    assert exact_pair.rollouts_cmp.ragged_shape_mismatches == {}
    assert exact_pair.final_eval_abs_return_gap == 0.0
