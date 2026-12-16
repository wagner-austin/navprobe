"""Raw witness NPZ check shared by the Track 3B-2 timing and CUPTI trial auditors."""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np

from navprobe_stage3b.phase1_audit_csr import compute_final_seven_field_sha256
from navprobe_stage3b.phase1_schema import (
    SCENE_FIELD_DIMS,
    TRACKED_SEVEN_FIELDS,
    SceneId,
)
from navprobe_stage3b.phase1_stats import Float32Array, Int32Array


def verify_witness_npz_raw(
    *,
    witness_path: pathlib.Path,
    expected_sha256: str,
    scene: SceneId,
    nworld: int,
    steps: int,
) -> tuple[bool, int, int, bool, str, list[str]]:
    """Open raw timing/CUPTI witness NPZ, check native dtypes BEFORE conversion, masks==0, finiteness & final SHA."""
    errs: list[str] = []
    if not witness_path.is_file():
        return False, -1, -1, False, "", [f"witness_npz_missing:{witness_path}"]
    actual_sha = hashlib.sha256(witness_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        errs.append(f"witness_npz_sha256_mismatch:{actual_sha}!={expected_sha256}")

    dims = SCENE_FIELD_DIMS[scene]
    mj_or = -1
    wp_or = -1
    all_fin = False
    final_sha = ""
    try:
        with np.load(str(witness_path), allow_pickle=False) as z:
            req = {"mj_overflow_per_step", "warp_error_per_step"} | {f"final_{f}" for f in TRACKED_SEVEN_FIELDS}
            missing = sorted(req - set(z.files))
            if missing:
                return False, -1, -1, False, "", [*errs, f"witness_missing_arrays:{missing}"]
            mj_raw = z["mj_overflow_per_step"]
            wp_raw = z["warp_error_per_step"]
            if mj_raw.dtype != np.dtype("<i4") or mj_raw.shape != (steps,):
                errs.append(f"witness_bad_mj_mask:{mj_raw.shape}/{mj_raw.dtype}")
            if wp_raw.dtype != np.dtype("<i4") or wp_raw.shape != (steps,):
                errs.append(f"witness_bad_wp_mask:{wp_raw.shape}/{wp_raw.dtype}")
            if mj_raw.dtype == np.dtype("<i4") and wp_raw.dtype == np.dtype("<i4"):
                mj: Int32Array = np.ascontiguousarray(mj_raw)
                wp: Int32Array = np.ascontiguousarray(wp_raw)
                mj_or = int(np.bitwise_or.reduce(mj)) if mj.size > 0 else 0
                wp_or = int(np.bitwise_or.reduce(wp)) if wp.size > 0 else 0
                if mj_or != 0 or wp_or != 0:
                    errs.append(f"witness_nonzero_raw_masks:mj={mj_or},wp={wp_or}")

            fin_fields: dict[str, Float32Array] = {}
            all_fin = True
            for fld in TRACKED_SEVEN_FIELDS:
                raw_a = z[f"final_{fld}"]
                if raw_a.dtype != np.dtype("<f4") or raw_a.shape != (nworld, dims[fld]):
                    errs.append(f"witness_bad_final_{fld}:{raw_a.shape}/{raw_a.dtype}")
                    all_fin = False
                    continue
                if not bool(np.all(np.isfinite(raw_a))):
                    errs.append(f"witness_nonfinite_final_{fld}")
                    all_fin = False
                fin_fields[fld] = np.ascontiguousarray(raw_a)[np.newaxis, :, :]
            if len(fin_fields) == len(TRACKED_SEVEN_FIELDS):
                final_sha = compute_final_seven_field_sha256(fin_fields)
    except (OSError, ValueError) as exc:
        errs.append(f"witness_load_error:{exc}")
    return len(errs) == 0, mj_or, wp_or, all_fin, final_sha, errs
