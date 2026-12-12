"""Pure-NumPy canonical channel-major tactile witness evaluator shared by Stage 3A and Stage 3B."""

from __future__ import annotations

import numpy as np

from stage2_pkg.protocols import NDArrayF32, NDArrayF64, NDArrayI32
from stage3_pkg.schema import TactileWitness


def evaluate_tactile_witness(
    sensor_adr: NDArrayI32,
    sensor_dim: NDArrayI32,
    sensor_cutoff: NDArrayF64,
    sensordata: NDArrayF32,
) -> TactileWitness:
    """Validate channel-major tactile sensordata (T, W, D): finite, >=0, <=cutoff, ch0 & any-channel distinct taxels."""
    sd = np.asarray(sensordata, dtype=np.float32)
    t_len, nworld, _ = sd.shape
    all_fin = bool(np.all(np.isfinite(sd)))
    if not all_fin:
        return TactileWitness(
            all_finite=False,
            all_nonnegative=False,
            within_cutoff=False,
            min_val=-999999.0,
            max_val=999999.0,
            max_distinct_active_taxels_by_env=tuple(0 for _ in range(nworld)),
            max_active_taxels_ch0_by_env=tuple(0 for _ in range(nworld)),
            max_nonzero_entries_by_env=tuple(0 for _ in range(nworld)),
            passed=False,
        )
    min_v = float(np.min(sd))
    max_v = float(np.max(sd))
    all_nonneg = min_v >= 0.0
    within_cut = True
    distinct_active_per_step = np.zeros((t_len, nworld), dtype=np.int64)
    ch0_active_per_step = np.zeros((t_len, nworld), dtype=np.int64)
    for sid in range(int(sensor_adr.shape[0])):
        adr = int(sensor_adr[sid])
        dim = int(sensor_dim[sid])
        cut = float(sensor_cutoff[sid])
        seg = sd[:, :, adr : adr + dim]
        if cut > 0.0 and float(np.max(seg)) > cut + 1e-6:
            within_cut = False
        ncon = dim // 3
        if ncon > 0 and dim == 3 * ncon:
            # Installed mujoco_warp._src.sensor._sensor_tactile (lines 2315-2321): adr + c * ncon + vertid
            seg_ch = seg.reshape(t_len, nworld, 3, ncon)
            ch0_active_per_step += np.sum(seg_ch[:, :, 0, :] > 0.0, axis=-1)
            distinct_active_per_step += np.sum(np.any(seg_ch > 0.0, axis=2), axis=-1)
        elif dim > 0:
            ch0_active_per_step += np.sum(seg > 0.0, axis=-1)
            distinct_active_per_step += np.sum(seg > 0.0, axis=-1)
    nz_per_step = np.sum(sd > 0.0, axis=-1)
    max_distinct = tuple(int(np.max(distinct_active_per_step[:, w])) for w in range(nworld))
    max_ch0 = tuple(int(np.max(ch0_active_per_step[:, w])) for w in range(nworld))
    max_nz = tuple(int(np.max(nz_per_step[:, w])) for w in range(nworld))
    passed = all_fin and all_nonneg and within_cut
    return TactileWitness(
        all_finite=all_fin,
        all_nonnegative=all_nonneg,
        within_cutoff=within_cut,
        min_val=min_v,
        max_val=max_v,
        max_distinct_active_taxels_by_env=max_distinct,
        max_active_taxels_ch0_by_env=max_ch0,
        max_nonzero_entries_by_env=max_nz,
        passed=passed,
    )
