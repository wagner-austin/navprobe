"""Strict R5 ring validation helper (checks exact shape==(obs_count,) and int32 dtype BEFORE any value predicate)."""

from __future__ import annotations

import numpy as np


def validate_ring_records(
    obs_count: int,
    max_entries: int,
    obs_step_cursor: int,
    steps: int,
    sites_capacities: list[int],
    h_site: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    h_step: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    h_e: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    h_cap: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    h_ov: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    h_sel_b: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    expect_unbucketed_u: bool = True,
) -> tuple[bool, list[str]]:
    """Strict R5/V4-4 validation: exact 1D int32 shape==(obs_count,) verified BEFORE any value checks."""
    errs: list[str] = []
    n_sites = len(sites_capacities)
    if obs_count <= 0 or obs_count > max_entries:
        errs.append(f"invalid_obs_count:{obs_count}/{max_entries}")
    if obs_step_cursor != steps or steps <= 0:
        errs.append(f"cursor_mismatch:{obs_step_cursor}!={steps}")
    if n_sites <= 0:
        errs.append("empty_sites_meta")

    expected_shape = (obs_count,)
    for name, arr in (
        ("site_id", h_site),
        ("step_idx", h_step),
        ("e_counter", h_e),
        ("capacity", h_cap),
        ("overflow", h_ov),
        ("selected_b", h_sel_b),
    ):
        if arr.dtype != np.int32:
            errs.append(f"ring_dtype_mismatch:{name}:{arr.dtype}")
        if arr.ndim != 1 or arr.shape != expected_shape:
            errs.append(f"ring_shape_mismatch:{name}:{arr.shape}!={expected_shape}")
    if errs:
        return False, errs

    if not bool(np.all((h_site >= 0) & (h_site < n_sites))):
        errs.append("invalid_site_id")
    if not bool(np.all((h_step >= 0) & (h_step < steps))):
        errs.append("invalid_step_idx")
    if not bool(np.all((h_e >= 0) & (h_e <= h_cap))):
        errs.append("invalid_e_bounds")
    if not bool(np.all(h_ov == 0)):
        errs.append("nonzero_ring_overflow")
    if not errs:
        cap_lut = np.asarray(sites_capacities, dtype=np.int32)
        if not bool(np.all(h_cap == cap_lut[h_site])):
            errs.append("site_capacity_mismatch")
        if expect_unbucketed_u:
            if not bool(np.all(h_sel_b == -99)):
                errs.append("unexpected_selected_b_for_unbucketed_U")
        else:
            ok_b = ((h_e == 0) & (h_sel_b == 0)) | ((h_e > 0) & (h_sel_b >= h_e) & (h_sel_b <= h_cap))
            if not bool(np.all(ok_b)):
                errs.append("invalid_selected_b_for_bucketed_variant")
    return len(errs) == 0, errs
