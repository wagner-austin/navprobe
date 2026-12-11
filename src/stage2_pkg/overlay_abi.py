"""ABI v2 ctypes overlay wrapper, bucket ladder, observer summarizer, and retained-pointer inventory."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from stage2_pkg.protocols import NDArrayI32, NDArrayI64, WarpArrayProto
from stage2_pkg.schema import ObserveReport, ObserveSiteSummary, VariantId

DEFAULT_PREFIX_LADDER: tuple[int, ...] = (
    1024,
    4096,
    16384,
    65536,
    262144,
    524288,
    1048576,
    4194304,
    16777216,
)


def compute_bucket_ladder(capacity: int, variant: VariantId) -> list[int]:
    """Return strictly increasing bucket sizes ending at exact capacity C."""
    if capacity <= 0:
        raise ValueError(f"capacity must be > 0, got {capacity}")
    if variant == "E":
        return [capacity]
    if variant in ("P", "PR"):
        out = [b for b in DEFAULT_PREFIX_LADDER if b < capacity]
        out.append(capacity)
        return out
    raise ValueError(f"compute_bucket_ladder only applies to E/P/PR, got {variant}")


def round_workspace_slot_bytes(workspace_size: int) -> int:
    """Align an immutable workspace slot to 4 KiB pages (adds at most 4095 bytes per allocation)."""
    if workspace_size <= 0:
        return 0
    return ((workspace_size + 4095) // 4096) * 4096


class OverlayCDLL:
    """Strictly typed ctypes wrapper around ABI v2 libwarp_det_overlay.so."""

    def __init__(self, so_path: pathlib.Path) -> None:
        if not so_path.exists():
            raise FileNotFoundError(f"Overlay library missing: {so_path}")
        self.so_path = so_path
        self.so_sha256 = hashlib.sha256(so_path.read_bytes()).hexdigest()
        lib = ctypes.CDLL(str(so_path))
        self.lib = lib

        lib.wp_overlay_abi_version.argtypes = []
        lib.wp_overlay_abi_version.restype = ctypes.c_int

        abi = int(lib.wp_overlay_abi_version())
        if abi != 2:
            raise RuntimeError(f"Expected overlay ABI version 2, got {abi} from {so_path}")

        lib.wp_overlay_set_stream.argtypes = [ctypes.c_uint64]
        lib.wp_overlay_set_stream.restype = None

        lib.wp_overlay_get_last_error.argtypes = []
        lib.wp_overlay_get_last_error.restype = ctypes.c_int

        lib.wp_overlay_clear_last_error.argtypes = []
        lib.wp_overlay_clear_last_error.restype = None

        lib.wp_overlay_ensure_helper_stream.argtypes = []
        lib.wp_overlay_ensure_helper_stream.restype = ctypes.c_int

        lib.wp_overlay_reset_binding.argtypes = []
        lib.wp_overlay_reset_binding.restype = ctypes.c_int

        lib.wp_overlay_observe_record.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.wp_overlay_observe_record.restype = ctypes.c_int

        lib.wp_overlay_accumulate_error.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.wp_overlay_accumulate_error.restype = ctypes.c_int

        lib.wp_overlay_record_step_witness.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.wp_overlay_record_step_witness.restype = ctypes.c_int

        lib.wp_deterministic_sort_reduce_workspace_size.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.wp_deterministic_sort_reduce_workspace_size.restype = ctypes.c_size_t

        lib.wp_overlay_sort_reduce_device_checked.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_size_t,
        ]
        lib.wp_overlay_sort_reduce_device_checked.restype = ctypes.c_int

        lib.wp_deterministic_sort_reduce_captured_device.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.wp_deterministic_sort_reduce_captured_device.restype = ctypes.c_int

    def check_ok(self, label: str, rc: int = 0) -> None:
        err = int(self.lib.wp_overlay_get_last_error())
        if rc != 0 or err != 0:
            self.lib.wp_overlay_clear_last_error()
            raise RuntimeError(f"Overlay error during {label}: rc={rc} last_err={err}")


@dataclass(frozen=True)
class SiteMeta:
    site_id: int
    kernel_key: str
    target_label: str
    capacity: int
    dest_span: int
    buckets: tuple[int, ...]


@dataclass
class GraphObserverState:
    """Device buffers for per-step witness + explicit (site_id, step_id, E, C, ov, selected_B) history."""

    max_entries: int
    d_step_error: WarpArrayProto
    d_step_cursor: WarpArrayProto | None = None
    d_hist_site: WarpArrayProto | None = None
    d_hist_step: WarpArrayProto | None = None
    d_hist_e: WarpArrayProto | None = None
    d_hist_cap: WarpArrayProto | None = None
    d_hist_ov: WarpArrayProto | None = None
    d_hist_sel_b: WarpArrayProto | None = None
    d_cursor: WarpArrayProto | None = None
    d_selected_buckets: list[WarpArrayProto] = field(default_factory=list)
    sites_meta: list[SiteMeta] = field(default_factory=list)


@dataclass
class EagerCaptureRecord:
    step_idx: int
    invocation_idx: int
    kernel_key: str
    target_label: str
    capacity: int
    dest_span: int
    e_counter: int
    overflow_word: int
    components: int
    scalar_dtype: str
    keys_i64: NDArrayI64
    values_raw: np.ndarray[tuple[int, ...], np.dtype[np.generic]]


@dataclass(frozen=True)
class CaptureBranchStat:
    site_id: int
    kernel_key: str
    target_label: str
    capacity: int
    buckets: tuple[int, ...]
    num_branches: int
    workspace_size_bytes: int
    allocated_slot_bytes: int
    workspace_ptr: int
    stream_ptr: int
    reused_slot: bool


def summarize_observe_history(
    sites_meta: Sequence[SiteMeta],
    cursor_total: int,
    max_entries: int,
    hist_site: NDArrayI32,
    hist_step: NDArrayI32,
    hist_e: NDArrayI32,
    hist_cap: NDArrayI32,
    hist_ov: NDArrayI32,
    hist_sel_b: NDArrayI32,
    raw_npz_path: pathlib.Path,
) -> ObserveReport:
    """Fail-closed explicit-site observer summarizer (zero modulo inference; unit-testable without GPU)."""
    raw_npz_path.parent.mkdir(parents=True, exist_ok=True)
    truncated = cursor_total > max_entries
    valid_n = max(0, min(cursor_total, max_entries))
    s_arr = hist_site[:valid_n].astype(np.int32)
    st_arr = hist_step[:valid_n].astype(np.int32)
    e_arr = hist_e[:valid_n].astype(np.int32)
    c_arr = hist_cap[:valid_n].astype(np.int32)
    o_arr = hist_ov[:valid_n].astype(np.int32)
    b_arr = hist_sel_b[:valid_n].astype(np.int32)

    np.savez(
        str(raw_npz_path),
        cursor_total=np.array([cursor_total], dtype=np.int32),
        max_entries=np.array([max_entries], dtype=np.int32),
        site_id=s_arr,
        step_id=st_arr,
        e_counter=e_arr,
        capacity=c_arr,
        overflow=o_arr,
        selected_b=b_arr,
    )
    raw_sha = hashlib.sha256(raw_npz_path.read_bytes()).hexdigest()

    meta_by_id: dict[int, SiteMeta] = {m.site_id: m for m in sites_meta}
    missing_mapping = 0
    invalid_total = 0
    by_site: dict[int, list[tuple[int, int, int, int]]] = {m.site_id: [] for m in sites_meta}

    for i in range(valid_n):
        sid = int(s_arr[i])
        ev = int(e_arr[i])
        cv = int(c_arr[i])
        ov = int(o_arr[i])
        bv = int(b_arr[i])
        if sid not in meta_by_id:
            missing_mapping += 1
            continue
        by_site[sid].append((ev, cv, ov, bv))
        if ev < 0 or ev > cv or ov != 0 or cv != meta_by_id[sid].capacity:
            invalid_total += 1
        elif bv != -99:
            if ev == 0 and bv != 0:
                invalid_total += 1
            elif ev > 0 and (bv < ev or bv > cv):
                invalid_total += 1

    site_summaries: list[ObserveSiteSummary] = []
    tot_e = 0
    tot_b = 0
    tot_c = 0
    for m in sites_meta:
        entries = by_site[m.site_id]
        es = [x[0] for x in entries]
        bs = [x[3] if x[3] >= 0 else (0 if x[0] <= 0 else m.capacity) for x in entries]
        inv_s = sum(1 for ev, cv, ov, bv in entries if ev < 0 or ev > cv or ov != 0 or (bv != -99 and ev > 0 and bv < ev))
        sum_e = sum(max(0, ev) for ev in es)
        sum_b = sum(max(0, bv) for bv in bs)
        tot_e += sum_e
        tot_b += sum_b
        tot_c += m.capacity * len(entries)
        site_summaries.append(
            ObserveSiteSummary(
                site_id=m.site_id,
                kernel_key=m.kernel_key,
                target_label=m.target_label,
                capacity=m.capacity,
                buckets=list(m.buckets),
                observed_count=len(entries),
                e_min=min(es) if es else 0,
                e_max=max(es) if es else 0,
                sum_e=sum_e,
                sum_b=sum_b,
                padding_b_minus_e=sum_b - sum_e,
                padding_pct_of_e=round(100.0 * (sum_b - sum_e) / sum_e, 3) if sum_e > 0 else 0.0,
                invalid_entry_count=inv_s,
            )
        )

    health_errors: list[str] = []
    if truncated:
        health_errors.append(f"observer_truncated:cursor={cursor_total}>max={max_entries}")
    if missing_mapping > 0:
        health_errors.append(f"missing_site_mapping={missing_mapping}")
    if invalid_total > 0:
        health_errors.append(f"invalid_observer_entries={invalid_total}")
    if cursor_total <= 0:
        health_errors.append("zero_observed_records")

    return ObserveReport(
        raw_history_npz=str(raw_npz_path),
        raw_history_sha256=raw_sha,
        cursor_total=cursor_total,
        max_entries=max_entries,
        truncated=truncated,
        invalid_entry_total=invalid_total,
        missing_site_mapping_total=missing_mapping,
        total_sum_e=tot_e,
        total_sum_b=tot_b,
        total_sum_c=tot_c,
        total_padding_b_minus_e=tot_b - tot_e,
        total_padding_pct_of_e=round(100.0 * (tot_b - tot_e) / tot_e, 3) if tot_e > 0 else 0.0,
        health_ok=len(health_errors) == 0,
        health_errors=health_errors,
        sites=site_summaries,
    )


def inspect_retained_graph_buffers(graph: object) -> tuple[int, int, dict[int, int]]:
    """Return (unique_buffer_count, total_dedup_bytes, ptr_to_bytes) for graph._deterministic_buffer_refs."""
    refs: object = getattr(graph, "_deterministic_buffer_refs", [])
    seen_ptrs: dict[int, int] = {}

    def _walk(obj: object, vis: set[int]) -> None:
        oid = id(obj)
        if oid in vis or obj is None:
            return
        vis.add(oid)
        inner = getattr(obj, "_inner", None)
        if inner is not None:
            _walk(inner, vis)
            return
        ptr = getattr(obj, "ptr", None)
        cap = getattr(obj, "capacity", None)
        if isinstance(ptr, int) and isinstance(cap, int) and ptr != 0 and cap > 0:
            seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), cap)
            return
        if isinstance(obj, (list, tuple)):
            for it in obj:
                _walk(it, vis)

    _walk(refs, set())
    return len(seen_ptrs), sum(seen_ptrs.values()), seen_ptrs
