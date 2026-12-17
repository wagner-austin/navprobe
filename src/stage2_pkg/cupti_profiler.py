"""Fail-closed CUPTI activity profiler with raw event archiving and strict warmup/measured drop health."""

from __future__ import annotations

import ctypes
import gzip
import hashlib
import json
import logging
import pathlib
from collections.abc import Callable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Protocol, Self, SupportsInt

from stage2_pkg.schema import CuptiDropQueryResult, CuptiProfileReport, CuptiTopKernel

logger = logging.getLogger(__name__)


def classify_cupti_event(name: str) -> str:
    if "DeviceReduceByKeyKernel" in name or "DeviceCompactInitKernel" in name or "reduce_by_key" in name:
        return "cub_reduce_by_key"
    if "DeviceRadixSort" in name or "radix_sort" in name:
        return "cub_radix_sort"
    if "fill_tail_sentinels_kernel" in name:
        return "stage2a_fill_tail"
    if "select_bucket_handles_kernel" in name:
        return "stage2a_bucket_select"
    if "record_step_witness_kernel" in name or "accumulate_error_word_kernel" in name or "observe_record_kernel" in name:
        return "stage2a_witness_overhead"
    if "apply_binned_float" in name or "apply_reduced_runs" in name:
        return "warp_det_writeback"
    if "memtile_value_kernel" in name or name.startswith("2|"):
        return "ambiguous_memset_and_memtile"
    if name.startswith("1|"):
        return "memcpy"
    if "_rank_" in name or "_merge_" in name or "_sparse_move" in name:
        return "mjwarp_sort"
    if any(
        tok in name
        for tok in (
            "_JTDACJ_",
            "_update_gradient_",
            "_update_constraint_",
            "_efc_",
            "_kinematics_",
            "_crb_",
            "_mul_jac_",
            "_linesearch_",
            "_qfrc_",
            "_next_velocity",
            "_next_position",
            "_primitive_narrowphase",
            "_nxn_broadphase",
            "_solve_",
            "_tile_cholesky",
            "_transmission",
            "_comvel_",
            "_M_",
        )
    ):
        return "mjwarp_physics"
    return "unclassified"


def merge_intervals_ms(intervals_ns: list[tuple[int, int]]) -> float:
    if not intervals_ns:
        return 0.0
    ivs = sorted(intervals_ns)
    cur_s, cur_e = ivs[0]
    total_ns = 0
    for s, e in ivs[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total_ns += cur_e - cur_s
            cur_s, cur_e = s, e
    total_ns += cur_e - cur_s
    return total_ns / 1e6


@dataclass(frozen=True)
class RawCuptiRecord:
    kind: int
    event: str
    start_ns: int
    end_ns: int
    context_id: int
    stream_id: int


def build_cupti_report_from_records(
    records: list[RawCuptiRecord],
    invalid_timestamp_count: int,
    warmup_drop_queries: list[CuptiDropQueryResult],
    measured_drop_queries: list[CuptiDropQueryResult],
    wall_ms: float,
    steps: int,
    raw_out_path: pathlib.Path,
    warmup_invalid_timestamp_count: int = 0,
    mapped_context_handles: dict[str, str] | None = None,
) -> CuptiProfileReport:
    """Pure fail-closed summarizer & raw serializer (directly unit-testable without a GPU)."""
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_out_path, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(
                json.dumps(
                    {
                        "kind": r.kind,
                        "event": r.event,
                        "start_ns": r.start_ns,
                        "end_ns": r.end_ns,
                        "context_id": r.context_id,
                        "stream_id": r.stream_id,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    raw_sha = hashlib.sha256(raw_out_path.read_bytes()).hexdigest()

    kernel_count = sum(1 for r in records if r.event.startswith("10|"))
    memset_count = sum(1 for r in records if r.event.startswith("2|"))
    memcpy_count = sum(1 for r in records if r.event.startswith("1|"))

    all_queries = [*warmup_drop_queries, *measured_drop_queries]
    all_drop_ok = bool(warmup_drop_queries) and bool(measured_drop_queries) and all(q.ok for q in all_queries)
    warmup_dropped = sum(q.dropped for q in warmup_drop_queries if q.ok)
    measured_dropped = sum(q.dropped for q in measured_drop_queries if q.ok)

    health_errors: list[str] = []
    if warmup_invalid_timestamp_count > 0:
        health_errors.append(f"warmup_invalid_timestamp_count={warmup_invalid_timestamp_count}")
    if invalid_timestamp_count > 0:
        health_errors.append(f"invalid_timestamp_count={invalid_timestamp_count}")
    if len(records) == 0:
        health_errors.append("zero_cupti_records")
    if kernel_count == 0:
        health_errors.append("zero_kernel_records_memcpy_or_memset_only")
    if not all_drop_ok:
        failed_q = [f"{q.phase}({q.context_id},{q.stream_id}):{q.error}" for q in all_queries if not q.ok]
        health_errors.append(f"drop_query_failed={failed_q or ['missing_queries']}")
    if warmup_dropped > 0:
        health_errors.append(f"warmup_dropped_total={warmup_dropped}")
    if measured_dropped > 0:
        health_errors.append(f"measured_dropped_total={measured_dropped}")

    union_ms = merge_intervals_ms([(r.start_ns, r.end_ns) for r in records])
    sum_ms = sum(r.end_ns - r.start_ns for r in records) / 1e6
    buckets_ms: dict[str, float] = {}
    by_evt: dict[str, list[float]] = {}
    for r in records:
        dt_ms = (r.end_ns - r.start_ns) / 1e6
        bk = classify_cupti_event(r.event)
        buckets_ms[bk] = buckets_ms.get(bk, 0.0) + dt_ms
        by_evt.setdefault(r.event, []).append(dt_ms)

    top_pairs: list[tuple[float, CuptiTopKernel]] = []
    for nm, vals in by_evt.items():
        tot_v = float(sum(vals))
        top_pairs.append(
            (
                tot_v,
                CuptiTopKernel(
                    event=nm,
                    bucket=classify_cupti_event(nm),
                    count=len(vals),
                    total_ms=round(tot_v, 5),
                    ms_per_step=round(tot_v / steps, 5),
                ),
            )
        )
    top_pairs.sort(key=lambda item: item[0], reverse=True)
    top_k = [item[1] for item in top_pairs[:20]]

    return CuptiProfileReport(
        raw_events_jsonl_gz=str(raw_out_path),
        raw_events_sha256=raw_sha,
        record_count=len(records),
        kernel_record_count=kernel_count,
        memset_record_count=memset_count,
        memcpy_record_count=memcpy_count,
        warmup_invalid_timestamp_count=warmup_invalid_timestamp_count,
        invalid_timestamp_count=invalid_timestamp_count,
        mapped_context_handles=dict(mapped_context_handles) if mapped_context_handles is not None else {},
        warmup_drop_queries=warmup_drop_queries,
        measured_drop_queries=measured_drop_queries,
        all_drop_queries_ok=all_drop_ok,
        warmup_dropped_total=warmup_dropped,
        measured_dropped_total=measured_dropped,
        health_ok=len(health_errors) == 0,
        health_errors=health_errors,
        gpu_union_ms_per_step=round(union_ms / steps, 6),
        gpu_sum_ms_per_step=round(sum_ms / steps, 6),
        gpu_overlap_ms_per_step=round((sum_ms - union_ms) / steps, 6),
        unattributed_wall_gap_ms_per_step=round((wall_ms - union_ms) / steps, 6),
        buckets_ms_per_step={k: round(v / steps, 6) for k, v in sorted(buckets_ms.items())},
        buckets_pct_of_gpu_union={k: round(100.0 * v / union_ms, 3) for k, v in sorted(buckets_ms.items())}
        if union_ms > 0.0
        else {},
        buckets_pct_of_gpu_sum={k: round(100.0 * v / sum_ms, 3) for k, v in sorted(buckets_ms.items())}
        if sum_ms > 0.0
        else {},
        top_kernels=top_k,
    )


class CuptiActivityKinds(Protocol):
    """The activity kinds a live session enables and classifies, as cupti.ActivityKind spells them."""

    @property
    def CONCURRENT_KERNEL(self) -> SupportsInt: ...

    @property
    def KERNEL(self) -> SupportsInt: ...

    @property
    def MEMSET(self) -> SupportsInt: ...

    @property
    def MEMCPY(self) -> SupportsInt: ...


class CuptiActivityRecord(Protocol):
    """A cupti-python activity record, by the fields the buffer callback reads.

    Every record has kind, start and end. name is read only from kernel records, value only from
    memset records and copy_kind only from memcpy records, the kinds that carry each.
    """

    @property
    def kind(self) -> SupportsInt: ...

    @property
    def start(self) -> SupportsInt: ...

    @property
    def end(self) -> SupportsInt: ...

    @property
    def name(self) -> str: ...

    @property
    def value(self) -> SupportsInt: ...

    @property
    def copy_kind(self) -> SupportsInt: ...


class CuptiActivityApi(Protocol):
    """The cupti-python calls a live session makes: the real cupti.cupti module, or a test's recording stand-in."""

    @property
    def ActivityKind(self) -> CuptiActivityKinds: ...

    def activity_register_callbacks(
        self, request: Callable[[], tuple[int, int]], complete: Callable[[list[CuptiActivityRecord]], None]
    ) -> None: ...

    def activity_enable(self, kind: SupportsInt) -> None: ...

    def activity_disable(self, kind: SupportsInt) -> None: ...

    def activity_flush_all(self, flag: int) -> None: ...

    def activity_get_num_dropped_records(self, context: int, stream_id: int, out_address: int) -> None: ...

    def get_context_id(self, context: int) -> int: ...


class CuptiDisableError(RuntimeError):
    """One or more CUPTI activity kinds could not be disabled, so collection is still running."""


def load_cupti_api() -> CuptiActivityApi:
    """The installed cupti-python module, imported only when a live session is made."""
    from cupti import cupti

    api: CuptiActivityApi = cupti
    return api


def warp_context_handles() -> list[int]:
    """The CUcontext handle of every CUDA device Warp has initialized."""
    import warp as wp

    handles: list[int] = []
    for dev in wp.get_cuda_devices():
        raw_ctx: object = getattr(dev, "context", 0)
        ctx_ptr = int(raw_ctx) if isinstance(raw_ctx, int) else 0
        if ctx_ptr > 0:
            handles.append(ctx_ptr)
    return handles


@dataclass
class LiveCuptiSession:
    """Live cupti-python activity collection, enabled before CUDA Graph capture.

    Use it as a context manager: entering starts collection, and leaving disables every kind that
    was enabled, on success, on a failure in the block and on a partial start alike.
    """

    api: CuptiActivityApi = field(default_factory=load_cupti_api)
    context_handles: Callable[[], list[int]] = warp_context_handles
    # Activity kinds enabled so far, in order; stop() disables exactly these.
    _enabled_kinds: list[SupportsInt] = field(default_factory=list)
    records: list[RawCuptiRecord] = field(default_factory=list)
    warmup_invalid_timestamp_count: int = 0
    invalid_timestamp_count: int = 0
    observed_ctx_streams: set[tuple[int, int]] = field(default_factory=set)
    context_id_to_handle: dict[int, int] = field(default_factory=dict)
    warmup_drop_queries: list[CuptiDropQueryResult] = field(default_factory=list)
    measured_drop_queries: list[CuptiDropQueryResult] = field(default_factory=list)

    def __enter__(self) -> Self:
        try:
            self.start()
        except BaseException as exc:
            self._stop_beneath(exc)
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc is None:
            self.stop()
        else:
            self._stop_beneath(exc)

    def _stop_beneath(self, primary: BaseException) -> None:
        """Stop after `primary` failed: a stop failure is attached to it as a note rather than replacing it."""
        try:
            self.stop()
        except CuptiDisableError as stop_exc:
            primary.add_note(f"then disabling CUPTI failed too: {stop_exc}")

    def register_context_handle(self, ctx_handle: int) -> int:
        if ctx_handle == 0:
            raise RuntimeError("Cannot register null CUcontext handle for CUPTI drop mapping")
        cid = int(self.api.get_context_id(ctx_handle))
        if cid <= 0:
            raise RuntimeError(f"cupti.get_context_id({hex(ctx_handle)}) returned non-positive id={cid}")
        self.context_id_to_handle[cid] = ctx_handle
        return cid

    def _register_known_warp_contexts(self) -> None:
        for ctx_ptr in self.context_handles():
            self.register_context_handle(ctx_ptr)

    def start(self) -> None:
        cupti = self.api

        def _buf_req() -> tuple[int, int]:
            return 8 * 1024 * 1024, 0

        def _buf_comp(acts: list[CuptiActivityRecord]) -> None:
            k_ck = int(cupti.ActivityKind.CONCURRENT_KERNEL)
            k_k = int(cupti.ActivityKind.KERNEL)
            k_ms = int(cupti.ActivityKind.MEMSET)
            k_mc = int(cupti.ActivityKind.MEMCPY)
            for act in acts:
                kind = int(act.kind)
                if kind in (k_ck, k_k):
                    nm = f"10|{act.name}"
                elif kind == k_ms:
                    nm = f"2|{int(act.value)}"
                elif kind == k_mc:
                    nm = f"1|{int(act.copy_kind)}"
                else:
                    continue
                s_ns = int(act.start)
                e_ns = int(act.end)
                cid = int(getattr(act, "context_id", 0))
                sid = int(getattr(act, "stream_id", 0))
                if cid > 0 and sid > 0:
                    self.observed_ctx_streams.add((cid, sid))
                if s_ns <= 0 or e_ns < s_ns:
                    self.invalid_timestamp_count += 1
                    continue
                self.records.append(
                    RawCuptiRecord(
                        kind=kind,
                        event=nm,
                        start_ns=s_ns,
                        end_ns=e_ns,
                        context_id=cid,
                        stream_id=sid,
                    )
                )

        cupti.activity_register_callbacks(_buf_req, _buf_comp)
        for ak in (
            cupti.ActivityKind.CONCURRENT_KERNEL,
            cupti.ActivityKind.MEMSET,
            cupti.ActivityKind.MEMCPY,
        ):
            cupti.activity_enable(ak)
            self._enabled_kinds.append(ak)
        self._register_known_warp_contexts()

    def _query_drops(self, phase: str) -> list[CuptiDropQueryResult]:
        cupti = self.api

        self._register_known_warp_contexts()
        pairs: list[tuple[int, int]] = [(0, 0), *sorted(self.observed_ctx_streams)]
        out: list[CuptiDropQueryResult] = []
        p_lit: str = phase
        assert p_lit in ("warmup", "measured")
        for cid, sid in pairs:
            if cid == 0:
                ctx_handle = 0
            elif cid in self.context_id_to_handle:
                ctx_handle = self.context_id_to_handle[cid]
            else:
                out.append(
                    CuptiDropQueryResult(
                        phase="warmup" if p_lit == "warmup" else "measured",
                        context_id=cid,
                        context_handle_hex="unmapped",
                        stream_id=sid,
                        ok=False,
                        dropped=0,
                        error=f"unknown_context_id_mapping:{cid}",
                    )
                )
                continue
            handle_hex = hex(ctx_handle)
            out_d = ctypes.c_size_t(0xDEAD)
            try:
                cupti.activity_get_num_dropped_records(ctx_handle, sid, ctypes.addressof(out_d))
                if out_d.value == 0xDEAD:
                    out.append(
                        CuptiDropQueryResult(
                            phase="warmup" if p_lit == "warmup" else "measured",
                            context_id=cid,
                            context_handle_hex=handle_hex,
                            stream_id=sid,
                            ok=False,
                            dropped=0,
                            error="sentinel_unchanged",
                        )
                    )
                else:
                    out.append(
                        CuptiDropQueryResult(
                            phase="warmup" if p_lit == "warmup" else "measured",
                            context_id=cid,
                            context_handle_hex=handle_hex,
                            stream_id=sid,
                            ok=True,
                            dropped=int(out_d.value),
                        )
                    )
            except Exception as exc:
                logger.exception("_query_drops: recording the exception as a failed result")
                out.append(
                    CuptiDropQueryResult(
                        phase="warmup" if p_lit == "warmup" else "measured",
                        context_id=cid,
                        context_handle_hex=handle_hex,
                        stream_id=sid,
                        ok=False,
                        dropped=0,
                        error=f"{type(exc).__name__}:{exc}",
                    )
                )
        return out

    def finish_warmup_and_reset(self) -> None:
        self.api.activity_flush_all(1)
        self.warmup_drop_queries = self._query_drops("warmup")
        self.warmup_invalid_timestamp_count += self.invalid_timestamp_count
        self.records.clear()
        self.invalid_timestamp_count = 0
        self.observed_ctx_streams.clear()

    def finish_measured_and_stop(self, wall_ms: float, steps: int, raw_out_path: pathlib.Path) -> CuptiProfileReport:
        self.api.activity_flush_all(1)
        self.measured_drop_queries = self._query_drops("measured")
        self.stop()
        return build_cupti_report_from_records(
            records=self.records,
            invalid_timestamp_count=self.invalid_timestamp_count,
            warmup_drop_queries=self.warmup_drop_queries,
            measured_drop_queries=self.measured_drop_queries,
            wall_ms=wall_ms,
            steps=steps,
            raw_out_path=raw_out_path,
            warmup_invalid_timestamp_count=self.warmup_invalid_timestamp_count,
            mapped_context_handles={str(k): hex(v) for k, v in sorted(self.context_id_to_handle.items())},
        )

    def stop(self) -> None:
        """Disable every activity kind start() enabled, including after a partial start; a second call does nothing.

        CUPTI left enabled would distort every later timing, so every kind is attempted even after one
        fails, and the failures are then raised together as CuptiDisableError, chained to the first.
        """
        failures: list[str] = []
        first: Exception | None = None
        while self._enabled_kinds:
            kind = self._enabled_kinds.pop()
            try:
                self.api.activity_disable(kind)
            except Exception as exc:
                logger.exception("stop: disabling CUPTI activity kind %s failed; disabling the others", kind)
                failures.append(f"{kind}: {type(exc).__name__}: {exc}")
                first = exc if first is None else first
        if first is not None:
            raise CuptiDisableError(
                f"{len(failures)} CUPTI activity kind(s) are still enabled: {'; '.join(failures)}"
            ) from first
