"""LiveCuptiSession leaves no CUPTI activity kind enabled, whichever way its block ends.

The session takes the cupti-python calls it makes as an injected API, so these tests stand in a
recording API for the real module and check exactly which kinds were enabled and disabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import SupportsInt

import pytest

from stage2_pkg.cupti_profiler import (
    CuptiActivityRecord,
    CuptiDisableError,
    LiveCuptiSession,
    RawCuptiRecord,
)


class Kinds:
    CONCURRENT_KERNEL = 10
    KERNEL = 3
    MEMSET = 5
    MEMCPY = 1


ENABLED_ORDER = [Kinds.CONCURRENT_KERNEL, Kinds.MEMSET, Kinds.MEMCPY]


@dataclass
class RecordingCuptiApi:
    """Records enable and disable calls; fails the enables and disables it is told to."""

    fail_enable: set[int] = field(default_factory=set)
    fail_disable: set[int] = field(default_factory=set)
    enabled: list[int] = field(default_factory=list)
    disable_attempts: list[int] = field(default_factory=list)
    ActivityKind: Kinds = field(default_factory=Kinds)
    # The buffer-complete callback the session registered, which CUPTI would call with records.
    complete: list[Callable[[list[CuptiActivityRecord]], None]] = field(default_factory=list)

    def activity_register_callbacks(
        self, request: Callable[[], tuple[int, int]], complete: Callable[[list[CuptiActivityRecord]], None]
    ) -> None:
        assert request() == (8 * 1024 * 1024, 0)
        self.complete.append(complete)

    def activity_enable(self, kind: SupportsInt) -> None:
        if int(kind) in self.fail_enable:
            raise RuntimeError(f"enable {int(kind)} refused")
        self.enabled.append(int(kind))

    def activity_disable(self, kind: SupportsInt) -> None:
        self.disable_attempts.append(int(kind))
        if int(kind) in self.fail_disable:
            raise RuntimeError(f"disable {int(kind)} refused")
        self.enabled.remove(int(kind))

    def activity_flush_all(self, flag: int) -> None:
        assert flag == 1

    def activity_get_num_dropped_records(self, context: int, stream_id: int, out_address: int) -> None:
        raise AssertionError("not reached in a lifecycle test")

    def get_context_id(self, context: int) -> int:
        return 7


def _session(api: RecordingCuptiApi) -> LiveCuptiSession:
    return LiveCuptiSession(api=api, context_handles=list)


def test_a_clean_block_enables_three_kinds_and_disables_them_in_reverse() -> None:
    api = RecordingCuptiApi()
    with _session(api):
        assert api.enabled == ENABLED_ORDER
    assert api.enabled == []
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))


def test_a_partial_start_disables_only_what_it_enabled_and_raises_the_start_error() -> None:
    api = RecordingCuptiApi(fail_enable={Kinds.MEMSET})
    with pytest.raises(RuntimeError, match="enable 5 refused"), _session(api):
        raise AssertionError("the block must not run after a failed start")
    assert api.enabled == []
    assert api.disable_attempts == [Kinds.CONCURRENT_KERNEL]


def test_a_failed_warmup_or_replay_in_the_block_still_disables_every_kind() -> None:
    api = RecordingCuptiApi()
    with pytest.raises(ValueError, match="replay failed"), _session(api):
        raise ValueError("replay failed")
    assert api.enabled == []
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))


def test_one_failed_disable_still_attempts_the_others_then_raises_chained_to_it() -> None:
    api = RecordingCuptiApi(fail_disable={Kinds.MEMSET})
    with (
        pytest.raises(CuptiDisableError, match=r"1 CUPTI activity kind\(s\) are still enabled: 5: ") as caught,
        _session(api),
    ):
        pass
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))
    assert api.enabled == [Kinds.MEMSET]
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "disable 5 refused"


def test_a_block_failure_stays_the_raised_error_with_the_disable_failure_noted() -> None:
    api = RecordingCuptiApi(fail_disable={Kinds.MEMCPY, Kinds.CONCURRENT_KERNEL})
    with pytest.raises(ValueError, match="replay failed") as caught, _session(api):
        raise ValueError("replay failed")
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))
    notes = caught.value.__notes__
    assert len(notes) == 1
    assert notes[0].startswith("then disabling CUPTI failed too: 2 CUPTI activity kind(s) are still enabled: 1: ")


@dataclass(frozen=True)
class Activity:
    """A cupti-python activity record; fields a kind does not carry are left at values nothing reads."""

    kind: int
    start: int
    end: int
    name: str = ""
    value: int = -1
    copy_kind: int = -1
    context_id: int = 0
    stream_id: int = 0


def test_completed_buffers_keep_kernel_memset_and_memcpy_records_and_count_bad_timestamps() -> None:
    api = RecordingCuptiApi()
    with _session(api) as sess:
        [complete] = api.complete
        complete([
            Activity(kind=Kinds.CONCURRENT_KERNEL, start=100, end=180, name="sort_reduce", context_id=7, stream_id=13),
            Activity(kind=Kinds.KERNEL, start=200, end=200, name="scan"),
            Activity(kind=Kinds.MEMSET, start=300, end=310, value=0, context_id=7, stream_id=14),
            Activity(kind=Kinds.MEMCPY, start=400, end=450, copy_kind=8),
            Activity(kind=99, start=500, end=600, name="an activity kind this session never enabled"),
            Activity(kind=Kinds.KERNEL, start=0, end=10, name="unset start"),
            Activity(kind=Kinds.MEMSET, start=700, end=650, value=1),
        ])

    assert sess.records == [
        RawCuptiRecord(kind=10, event="10|sort_reduce", start_ns=100, end_ns=180, context_id=7, stream_id=13),
        RawCuptiRecord(kind=3, event="10|scan", start_ns=200, end_ns=200, context_id=0, stream_id=0),
        RawCuptiRecord(kind=5, event="2|0", start_ns=300, end_ns=310, context_id=7, stream_id=14),
        RawCuptiRecord(kind=1, event="1|8", start_ns=400, end_ns=450, context_id=0, stream_id=0),
    ]
    assert sess.invalid_timestamp_count == 2
    assert sess.observed_ctx_streams == {(7, 13), (7, 14)}


def test_stopping_inside_the_block_leaves_nothing_for_the_exit_to_disable() -> None:
    api = RecordingCuptiApi()
    with _session(api) as sess:
        sess.stop()
        assert api.enabled == []
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))
