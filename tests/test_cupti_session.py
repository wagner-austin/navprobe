"""LiveCuptiSession leaves no CUPTI activity kind enabled, whichever way its block ends.

The session takes the cupti-python calls it makes as an injected API, so these tests stand in a
recording API for the real module and check exactly which kinds were enabled and disabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import SupportsInt

import pytest

from stage2_pkg.cupti_profiler import CuptiDisableError, LiveCuptiSession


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

    def activity_register_callbacks(
        self, request: Callable[[], tuple[int, int]], complete: Callable[[list[object]], None]
    ) -> None:
        assert request() == (8 * 1024 * 1024, 0)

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


def test_stopping_inside_the_block_leaves_nothing_for_the_exit_to_disable() -> None:
    api = RecordingCuptiApi()
    with _session(api) as sess:
        sess.stop()
        assert api.enabled == []
    assert api.disable_attempts == list(reversed(ENABLED_ORDER))
