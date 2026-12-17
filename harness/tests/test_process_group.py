"""terminate_process_group ends every member of a worker's group, on real processes.

Each case starts a group leader that forks a child ignoring SIGTERM, the way a worker's own
helper process outlives it. Process exits are observed through pidfds, which become readable
when the process ends, so no case sleeps or measures time; the 30 s bound only stops a broken
case from hanging the suite.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys

import pytest
from navprobe_harness.process_group import (
    LeaderAlreadyReapedError,
    leader_has_exited,
    terminate_process_group,
)

# argv[1] is "exit" (the leader exits with status 3 at once) or "ignore" (it ignores SIGTERM and
# waits). Either way it first forks a child that ignores SIGTERM, waits until the child says so,
# and prints the child's pid.
LEADER = r"""
import os, signal, sys
r, w = os.pipe()
child = os.fork()
if child == 0:
    os.close(r)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.write(w, b"1")
    os.close(w)
    while True:
        signal.pause()
os.close(w)
os.read(r, 1)
if sys.argv[1] == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.write(f"{child}\n")
sys.stdout.flush()
if sys.argv[1] == "exit":
    os._exit(3)
while True:
    signal.pause()
"""

HANG_GUARD_S = 30.0


def _start(mode: str) -> tuple[subprocess.Popen[str], int]:
    """The leader, and a pidfd for its SIGTERM-ignoring child."""
    proc = subprocess.Popen([sys.executable, "-c", LEADER, mode], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert proc.stdout is not None
    child_pid = int(proc.stdout.readline())
    return proc, os.pidfd_open(child_pid)


def _has_exited(pidfd: int, timeout_s: float) -> bool:
    readable, _, _ = select.select([pidfd], [], [], timeout_s)
    return bool(readable)


def _cleanup(proc: subprocess.Popen[str], pidfd: int) -> None:
    """Leave no test process behind, whatever the case did."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    os.close(pidfd)
    assert proc.stdout is not None
    proc.stdout.close()


def _await_leader_exit(proc: subprocess.Popen[str]) -> None:
    """Block until the leader has exited, leaving it unreaped, as a caller's watch loop does."""
    leader = os.pidfd_open(proc.pid)
    try:
        assert _has_exited(leader, HANG_GUARD_S)
    finally:
        os.close(leader)


def test_a_child_that_outlives_its_exited_leader_is_killed() -> None:
    proc, child = _start("exit")
    try:
        _await_leader_exit(proc)
        assert leader_has_exited(proc)
        assert proc.returncode is None, "leader_has_exited must leave the leader unreaped"
        assert not _has_exited(child, 0.0), "the child must still be running once its leader has exited"

        assert terminate_process_group(proc) == 3

        assert _has_exited(child, HANG_GUARD_S)
    finally:
        _cleanup(proc, child)


def test_a_running_leader_has_not_exited() -> None:
    proc, child = _start("ignore")
    try:
        assert not leader_has_exited(proc)
    finally:
        _cleanup(proc, child)


def test_a_leader_already_reaped_is_refused_before_any_signal() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    assert proc.wait() == 0
    sent: list[tuple[int, int]] = []

    def record(pgid: int, sig: int) -> None:
        sent.append((pgid, sig))

    with pytest.raises(LeaderAlreadyReapedError, match=f"leader {proc.pid} was reaped"):
        terminate_process_group(proc, kill_group=record)
    with pytest.raises(LeaderAlreadyReapedError):
        leader_has_exited(proc)
    assert sent == []


def test_a_leader_ignoring_sigterm_is_killed_with_its_group_after_the_grace_period() -> None:
    proc, child = _start("ignore")
    try:
        assert terminate_process_group(proc, grace_s=0.0) == -signal.SIGKILL
        assert _has_exited(child, HANG_GUARD_S)
    finally:
        _cleanup(proc, child)


def test_a_group_with_no_members_left_is_already_ended() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    _await_leader_exit(proc)
    assert terminate_process_group(proc) == 0
    assert proc.stdout is not None
    proc.stdout.close()


def test_a_failure_other_than_an_empty_group_is_raised() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    sent: list[tuple[int, int]] = []

    def refuse(pgid: int, sig: int) -> None:
        sent.append((pgid, sig))
        raise PermissionError(1, "Operation not permitted")

    try:
        with pytest.raises(PermissionError):
            terminate_process_group(proc, kill_group=refuse)
        assert sent == [(proc.pid, signal.SIGTERM)]
    finally:
        proc.wait()
