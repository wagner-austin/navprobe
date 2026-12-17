"""Ending a child process together with every process it started.

Both stages start a worker with start_new_session=True, so the worker leads a new process
group whose id is its pid. A caller watches the leader with leader_has_exited, which never
reaps it, and calls terminate_process_group exactly once on every way out, normal exit
included. That call signals the group while the leader is still alive or an unreaped zombie,
which keeps the group id from being taken by an unrelated group, and only then reaps the
leader. Any process the leader left behind in its group is killed with it.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
from collections.abc import Callable

# Sends a signal to a process group; os.killpg, or a test's stand-in.
SignalGroupFn = Callable[[int, int], None]

# How long the leader gets to be reaped once SIGKILL, which it cannot ignore, has been sent.
KILL_REAP_TIMEOUT_S = 5.0


class LeaderAlreadyReapedError(RuntimeError):
    """The group leader was reaped before its group was ended, so its group id may now name another group."""


def _require_unreaped(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    if proc.returncode is not None:
        raise LeaderAlreadyReapedError(
            f"process group leader {proc.pid} was reaped (returncode {proc.returncode}) before its group was ended"
        )


def _leader_exits_within(proc: subprocess.Popen[bytes] | subprocess.Popen[str], timeout_s: float) -> bool:
    """Whether the leader has exited, or exits within timeout_s, observed through a pidfd without reaping it."""
    _require_unreaped(proc)
    pidfd = os.pidfd_open(proc.pid)
    try:
        readable, _, _ = select.select([pidfd], [], [], timeout_s)
    finally:
        os.close(pidfd)
    return bool(readable)


def leader_has_exited(proc: subprocess.Popen[bytes] | subprocess.Popen[str]) -> bool:
    """Whether the group leader has exited, leaving it unreaped for terminate_process_group."""
    return _leader_exits_within(proc, 0.0)


def _signal_group(kill_group: SignalGroupFn, pgid: int, sig: int) -> None:
    """Signal the group; a group with no members left is already ended, and any other failure is raised."""
    try:
        kill_group(pgid, sig)
    except ProcessLookupError:
        return


def terminate_process_group(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    *,
    grace_s: float = 5.0,
    kill_group: SignalGroupFn = os.killpg,
) -> int:
    """End proc's whole process group, then reap proc and return its exit status.

    SIGTERM goes to the group and the leader gets grace_s to exit; SIGKILL then goes to the
    group whether or not the leader exited, so no member that outlived the leader or ignored
    SIGTERM is left running. Both signals are sent before the leader is reaped, and a leader
    that had already exited keeps the status it exited with. A leader still alive
    KILL_REAP_TIMEOUT_S after SIGKILL (stuck in the kernel) raises subprocess.TimeoutExpired
    rather than hanging the caller. proc must have been started with start_new_session=True and
    not yet reaped by poll() or wait(); LeaderAlreadyReapedError is raised otherwise.
    """
    _require_unreaped(proc)
    _signal_group(kill_group, proc.pid, signal.SIGTERM)
    _leader_exits_within(proc, grace_s)
    _signal_group(kill_group, proc.pid, signal.SIGKILL)
    return proc.wait(timeout=KILL_REAP_TIMEOUT_S)
