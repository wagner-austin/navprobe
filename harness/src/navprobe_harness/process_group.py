"""Ending a child process together with every process it started.

Both stages start a worker with start_new_session=True, so the worker leads a new process
group whose id is its pid. The group keeps that id after the leader exits, for as long as any
member lives, so signalling proc.pid as a group reaches the leader's children even once the
leader itself is gone.
"""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable

# Sends a signal to a process group; os.killpg, or a test's stand-in.
SignalGroupFn = Callable[[int, int], None]

# How long the leader gets to be reaped once SIGKILL, which it cannot ignore, has been sent.
KILL_REAP_TIMEOUT_S = 5.0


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
    """Stop proc's whole process group and return proc's exit status.

    SIGTERM goes to the group and the leader gets grace_s to exit. SIGKILL then goes to the
    group whether or not the leader exited, so no member that outlived the leader or ignored
    SIGTERM is left running. A leader still alive KILL_REAP_TIMEOUT_S after SIGKILL (stuck in
    the kernel) raises subprocess.TimeoutExpired rather than hanging the caller. proc must have
    been started with start_new_session=True.
    """
    _signal_group(kill_group, proc.pid, signal.SIGTERM)
    try:
        status = proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        _signal_group(kill_group, proc.pid, signal.SIGKILL)
        return proc.wait(timeout=KILL_REAP_TIMEOUT_S)
    _signal_group(kill_group, proc.pid, signal.SIGKILL)
    return status
