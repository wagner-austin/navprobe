"""A worker that leaves a SIGTERM-ignoring child behind, and a FIFO that reports when that child is gone.

The leader forks a survivor that ignores SIGTERM, opens the FIFO for writing and writes its pid,
then the leader either exits with status 3 at once ("exit") or waits forever ("hang"). The test
holds the FIFO's read end, so end-of-file on it means every writer, the survivor, has ended:
no sleep, no pid lookup that a reused pid could fool. Each wait is bounded only so a broken
case cannot hang the suite.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import select
import signal
import sys

LEADER = r"""
import os, signal, sys
fifo, mode = sys.argv[1], sys.argv[2]
r, w = os.pipe()
if os.fork() == 0:
    os.close(r)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    out = os.open(fifo, os.O_WRONLY)
    os.write(out, f"{os.getpid()}\n".encode())
    os.write(w, b"1")
    os.close(w)
    while True:
        signal.pause()
os.close(w)
os.read(r, 1)
if mode == "exit":
    os._exit(3)
while True:
    signal.pause()
"""

HANG_GUARD_S = 30.0


class SurvivorProbe:
    """The FIFO a launched leader's survivor writes to; open before the launch, closed by close()."""

    def __init__(self, tmp_path: pathlib.Path) -> None:
        self._path = tmp_path / "survivor.fifo"
        os.mkfifo(self._path)
        self._fd = os.open(self._path, os.O_RDONLY | os.O_NONBLOCK)
        self._pid: int | None = None

    def argv(self, mode: str) -> list[str]:
        """The command that starts a leader in mode "exit" or "hang"."""
        return [sys.executable, "-c", LEADER, str(self._path), mode]

    def survivor_started(self) -> int:
        """The survivor's pid, waiting until it has written it; a guard that stops the leader calls this first."""
        if self._pid is not None:
            return self._pid
        readable, _, _ = select.select([self._fd], [], [], HANG_GUARD_S)
        assert readable, "the survivor never wrote its pid"
        line = os.read(self._fd, 64)
        assert line.endswith(b"\n"), line
        self._pid = int(line)
        return self._pid

    def survivor_gone(self) -> bool:
        """Whether the survivor has ended: end-of-file on the FIFO once its only writer is gone."""
        readable, _, _ = select.select([self._fd], [], [], HANG_GUARD_S)
        return bool(readable) and os.read(self._fd, 64) == b""

    def close(self, *, survivor_gone: bool) -> None:
        """Close the FIFO, killing the survivor first when the case found it still running."""
        if not survivor_gone and self._pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(self._pid, signal.SIGKILL)
        os.close(self._fd)
