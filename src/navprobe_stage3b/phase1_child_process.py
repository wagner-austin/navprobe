"""The one way Stage 3B Phase 1 runs a child interpreter, injectable so tests can stand in for it."""

from __future__ import annotations

import subprocess
from collections.abc import Callable

SubprocessExecFn = Callable[[list[str]], int]


def run_child_process(cmd: list[str]) -> int:
    """Run a command to completion and return its exit code; judging a nonzero code is the caller's job."""
    return int(subprocess.run(cmd, check=False).returncode)
