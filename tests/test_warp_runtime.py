"""Typed Warp runtime access and the observer that consumes it, eager and under graph capture.

Each check runs in a child interpreter (tests/warp_process_checks.py) so this process never imports Warp.
"""

from __future__ import annotations

import pytest
from warp_process_checks import assert_child_check_passes


@pytest.mark.parametrize("check", ["runtime_refusals", "stream_capture_state", "pure_wheel_observer"])
def test_warp_runtime_and_its_observer_consumer(check: str) -> None:
    assert_child_check_passes(check)
