"""Live device identity and memory-pool high-water queries the Phase 1 workers share.

The check runs in a child interpreter (tests/warp_process_checks.py) so this process never imports Warp.
"""

from __future__ import annotations

from warp_process_checks import assert_child_check_passes


def test_live_device_uuid_and_pool_highwater() -> None:
    assert_child_check_passes("live_device")
