"""SkipFullFillProxy skips only the reset fills and passes every other array operation through.

The check runs in a child interpreter (tests/warp_process_checks.py) so this process never imports Warp.
"""

from __future__ import annotations

from warp_process_checks import assert_child_check_passes


def test_proxy_skips_fill_and_zero_but_delegates_the_rest() -> None:
    assert_child_check_passes("skip_fill_proxy")
