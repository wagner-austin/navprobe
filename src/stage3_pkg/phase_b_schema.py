"""Strict Pydantic v2 schemas, pinned scene constants, and deterministic schedule helpers for Stage 3A Phase B (v7_1)."""

from __future__ import annotations

from typing import Literal


from stage3_pkg.schema import (
    DetModeId,
    Variant3Id,
)

TimingVariantId = Literal["NONE_W", "ALL_W", "ALL_U", "ALL_PR"]


def parse_timing_variant(tv: TimingVariantId) -> tuple[DetModeId, Variant3Id]:
    if tv == "NONE_W":
        return "NONE", "W"
    if tv == "ALL_W":
        return "ALL", "W"
    if tv == "ALL_U":
        return "ALL", "U"
    return "ALL", "PR"
