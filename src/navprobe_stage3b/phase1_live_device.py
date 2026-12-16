"""Live CUDA device identity and Warp memory-pool high-water queries shared by the Phase 1 workers."""

from __future__ import annotations


def live_init_gpu_uuid() -> str:
    """Initialize Warp and return the UUID of device cuda:0."""
    import warp as wp

    wp.init()
    return str(getattr(wp.get_device("cuda:0"), "uuid", ""))


def live_query_pool_highwater() -> tuple[float, str]:
    """Return Warp's cuda:0 memory-pool high-water mark in MiB and the source it was read from."""
    from navprobe_stage3b.phase0_probe import _query_wp_pool_highwater_mib

    return _query_wp_pool_highwater_mib()
