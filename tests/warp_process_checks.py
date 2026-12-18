"""Warp checks that run in a child interpreter, so the pytest process never imports Warp.

The suite's own process stays free of Warp and CUDA (test_phase1_prewarm_isolated asserts
``"warp" not in sys.modules``), so every check that needs Warp runs here as
``python tests/warp_process_checks.py <check>`` and the calling test reads its exit.
"""

from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable, Mapping

import pytest
from navprobe_harness.gpu_host import (
    DEFAULT_OPENGL_DRIVER_LIB_DIR,
    append_opengl_driver_lib_dir,
)

NO_CUDA_EXIT = 3


def build_child_check_env(
    base_env: Mapping[str, str],
    repo_root: pathlib.Path,
    *,
    opengl_driver_lib_dir: pathlib.Path = DEFAULT_OPENGL_DRIVER_LIB_DIR,
) -> dict[str, str]:
    """Build child interpreter env with repo PYTHONPATH and shared NixOS driver library path when present."""
    env = append_opengl_driver_lib_dir(base_env, opengl_driver_lib_dir=opengl_driver_lib_dir)
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'tests'}"
    return env


def assert_child_check_passes(name: str) -> None:
    """Run one named check in a fresh interpreter; skip when the machine has no CUDA device."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    env = build_child_check_env(os.environ, repo_root)
    proc = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve()), name],
        capture_output=True, text=True, check=False, env=env, timeout=600,
    )
    if proc.returncode == NO_CUDA_EXIT:
        pytest.skip(f"{name} needs a CUDA device")
    assert proc.returncode == 0, f"{name} exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    assert proc.stdout.strip().splitlines()[-1] == f"PASS {name}"


def _require_cuda() -> None:
    import warp as wp

    wp.init()
    if wp.get_cuda_device_count() == 0:
        raise SystemExit(NO_CUDA_EXIT)


def check_runtime_refusals() -> None:
    import warp as wp
    from warp._src import context as warp_context

    from stage2_pkg.warp_runtime import current_warp_runtime

    with pytest.raises(RuntimeError, match="not initialized"):
        current_warp_runtime()

    wp.init()
    runtime = current_warp_runtime()
    assert (type(runtime).__module__, type(runtime).__name__) == ("warp._src.context", "Runtime")
    assert isinstance(runtime.captures, dict)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(warp_context, "runtime", object())
        with pytest.raises(TypeError, match="lacks the captures and core"):
            current_warp_runtime()
    assert current_warp_runtime() is runtime


def check_stream_capture_state() -> None:
    _require_cuda()
    import warp as wp

    from stage2_pkg.warp_runtime import stream_capture_state

    stream = wp.get_stream("cuda:0")
    eager = stream_capture_state(stream)
    assert eager.is_capturing is False
    assert eager.graph is None

    with wp.ScopedCapture() as cap:
        inside = stream_capture_state(stream)
    assert inside.is_capturing is True
    assert inside.graph is cap.graph
    assert stream_capture_state(stream).is_capturing is False


def check_pure_wheel_observer() -> None:
    _require_cuda()
    import numpy as np
    import warp as wp

    from stage2_pkg.synth_kernels import synth_overflow_kernel
    from stage3_pkg.scenes import PureWheelDetObserver

    d_out = wp.zeros((16,), dtype=wp.float32)
    obs = PureWheelDetObserver()
    obs.install()
    try:
        # Eager: the launch is not captured, so the observer binds no overflow buffer.
        wp.launch(synth_overflow_kernel, dim=64, inputs=[1, d_out])
        wp.synchronize()
        assert obs.overflow_bufs == []
        assert obs.read_warp_error_union() == 0
        assert float(np.sum(d_out.numpy())) == 64.0

        # Captured within capacity (64 records, capacity 1024): one buffer bound, no error on replay.
        obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap_clean:
            wp.launch(synth_overflow_kernel, dim=64, inputs=[1, d_out])
        assert len(obs.overflow_bufs) == 1
        assert obs.excluded_counter_buf_count >= 1
        d_out.zero_()
        obs.reset_step_error()
        wp.capture_launch(cap_clean.graph)
        wp.synchronize()
        assert obs.read_warp_error_union() == 0
        assert float(np.sum(d_out.numpy())) == 64.0

        # Captured past capacity (64 threads x 17 records = 1088 > 1024): the replay reports the overflow.
        obs.reset_capture_tracking()
        with wp.ScopedCapture() as cap_fault:
            wp.launch(synth_overflow_kernel, dim=64, inputs=[17, d_out])
        assert len(obs.overflow_bufs) == 1
        obs.reset_step_error()
        wp.capture_launch(cap_fault.graph)
        wp.synchronize()
        assert obs.read_warp_error_union() != 0
    finally:
        obs.uninstall()


def check_skip_fill_proxy() -> None:
    import numpy as np
    import warp as wp

    from stage2_pkg.skip_fill_proxy import SkipFullFillProxy

    wp.init()
    inner = wp.array(np.array([3, 5, 7], dtype=np.int32), dtype=wp.int32, device="cpu")
    proxy = SkipFullFillProxy(inner)

    proxy.fill_(-1)
    proxy.zero_()
    assert inner.numpy().tolist() == [3, 5, 7]

    assert proxy.ptr == inner.ptr
    assert proxy.capacity == inner.capacity
    assert proxy.numpy().tolist() == [3, 5, 7]
    assert proxy.shape == (3,)

    proxy.assign(wp.array(np.array([1, 2, 4], dtype=np.int32), dtype=wp.int32, device="cpu"))
    assert inner.numpy().tolist() == [1, 2, 4]


def check_live_device() -> None:
    _require_cuda()
    import warp as wp

    from navprobe_stage3b.phase1_live_device import (
        live_init_gpu_uuid,
        live_query_pool_highwater,
    )

    gpu_uuid = live_init_gpu_uuid()
    assert gpu_uuid == str(wp.get_device("cuda:0").uuid)
    assert gpu_uuid.startswith("GPU-")

    wp.zeros((1 << 20,), dtype=wp.float32, device="cuda:0")
    wp.synchronize()
    mib, source = live_query_pool_highwater()
    assert source == "wp.get_mempool_used_mem_high"
    assert math.isfinite(mib)
    assert mib >= 4.0


def check_wheel_kernel_no_gpu() -> None:
    import inspect

    import warp as wp
    from navprobe_harness.wheel_kernel import (
        accumulate_error_impl,
        accumulate_error_wp_kernel,
    )
    from warp._src import context as wp_ctx

    assert wp_ctx.runtime is None, "wp.init() must NOT be called"
    assert isinstance(accumulate_error_wp_kernel, wp.Kernel)
    arg_types = accumulate_error_wp_kernel.adj.arg_types
    assert set(arg_types.keys()) == {"ov_buf", "step_err"}
    assert "int32" in str(arg_types["ov_buf"]) and "int32" in str(arg_types["step_err"])
    ann = inspect.get_annotations(accumulate_error_impl, eval_str=True)
    assert set(ann.keys()) == {"ov_buf", "step_err", "return"}


CHECKS: dict[str, Callable[[], None]] = {
    "runtime_refusals": check_runtime_refusals,
    "stream_capture_state": check_stream_capture_state,
    "pure_wheel_observer": check_pure_wheel_observer,
    "skip_fill_proxy": check_skip_fill_proxy,
    "live_device": check_live_device,
    "wheel_kernel_no_gpu": check_wheel_kernel_no_gpu,
}


if __name__ == "__main__":
    check_name = sys.argv[1]
    CHECKS[check_name]()
    print(f"PASS {check_name}")
