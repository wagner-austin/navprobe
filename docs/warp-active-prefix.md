# Faster deterministic CUDA graph replay

A local Warp patch reduced the measured step time for 512 humanoids from
56.31 ms to 3.30 ms on an RTX 3090 Ti. It reduces sorting of unused buffer slots
during CUDA graph replay. The recorded trajectories match the
unpatched implementation within each tested MuJoCo version.

The patch is **local and not submitted to NVIDIA**. It is separate from this
repository's pinned Warp dependency. Results and source snapshots are retained
in the [evidence bundle][evidence] and explained in the [technical record][record].

## What changes

Warp makes scattered floating-point updates deterministic by recording them,
sorting them and combining updates to the same destination in a defined way.
During graph capture, the existing implementation sorts the buffer's full
capacity, even when a launch writes few records.

The patch checks the record count on the GPU and selects the smallest prepared
prefix that fits: 1,024 slots, then 4,096, 16,384, and so on, ending at capacity.
For example, 1,025 records select 4,096 slots. Zero records skip sorting and
reduction. Sorting and reduction use the existing native routines.

This applies to scatter updates in captures tracked by Warp, on devices with
conditional graph support. Other captures retain the full-buffer path. The
buffer reset and workspace allocation still cover full capacity. The separate
path for kernels that consume an atomic counter's return value is unchanged.
This therefore addresses part of [Warp issue #2308][issue], not its full
request for runtime and memory scaling.

The tested build needs [PR #2534][dependency], which was open on 2026-12-16.
It fixes conditional capture on a joined stream, a pattern used by
MuJoCo-Warp's solver. Without it, the regression test reports CUDA errors
900/901 and the process crashes. Its limitation for other wrappers of the same
CUDA stream handle remains; those wrappers were not part of this test.

## Measured result

RTX 3090 Ti, driver 595.71.05, Warp built with CUDA 13.2. Each run used 512
humanoids, a sparse Jacobian, `DeterminismType.ALL`, `nconmax=64` and
`njmax=256`. Each table entry is the median of ten CUDA-event timing blocks,
with 50 captured steps per block and one process per configuration.

| MuJoCo / MuJoCo-Warp | Warp main | Main + #2534 | + prefix patch | Speedup vs main |
|---|---:|---:|---:|---:|
| 4.1.0 | 56.31 ms | 56.52 ms | 3.30 ms | 17.08× |
| 4.2.0 | 56.49 ms | 56.49 ms | 3.27 ms | 17.27× |

The base is Warp `b35503f5c0c131d51de085861f065f587578b422`. PR #2534's
tested head is `acbc51d610a4da05ec07f92c95ebb31fcf56997b`, applied locally as
`9d7d90e08b487e8f634fab56c480b59695933029`. The evidence bundle includes exact
binary/source hashes, the driver under `arms.driver`, and all timing blocks
under `arms.e2e`. These timings are one fixture on one GPU, without
confidence intervals from independent process repetitions.

## What was checked

For each version and build, the driver saved 50 steps executed eagerly and
two 50-step sequences replaying a captured step. It retained `qpos`, `qvel`,
`qacc`, `qfrc_constraint`, `nefc`, `nacon` and `overflow` at every step.
An independent CPU audit checked all 6,300 arrays: exact shapes and types,
finite values, count bounds, quaternion norms and zero overflow. All three
builds and execution modes matched byte for byte **within each version**.
The two versions are not claimed to match each other.

Regression tests cover prefix boundaries, zero and excessive record counts,
negative counters, cancellation, a non-geometric capacity, conditional loops,
joined streams and concurrent graph lifetimes. The final targeted run executed
200 tests. All CUDA tests passed; one CPU cache test failed in all three builds
because the quick build lacked LLVM. That is not a fully passing test suite.

## Remaining cost

A separate profile of the patched 4.1.0 fixture attributed 35.098% of summed
GPU activity durations to fills/clears, 21.318% to reduction and 20.390% to
radix sorting. The fills serve mixed purposes; they are not all identified as
deterministic-buffer resets. Profiling added about 27–29% elapsed-time overhead,
and activities can overlap. These shares identify work to investigate, not
another measured speedup or additive time savings.

[evidence]: https://github.com/wagner-austin/wiki/blob/3b69140ed9a8f43674d951ae81d978cfc96c66f3/tech/sources/navprobe-warp-active-prefix-20261216-evidence.json
[record]: https://github.com/wagner-austin/wiki/blob/main/tech/pages/mjwarp-warp-active-prefix-captured-sort-reduce.md
[issue]: https://github.com/NVIDIA/warp/issues/2308
[dependency]: https://github.com/NVIDIA/warp/pull/2534
