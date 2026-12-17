# Faster deterministic CUDA graph replay

[Warp PR #2608][pr] proposes opt-in sorting and resetting of smaller record
buffers during CUDA graph replay. In a 512-world humanoid benchmark on an
RTX 3090 Ti, the measured step fell from **56.48 ms to 2.30 ms** with
MuJoCo-Warp 4.1.0: **24.54× for this fixture**. Saved trajectories match the
baseline within each tested version.

The PR is a draft and depends on [PR #2534][dependency]. These changes are
separate from NavProbe's pinned Warp dependency. The [evidence bundle][evidence]
retains source, timing blocks, array hashes and independent audit results.

## What changes

Warp records scattered floating-point updates, sorts them, and combines
updates to each destination in a defined way. During graph capture, the
default path sorts and clears the buffer's full capacity even when few
records are emitted.

The proposed option belongs to each capture:

```python
with wp.ScopedCapture(device="cuda", deterministic_sort_prefix=True) as capture:
    mjw.step(model, data)
wp.capture_launch(capture.graph)
```

It is also available on `capture_begin()`. A GPU kernel selects the smallest
prepared prefix that fits the emitted records: up to 1,024 slots, then
4,096, 16,384, and so on, ending at capacity. For example, 1,025 records
select 4,096 slots. Existing native routines sort and reduce that prefix,
then clear its keys and values for the next replay. Zero records skip these
operations. The whole buffer is initialized once.

Arithmetic and workspace capacity are unchanged. This addresses part of
[Warp issue #2308][issue]; it does not make memory allocation scale with the
emitted count. The separate path for kernels that consume an atomic
counter's return value is unchanged.

## Capture compatibility

The option defaults to `False`. Default captures retain their existing
behavior and can still be used as a `Graph` branch of `capture_if()` or
`capture_while()`.

Opting in adds CUDA conditional nodes. CUDA rejects a graph containing such
nodes when it is inserted as a child-graph branch. To put optimized work
inside an `if` or `while`, pass a callable body that records the work in
the outer capture and enable the option on that capture. Devices without
conditional graph support retain the full-buffer path.

Prefix sorting also requires Warp to own the capture. The follow-up candidate
`4d0d255e721077099c70c1a8bd6aa8cb0f3e493e` rejects
`external=True, deterministic_sort_prefix=True` before changing CUDA or Warp
capture state. External integrations retain deterministic updates with the
default option. Real CUDA tests cover both `capture_begin()` and
`ScopedCapture()`: rejection preserves the owner's capture ID, subsequent
recording and replay; default external scatter still matches eager results.

The test build applies #2534 separately: MuJoCo-Warp's solver uses a joined
side stream inside `capture_while()`, which requires that repair. #2608 does
not include #2534's code.

## Measured result

RTX 3090 Ti, driver 595.71.05, CUDA 13.2 quick build. The fixture used
512 humanoids, sparse Jacobians, `DeterminismType.ALL`, `nconmax=64`,
`njmax=256`, and zero control. Each fresh process timed ten CUDA-event
blocks of 50 captured steps. Entries are medians of two process medians.

| MuJoCo-Warp | Main | Candidate, default | Candidate, opt-in | Speedup vs main |
|---|---:|---:|---:|---:|
| 4.1.0 | 56.481 ms | 56.742 ms | 2.301 ms | 24.54× |
| 4.2.0 | 56.836 ms | 56.829 ms | 2.278 ms | 24.94× |

The base was Warp `b35503f5c0c131d51de085861f065f587578b422`. The candidate
test build added #2534 at `acbc51d610a4da05ec07f92c95ebb31fcf56997b`.
Two processes per configuration give a bounded comparison, without
confidence intervals or a general speedup guarantee.

The earlier prefix-only revision took about 3.30 ms on 4.1.0. A separate
paired experiment found about 30% less time after limiting buffer resets
to the selected prefix. The current opt-in API preserves that improvement.
The [earlier evidence][previous] retains the original 17× measurement;
the table above reports the later implementation.

## What was checked

All four measured implementations—main, candidate default, candidate
opt-in, and the preceding reset revision—ran twice under each version.
Each process saved 50 eager steps and two 50-step captured sequences,
retaining `qpos`, `qvel`, `qacc`, `qfrc_constraint`, `nefc`, `nacon`
and `overflow` at every step.

An independent CPU audit checked all **16,800 arrays** against the earlier
reference: shapes, types, finite values, contact/constraint count bounds,
quaternion norms, nonconstant trajectories and zero overflow. Results match
byte for byte within each version. This does not establish cross-version
equality or complete physical correctness.

Tests cover prefix boundaries, invalid counts, cancellation, buffer
sentinels, changing counts across replays, loops, joined streams, graph
lifetimes and the default/opt-in composition contract. The final targeted
suite ran 204 tests: 203 passed; one CPU cache test failed because the quick
build lacks LLVM and its requested child test is not registered. The
baseline has the same failure. Ruff 0.16.10 checks passed.

The [external-capture follow-up][capture-evidence] tested the candidate above
on the same GPU and driver. With the exact #2534 prerequisite, 206 of 207
tests passed; the same no-LLVM CPU cache failure remains. Standalone, 184
tests passed, that CPU test failed, and the joined-stream case crashed;
the crash was isolated so the other cases could finish. The tests also check
actual prefix selection across capture modes and pause/resume. Existing
foreign-capture scan tests, configured pre-commit checks and the HTML docs
build passed. These are compatibility results; the timing table above
remains evidence for the earlier tested revision, not a new benchmark.

[evidence]: evidence/warp-optin-prefix-20261216.json
[capture-evidence]: evidence/warp-external-capture-20261217.json
[previous]: evidence/warp-prefix-original-measurements-20261216.json
[pr]: https://github.com/NVIDIA/warp/pull/2608
[issue]: https://github.com/NVIDIA/warp/issues/2308
[dependency]: https://github.com/NVIDIA/warp/pull/2534
