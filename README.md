# NavProbe

NavProbe tests whether MuJoCo-Warp GPU simulations reproduce the same results
when rerun, batched differently, or moved to another GPU or software version.
It compares saved simulation arrays byte for byte and checks contacts,
constraints, and buffer overflows. The main study uses MuJoCo-Warp 4.1.0's
native `DeterminismType.ALL` mode.

A separate [Warp proposal](https://github.com/NVIDIA/warp/pull/2608) reduced
a 512-world humanoid step from **56.48 ms to 2.30 ms** on an RTX 3090 Ti,
with matching recorded trajectories. The optimization is opt-in: **24.54×
for this fixture**, with default capture behavior unchanged. The
[benchmark and patch notes](docs/warp-active-prefix.md) give the test
conditions and capture restrictions. The draft depends on Warp PR #2534
and is not included in the dependencies installed below.

## Experiments

| Location | Question | State as of 2026-12-18 |
|---|---|---|
| Root: `src/`, `tests/`, `contracts/` | Do contact-rich manipulation runs reproduce across GPU architectures? | V100, A30 and L40S measured; the A100 matrix is incomplete. |
| `stage4/` | What changes when one driver, CUDA, Warp, MuJoCo-Warp version or CUDA codegen output path changes? | Planned version matrix measured; single-factor PTX-vs-CUBIN output-path boundary measured on a bounded 600-step Sharpa grasp (RTX A2000, `sm_86`) with byte-identical saved states across repeats and output paths (artifact bytes distinct). |
| `stage5/` | Do repeated training runs reproduce with GPU physics and a CPU or CUDA learner? | Fixed-budget CPU-learner study measured; explicit closed-loop CUDA learner landed and verified on a bounded paired humanoid run (1 seed, 2 updates, 128 Adam steps, RTX A2000) with byte-identical saved physics and learner states across fresh-process repeats. |

The root contains `navprobe_stage3b` and its `stage2_pkg` and `stage3_pkg`
dependencies. `harness/` is the `navprobe_harness` package that Stage 4 and
Stage 5 both import: harness staging, cache snapshots, GPU host checks,
the CUDA runtime probes, the MuJoCo model fingerprint fields, the Warp
overlay and observer hooks, and the sha256sum and scene-closure verifiers.
Each of these is a separate Python project with its own lockfile.
These are research harnesses; matching runs establish repeatability under
their recorded conditions, not universal cross-GPU equality or sim-to-real
performance.

## Install and check

On Linux x86_64, with [uv](https://docs.astral.sh/uv/) installed, run from
the root:

```sh
make check
```

It runs `ruff check` over the whole repository, then for the root,
`harness/`, `stage4/` and `stage5/` in turn: `mypy`, the reachability check
and `pytest`, each in that project's own locked environment. It writes
nothing to the tree; `make format` applies ruff's fixes.

The reachability check (`tools/check_reachability.py`) reads each
project's `reachability.toml`, which lists the modules launched directly
and what launches them. It fails when a source module is imported by none
of them, or when a module's `if __name__ == "__main__":` block and the
list disagree. The harness declares Stage 4 and Stage 5 as its consumers,
so a harness module counts as reached when either stage's entrypoints
reach it. Code that no entrypoint reaches is deleted rather than kept; the
Stage 2A and 3A drivers removed this way remain in the commits listed under
[Reproduce a recorded run](#reproduce-a-recorded-run).

Before a Stage 4 or Stage 5 run, `python -m navprobe_harness.staging
--stage-package navprobe_stage4 --out <dir>` (or `navprobe_stage5`) copies
the stage and harness sources into `<dir>` and writes their manifest.
Every launch path verifies that staged copy against the manifest SHA-256
its contract pins; evaluation compares the recorded hashes only.

Each stage keeps its own environment.
The root and Stage 5 pin Warp 1.20.0 (`+cu12`), MuJoCo/MuJoCo-Warp 4.1.0 and
NumPy 2.5.5. Stage 5's lockfile pins CPU PyTorch `2.9.1+cpu` and Python 3.12.15
for the default CPU-learner path and `make check`; the verified closed-loop
CUDA learner runs through an explicit extension descriptor in a separate
isolated CUDA environment (verified with PyTorch `2.9.1+cu126`, CUDA 12.6).
Stage 4 installs its orchestrator; the versions it compares run in separate
environments on the measurement host.

Known check limitation: tests that require retained run archives, staged
environments, or optional external packages skip when those inputs are
absent, and a local test pass does not rerun the GPU studies.

## Reproduce a recorded run

Use the run's commit **and recorded environment**, rather than today's
`main` and lockfile. The root's Phase 1 image uses Python 3.12.3; the current
development environments do not reconstruct every historical run.

| Stage | Commit | What it records |
|---|---|---|
| 3B | `80fe5d1cddeb0135315aa0b0d05fc6f1074d390b` | Phase 0 image build |
| 3B | `5547db7618f35102dcf32df385628923e191b17d` | Phase 1 image build, v3-a5r2 |
| 3B | `920e08114d779a459650b96631801b7a3d1d64ba` | Phase 1 image specification pinned to that build |
| 4 | `d7c14144f4aa62ec95528017604ed7636d97e8c0` | Version experiments and archive verifiers |
| 5 | `451a835a513da1ccfcc197a104618e58c4daa0a5` | GPU physics execution |
| 5 | `29f83bf68535aafc7ca285b0763c201215c795ce` | CPU comparator correction |
| 5 | `6fa5193c4420c0c9ebae1564203cab7e4287e4c5` | Regression tests using archived counterexamples |

The three original stage histories are preserved in this repository. Image
specifications live in [`contracts/`](contracts/). Source alone is insufficient
to reproduce a historical measurement: its model inputs, runtime versions,
device details and retained outputs belong to the run record.

The verdict files, unlike the measurements, are recomputed on a CPU by the
current code from the retained raw archives, and come out byte for byte the
same as the sealed ones:

- Stage 4: `python -m navprobe_stage4.continuation eval` with the v5.2.3
  contract, the Run 3 to Run 6 directories, `--archives-root` and
  `--assets-root` gives `stage4_v5_2_3_final_verdicts.json`, SHA-256
  `57850484a7752fa4f873ad09bbf7e9b3015c8ef7878bcdb7f34d1fc302fc1589`.
- Stage 5: `python -m navprobe_stage5.evaluator` with the v6 contract and
  archive gives `stage5_verdicts.json`, SHA-256
  `59e7872cef82757fd575ac78d398f73d0aa76d83479a033c3755339bb9512d38`.
