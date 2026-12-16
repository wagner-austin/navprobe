# navprobe

Harnesses for measuring how deterministic MuJoCo-Warp v4.1.0 GPU simulation
is under its native `DeterminismType.ALL` mode: within one stack, across batch
sizes and world placement, across GPU architectures, across driver, CUDA, Warp
and MuJoCo-Warp versions, and inside a downstream RL training loop.

This repository joins three stage repositories that were developed separately.
Every original commit keeps its sha, so a sha cited by an archived run record
resolves here with `git cat-file -e <sha>`.

## Layout

| Path | Stage | Package(s) | Python |
|---|---|---|---|
| `/` (`src/`, `tests/`, `contracts/`) | Stage 3B: UCI HPC3 cross-architecture runs (V100, A30, L40S, A100), carrying the audited Stage 2 and Stage 3A modules it builds on | `navprobe_stage3b`, `stage2_pkg`, `stage3_pkg` | >=3.11 |
| `stage4/` | Stage 4: single-factor driver, CUDA, Warp and MuJoCo-Warp version sensitivity | `navprobe_stage4` | >=3.12 |
| `stage5/` | Stage 5: fixed-budget RL seed reproducibility (upstream NONE, upstream ALL, and the Stage 2 prototype) | `navprobe_stage5` | >=3.12 |

Each stage keeps its own `pyproject.toml`, mypy configuration and tests,
unchanged from its original repository. Run a stage's checks from its own
directory.

Stage 3B stays at the root because its container image was built from commits
on this history and the HPC3 submission tooling compares those commits with
`HEAD` over `src/navprobe_stage3b`, `src/stage2_pkg` and `src/stage3_pkg`.

## Commits that produced sealed results

| Stage | Commit | Role |
|---|---|---|
| 3B | `80fe5d1cddeb0135315aa0b0d05fc6f1074d390b` | Phase 0 image build (`contracts/navprobe-cu128-image-spec.json`) |
| 3B | `5547db7618f35102dcf32df385628923e191b17d` | Phase 1 image build, v3-a5r2 isolated prewarm (`contracts/navprobe-cu128-phase1-image-spec.json`) |
| 3B | `920e08114d779a459650b96631801b7a3d1d64ba` | Phase 1 image spec pinned to `5547db76` |
| 4 | `d7c14144f4aa62ec95528017604ed7636d97e8c0` | Stage 4 execution and archive verifiers |
| 5 | `451a835a513da1ccfcc197a104618e58c4daa0a5` | Stage 5 GPU execution |
| 5 | `29f83bf68535aafc7ca285b0763c201215c795ce` | CPU-only comparator repair |
| 5 | `6fa5193c4420c0c9ebae1564203cab7e4287e4c5` | Tests for the comparator repair over archived v6 counterexamples |

To reproduce a sealed result, check out its commit, not `main`.

## Scope of the results

The findings are simulation reproducibility only. They make no claim about
sim-to-real transfer, and they keep within-stack repeatability separate from
cross-version, cross-driver and cross-architecture bitwise equality.
