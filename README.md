# navprobe

Harnesses that measure how deterministic MuJoCo-Warp v4.1.0 GPU simulation is
under its native `DeterminismType.ALL` mode: within one stack, across batch
sizes and world placement, across GPU architectures, across driver, CUDA, Warp
and MuJoCo-Warp versions, and inside a downstream RL training loop.

The repository joins three stage repositories that were developed separately.
Every original commit keeps its sha, so a sha cited by an archived run record
resolves here with `git cat-file -e <sha>`.

## Layout

| Path | Stage | Package(s) |
|---|---|---|
| `/` (`src/`, `tests/`, `contracts/`) | Stage 3B: UCI HPC3 cross-architecture runs, with the Stage 2 and Stage 3A modules it builds on | `navprobe_stage3b`, `stage2_pkg`, `stage3_pkg` |
| `stage4/` | Stage 4: single-factor driver, CUDA, Warp and MuJoCo-Warp version sensitivity | `navprobe_stage4` |
| `stage5/` | Stage 5: fixed-budget RL seed reproducibility (upstream NONE, upstream ALL, and the Stage 2 prototype) | `navprobe_stage5` |

Each stage is its own project, with its own `pyproject.toml`, `uv.lock`, mypy
configuration and tests. Stage 3B stays at the root because its container
images were built from commits on this history, and the HPC3 submission tooling
compares those commits with `HEAD` over `src/navprobe_stage3b`,
`src/stage2_pkg` and `src/stage3_pkg`.

## Setup and checks

Each stage uses [uv](https://docs.astral.sh/uv/). From the repository root for
Stage 3B, or from `stage4/` or `stage5/`:

```sh
uv sync --locked
uv run --locked pytest
uv run --locked mypy src tests
```

The environments are Linux x86_64 only. Stage 3B and Stage 5 pin the versions
their runs used: Warp 1.20.0 (the `+cu12` release wheel from GitHub),
MuJoCo and MuJoCo-Warp 4.1.0, and numpy 2.5.5. Stage 5 also pins PyTorch
2.9.1 (CPU build) and Python 3.12.15, and its tests check the running
interpreter against those pins. Stage 4's environment holds only its
orchestrator: each Warp and MuJoCo-Warp version it compares runs in a separate
venv on the measurement host.

These are development environments. They are not the environments that
produced the results. Stage 3B ran in the container image described by
`contracts/navprobe-cu128-phase1-image-spec.json` (Python 3.12.3), and Stage 4
and Stage 5 ran in venvs recorded in their run archives.

Some tests read run archives or staged venvs that exist only on the machines
that produced them, and skip elsewhere: 1 in Stage 3B, 6 in Stage 4 and 1 in
Stage 5.

## Status

| Stage | State |
|---|---|
| 3B | V100 (`sm_70`), A30 (`sm_80`) and L40S (`sm_89`) measured. The A100 run is queued on HPC3. |
| 4 | Complete. |
| 5 | Complete. |

## Commits that produced results

| Stage | Commit | Role |
|---|---|---|
| 3B | `80fe5d1cddeb0135315aa0b0d05fc6f1074d390b` | Phase 0 image build (`contracts/navprobe-cu128-image-spec.json`) |
| 3B | `5547db7618f35102dcf32df385628923e191b17d` | Phase 1 image build, v3-a5r2 isolated prewarm (`contracts/navprobe-cu128-phase1-image-spec.json`) |
| 3B | `920e08114d779a459650b96631801b7a3d1d64ba` | Phase 1 image spec pinned to `5547db76` |
| 4 | `d7c14144f4aa62ec95528017604ed7636d97e8c0` | Stage 4 execution and archive verifiers |
| 5 | `451a835a513da1ccfcc197a104618e58c4daa0a5` | Stage 5 GPU execution |
| 5 | `29f83bf68535aafc7ca285b0763c201215c795ce` | CPU-only comparator repair |
| 5 | `6fa5193c4420c0c9ebae1564203cab7e4287e4c5` | Tests for the comparator repair over archived v6 counterexamples |

To reproduce a result, check out its commit, not `main`.

## Known issues

- `mypy` reports 23 errors in Stage 3B, in `src/` and `tests/`, all present
  before the repositories were merged. They will be fixed after the A100 run
  finishes, because that run executes this source.
- `tests/test_phase0_contract.py` imports the `hpc3` package from a fixed path
  in a private repository, so it fails on machines without that checkout.

## Scope of the results

The findings cover simulation reproducibility only. They make no claim about
sim-to-real transfer, and they keep within-stack repeatability separate from
cross-version, cross-driver and cross-architecture bitwise equality.
