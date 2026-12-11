"""Stage 3A Phase B host orchestrator (v7_1): immediate stop-on-first-divergence, immutable outputs, artifact-bound gates."""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys

from stage3_pkg.phase_b_schema import (
    EXPECTED_TIMING_WINDOW,
    PHASE_B_CUPTI_COUNTS,
    PHASE_B_OBSERVE_VARIANTS,
    PHASE_B_TIMING_BLOCKS,
    PHASE_B_TIMING_SEED,
    PHASE_B_TIMING_SIZES,
    TimingVariantId,
    build_randomized_block_schedule,
    parse_timing_variant,
)
from stage3_pkg.phase_b_validate import verify_phase_b_gate_manifest
from stage3_pkg.provenance import verify_approved_package_and_closure
from stage3_pkg.run_preflight_host import PY, ROOT, SO_MAP, _assert_pair_equal, _ManifestLogger, run_cmd
from stage3_pkg.schema import ApprovedPackagePins, SceneId


class _ImmutableManifestLogger(_ManifestLogger):
    """Manifest logger that refuses to overwrite an existing manifest file."""

    def __init__(self, path: pathlib.Path) -> None:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing Phase B manifest: {path}")
        self.path = path
        self.entries: list[dict[str, object]] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush()

    def _flush(self) -> None:
        self.path.write_text(json.dumps({"jobs": self.entries}, indent=2), encoding="utf-8")


def _refuse_if_exists(path: pathlib.Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase B output: {path}")


def _preflight_json_for(
    n64_dir: pathlib.Path,
    large_dir: pathlib.Path,
    scene: SceneId,
    nworld: int,
    timing_variant: TimingVariantId,
) -> pathlib.Path | None:
    if timing_variant == "NONE_W":
        return None
    _det, var = parse_timing_variant(timing_variant)
    win = EXPECTED_TIMING_WINDOW[scene]
    stem = f"{scene}_{win}_ALL_{var}_n{nworld}_id_r0_record.json"
    base = n64_dir if nworld == 64 else large_dir
    return base / stem


def _scene_window_args(scene: SceneId, t350_ckpt: pathlib.Path) -> tuple[list[str], int]:
    if scene == "sharpa_wave":
        return ["--from-t350", str(t350_ckpt)], 50
    return ["--amp", "0.3"], 50


def run_track31_amp0(host: str, out_dir: pathlib.Path, log: _ManifestLogger) -> None:
    if host != "diphtheria":
        raise RuntimeError(f"track31-amp0 is pinned to diphtheria, got {host}")
    so = SO_MAP[host]
    t31_dir = out_dir / "track31_amp0"
    for n in (1, 9):
        _refuse_if_exists(t31_dir / f"track31_unitree_g1_with_hands_amp0.0_n{n}_s100_summary.json")
        run_cmd(
            [
                PY,
                "-m",
                "stage3_pkg.runner",
                "--mode",
                "observe-track31",
                "--out-dir",
                str(t31_dir),
                "--scene",
                "unitree_g1_with_hands",
                "--nworld",
                str(n),
                "--steps",
                "100",
                "--amp",
                "0.0",
                "--so-path",
                so,
            ],
            log,
            f"track31_g1_amp0.0_n{n}",
            timeout_s=900,
            host=host,
        )


def _run_rollout_checked(
    host: str,
    t32_dir: pathlib.Path,
    scene: SceneId,
    win: str,
    det: str,
    var: str,
    nworld: int,
    steps: int,
    rep: int,
    amp_args: list[str],
    so_path: str | None,
    log: _ManifestLogger,
    job_id: str,
) -> None:
    rec_p = t32_dir / f"{scene}_{win}_{det}_{var}_n{nworld}_id_r{rep}_record.json"
    _refuse_if_exists(rec_p)
    cmd = [
        PY,
        "-m",
        "stage3_pkg.runner",
        "--mode",
        "rollout",
        "--out-dir",
        str(t32_dir),
        "--scene",
        scene,
        "--det-mode",
        det,
        "--variant",
        var,
        "--nworld",
        str(nworld),
        "--steps",
        str(steps),
        "--rep",
        str(rep),
        *amp_args,
    ]
    if so_path is not None:
        cmd.extend(["--so-path", so_path])
    run_cmd(cmd, log, job_id, timeout_s=900, host=host)


def run_track32(host: str, out_dir: pathlib.Path, log: _ManifestLogger) -> None:
    """Run Track 3.2 with IMMEDIATE stop-on-first-divergence gates after every newly comparable ALL cell."""
    t32_dir = out_dir / "track32"
    scenes_cfg: list[tuple[SceneId, int, list[str], str]] = [
        ("sharpa_wave", 600, [], "s0_600"),
        ("unitree_g1_with_hands", 100, ["--amp", "0.3"], "amp0.3_s0_100"),
    ]
    if host == "lavender":
        for scene, steps, amp_args, win in scenes_cfg:
            s_base = f"{scene}_{win}_ALL_W_n1_id"
            for r in (0, 1, 2):
                _run_rollout_checked(
                    host, t32_dir, scene, win, "ALL", "W", 1, steps, r, amp_args, None, log, f"t32_lav_{scene}_ALL_W_n1_r{r}"
                )
                if r > 0:
                    _assert_pair_equal(
                        t32_dir, f"{s_base}_r0", f"{s_base}_r{r}", f"t32_lav_{scene}_n1_r0_vs_r{r}", log, scene, steps
                    )
            for r in (0, 1, 2):
                _run_rollout_checked(
                    host, t32_dir, scene, win, "NONE", "W", 1, steps, r, amp_args, None, log, f"t32_lav_{scene}_NONE_W_n1_r{r}"
                )
        return

    so = SO_MAP[host]
    for scene, steps, amp_args, win in scenes_cfg:
        for n in (1, 9, 33):
            s_base = f"{scene}_{win}_ALL_W_n{n}_id"
            _run_rollout_checked(
                host, t32_dir, scene, win, "ALL", "W", n, steps, 0, amp_args, None, log, f"t32_{host}_{scene}_ALL_W_n{n}_r0"
            )
            if n == 9:
                _assert_pair_equal(
                    t32_dir,
                    f"{scene}_{win}_ALL_W_n1_id_r0",
                    f"{s_base}_r0",
                    f"t32_{host}_{scene}_n1_vs_n9",
                    log,
                    scene,
                    steps,
                    env_ids=(0,),
                )
            elif n == 33:
                _assert_pair_equal(
                    t32_dir,
                    f"{scene}_{win}_ALL_W_n9_id_r0",
                    f"{s_base}_r0",
                    f"t32_{host}_{scene}_n9_vs_n33",
                    log,
                    scene,
                    steps,
                    env_ids=tuple(range(9)),
                )
            for r in (1, 2):
                _run_rollout_checked(
                    host, t32_dir, scene, win, "ALL", "W", n, steps, r, amp_args, None, log, f"t32_{host}_{scene}_ALL_W_n{n}_r{r}"
                )
                _assert_pair_equal(
                    t32_dir, f"{s_base}_r0", f"{s_base}_r{r}", f"t32_{host}_{scene}_n{n}_r0_vs_r{r}", log, scene, steps
                )
            if n == 33:
                for var in ("U", "PR"):
                    _run_rollout_checked(
                        host,
                        t32_dir,
                        scene,
                        win,
                        "ALL",
                        var,
                        33,
                        steps,
                        0,
                        amp_args,
                        so,
                        log,
                        f"t32_{host}_{scene}_ALL_{var}_n33_r0",
                    )
                    _assert_pair_equal(
                        t32_dir,
                        f"{s_base}_r0",
                        f"{scene}_{win}_ALL_{var}_n33_id_r0",
                        f"t32_{host}_{scene}_n33_W_vs_{var}",
                        log,
                        scene,
                        steps,
                    )
            for r in (0, 1, 2):
                _run_rollout_checked(
                    host, t32_dir, scene, win, "NONE", "W", n, steps, r, amp_args, None, log, f"t32_{host}_{scene}_NONE_W_n{n}_r{r}"
                )


def run_preflight_large(host: str, out_dir: pathlib.Path, t350_ckpt: pathlib.Path, log: _ManifestLogger) -> None:
    if host not in SO_MAP:
        raise RuntimeError(f"preflight-large requires sm_86 host, got {host}")
    so = SO_MAP[host]
    pf_dir = out_dir / "preflight_large"
    specs: list[tuple[SceneId, int, str, list[str]]] = [
        ("sharpa_wave", 256, "t350_400", ["--from-t350", str(t350_ckpt)]),
        ("unitree_g1_with_hands", 128, "amp0.3_s0_50", ["--amp", "0.3"]),
    ]
    for scene, n, win, extra in specs:
        for var in ("W", "U", "PR"):
            _refuse_if_exists(pf_dir / f"{scene}_{win}_ALL_{var}_n{n}_id_r0_record.json")
            so_args = ["--so-path", so] if var != "W" else []
            run_cmd(
                [
                    PY,
                    "-m",
                    "stage3_pkg.runner",
                    "--mode",
                    "rollout",
                    "--out-dir",
                    str(pf_dir),
                    "--scene",
                    scene,
                    "--det-mode",
                    "ALL",
                    "--variant",
                    var,
                    "--nworld",
                    str(n),
                    "--steps",
                    "50",
                    *extra,
                    *so_args,
                ],
                log,
                f"pflarge_{host}_{scene}_ALL_{var}_n{n}",
                timeout_s=900,
                host=host,
            )
            if var in ("U", "PR"):
                _assert_pair_equal(
                    pf_dir,
                    f"{scene}_{win}_ALL_W_n{n}_id_r0",
                    f"{scene}_{win}_ALL_{var}_n{n}_id_r0",
                    f"pflarge_{host}_{scene}_n{n}_W_vs_{var}",
                    log,
                    scene,
                    50,
                )


def _selected_scene_sizes(size_filter: str) -> list[tuple[SceneId, int]]:
    out: list[tuple[SceneId, int]] = []
    scenes: tuple[SceneId, ...] = ("sharpa_wave", "unitree_g1_with_hands")
    for scene in scenes:
        n_small, n_large = PHASE_B_TIMING_SIZES[scene]
        if size_filter in ("64", "all"):
            out.append((scene, n_small))
        if size_filter in ("large", "all"):
            out.append((scene, n_large))
    return out


def _gate_for_size(nworld: int, n64_gate: pathlib.Path | None, large_gate: pathlib.Path | None) -> pathlib.Path:
    p = n64_gate if nworld == 64 else large_gate
    if p is None:
        raise ValueError(f"Missing required gate manifest for nworld={nworld}")
    return p


def run_timing_track(
    host: str,
    out_dir: pathlib.Path,
    t350_ckpt: pathlib.Path,
    n64_dir: pathlib.Path,
    large_dir: pathlib.Path,
    n64_gate: pathlib.Path | None,
    large_gate: pathlib.Path | None,
    size_filter: str,
    pins: ApprovedPackagePins,
    log: _ManifestLogger,
) -> None:
    so = SO_MAP[host]
    t_dir = out_dir / "timing"
    selected = _selected_scene_sizes(size_filter)
    for _sc, n in selected:
        verify_phase_b_gate_manifest(_gate_for_size(n, n64_gate, large_gate), n, pins)

    for scene, n in selected:
        win_args, steps = _scene_window_args(scene, t350_ckpt)
        gate_p = _gate_for_size(n, n64_gate, large_gate)
        sched = build_randomized_block_schedule(host, scene, n, blocks=PHASE_B_TIMING_BLOCKS, seed=PHASE_B_TIMING_SEED)
        for b_id, pos, tv in sched:
            pf_rec = _preflight_json_for(n64_dir, large_dir, scene, n, tv)
            out_f = t_dir / f"timing_{host}_{scene}_n{n}_b{b_id:02d}_p{pos}_{tv}.json"
            _refuse_if_exists(out_f)
            cmd = [
                PY,
                "-m",
                "stage3_pkg.timing_trial",
                "--out-file",
                str(out_f),
                "--track",
                "timing",
                "--scene",
                scene,
                "--timing-variant",
                tv,
                "--nworld",
                str(n),
                "--steps",
                str(steps),
                "--gate-manifest",
                str(gate_p),
                "--block-id",
                str(b_id),
                "--order-in-block",
                str(pos),
                "--schedule-seed",
                str(PHASE_B_TIMING_SEED),
                "--rep",
                str(b_id),
                *win_args,
            ]
            if tv in ("ALL_U", "ALL_PR"):
                cmd.extend(["--so-path", so])
            if pf_rec is not None:
                cmd.extend(["--preflight-record", str(pf_rec)])
            run_cmd(cmd, log, f"timing_{host}_{scene}_n{n}_b{b_id:02d}_{tv}", timeout_s=600, host=host)


def run_cupti_or_observe(
    host: str,
    track: str,
    out_dir: pathlib.Path,
    t350_ckpt: pathlib.Path,
    n64_dir: pathlib.Path,
    large_dir: pathlib.Path,
    n64_gate: pathlib.Path | None,
    large_gate: pathlib.Path | None,
    size_filter: str,
    pins: ApprovedPackagePins,
    log: _ManifestLogger,
) -> None:
    so = SO_MAP[host]
    sub_dir = out_dir / track
    selected = _selected_scene_sizes(size_filter)
    for _sc, n in selected:
        verify_phase_b_gate_manifest(_gate_for_size(n, n64_gate, large_gate), n, pins)

    for scene, n in selected:
        win_args, steps = _scene_window_args(scene, t350_ckpt)
        gate_p = _gate_for_size(n, n64_gate, large_gate)
        plan: list[tuple[TimingVariantId, int]] = (
            [(tv, r) for tv, cnt in PHASE_B_CUPTI_COUNTS.items() for r in range(cnt)]
            if track == "cupti"
            else [(tv, 0) for tv in PHASE_B_OBSERVE_VARIANTS]
        )
        for tv, rep in plan:
            pf_rec = _preflight_json_for(n64_dir, large_dir, scene, n, tv)
            assert pf_rec is not None
            out_f = sub_dir / f"{track}_{host}_{scene}_n{n}_{tv}_r{rep}.json"
            _refuse_if_exists(out_f)
            run_cmd(
                [
                    PY,
                    "-m",
                    "stage3_pkg.timing_trial",
                    "--out-file",
                    str(out_f),
                    "--track",
                    track,
                    "--scene",
                    scene,
                    "--timing-variant",
                    tv,
                    "--nworld",
                    str(n),
                    "--steps",
                    str(steps),
                    "--gate-manifest",
                    str(gate_p),
                    "--so-path",
                    so,
                    "--preflight-record",
                    str(pf_rec),
                    "--rep",
                    str(rep),
                    *win_args,
                ],
                log,
                f"{track}_{host}_{scene}_n{n}_{tv}_r{rep}",
                timeout_s=600,
                host=host,
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3A Phase B host orchestrator (v7_1)")
    ap.add_argument(
        "--phase",
        choices=("track31-amp0", "track32", "preflight-large", "timing", "cupti", "observe"),
        required=True,
    )
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--t350-ckpt", type=pathlib.Path, default=None)
    ap.add_argument("--n64-preflight-dir", type=pathlib.Path, default=None)
    ap.add_argument("--large-preflight-dir", type=pathlib.Path, default=None)
    ap.add_argument("--n64-gate-manifest", type=pathlib.Path, default=None)
    ap.add_argument("--large-gate-manifest", type=pathlib.Path, default=None)
    ap.add_argument("--sizes", choices=("64", "large", "all"), default="all")
    args = ap.parse_args()

    host = platform.node().split(".")[0]
    so_p = pathlib.Path(SO_MAP[host]) if host in SO_MAP else None
    pins = verify_approved_package_and_closure(ROOT, host, so_p)
    log = _ImmutableManifestLogger(args.out_dir / f"phase_b_{args.phase}_{host}_manifest.json")

    if args.phase == "track31-amp0":
        run_track31_amp0(host, args.out_dir, log)
    elif args.phase == "track32":
        run_track32(host, args.out_dir, log)
    elif args.phase == "preflight-large":
        if args.t350_ckpt is None:
            raise ValueError("--preflight-large requires --t350-ckpt")
        run_preflight_large(host, args.out_dir, args.t350_ckpt, log)
    elif args.phase == "timing":
        if args.t350_ckpt is None or args.n64_preflight_dir is None or args.large_preflight_dir is None:
            raise ValueError("--timing requires --t350-ckpt, --n64-preflight-dir, and --large-preflight-dir")
        run_timing_track(
            host,
            args.out_dir,
            args.t350_ckpt,
            args.n64_preflight_dir,
            args.large_preflight_dir,
            args.n64_gate_manifest,
            args.large_gate_manifest,
            args.sizes,
            pins,
            log,
        )
    else:
        if args.t350_ckpt is None or args.n64_preflight_dir is None or args.large_preflight_dir is None:
            raise ValueError(f"--{args.phase} requires --t350-ckpt, --n64-preflight-dir, and --large-preflight-dir")
        run_cupti_or_observe(
            host,
            args.phase,
            args.out_dir,
            args.t350_ckpt,
            args.n64_preflight_dir,
            args.large_preflight_dir,
            args.n64_gate_manifest,
            args.large_gate_manifest,
            args.sizes,
            pins,
            log,
        )
    print(f"\nPHASE B [{args.phase}] ON {host} COMPLETED CLEANLY.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
