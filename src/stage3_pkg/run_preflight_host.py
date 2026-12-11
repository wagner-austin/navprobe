"""Phase A bounded preflight orchestrator (v4): immediate per-variant gates, typed artifact-bound small gate before n64."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

from stage3_pkg.comparator import compare_traces_bitwise
from stage3_pkg.gate_validators import validate_small_preflight_gate_manifest, verify_t350_audit_record
from stage3_pkg.provenance import sha256_file, verify_approved_package_and_closure
from stage3_pkg.schema import SceneId, SmallPreflightGateManifest, T350ContinuationAuditRecord

ROOT = pathlib.Path("/home/corvis/scratch/navprobe-stage3")
PY = str(ROOT / ".venv/bin/python")
SO_MAP = {
    "diphtheria": str(ROOT / "build/libwarp_det_overlay.so"),
    "demure": str(ROOT / "build/libwarp_det_overlay.so"),
}


class _ManifestLogger:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.entries: list[dict[str, object]] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._flush()

    def record(self, entry: dict[str, object]) -> None:
        self.entries.append(entry)
        self._flush()

    def _flush(self) -> None:
        self.path.write_text(json.dumps({"jobs": self.entries}, indent=2), encoding="utf-8")


def run_cmd(args: list[str], log: _ManifestLogger, job_id: str, timeout_s: int = 600, host: str = "") -> None:
    print(f"\n>>> [{job_id}] RUN ({timeout_s}s): {' '.join(args)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    if host == "demure":
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"/run/opengl-driver/lib:{cur_ld}" if cur_ld else "/run/opengl-driver/lib"
    t0 = time.perf_counter()
    try:
        res = subprocess.run(args, cwd=str(ROOT), env=env, timeout=timeout_s, check=False)
        elapsed = round(time.perf_counter() - t0, 3)
        status = "ok" if res.returncode == 0 else ("physics_failed" if res.returncode == 3 else "fatal_failed")
        log.record({"job_id": job_id, "status": status, "returncode": res.returncode, "elapsed_s": elapsed, "cmd": args})
        if res.returncode != 0:
            raise RuntimeError(f"Job {job_id} failed closed (status={status}, rc={res.returncode})")
    except subprocess.TimeoutExpired:
        elapsed = round(time.perf_counter() - t0, 3)
        log.record({"job_id": job_id, "status": "timeout", "returncode": -1, "elapsed_s": elapsed, "cmd": args})
        raise RuntimeError(f"Job {job_id} timed out after {timeout_s}s") from None


def _assert_pair_equal(
    out_dir: pathlib.Path,
    stem_a: str,
    stem_b: str,
    label: str,
    log: _ManifestLogger,
    expected_scene: SceneId,
    expected_steps: int,
    env_ids: tuple[int, ...] | None = None,
) -> None:
    cmp_rec = compare_traces_bitwise(
        label=label,
        trace_a_path=out_dir / f"{stem_a}_trace.npz",
        trace_b_path=out_dir / f"{stem_b}_trace.npz",
        inputs_a_path=out_dir / f"{stem_a}_inputs.npz",
        inputs_b_path=out_dir / f"{stem_b}_inputs.npz",
        ctrl_a_path=out_dir / f"{stem_a}_ctrl.npy",
        ctrl_b_path=out_dir / f"{stem_b}_ctrl.npy",
        env_ids=env_ids,
        expected_scene=expected_scene,
        expected_steps=expected_steps,
    )
    log.record(
        {
            "job_id": f"gate:{label}",
            "status": "ok" if cmp_rec.valid_match else "parity_failed",
            "byte_match": cmp_rec.byte_match,
            "contacts_match": cmp_rec.contacts_match,
            "valid_match": cmp_rec.valid_match,
            "total_bit_diffs": cmp_rec.total_bit_diffs,
            "rejection_reasons": list(cmp_rec.rejection_reasons),
        }
    )
    print(f"  [GATE {label}] valid_match={cmp_rec.valid_match} diffs={cmp_rec.total_bit_diffs}", flush=True)
    if not cmp_rec.valid_match:
        raise RuntimeError(f"Incremental parity gate FAILED for {label}: {cmp_rec.model_dump_json()}")


def run_lavender(out_dir: pathlib.Path, log: _ManifestLogger) -> None:
    run_cmd([
        PY, "-m", "stage3_pkg.runner", "--mode", "test-wheel-observer",
        "--out-dir", str(out_dir / "synthetic"),
    ], log, "lavender_wheel_observer_fault")
    for scene, steps, amp_args in [
        ("sharpa_wave", 600, []),
        ("unitree_g1_with_hands", 100, ["--amp", "0.3"]),
    ]:
        for det in ("ALL", "NONE"):
            run_cmd([
                PY, "-m", "stage3_pkg.runner", "--mode", "rollout",
                "--out-dir", str(out_dir / "small"),
                "--scene", scene, "--det-mode", det, "--variant", "W",
                "--nworld", "1", "--steps", str(steps), *amp_args,
            ], log, f"lavender_{scene}_{det}_W_n1")


def run_small_sm86(host: str, out_dir: pathlib.Path, log: _ManifestLogger, run_track31: bool, make_t350: bool) -> None:
    so = SO_MAP[host]
    run_cmd([
        PY, "-m", "stage3_pkg.runner", "--mode", "test-wheel-observer",
        "--out-dir", str(out_dir / "synthetic"),
    ], log, f"{host}_wheel_observer_fault", host=host)
    run_cmd([
        PY, "-m", "stage3_pkg.runner", "--mode", "test-composite",
        "--out-dir", str(out_dir / "synthetic"), "--so-path", so,
    ], log, f"{host}_composite_6comp", host=host)

    small_dir = out_dir / "small"
    scenes_cfg: list[tuple[SceneId, str, int, list[str]]] = [
        ("sharpa_wave", "s0_600", 600, []),
        ("unitree_g1_with_hands", "amp0.3_s0_100", 100, ["--amp", "0.3"]),
    ]
    for scene, win, steps, amp_args in scenes_cfg:
        # n=1: W -> U -> immediate W==U gate -> PR -> immediate W==PR gate -> NONE
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "W", "--nworld", "1", "--steps", str(steps), *amp_args,
        ], log, f"{host}_{scene}_ALL_W_n1", host=host)
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "U", "--nworld", "1", "--steps", str(steps), *amp_args, "--so-path", so,
        ], log, f"{host}_{scene}_ALL_U_n1", host=host)
        _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_W_n1_id_r0", f"{scene}_{win}_ALL_U_n1_id_r0", f"{scene}_n1_W_vs_U", log, scene, steps)
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "PR", "--nworld", "1", "--steps", str(steps), *amp_args, "--so-path", so,
        ], log, f"{host}_{scene}_ALL_PR_n1", host=host)
        _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_W_n1_id_r0", f"{scene}_{win}_ALL_PR_n1_id_r0", f"{scene}_n1_W_vs_PR", log, scene, steps)
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "NONE", "--variant", "W", "--nworld", "1", "--steps", str(steps), *amp_args,
        ], log, f"{host}_{scene}_NONE_W_n1", host=host)

        # R3/R4: Generate & audit t=350 ONLY AFTER canonical sharpa_wave n=1 passes!
        if make_t350 and scene == "sharpa_wave":
            run_cmd([
                PY, "-m", "stage3_pkg.runner", "--mode", "make-t350", "--out-dir", str(out_dir / "t350"),
            ], log, f"{host}_make_t350", host=host)

        # n=9: W -> immediate batch n1==n9 gate -> U -> immediate W==U gate -> PR -> immediate W==PR gate -> NONE
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "W", "--nworld", "9", "--steps", str(steps), *amp_args,
        ], log, f"{host}_{scene}_ALL_W_n9", host=host)
        _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_W_n1_id_r0", f"{scene}_{win}_ALL_W_n9_id_r0", f"{scene}_batch_n1_vs_n9_W", log, scene, steps, env_ids=(0,))
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "U", "--nworld", "9", "--steps", str(steps), *amp_args, "--so-path", so,
        ], log, f"{host}_{scene}_ALL_U_n9", host=host)
        _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_W_n9_id_r0", f"{scene}_{win}_ALL_U_n9_id_r0", f"{scene}_n9_W_vs_U", log, scene, steps)
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "ALL", "--variant", "PR", "--nworld", "9", "--steps", str(steps), *amp_args, "--so-path", so,
        ], log, f"{host}_{scene}_ALL_PR_n9", host=host)
        _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_W_n9_id_r0", f"{scene}_{win}_ALL_PR_n9_id_r0", f"{scene}_n9_W_vs_PR", log, scene, steps)
        run_cmd([
            PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
            "--scene", scene, "--det-mode", "NONE", "--variant", "W", "--nworld", "9", "--steps", str(steps), *amp_args,
        ], log, f"{host}_{scene}_NONE_W_n9", host=host)

        for v in ("W", "PR"):
            so_args = [] if v == "W" else ["--so-path", so]
            run_cmd([
                PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(small_dir),
                "--scene", scene, "--det-mode", "ALL", "--variant", v, "--nworld", "9", "--steps", str(steps), "--perm-n9", *amp_args, *so_args,
            ], log, f"{host}_{scene}_ALL_{v}_n9_perm", host=host)
            _assert_pair_equal(small_dir, f"{scene}_{win}_ALL_{v}_n9_id_r0", f"{scene}_{win}_ALL_{v}_n9_perm_r0", f"{scene}_perm_n9_{v}", log, scene, steps)

        if run_track31:
            for n in (1, 9):
                run_cmd([
                    PY, "-m", "stage3_pkg.runner", "--mode", "observe-track31",
                    "--out-dir", str(out_dir / "track31"),
                    "--scene", scene, "--nworld", str(n), "--steps", str(steps),
                    "--so-path", so, *amp_args,
                ], log, f"{host}_track31_{scene}_n{n}", timeout_s=900, host=host)


def run_n64_sm86(
    host: str,
    out_dir: pathlib.Path,
    t350_ckpt: pathlib.Path,
    small_gate_manifest_json: pathlib.Path,
    log: _ManifestLogger,
    root_dir: pathlib.Path = ROOT,
) -> None:
    """Strictly verify typed artifact-bound SmallPreflightGateManifest + approved pins + checkpoint before any n=64 launch."""
    so = pathlib.Path(SO_MAP[host])
    pins = verify_approved_package_and_closure(root_dir, host, so_path=so)

    if not small_gate_manifest_json.exists():
        raise FileNotFoundError(f"Refusing n=64 without SmallPreflightGateManifest: {small_gate_manifest_json}")
    gate = SmallPreflightGateManifest.model_validate_json(small_gate_manifest_json.read_text(encoding="utf-8"))
    gate_errs = validate_small_preflight_gate_manifest(gate, pins, expected_phase="small")
    if gate_errs:
        raise RuntimeError(f"Refusing n=64: small-cell gate validation failed: {gate_errs}")

    if not t350_ckpt.exists():
        raise FileNotFoundError(f"Refusing n=64: checkpoint missing: {t350_ckpt}")
    if sha256_file(t350_ckpt) != gate.t350_ckpt_sha256:
        raise RuntimeError("Refusing n=64: checkpoint SHA does not match approved small-cell gate manifest")
    audit_path = t350_ckpt.parent / "t350_continuation_audit.json"
    if not audit_path.exists() or sha256_file(audit_path) != gate.t350_audit_sha256:
        raise RuntimeError("Refusing n=64: checkpoint producer audit missing or SHA mismatch vs gate manifest")
    audit = T350ContinuationAuditRecord.model_validate_json(audit_path.read_text(encoding="utf-8"))
    audit_errs = verify_t350_audit_record(audit, audit_path, pins)
    if audit_errs or audit.ckpt_sha256 != gate.t350_ckpt_sha256:
        raise RuntimeError(f"Refusing n=64: checkpoint producer audit failed component verification: {audit_errs}")

    log.record({"job_id": "prerequisite_small_gate", "status": "ok", "gate_sha256": sha256_file(small_gate_manifest_json), "t350_ckpt_sha256": gate.t350_ckpt_sha256})

    n64_dir = out_dir / "n64"
    # Sharpa t=350..400: W -> U -> immediate gate -> PR -> immediate gate
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "sharpa_wave", "--det-mode", "ALL", "--variant", "W", "--nworld", "64", "--steps", "50", "--from-t350", str(t350_ckpt)], log, f"{host}_sharpa_n64_ALL_W", host=host)
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "sharpa_wave", "--det-mode", "ALL", "--variant", "U", "--nworld", "64", "--steps", "50", "--from-t350", str(t350_ckpt), "--so-path", str(so)], log, f"{host}_sharpa_n64_ALL_U", host=host)
    _assert_pair_equal(n64_dir, "sharpa_wave_t350_400_ALL_W_n64_id_r0", "sharpa_wave_t350_400_ALL_U_n64_id_r0", "sharpa_n64_W_vs_U", log, "sharpa_wave", 50)
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "sharpa_wave", "--det-mode", "ALL", "--variant", "PR", "--nworld", "64", "--steps", "50", "--from-t350", str(t350_ckpt), "--so-path", str(so)], log, f"{host}_sharpa_n64_ALL_PR", host=host)
    _assert_pair_equal(n64_dir, "sharpa_wave_t350_400_ALL_W_n64_id_r0", "sharpa_wave_t350_400_ALL_PR_n64_id_r0", "sharpa_n64_W_vs_PR", log, "sharpa_wave", 50)

    # G1 amp=0.3 s=0..50: W -> U -> immediate gate -> PR -> immediate gate
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "unitree_g1_with_hands", "--det-mode", "ALL", "--variant", "W", "--nworld", "64", "--steps", "50", "--amp", "0.3"], log, f"{host}_g1_n64_ALL_W", host=host)
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "unitree_g1_with_hands", "--det-mode", "ALL", "--variant", "U", "--nworld", "64", "--steps", "50", "--amp", "0.3", "--so-path", str(so)], log, f"{host}_g1_n64_ALL_U", host=host)
    _assert_pair_equal(n64_dir, "unitree_g1_with_hands_amp0.3_s0_50_ALL_W_n64_id_r0", "unitree_g1_with_hands_amp0.3_s0_50_ALL_U_n64_id_r0", "g1_n64_W_vs_U", log, "unitree_g1_with_hands", 50)
    run_cmd([PY, "-m", "stage3_pkg.runner", "--mode", "rollout", "--out-dir", str(n64_dir), "--scene", "unitree_g1_with_hands", "--det-mode", "ALL", "--variant", "PR", "--nworld", "64", "--steps", "50", "--amp", "0.3", "--so-path", str(so)], log, f"{host}_g1_n64_ALL_PR", host=host)
    _assert_pair_equal(n64_dir, "unitree_g1_with_hands_amp0.3_s0_50_ALL_W_n64_id_r0", "unitree_g1_with_hands_amp0.3_s0_50_ALL_PR_n64_id_r0", "g1_n64_W_vs_PR", log, "unitree_g1_with_hands", 50)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, choices=["lavender", "small", "n64"])
    p.add_argument("--host", required=True, choices=["diphtheria", "demure", "lavender"])
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    p.add_argument("--track31", action="store_true")
    p.add_argument("--make-t350", action="store_true")
    p.add_argument("--t350-ckpt", type=pathlib.Path, default=None)
    p.add_argument("--small-gate-json", type=pathlib.Path, default=None)
    args = p.parse_args()

    log = _ManifestLogger(args.out_dir / f"preflight_host_manifest_{args.host}_{args.phase}.json")
    try:
        if args.phase == "lavender":
            run_lavender(args.out_dir, log)
        elif args.phase == "small":
            run_small_sm86(args.host, args.out_dir, log, run_track31=args.track31, make_t350=args.make_t350)
        else:
            assert args.t350_ckpt is not None and args.small_gate_json is not None
            run_n64_sm86(args.host, args.out_dir, args.t350_ckpt, args.small_gate_json, log)
    except Exception as exc:
        log.record({"job_id": "terminal_exception", "status": "exception", "error_type": type(exc).__name__, "message": str(exc)})
        raise
    print("\n=== PHASE COMPLETED OK ===", flush=True)


if __name__ == "__main__":
    main()
