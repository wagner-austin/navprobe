"""Fail-closed Stage 3A preflight gate auditor (v6): shared key universe, helper validators, and XML integrity checks."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Literal

from stage3_pkg.artifact_schemas import (
    CellKey,
    cell_key_str as _cell_key_str,
    expected_n64_preflight_keys,
    expected_small_preflight_keys,
)
from stage3_pkg.comparator import compare_traces_bitwise
from stage3_pkg.gate_validators import (
    EXPECTED_TRACK31_SUMMARIES,
    validate_small_preflight_gate_manifest,
    verify_composite_record,
    verify_record_integrity,
    verify_t350_audit_record,
    verify_track31_summary,
    verify_wheel_fault_record,
)
from stage3_pkg.provenance import sha256_file, verify_approved_package_and_closure
from stage3_pkg.schema import (
    REQUIRED_PACKAGES,
    ApprovedPackagePins,
    BitwiseComparisonRecord,
    CompositeSyntheticTestRecord,
    RolloutRecord,
    SceneId,
    SmallPreflightGateManifest,
    T350ContinuationAuditRecord,
    WheelObserverFaultRecord,
)

__all__ = [
    "CellKey",
    "_cell_key_str",
    "_verify_helper_prerequisites",
    "_verify_record_integrity",
    "expected_n64_preflight_keys",
    "expected_small_preflight_keys",
    "run_preflight_comparisons",
]

def _paths_for(base_dir: pathlib.Path, rec: RolloutRecord) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    return base_dir / rec.trace_npz_rel, base_dir / rec.inputs_npz_rel, base_dir / rec.ctrl_npy_rel


def _verify_record_integrity(
    base_dir: pathlib.Path,
    rec: RolloutRecord,
    approved_pins: ApprovedPackagePins,
    root_dir: pathlib.Path | None = None,
    *,
    require_xml_recompute: bool = True,
) -> list[str]:
    return verify_record_integrity(
        base_dir, rec, approved_pins, root_dir=root_dir, require_xml_recompute=require_xml_recompute
    )


def _verify_helper_prerequisites(
    preflight_dir: pathlib.Path,
    pins: ApprovedPackagePins,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], str, str, list[str]]:
    errs: list[str] = []
    wheel_shas: dict[str, str] = {}
    comp_shas: dict[str, str] = {}
    t31_shas: dict[str, str] = {}
    t350_audit_sha = ""
    t350_ckpt_sha = ""

    for h in ("diphtheria", "demure", "lavender"):
        matches = sorted(preflight_dir.rglob(f"wheel_observer_fault_{h}.json"))
        if len(matches) != 1:
            errs.append(f"missing_or_dup_wheel_fault:{h}:{len(matches)}")
            continue
        wrec = WheelObserverFaultRecord.model_validate_json(matches[0].read_text(encoding="utf-8"))
        w_errs = verify_wheel_fault_record(wrec, pins, expected_host=h)
        errs.extend(w_errs)
        if not w_errs:
            wheel_shas[h] = sha256_file(matches[0])

    for h in ("diphtheria", "demure"):
        matches = sorted(preflight_dir.rglob(f"composite_6comp_{h}.json"))
        if len(matches) != 1:
            errs.append(f"missing_or_dup_composite:{h}:{len(matches)}")
            continue
        crec = CompositeSyntheticTestRecord.model_validate_json(matches[0].read_text(encoding="utf-8"))
        c_errs = verify_composite_record(crec, matches[0], h, pins)
        errs.extend(c_errs)
        if not c_errs:
            comp_shas[h] = sha256_file(matches[0])

    for stem in EXPECTED_TRACK31_SUMMARIES:
        matches = sorted(preflight_dir.rglob(stem))
        if len(matches) != 1:
            errs.append(f"missing_or_dup_track31:{stem}:{len(matches)}")
            continue
        td = json.loads(matches[0].read_text(encoding="utf-8"))
        t_errs = verify_track31_summary(td, matches[0], pins)
        errs.extend(t_errs)
        if not t_errs:
            t31_shas[stem] = sha256_file(matches[0])

    t350_matches = sorted(preflight_dir.rglob("t350_continuation_audit.json"))
    if len(t350_matches) != 1:
        errs.append(f"missing_or_dup_t350_audit:{len(t350_matches)}")
    else:
        trec = T350ContinuationAuditRecord.model_validate_json(t350_matches[0].read_text(encoding="utf-8"))
        a_errs = verify_t350_audit_record(trec, t350_matches[0], pins)
        errs.extend(a_errs)
        if not a_errs:
            t350_audit_sha = sha256_file(t350_matches[0])
            t350_ckpt_sha = trec.ckpt_sha256

    return wheel_shas, comp_shas, t31_shas, t350_audit_sha, t350_ckpt_sha, errs


def run_preflight_comparisons(
    preflight_dir: pathlib.Path,
    out_json: pathlib.Path,
    root_dir: pathlib.Path,
    expect_phase: Literal["small", "full-preflight"] = "small",
) -> dict[str, object]:
    pins = verify_approved_package_and_closure(root_dir, host="ziggurat", so_path=None)

    idx: dict[CellKey, tuple[pathlib.Path, RolloutRecord]] = {}
    rollout_shas: dict[str, str] = {}
    duplicate_keys: list[list[object]] = []
    integrity_errors: dict[str, list[str]] = {}
    for p in sorted(preflight_dir.rglob("*_record.json")):
        rec = RolloutRecord.model_validate_json(p.read_text(encoding="utf-8"))
        h = rec.host.split(".")[0]
        key: CellKey = (h, rec.scene, rec.window_label, rec.det_mode, rec.variant, rec.nworld, rec.perm is not None, rec.rep)
        if key in idx:
            duplicate_keys.append(list(key))
            continue
        idx[key] = (p.parent, rec)
        k_str = _cell_key_str(key)
        rollout_shas[k_str] = sha256_file(p)
        errs = verify_record_integrity(p.parent, rec, pins, root_dir=root_dir)
        if errs:
            integrity_errors[k_str] = errs

    expected_keys = expected_small_preflight_keys()
    if expect_phase == "full-preflight":
        expected_keys.extend(expected_n64_preflight_keys())
    missing_cells = [list(k) for k in expected_keys if k not in idx]

    wheel_shas, comp_shas, t31_shas, t350_audit_sha, t350_ckpt_sha, prereq_errors = _verify_helper_prerequisites(
        preflight_dir, pins
    )

    comps: list[BitwiseComparisonRecord] = []
    missing_cmps: list[str] = []
    provenance_errors: list[str] = []

    def require_cmp(
        label: str,
        ka: CellKey,
        kb: CellKey,
        scene: SceneId,
        expected_steps: int,
        env_ids: tuple[int, ...] | None = None,
        kind: Literal["determinism_check", "control_mode_diff_diagnostic"] = "determinism_check",
        require_same_driver_pins: bool = False,
    ) -> None:
        if ka not in idx or kb not in idx:
            missing_cmps.append(label)
            return
        da, ra = idx[ka]
        db, rb = idx[kb]
        if (
            ra.xml_sha256 != rb.xml_sha256
            or ra.scene_closure_sha256 != rb.scene_closure_sha256
            or ra.model_options_sha256 != rb.model_options_sha256
            or ra.harness_source_sha256 != rb.harness_source_sha256
            or ra.contract_sha256 != rb.contract_sha256
            or ra.nconmax != rb.nconmax
            or ra.njmax != rb.njmax
        ):
            provenance_errors.append(f"{label}:provenance_or_capacity_mismatch")
        if require_same_driver_pins:
            if ra.driver_version != rb.driver_version:
                provenance_errors.append(f"{label}:driver_mismatch:{ra.driver_version}_vs_{rb.driver_version}")
            if ra.cuda_toolkit_version != rb.cuda_toolkit_version:
                provenance_errors.append(f"{label}:cuda_toolkit_mismatch:{ra.cuda_toolkit_version}_vs_{rb.cuda_toolkit_version}")
            if ra.python_version != rb.python_version:
                provenance_errors.append(f"{label}:python_mismatch:{ra.python_version}_vs_{rb.python_version}")
            for pkg in REQUIRED_PACKAGES:
                if ra.installed_packages.get(pkg) != rb.installed_packages.get(pkg):
                    provenance_errors.append(f"{label}:pkg_mismatch:{pkg}")
        ta, ia, ca = _paths_for(da, ra)
        tb, ib, cb = _paths_for(db, rb)
        comps.append(
            compare_traces_bitwise(
                label, ta, tb, ia, ib, ca, cb,
                env_ids=env_ids, comparison_kind=kind, expected_scene=scene, expected_steps=expected_steps,
            )
        )

    small_sw: list[tuple[SceneId, str, int]] = [
        ("sharpa_wave", "s0_600", 600),
        ("unitree_g1_with_hands", "amp0.3_s0_100", 100),
    ]
    for scene, win, steps in small_sw:
        for host in ("diphtheria", "demure"):
            for n in (1, 9):
                require_cmp(f"variant_{host}_{scene}_{win}_n{n}_W_vs_U", (host, scene, win, "ALL", "W", n, False, 0), (host, scene, win, "ALL", "U", n, False, 0), scene, steps)
                require_cmp(f"variant_{host}_{scene}_{win}_n{n}_W_vs_PR", (host, scene, win, "ALL", "W", n, False, 0), (host, scene, win, "ALL", "PR", n, False, 0), scene, steps)
                require_cmp(
                    f"control_mode_diff_NONE_vs_ALL_{host}_{scene}_{win}_n{n}_W",
                    (host, scene, win, "ALL", "W", n, False, 0), (host, scene, win, "NONE", "W", n, False, 0),
                    scene, steps, kind="control_mode_diff_diagnostic",
                )
            for v in ("W", "U", "PR"):
                require_cmp(f"batch_{host}_{scene}_{win}_{v}_n1_vs_n9_env0", (host, scene, win, "ALL", v, 1, False, 0), (host, scene, win, "ALL", v, 9, False, 0), scene, steps, env_ids=(0,))
            for v in ("W", "PR"):
                require_cmp(f"perm_{host}_{scene}_{win}_{v}_n9_all9", (host, scene, win, "ALL", v, 9, False, 0), (host, scene, win, "ALL", v, 9, True, 0), scene, steps)
        require_cmp(
            f"control_mode_diff_NONE_vs_ALL_lavender_{scene}_{win}_n1_W",
            ("lavender", scene, win, "ALL", "W", 1, False, 0), ("lavender", scene, win, "NONE", "W", 1, False, 0),
            scene, steps, kind="control_mode_diff_diagnostic",
        )
        for n in (1, 9):
            for v in ("W", "U", "PR"):
                require_cmp(f"hw_driver_demure_vs_diphtheria_{scene}_{win}_{v}_n{n}", ("diphtheria", scene, win, "ALL", v, n, False, 0), ("demure", scene, win, "ALL", v, n, False, 0), scene, steps)
        require_cmp(
            f"same_driver_arch_lavender_sm75_vs_diphtheria_sm86_{scene}_{win}_W_n1",
            ("diphtheria", scene, win, "ALL", "W", 1, False, 0), ("lavender", scene, win, "ALL", "W", 1, False, 0),
            scene, steps, require_same_driver_pins=True,
        )

    if expect_phase == "full-preflight":
        n64_sw: list[tuple[SceneId, str, int]] = [
            ("sharpa_wave", "t350_400", 50),
            ("unitree_g1_with_hands", "amp0.3_s0_50", 50),
        ]
        for scene, win, steps in n64_sw:
            for host in ("diphtheria", "demure"):
                require_cmp(f"variant_{host}_{scene}_{win}_n64_W_vs_U", (host, scene, win, "ALL", "W", 64, False, 0), (host, scene, win, "ALL", "U", 64, False, 0), scene, steps)
                require_cmp(f"variant_{host}_{scene}_{win}_n64_W_vs_PR", (host, scene, win, "ALL", "W", 64, False, 0), (host, scene, win, "ALL", "PR", 64, False, 0), scene, steps)
            for v in ("W", "U", "PR"):
                require_cmp(f"hw_driver_demure_vs_diphtheria_{scene}_{win}_{v}_n64", ("diphtheria", scene, win, "ALL", v, 64, False, 0), ("demure", scene, win, "ALL", v, 64, False, 0), scene, steps)

    det_cmps = [c for c in comps if c.comparison_kind == "determinism_check"]
    all_det_valid = len(det_cmps) > 0 and all(c.valid_match for c in det_cmps)
    provisional_gate = SmallPreflightGateManifest(
        expect_phase=expect_phase,
        harness_source_sha256=pins.harness_source_sha256,
        contract_sha256=pins.contract_sha256,
        package_manifest_sha256=pins.package_manifest_sha256,
        scene_closure_sha256=pins.scene_closure_sha256,
        expected_cell_count=len(expected_keys),
        unique_rollout_count=len(idx),
        duplicate_key_count=len(duplicate_keys),
        missing_expected_cell_count=len(missing_cells),
        record_integrity_error_count=len(integrity_errors),
        provenance_error_count=len(provenance_errors),
        prerequisite_error_count=len(prereq_errors),
        missing_comparison_count=len(missing_cmps),
        comparison_count=len(comps),
        wheel_observer_fault_shas=wheel_shas,
        composite_6comp_shas=comp_shas,
        track31_summary_shas=t31_shas,
        t350_audit_sha256=t350_audit_sha,
        t350_ckpt_sha256=t350_ckpt_sha,
        rollout_record_shas=rollout_shas,
        all_determinism_comparisons_valid_match=all_det_valid,
        overall_passed=True,
    )
    gate_errs = validate_small_preflight_gate_manifest(provisional_gate, pins, expected_phase=expect_phase)
    overall_passed = len(gate_errs) == 0
    gate_manifest = provisional_gate.model_copy(update={"overall_passed": overall_passed})

    gate_path = out_json.with_name(f"{out_json.stem}_gate_manifest.json")
    gate_path.write_text(gate_manifest.model_dump_json(indent=2), encoding="utf-8")

    summary: dict[str, object] = {
        "gate_manifest": gate_manifest.model_dump(),
        "gate_manifest_rel": gate_path.name,
        "gate_validation_errors": gate_errs,
        "duplicate_keys": duplicate_keys,
        "missing_expected_cells": missing_cells,
        "record_integrity_errors": integrity_errors,
        "provenance_errors": provenance_errors,
        "prerequisite_errors": prereq_errors,
        "missing_comparisons": missing_cmps,
        "comparisons": [c.model_dump() for c in comps],
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preflight-dir", type=pathlib.Path, required=True)
    p.add_argument("--out-json", type=pathlib.Path, required=True)
    p.add_argument("--root-dir", type=pathlib.Path, default=pathlib.Path("/home/corvis/scratch/navprobe-stage3"))
    p.add_argument("--expect-phase", choices=["small", "full-preflight"], default="small")
    args = p.parse_args()
    res = run_preflight_comparisons(args.preflight_dir, args.out_json, root_dir=args.root_dir, expect_phase=args.expect_phase)
    gm = res["gate_manifest"]
    print(json.dumps(gm, indent=2))
    if not isinstance(gm, dict) or gm.get("overall_passed") is not True:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
