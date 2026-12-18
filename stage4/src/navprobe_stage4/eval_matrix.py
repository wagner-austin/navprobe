"""Cross-host Stage 4 119-edge matrix evaluator enforcing authoritative contract/source/stack pins and fail-closed exit."""

from __future__ import annotations

import argparse
import json
import pathlib

from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.codegen_schema import (
    CodegenArtifactComparison,
    CodegenAuxiliaryArrayDiff,
    Stage4CodegenEvidence,
)
from navprobe_stage4.contract import load_stage4_contract
from navprobe_stage4.edge_eval import (
    compare_auxiliary_scientific_arrays,
    evaluate_edge_from_loaded,
)
from navprobe_stage4.frozen_inputs import verify_and_load_frozen_input_bundle
from navprobe_stage4.guards import (
    validate_codegen_schedule_and_edges,
    validate_schedule_and_edges,
)
from navprobe_stage4.preflight import (
    extract_expected_stack_pins,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.rollout_io import StrictLoadedTrace
from navprobe_stage4.schema import (
    Stage4CellRecord,
    Stage4EdgeVerdict,
)
from navprobe_stage4.sealed_archive import load_verified_archived_a30_trace
from navprobe_stage4.worker_codegen import (
    compare_codegen_artifacts,
    verify_codegen_compile_recipe_invariance,
)


def evaluate_full_matrix(
    *,
    contract_path: pathlib.Path,
    expected_contract_sha256: str,
    expected_harness_manifest_sha256: str,
    run_artifacts_dir: pathlib.Path,
    archives_root: pathlib.Path,
    assets_root: pathlib.Path,
    out_path: pathlib.Path,
) -> tuple[list[Stage4EdgeVerdict], dict[str, dict[str, int]], bool]:
    """Verify all live cell records/raw NPZs against authoritative pins and evaluate all edges; return (verdicts, summary, all_ok)."""
    contract = load_stage4_contract(contract_path, expected_sha256=expected_contract_sha256)
    cells = list(contract.planned_cells)
    edges = list(contract.planned_edges)
    codegen_spec = contract.cuda_output_path_experiment
    if codegen_spec is not None:
        validate_codegen_schedule_and_edges(cells, edges, codegen_spec)
    else:
        validate_schedule_and_edges(cells, edges)
    cell_by_id = {c.cell_id: c for c in cells}
    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract, c.stack_id) for c in cells}

    # Pre-verify frozen input bundles so qpos0, qvel0, logical_env_ids, and applied_ctrl_seq are checked bit-for-bit
    inputs_by_sha = {}
    for c in cells:
        if c.input_bundle_sha256 not in inputs_by_sha:
            inputs_by_sha[c.input_bundle_sha256] = verify_and_load_frozen_input_bundle(
                assets_root / c.input_bundle_rel, c.input_bundle_sha256,
                scene=c.scene, nworld=c.nworld, steps=c.steps,
            )

    records: dict[str, Stage4CellRecord] = {}
    loaded_live: dict[str, StrictLoadedTrace] = {}
    codegen_evidences: dict[str, Stage4CodegenEvidence] = {}
    for c in cells:
        host_dir = run_artifacts_dir / c.host
        rp = host_dir / f"{c.cell_id}_record.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing cell record for {c.cell_id}: {rp}")
        rec = Stage4CellRecord.model_validate_json(rp.read_text(encoding="utf-8"))
        loaded = verify_live_cell_record_and_artifacts(
            cell=c,
            pins=pins_by_stack[c.stack_id],
            expected_contract_sha256=expected_contract_sha256,
            expected_harness_manifest_sha256=expected_harness_manifest_sha256,
            record=rec,
            cell_dir=host_dir,
            expected_inputs=inputs_by_sha[c.input_bundle_sha256],
            codegen_spec=codegen_spec,
        )
        records[c.cell_id] = rec
        loaded_live[c.cell_id] = loaded
        if codegen_spec is not None and rec.codegen_evidence_rel is not None:
            codegen_evidences[c.cell_id] = Stage4CodegenEvidence.model_validate_json(
                (host_dir / rec.codegen_evidence_rel).read_text(encoding="utf-8")
            )

    # Enforce MANDATORY host preflight receipt + host cache chain + blob integrity + distinct cache_run_id per host!
    hosts_present = sorted({c.host for c in cells})
    host_run_ids: dict[str, str] = {}
    for host_name in hosts_present:
        host_cells = [c for c in cells if c.host == host_name]
        host_run_ids[host_name] = verify_host_cache_chain(
            host_name=host_name,
            host_cells=host_cells,
            records=records,
            host_dir=run_artifacts_dir / host_name,
            expected_contract_sha256=expected_contract_sha256,
        )
    if len(set(host_run_ids.values())) != len(host_run_ids):
        raise ValueError(f"Duplicate cache_run_id across hosts: {host_run_ids}")

    verdicts: list[Stage4EdgeVerdict] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    codegen_aux_diffs: list[CodegenAuxiliaryArrayDiff] = []
    any_failure = False

    for e in edges:
        ca = cell_by_id[e.cell_a]
        ra = records[e.cell_a]
        la = loaded_live[e.cell_a]
        if e.cell_b is not None:
            rb = records[e.cell_b]
            lb = loaded_live[e.cell_b]
            b_label = e.cell_b
            t0_b: str | None = rb.t0_post_restore_eleven_field_sha256
            if codegen_spec is not None:
                if e.stratum == "within_stack_repeatability" and ra.process_uuid == rb.process_uuid:
                    raise ValueError(
                        f"Edge {e.edge_id}: repeat cells {e.cell_a!r} and {e.cell_b!r} share process_uuid {ra.process_uuid!r}"
                    )
                verify_codegen_compile_recipe_invariance(
                    codegen_evidences[e.cell_a],
                    codegen_evidences[e.cell_b],
                    same_arm=(e.stratum == "within_stack_repeatability"),
                )
        else:
            lb, b_label, t0_b = load_verified_archived_a30_trace(edge=e, cell_a=ca, archives_root=archives_root)

        aux_diff: CodegenAuxiliaryArrayDiff | None = None
        if codegen_spec is not None:
            aux_diff = compare_auxiliary_scientific_arrays(
                edge_id=e.edge_id,
                cell_a_id=e.cell_a,
                cell_b_id=b_label,
                scene=ca.scene,
                loaded_a=la,
                loaded_b=lb,
            )
            if aux_diff is not None:
                codegen_aux_diffs.append(aux_diff)

        ev = evaluate_edge_from_loaded(
            edge=e, cell_a=ca, loaded_a=la, loaded_b=lb, cell_b_label=b_label,
            t0_sha_a=ra.t0_post_restore_eleven_field_sha256, t0_sha_b=t0_b,
            strict_scientific_arrays=(codegen_spec is not None),
        )
        verdicts.append(ev)
        if not ev.edge_passed or ev.stop_triggered:
            any_failure = True
        sc = stratum_counts.setdefault(
            e.stratum, {"total": 0, "exact_match": 0, "differed": 0, "passed": 0, "stop_triggered": 0}
        )
        sc["total"] += 1
        edge_is_exact = ev.trace_verdict.exact_match and ev.contact_verdict.matched
        if codegen_spec is not None:
            edge_is_exact = edge_is_exact and (ev.t0_eleven_field_matched is not False) and (aux_diff is None)
        if edge_is_exact:
            sc["exact_match"] += 1
        else:
            sc["differed"] += 1
        if ev.edge_passed:
            sc["passed"] += 1
        if ev.stop_triggered:
            sc["stop_triggered"] += 1

    all_ok = not any_failure
    codegen_comparisons: list[CodegenArtifactComparison] = []
    if codegen_spec is not None:
        for e in edges:
            if e.cell_b is not None:
                codegen_comparisons.append(
                    compare_codegen_artifacts(e.edge_id, codegen_evidences[e.cell_a], codegen_evidences[e.cell_b])
                )
    payload: dict[str, object] = {
        "schema_version": "stage4_edge_verdicts_v1",
        "expected_contract_sha256": expected_contract_sha256,
        "expected_harness_manifest_sha256": expected_harness_manifest_sha256,
        "evaluated_edge_count": len(verdicts),
        "all_passed": all_ok,
        "stratum_summary": stratum_counts,
        "verdicts": [v.model_dump() for v in verdicts],
    }
    if codegen_spec is not None:
        payload["codegen_artifact_comparison"] = [c.model_dump() for c in codegen_comparisons]
        payload["codegen_auxiliary_array_diffs"] = [d.model_dump() for d in codegen_aux_diffs]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return verdicts, stratum_counts, all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate all 119 Stage 4 edges from frozen raw traces.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    ap.add_argument("--run-artifacts-dir", type=pathlib.Path, required=True)
    ap.add_argument("--archives-root", type=pathlib.Path, required=True)
    ap.add_argument("--assets-root", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    _verdicts, summary, all_ok = evaluate_full_matrix(
        contract_path=args.contract,
        expected_contract_sha256=args.expected_contract_sha256,
        expected_harness_manifest_sha256=args.expected_harness_manifest_sha256,
        run_artifacts_dir=args.run_artifacts_dir,
        archives_root=args.archives_root,
        assets_root=args.assets_root,
        out_path=args.out,
    )
    print(json.dumps({"all_passed": all_ok, "stratum_summary": summary}, indent=2))
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
