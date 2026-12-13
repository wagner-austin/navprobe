"""Cross-host Stage 4 119-edge matrix evaluator enforcing authoritative contract/source/stack pins and fail-closed exit."""

from __future__ import annotations

import argparse
import json
import pathlib

from navprobe_stage4.guards import validate_schedule_and_edges
from navprobe_stage4.orchestrator import evaluate_edge_from_loaded
from navprobe_stage4.preflight import (
    StrictLoadedTrace,
    extract_expected_stack_pins,
    load_trace_npz_strict,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.schema import (
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)
from navprobe_stage4.witness import verify_and_load_frozen_input_bundle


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
    got_csha = sha256_file_bytes(contract_path)
    if got_csha != expected_contract_sha256:
        raise ValueError(f"Authoritative contract SHA-256 mismatch: {got_csha} != {expected_contract_sha256}")

    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(cells, edges)
    cell_by_id = {c.cell_id: c for c in cells}
    pins_by_stack = {c.stack_id: extract_expected_stack_pins(raw, c.stack_id) for c in cells}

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
        )
        records[c.cell_id] = rec
        loaded_live[c.cell_id] = loaded

    # Enforce strict per-host run_id uniqueness (zero prior-run reuse) and orchestrator post-exit cache chain if present
    host_run_ids: dict[str, str] = {}
    for c in cells:
        rid = records[c.cell_id].cache_run_id
        if c.host in host_run_ids and host_run_ids[c.host] != rid:
            raise ValueError(f"Mixed cache_run_id on host {c.host}: {host_run_ids[c.host]} vs {rid} ({c.cell_id})")
        host_run_ids[c.host] = rid
    if len(set(host_run_ids.values())) != len(host_run_ids):
        raise ValueError(f"Duplicate cache_run_id across hosts: {host_run_ids}")

    for host_name in sorted(host_run_ids):
        chain_p = run_artifacts_dir / host_name / f"host_cache_chain_{host_name}.json"
        if chain_p.is_file():
            rows = json.loads(chain_p.read_text(encoding="utf-8"))
            host_cells = [c for c in cells if c.host == host_name]
            if not isinstance(rows, list) or len(rows) != len(host_cells):
                raise ValueError(f"host_cache_chain_{host_name}.json length mismatch")
            prev_post: dict[str, tuple[str, str]] = {}
            for c, row in zip(host_cells, rows, strict=True):
                rec = records[c.cell_id]
                if row["cell_id"] != c.cell_id or row["cache_cohort_id"] != c.cache_cohort_id or row["cache_run_id"] != rec.cache_run_id:
                    raise ValueError(f"Cache chain identity mismatch on {c.cell_id}")
                if (row["pre_xdg_sha256"], row["pre_cuda_sha256"]) != (rec.xdg_cache_pre_sha256, rec.cuda_cache_pre_sha256):
                    raise ValueError(f"Cache chain pre-hash disagrees with worker record on {c.cell_id}")
                if c.cache_role == "cohort_reuse" and prev_post.get(c.cache_cohort_id) != (row["pre_xdg_sha256"], row["pre_cuda_sha256"]):
                    raise ValueError(f"Broken cohort cache chain before {c.cell_id}")
                prev_post[c.cache_cohort_id] = (str(row["post_exit_xdg_sha256"]), str(row["post_exit_cuda_sha256"]))

    verdicts: list[Stage4EdgeVerdict] = []
    stratum_counts: dict[str, dict[str, int]] = {}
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
        else:
            assert e.cell_b_archived_trace_rel_from_archives is not None
            assert e.cell_b_archived_trace_sha256 is not None
            assert e.cell_b_archived_record_rel_from_archives is not None
            assert e.cell_b_archived_record_sha256 is not None
            trace_b = archives_root / e.cell_b_archived_trace_rel_from_archives
            rec_b = archives_root / e.cell_b_archived_record_rel_from_archives
            if sha256_file_bytes(trace_b) != e.cell_b_archived_trace_sha256:
                raise ValueError(f"Archived trace SHA-256 mismatch for {e.edge_id}: {trace_b}")
            if sha256_file_bytes(rec_b) != e.cell_b_archived_record_sha256:
                raise ValueError(f"Archived record SHA-256 mismatch for {e.edge_id}: {rec_b}")
            lb = load_trace_npz_strict(
                trace_b, scene=ca.scene, expected_steps=ca.steps, expected_nworld=ca.nworld,
                require_stage4_nefc_nacon=False,
            )
            b_label = e.cell_b_archived_producer or "archived_a30_60524975"
            rec_b_obj = json.loads(rec_b.read_text(encoding="utf-8"))
            t0_b = str(rec_b_obj.get("t0_post_restore_sha256", "")) or None

        ev = evaluate_edge_from_loaded(
            edge=e, cell_a=ca, loaded_a=la, loaded_b=lb, cell_b_label=b_label,
            t0_sha_a=ra.t0_post_restore_eleven_field_sha256, t0_sha_b=t0_b,
        )
        verdicts.append(ev)
        if not ev.edge_passed or ev.stop_triggered:
            any_failure = True
        sc = stratum_counts.setdefault(
            e.stratum, {"total": 0, "exact_match": 0, "differed": 0, "passed": 0, "stop_triggered": 0}
        )
        sc["total"] += 1
        if ev.trace_verdict.exact_match and ev.contact_verdict.matched:
            sc["exact_match"] += 1
        else:
            sc["differed"] += 1
        if ev.edge_passed:
            sc["passed"] += 1
        if ev.stop_triggered:
            sc["stop_triggered"] += 1

    all_ok = not any_failure
    payload = {
        "schema_version": "stage4_edge_verdicts_v1",
        "expected_contract_sha256": expected_contract_sha256,
        "expected_harness_manifest_sha256": expected_harness_manifest_sha256,
        "evaluated_edge_count": len(verdicts),
        "all_passed": all_ok,
        "stratum_summary": stratum_counts,
        "verdicts": [v.model_dump() for v in verdicts],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return verdicts, stratum_counts, all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate all 119 Stage 4 edges from frozen raw traces.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--expected-contract-sha256", type=str, required=True)
    ap.add_argument("--expected-harness-manifest-sha256", type=str, required=True)
    ap.add_argument("--run-artifacts-dir", type=pathlib.Path, required=True)
    ap.add_argument("--archives-root", type=pathlib.Path, default=pathlib.Path("/home/corvis/archives"))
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
