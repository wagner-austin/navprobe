"""Cross-host Stage 4 119-edge matrix evaluator reading strictly from frozen raw traces on disk."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from navprobe_stage4.guards import validate_schedule_and_edges
from navprobe_stage4.orchestrator import evaluate_edge_from_disk
from navprobe_stage4.schema import (
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    Stage4EdgeVerdict,
)


def evaluate_full_matrix(
    *,
    contract_path: pathlib.Path,
    run_artifacts_dir: pathlib.Path,
    archives_root: pathlib.Path,
    out_path: pathlib.Path,
) -> tuple[list[Stage4EdgeVerdict], dict[str, dict[str, int]]]:
    """Evaluate all 119 planned edges (live + archived A30 job 60524975) from frozen on-disk NPZs."""
    raw = json.loads(contract_path.read_text(encoding="utf-8"))
    cells = [Stage4CellSpec.model_validate_json(json.dumps(c)) for c in raw["planned_cells"]]
    edges = [Stage4EdgeSpec.model_validate_json(json.dumps(e)) for e in raw["planned_edges"]]
    validate_schedule_and_edges(cells, edges)
    cell_by_id = {c.cell_id: c for c in cells}

    records: dict[str, Stage4CellRecord] = {}
    for c in cells:
        rp = run_artifacts_dir / c.host / f"{c.cell_id}_record.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing cell record for {c.cell_id}: {rp}")
        records[c.cell_id] = Stage4CellRecord.model_validate_json(rp.read_text(encoding="utf-8"))

    verdicts: list[Stage4EdgeVerdict] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    for e in edges:
        ca = cell_by_id[e.cell_a]
        ra = records[e.cell_a]
        trace_a = run_artifacts_dir / ca.host / ra.trace_npz_rel
        if e.cell_b is not None:
            cb = cell_by_id[e.cell_b]
            rb = records[e.cell_b]
            trace_b = run_artifacts_dir / cb.host / rb.trace_npz_rel
            b_label = e.cell_b
            t0_b: str | None = rb.t0_post_restore_eleven_field_sha256
        else:
            assert e.cell_b_archived_trace_rel_from_archives is not None
            assert e.cell_b_archived_trace_sha256 is not None
            assert e.cell_b_archived_record_rel_from_archives is not None
            assert e.cell_b_archived_record_sha256 is not None
            trace_b = archives_root / e.cell_b_archived_trace_rel_from_archives
            rec_b = archives_root / e.cell_b_archived_record_rel_from_archives
            if hashlib.sha256(trace_b.read_bytes()).hexdigest() != e.cell_b_archived_trace_sha256:
                raise ValueError(f"Archived trace SHA-256 mismatch for {e.edge_id}: {trace_b}")
            if hashlib.sha256(rec_b.read_bytes()).hexdigest() != e.cell_b_archived_record_sha256:
                raise ValueError(f"Archived record SHA-256 mismatch for {e.edge_id}: {rec_b}")
            b_label = e.cell_b_archived_producer or "archived_a30_60524975"
            rec_b_obj = json.loads(rec_b.read_text(encoding="utf-8"))
            t0_b = str(rec_b_obj.get("t0_post_restore_sha256", "")) or None

        ev = evaluate_edge_from_disk(
            edge=e,
            cell_a=ca,
            trace_a_path=trace_a,
            trace_b_path=trace_b,
            cell_b_label=b_label,
            t0_sha_a=ra.t0_post_restore_eleven_field_sha256,
            t0_sha_b=t0_b,
        )
        verdicts.append(ev)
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

    payload = {
        "schema_version": "stage4_edge_verdicts_v1",
        "evaluated_edge_count": len(verdicts),
        "stratum_summary": stratum_counts,
        "verdicts": [v.model_dump() for v in verdicts],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return verdicts, stratum_counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate all 119 Stage 4 edges from frozen raw traces.")
    ap.add_argument("--contract", type=pathlib.Path, required=True)
    ap.add_argument("--run-artifacts-dir", type=pathlib.Path, required=True)
    ap.add_argument("--archives-root", type=pathlib.Path, default=pathlib.Path("/home/corvis/archives"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    _verdicts, summary = evaluate_full_matrix(
        contract_path=args.contract,
        run_artifacts_dir=args.run_artifacts_dir,
        archives_root=args.archives_root,
        out_path=args.out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
