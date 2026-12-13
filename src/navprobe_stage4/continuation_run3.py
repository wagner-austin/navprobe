"""Immutable Run 3 archive seal and cell-binding verification helpers for Stage 4 Contract v5.2."""

from __future__ import annotations

import pathlib

from navprobe_stage4.cache_audit import verify_host_cache_chain
from navprobe_stage4.preflight import (
    StrictLoadedTrace,
    extract_expected_stack_pins,
    sha256_file_bytes,
    verify_live_cell_record_and_artifacts,
)
from navprobe_stage4.schema import HostId, Stage4CellRecord, Stage4CellSpec
from navprobe_stage4.witness import LoadedFrozenInputs

KNOWN_S4_FAILED_STOP_EDGE_ID: str = "within_rep__S4_MJW401__sharpa_n1_s0_600__ALL_W__r0_vs_r1"


def parse_sha256sums_file(sums_path: pathlib.Path) -> dict[str, str]:
    """Parse a SHA256SUMS.txt file strictly, rejecting duplicates, empty files, or malformed hashes."""
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS.txt: {sums_path}")
    entries: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed SHA256SUMS line in {sums_path}: {ln!r}")
        rel = parts[1].strip()
        if rel in entries:
            raise ValueError(f"Duplicate SHA256SUMS entry {rel!r} in {sums_path}")
        entries[rel] = parts[0]
    if not entries:
        raise ValueError(f"Empty SHA256SUMS.txt: {sums_path}")
    return entries


def host_literal(host_str: str) -> HostId:
    """Narrow a host string to the literal HostId union."""
    if host_str == "diphtheria":
        return "diphtheria"
    if host_str == "demure":
        return "demure"
    if host_str == "lavender":
        return "lavender"
    raise ValueError(f"Invalid host: {host_str!r}")


def verify_immutable_run3_archive(
    *,
    contract_raw: dict[str, object],
    all_cells: list[Stage4CellSpec],
    run3_dir: pathlib.Path,
    inputs_by_sha: dict[str, LoadedFrozenInputs],
    verify_all_seal_entries: bool = True,
    subset_orders: set[int] | None = None,
) -> tuple[dict[str, Stage4CellRecord], dict[str, StrictLoadedTrace], str]:
    """Verify immutable Run 3 seal, old v5.1 contract/source authority, cell bindings, and Run 3 cache chain."""
    b_obj = contract_raw.get("immutable_run3_bindings")
    if not isinstance(b_obj, dict):
        raise ValueError("Contract missing immutable_run3_bindings")
    exp_seal_sha = str(b_obj["sha256sums_sha256"])
    old_csha = str(b_obj["old_contract_sha256"])
    old_msha = str(b_obj["old_harness_manifest_sha256"])
    exp_run3_id = str(b_obj["expected_cache_run_id"])
    cell_bindings_raw = b_obj.get("cell_bindings")
    if not isinstance(cell_bindings_raw, dict):
        raise ValueError("immutable_run3_bindings missing cell_bindings map")

    sums_p = run3_dir / "SHA256SUMS.txt"
    got_seal = sha256_file_bytes(sums_p)
    if got_seal != exp_seal_sha:
        raise ValueError(f"Immutable Run 3 SHA256SUMS.txt mismatch: {got_seal} != {exp_seal_sha}")
    seal_map = parse_sha256sums_file(sums_p)
    if verify_all_seal_entries:
        for rel, exp_h in seal_map.items():
            got_h = sha256_file_bytes(run3_dir / rel)
            if got_h != exp_h:
                raise ValueError(f"Immutable Run 3 file corrupted ({rel}): {got_h} != {exp_h}")

    exp_run3_orders = b_obj.get("execution_orders")
    if not isinstance(exp_run3_orders, list) or not all(isinstance(x, int) for x in exp_run3_orders):
        raise ValueError("immutable_run3_bindings missing execution_orders list")
    run3_order_set = set(exp_run3_orders)
    run3_cells = [c for c in all_cells if c.execution_order in run3_order_set]
    if [c.execution_order for c in run3_cells] != exp_run3_orders or len(run3_cells) != len(cell_bindings_raw):
        raise ValueError(f"Run 3 cell orders mismatch binding count {len(run3_cells)} != {len(cell_bindings_raw)}")

    pins_by_stack = {c.stack_id: extract_expected_stack_pins(contract_raw, c.stack_id) for c in run3_cells}
    records: dict[str, Stage4CellRecord] = {}
    loaded_map: dict[str, StrictLoadedTrace] = {}
    for c in run3_cells:
        if subset_orders is not None and c.execution_order not in subset_orders:
            continue
        cb = cell_bindings_raw.get(c.cell_id)
        if not isinstance(cb, dict):
            raise ValueError(f"Missing immutable Run 3 binding for {c.cell_id}")
        for rel_name, key in (
            (f"{c.cell_id}_record.json", "record_sha256"),
            (f"{c.cell_id}_trace.npz", "trace_npz_sha256"),
            (f"{c.cell_id}_t0_state.npz", "t0_state_npz_sha256"),
            (f"{c.cell_id}_preflight_receipt.json", "preflight_receipt_sha256"),
        ):
            exp_h = str(cb[key])
            if seal_map.get(rel_name) != exp_h:
                raise ValueError(f"Run 3 seal entry mismatch for {rel_name}")
            if sha256_file_bytes(run3_dir / rel_name) != exp_h:
                raise ValueError(f"Run 3 file hash mismatch on disk for {rel_name}")
        rec = Stage4CellRecord.model_validate_json((run3_dir / f"{c.cell_id}_record.json").read_text(encoding="utf-8"))
        if rec.cache_run_id != exp_run3_id:
            raise ValueError(f"Run 3 record {c.cell_id} cache_run_id {rec.cache_run_id!r} != {exp_run3_id!r}")
        loaded = verify_live_cell_record_and_artifacts(
            cell=c,
            pins=pins_by_stack[c.stack_id],
            expected_contract_sha256=old_csha,
            expected_harness_manifest_sha256=old_msha,
            record=rec,
            cell_dir=run3_dir,
            expected_inputs=inputs_by_sha[c.input_bundle_sha256],
        )
        records[c.cell_id] = rec
        loaded_map[c.cell_id] = loaded

    if subset_orders is None:
        got_rid = verify_host_cache_chain(
            host_name="diphtheria",
            host_cells=run3_cells,
            records=records,
            host_dir=run3_dir,
            expected_contract_sha256=old_csha,
        )
        if got_rid != exp_run3_id:
            raise ValueError(f"Run 3 cache chain run_id {got_rid!r} != {exp_run3_id!r}")
    return records, loaded_map, exp_run3_id
