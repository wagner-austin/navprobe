"""Real-CLI boundary tests for Stage 4 CUDA PTX-vs-CUBIN output-path comparison."""

from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from navprobe_harness.cache_store import FORBIDDEN_CUDA_JIT_ENV_VARS
from navprobe_harness.runtime_probe import LoadedLibraryHash
from navprobe_stage4.cell_launch import build_worker_subprocess_env
from navprobe_stage4.codegen_schema import CodegenArmId, CudaOutputPathArm
from navprobe_stage4.eval_matrix import main as eval_main
from navprobe_stage4.orchestrator import main as orch_main
from navprobe_stage4.receipts import Stage4TimeoutReceipt, Stage4VramStopReceipt
from navprobe_stage4.schema import (
    GpuTelemetrySnapshot,
    HostVramLimits,
    Stage4CellSpec,
)
from navprobe_stage4.worker_codegen import (
    apply_codegen_config_before_init,
    verify_live_codegen_device_selection,
)
from pydantic import ValidationError
from stage4_codegen_fixtures import (
    build_4cell_codegen_contract,
    make_cubin_bytes,
    make_ptx_bytes,
    write_codegen_cell_packet,
    write_frozen_sharpa_bundle,
)
from stage4_contract_fixtures import write_host_preflight


def test_01_codegen_contract_rejects_malformed_arms_and_schedule_through_cli(
    tmp_path: pathlib.Path,
) -> None:
    """Malformed/missing arm, empty library pins, self-repeats, missing cross-path edges, or bad env vars fail closed through CLI."""
    assets = tmp_path / "assets"
    bundle_sha, _, _, _, _ = write_frozen_sharpa_bundle(assets)
    base_raw, _ = build_4cell_codegen_contract(
        bundle_sha=bundle_sha,
        expected_lib_sha={"warp.so": "a" * 64, "libcuda.so.1": "b" * 64},
    )

    def _run_bad_contract(mutated: dict[str, object], name: str, exc_type: type[Exception], match: str) -> None:
        cp = tmp_path / f"{name}.json"
        cp.write_text(json.dumps(mutated), encoding="utf-8")
        csha = hashlib.sha256(cp.read_bytes()).hexdigest()
        with pytest.raises(exc_type, match=match):
            eval_main([
                "--contract", str(cp), "--expected-contract-sha256", csha,
                "--expected-harness-manifest-sha256", "d" * 64,
                "--run-artifacts-dir", str(tmp_path / "runs"),
                "--assets-root", str(assets), "--archives-root", str(tmp_path),
                "--out", str(tmp_path / f"{name}_out.json"),
            ])

    # 1) Missing arm_b_cubin
    m1 = json.loads(json.dumps(base_raw))
    del m1["cuda_output_path_experiment"]["arms"]["arm_b_cubin"]
    _run_bad_contract(m1, "missing_arm", ValidationError, "must declare exactly")

    # 2) Mismatched target arch between arms
    m2 = json.loads(json.dumps(base_raw))
    m2["cuda_output_path_experiment"]["arms"]["arm_b_cubin"]["ptx_target_arch"] = 80
    _run_bad_contract(m2, "arch_mismatch", ValidationError, "same ptx_target_arch")

    # 3) Cell target arch disagrees with arm
    m3 = json.loads(json.dumps(base_raw))
    m3["planned_cells"][0]["ptx_target_arch"] = 75
    _run_bad_contract(m3, "cell_arch_mismatch", ValidationError, "!= arm")

    # 4) Overlay variant ALL_PR forbidden in codegen experiment
    m4 = json.loads(json.dumps(base_raw))
    m4["planned_cells"][0]["variant"] = "ALL_PR"
    _run_bad_contract(m4, "overlay_forbidden", ValidationError, "requires native ALL_W")

    # 5) Cache reuse forbidden (each cell needs its own empty cache)
    m5 = json.loads(json.dumps(base_raw))
    m5["planned_cells"][1]["cache_cohort_id"] = "codegen_A0"
    m5["planned_cells"][1]["cache_role"] = "cohort_reuse"
    _run_bad_contract(m5, "cache_reuse_forbidden", ValidationError, "cohort_first_empty")

    # 6) Arm B scheduled before Arm A
    m6 = json.loads(json.dumps(base_raw))
    m6["planned_cells"][1], m6["planned_cells"][2] = m6["planned_cells"][2], m6["planned_cells"][1]
    m6["planned_cells"][1]["execution_order"] = 1
    m6["planned_cells"][2]["execution_order"] = 2
    _run_bad_contract(m6, "arm_order_violation", ValueError, "complete strictly before")

    # 7) Cross-path edge mistakenly marked stop-on-diff
    m7 = json.loads(json.dumps(base_raw))
    m7["planned_edges"][2]["triggers_stop_on_diff"] = True
    _run_bad_contract(m7, "cross_path_stop", ValidationError, "cross_path_cuda_output_observational")

    # 8) M1: omitted or empty expected_loaded_library_sha256 fails closed
    m8a = json.loads(json.dumps(base_raw))
    del m8a["cuda_output_path_experiment"]["expected_loaded_library_sha256"]
    _run_bad_contract(m8a, "missing_lib_pins", ValidationError, "expected_loaded_library_sha256")
    m8b = json.loads(json.dumps(base_raw))
    m8b["cuda_output_path_experiment"]["expected_loaded_library_sha256"] = {}
    _run_bad_contract(m8b, "empty_lib_pins", ValidationError, "expected_loaded_library_sha256")

    # 9) M3 + R3: missing cross_path edge, self-repeat edge, archived cell_b=None, and unsupported stratum fail closed
    m9a = json.loads(json.dumps(base_raw))
    m9a["planned_edges"] = m9a["planned_edges"][:2]
    _run_bad_contract(m9a, "missing_cross_path", ValidationError, "at least one cross_path_cuda_output_observational")
    m9b = json.loads(json.dumps(base_raw))
    m9b["planned_edges"][0]["cell_b"] = m9b["planned_edges"][0]["cell_a"]
    _run_bad_contract(m9b, "self_repeat", ValidationError, "self-comparison edge")
    m9c = json.loads(json.dumps(base_raw))
    m9c["planned_edges"].append({
        "edge_id": "bad_stratum", "stratum": "single_factor_cross_version",
        "cell_a": "A0_PTX_r0", "cell_b": "B0_CUBIN_r0",
        "expect_exact_match": None, "triggers_stop_on_diff": False,
    })
    _run_bad_contract(m9c, "bad_stratum", ValidationError, "unsupported stratum")

    # 10) Forbidden inherited CUDA JIT env vars & WARP_DEBUG when disabled refused by worker subprocess env builder
    for env_var in FORBIDDEN_CUDA_JIT_ENV_VARS:
        with pytest.raises(ValueError, match=env_var):
            build_worker_subprocess_env(
                base_env={env_var: "1"},
                xdg_dir=tmp_path / "x",
                cuda_dir=tmp_path / "c",
                gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
                harness_src_dir=tmp_path / "src",
                refuse_cuda_jit_env=True,
                warp_debug=True,
            )
    with pytest.raises(ValueError, match="WARP_DEBUG"):
        build_worker_subprocess_env(
            base_env={"WARP_DEBUG": "0"},
            xdg_dir=tmp_path / "x",
            cuda_dir=tmp_path / "c",
            gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
            harness_src_dir=tmp_path / "src",
            refuse_cuda_jit_env=True,
            warp_debug=False,
        )


def test_02_pre_init_config_order_and_wrong_effective_device_fail_closed() -> None:
    """Output/target settings apply strictly BEFORE wp.init(), and wrong effective device selection fails closed."""

    @dataclass
    class _FakeWarpConfig:
        cuda_output: str | None = None
        ptx_target_arch: int | None = None

    @dataclass
    class _FakeDevice:
        fmt: str
        arch: int

        def get_cuda_output_format(self) -> str:
            return self.fmt

        def get_cuda_compile_arch(self) -> int:
            return self.arch

    cfg = _FakeWarpConfig()
    arm_ptx = CudaOutputPathArm(arm_id="arm_a_ptx", cuda_output="ptx", ptx_target_arch=86, warp_debug=True)
    arm_cubin = CudaOutputPathArm(arm_id="arm_b_cubin", cuda_output="cubin", ptx_target_arch=86, warp_debug=True)

    observed_at_init: list[tuple[str | None, int | None]] = []

    def _fake_wp_init() -> None:
        observed_at_init.append((cfg.cuda_output, cfg.ptx_target_arch))

    with pytest.raises(ValueError, match="WARP_DEBUG='1'"):
        apply_codegen_config_before_init(cfg, arm_ptx, env={})
    with pytest.raises(ValueError, match="WARP_DEBUG='1'"):
        apply_codegen_config_before_init(cfg, arm_ptx, env={"WARP_DEBUG": "0"})

    # M4b: Warp C++ checks getenv("WARP_DEBUG") != nullptr, so even WARP_DEBUG="0" must fail when warp_debug=False
    arm_no_dbg = CudaOutputPathArm(arm_id="arm_a_ptx", cuda_output="ptx", ptx_target_arch=86, warp_debug=False)
    with pytest.raises(ValueError, match="WARP_DEBUG must be unset"):
        apply_codegen_config_before_init(cfg, arm_no_dbg, env={"WARP_DEBUG": "0"})
    with pytest.raises(ValueError, match="WARP_DEBUG must be unset"):
        apply_codegen_config_before_init(cfg, arm_no_dbg, env={"WARP_DEBUG": ""})
    _abs_nd, _libs_nd, dbg_nd = apply_codegen_config_before_init(cfg, arm_no_dbg, env={})
    assert dbg_nd is False

    with pytest.raises(ValueError, match="CUDA_FORCE_PTX_JIT"):
        apply_codegen_config_before_init(cfg, arm_ptx, env={"WARP_DEBUG": "1", "CUDA_FORCE_PTX_JIT": "1"})

    absent, _libs_pre, dbg = apply_codegen_config_before_init(cfg, arm_ptx, env={"WARP_DEBUG": "1"})
    assert absent == FORBIDDEN_CUDA_JIT_ENV_VARS
    assert dbg is True
    _fake_wp_init()
    assert observed_at_init == [("ptx", 86)]

    assert verify_live_codegen_device_selection(_FakeDevice("ptx", 86), arm_ptx) == ("ptx", 86)
    assert verify_live_codegen_device_selection(_FakeDevice("cubin", 86), arm_cubin) == ("cubin", 86)

    with pytest.raises(RuntimeError, match="cuda_output='cubin' != requested 'ptx'"):
        verify_live_codegen_device_selection(_FakeDevice("cubin", 86), arm_ptx)
    with pytest.raises(RuntimeError, match="compile_arch=75 != requested 86"):
        verify_live_codegen_device_selection(_FakeDevice("ptx", 75), arm_ptx)
    with pytest.raises(RuntimeError, match="Unexpected live Warp get_cuda_output_format"):
        verify_live_codegen_device_selection(_FakeDevice("sass", 86), arm_ptx)


def test_03_eval_matrix_cli_observational_vs_repeat_and_artifact_integrity(
    tmp_path: pathlib.Path,
) -> None:
    """Real eval_matrix CLI separates same-arm repeat failure from cross-path observational diff and fails closed on tampered artifacts."""
    assets = tmp_path / "assets"
    bundle_sha, _, _, ctrl_seq, lids = write_frozen_sharpa_bundle(assets)
    lib_hashes = (
        LoadedLibraryHash(path="/venv/warp/bin/warp.so", sha256="a" * 64, bytes=1024),
        LoadedLibraryHash(path="/usr/lib/libcuda.so.1", sha256="b" * 64, bytes=2048),
    )
    expected_libs = {"warp.so": "a" * 64, "libcuda.so.1": "b" * 64}
    raw_contract, cells = build_4cell_codegen_contract(bundle_sha=bundle_sha, expected_lib_sha=expected_libs)
    contract_p = tmp_path / "codegen_contract.json"
    contract_p.write_text(json.dumps(raw_contract), encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()
    m_sha = "d" * 64
    run_dir = tmp_path / "runs" / "diphtheria"
    run_dir.mkdir(parents=True)
    arms_by_cell: dict[str, CodegenArmId] = {
        "A0_PTX_r0": "arm_a_ptx", "A1_PTX_r1": "arm_a_ptx",
        "B0_CUBIN_r0": "arm_b_cubin", "B1_CUBIN_r1": "arm_b_cubin",
    }

    def _populate_all(
        *,
        a1_ptx_comment: str = "",
        a1_ulp_bump: int = 0,
        a1_neg_zero: bool = False,
        a1_t0_ctrl_bump: float = 0.0,
        b_ulp_bump: int = 0,
        b_neg_zero: bool = False,
    ) -> None:
        rows: list[dict[str, object]] = []
        for c in cells:
            is_a1 = c.cell_id == "A1_PTX_r1"
            is_b = c.cell_id.startswith("B")
            art_bytes = make_ptx_bytes(86, comment=a1_ptx_comment) if (is_a1 and a1_ptx_comment) else None
            _rec, row = write_codegen_cell_packet(
                tmp_path=tmp_path, run_dir=run_dir, cell=c, arm_id=arms_by_cell[c.cell_id],
                contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
                ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes,
                qpos_ulp_bump=(a1_ulp_bump if is_a1 else (b_ulp_bump if is_b else 0)),
                qvel_neg_zero=(a1_neg_zero if is_a1 else (b_neg_zero if is_b else False)),
                t0_ctrl_bump=(a1_t0_ctrl_bump if is_a1 else 0.0),
                artifact_bytes=art_bytes,
            )
            rows.append(row)
        write_host_preflight(
            run_dir / "host_preflight_diphtheria.json",
            host="diphtheria", contract_sha256=c_sha, cache_run_id="run_codegen_test", planned_cell_count=4,
        )
        (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(rows), encoding="utf-8")

    out_verdicts = tmp_path / "codegen_verdicts.json"
    eval_argv = [
        "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
        "--expected-harness-manifest-sha256", m_sha,
        "--run-artifacts-dir", str(tmp_path / "runs"), "--assets-root", str(assets),
        "--archives-root", str(tmp_path), "--out", str(out_verdicts),
    ]

    # Case A: Clean physics with distinct compiled PTX bytes on A1 vs A0 -> rc 0, artifact diff reported separately!
    _populate_all(a1_ptx_comment="independent_compile_nonce")
    assert eval_main(eval_argv) == 0
    payload_a = json.loads(out_verdicts.read_text(encoding="utf-8"))
    assert payload_a["all_passed"] is True
    art_cmp_a = {row["edge_id"]: row for row in payload_a["codegen_artifact_comparison"]}
    assert art_cmp_a["within_arm_a_ptx"]["differing_binary_sha256_count"] == 1
    assert art_cmp_a["cross_path_r0"]["differing_binary_sha256_count"] == 1

    # Case B: Cross-path observational single-bit + signed-zero diff (A0==A1, B0==B1, A!=B) -> STILL rc 0!
    _populate_all(b_ulp_bump=1, b_neg_zero=True)
    assert eval_main(eval_argv) == 0
    payload_b = json.loads(out_verdicts.read_text(encoding="utf-8"))
    assert payload_b["all_passed"] is True
    by_edge = {v["edge_id"]: v for v in payload_b["verdicts"]}
    for cid in ("cross_path_r0", "cross_path_r1"):
        ev = by_edge[cid]
        assert ev["edge_passed"] is True and ev["stop_triggered"] is False
        assert ev["t0_eleven_field_matched"] is True
        tv = ev["trace_verdict"]
        assert tv["exact_match"] is False
        assert tv["signed_zero_diff_count"] == 1
        assert tv["unequal_float32_words"] == 2
        assert tv["max_ulp_distance"] == 1
        assert tv["first_divergence"]["frame"] == 1
        assert tv["first_divergence"]["u32_hex_a"] == "0x00000000"
        assert tv["first_divergence"]["u32_hex_b"] == "0x80000000"

    # Case C1: Same-arm repeat 1-ULP diff -> rc 2, stop_triggered=True
    _populate_all(a1_ulp_bump=1)
    assert eval_main(eval_argv) == 2

    # Case C2: Same-arm repeat signed-zero-only diff -> rc 2, stop_triggered=True
    _populate_all(a1_neg_zero=True)
    assert eval_main(eval_argv) == 2

    # Case C3: Same-arm repeat t0 11-field checkpoint diff -> rc 2, stop_triggered=True, note='t0_mismatch' (M2!)
    _populate_all(a1_t0_ctrl_bump=0.25)
    assert eval_main(eval_argv) == 2
    payload_t0 = json.loads(out_verdicts.read_text(encoding="utf-8"))
    v_a = next(v for v in payload_t0["verdicts"] if v["edge_id"] == "within_arm_a_ptx")
    assert v_a["t0_eleven_field_matched"] is False and v_a["stop_triggered"] is True
    assert v_a["note"] == "t0_mismatch"

    # Case C4 (R1): Same-arm nefc_per_step diff -> rc 2, stop_triggered=True, concrete aux_diff reported!
    _populate_all()
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, nefc_bump=1,
    )
    assert eval_main(eval_argv) == 2
    payload_nefc = json.loads(out_verdicts.read_text(encoding="utf-8"))
    v_nefc = next(v for v in payload_nefc["verdicts"] if v["edge_id"] == "within_arm_a_ptx")
    assert v_nefc["stop_triggered"] is True and "aux_diff:nefc_per_step" in v_nefc["note"]
    assert any(d["array_name"] == "nefc_per_step" for d in payload_nefc["codegen_auxiliary_array_diffs"])

    # Case C5 (R1): Same-arm CPU geometry diff -> rc 2, stop_triggered=True, concrete aux_diff reported!
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, geom_bump=0.25,
    )
    assert eval_main(eval_argv) == 2
    payload_geom = json.loads(out_verdicts.read_text(encoding="utf-8"))
    v_geom = next(v for v in payload_geom["verdicts"] if v["edge_id"] == "within_arm_a_ptx")
    assert v_geom["stop_triggered"] is True and "aux_diff:body_com_z_kin" in v_geom["note"]

    # Case C6 (R1): Non-finite CPU geometry (NaN) -> fails closed!
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, geom_nan=True,
    )
    with pytest.raises(ValueError, match="Non-finite values detected in body_com_z_kin"):
        eval_main(eval_argv)

    # Case C7 (R1): Raw CSR order swap (identical unordered contact multiset, differing contact_geom_flat order) -> rc 2!
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, include_two_contacts=True, raw_csr_swap=False,
    )
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, include_two_contacts=True, raw_csr_swap=True,
    )
    assert eval_main(eval_argv) == 2
    payload_csr = json.loads(out_verdicts.read_text(encoding="utf-8"))
    v_csr = next(v for v in payload_csr["verdicts"] if v["edge_id"] == "within_arm_a_ptx")
    assert v_csr["stop_triggered"] is True and "aux_diff:contact_geom_flat" in v_csr["note"]

    def _restore_cell(idx: int) -> None:
        c = cells[idx]
        _rec, row = write_codegen_cell_packet(
            tmp_path=tmp_path, run_dir=run_dir, cell=c, arm_id=arms_by_cell[c.cell_id],
            contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
            ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes,
        )
        chain = json.loads((run_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
        chain[idx] = row
        (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain), encoding="utf-8")

    # Case D1: Missing codegen evidence -> fails closed
    _populate_all()
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, omit_codegen_evidence=True,
    )
    with pytest.raises(ValueError, match="missing required codegen_evidence"):
        eval_main(eval_argv)

    # Case D2: Corrupted artifact blob bytes in cache_blobs -> fails closed
    _restore_cell(0)
    ptx_sha = hashlib.sha256(make_ptx_bytes(86)).hexdigest()
    blob_p = run_dir / "cache_blobs" / ptx_sha[:2] / ptx_sha
    orig_blob = blob_p.read_bytes()
    blob_p.write_bytes(orig_blob[:-1] + b"X")
    with pytest.raises(ValueError, match="Corrupted cache leaf blob"):
        eval_main(eval_argv)
    blob_p.write_bytes(orig_blob)

    # Case D3: Loaded binary absent from persisted XDG cache manifest -> fails closed
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, skip_artifact_in_xdg_cache=True,
    )
    with pytest.raises(ValueError, match="absent from persisted XDG cache manifest"):
        eval_main(eval_argv)

    # Case D4: Wrong binary format/suffix (.cubin in PTX arm) -> fails closed
    _rec, row0 = write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes,
        artifact_bytes=make_cubin_bytes(86), artifact_filename="wp_mjw_step.sm86.cubin",
    )
    chain = json.loads((run_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
    chain[0] = row0
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain), encoding="utf-8")
    with pytest.raises(ValueError, match="output_format 'cubin' != expected 'ptx'"):
        eval_main(eval_argv)

    # Case D5: Wrong PTX .target (sm_75 in sm_86 arm) -> fails closed
    _rec, row0 = write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes,
        artifact_bytes=make_ptx_bytes(75),
    )
    chain = json.loads((run_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
    chain[0] = row0
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain), encoding="utf-8")
    with pytest.raises(ValueError, match="PTX .target 'sm_75' != expected 'sm_86'"):
        eval_main(eval_argv)

    # Case D6: Wrong CUBIN ELF sm_arch (75 in sm_86 arm) -> fails closed
    _restore_cell(0)
    _rec, row2 = write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[2], arm_id="arm_b_cubin",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes,
        artifact_bytes=make_cubin_bytes(75),
    )
    chain = json.loads((run_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
    chain[2] = row2
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain), encoding="utf-8")
    with pytest.raises(ValueError, match="CUBIN ELF sm_arch 75 != expected 86"):
        eval_main(eval_argv)

    # Case D7: Wrong effective_cuda_output in Stage4CodegenEvidence -> fails closed
    _restore_cell(2)
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, effective_output_override="cubin",
    )
    with pytest.raises(ValueError, match="effective output/arch"):
        eval_main(eval_argv)

    # Case D8: Loaded library SHA-256 mismatch -> fails closed
    bad_libs = (
        LoadedLibraryHash(path="/venv/warp/bin/warp.so", sha256="a" * 64, bytes=1024),
        LoadedLibraryHash(path="/usr/lib/libcuda.so.1", sha256="c" * 64, bytes=2048),
    )
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=bad_libs,
    )
    with pytest.raises(ValueError, match="Loaded CUDA runtime library SHA-256 mismatch"):
        eval_main(eval_argv)

    # Case D9: Missing preserved WARP_DEBUG log -> fails closed
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, omit_logs=True,
    )
    with pytest.raises(FileNotFoundError, match="missing preserved WARP_DEBUG"):
        eval_main(eval_argv)

    # Case D10 (R2): Missing compile recipe -> fails closed
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, omit_recipe=True,
    )
    with pytest.raises(ValueError, match="missing required CUDA compile recipe"):
        eval_main(eval_argv)

    # Case D11 (R2): Missing generated .cu source metadata or missing .cu blob in XDG cache -> fails closed
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, omit_source_meta=True,
    )
    with pytest.raises(ValueError, match="generated source"):
        eval_main(eval_argv)
    _rec, row0 = write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, skip_source_in_xdg_cache=True,
    )
    chain = json.loads((run_dir / "host_cache_chain_diphtheria.json").read_text(encoding="utf-8"))
    chain[0] = row0
    (run_dir / "host_cache_chain_diphtheria.json").write_text(json.dumps(chain), encoding="utf-8")
    with pytest.raises(ValueError, match="generated source .* absent from persisted XDG cache manifest"):
        eval_main(eval_argv)

    # Case D12 (R2): Unverified fallback_reason -> fails closed
    _restore_cell(0)
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[0], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, fallback_reason_override="unverified_binary",
    )
    with pytest.raises(ValueError, match="unverified compile fallback_reason"):
        eval_main(eval_argv)

    # Case D13 (R2): Changed fast_math option in A1 (same-arm) or B0 (cross-arm) -> fails closed!
    _restore_cell(0)
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, fast_math_override=True,
    )
    with pytest.raises(ValueError, match="Compile recipe changed"):
        eval_main(eval_argv)
    _restore_cell(1)
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[2], arm_id="arm_b_cubin",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, fast_math_override=True,
    )
    with pytest.raises(ValueError, match="Compile recipe changed"):
        eval_main(eval_argv)

    # Case D14 (R3): Repeat cells sharing identical process_uuid -> fails closed!
    _restore_cell(2)
    write_codegen_cell_packet(
        tmp_path=tmp_path, run_dir=run_dir, cell=cells[1], arm_id="arm_a_ptx",
        contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
        ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, process_uuid_override="proc-A0_PTX_r0",
    )
    with pytest.raises(ValueError, match="share process_uuid"):
        eval_main(eval_argv)


def test_04_orchestrator_cli_arm_a_stop_prevents_arm_b_and_sets_warp_debug(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real orchestrator.main enforces forbidden JIT env refusal, WARP_DEBUG=1, and stops before Arm B if Arm A repeats differ."""
    import navprobe_stage4.orchestrator as orch_mod

    assets = tmp_path / "assets"
    scratch = tmp_path / "scratch"
    venv_py = scratch / "venvs" / "S0_BASE" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n", encoding="utf-8")

    harness_root = tmp_path / "harness"
    harness_root.mkdir()
    harness_manifest = tmp_path / "harness_manifest.json"
    harness_manifest.write_text("{}", encoding="utf-8")
    m_sha = "d" * 64

    bundle_sha, _, _, ctrl_seq, lids = write_frozen_sharpa_bundle(assets)
    lib_hashes = (
        LoadedLibraryHash(path="/venv/warp/bin/warp.so", sha256="a" * 64, bytes=1024),
        LoadedLibraryHash(path="/usr/lib/libcuda.so.1", sha256="b" * 64, bytes=2048),
    )
    raw_contract, _cells = build_4cell_codegen_contract(
        bundle_sha=bundle_sha, expected_lib_sha={"warp.so": "a" * 64, "libcuda.so.1": "b" * 64}
    )
    contract_p = tmp_path / "orch_codegen_contract.json"
    contract_p.write_text(json.dumps(raw_contract), encoding="utf-8")
    c_sha = hashlib.sha256(contract_p.read_bytes()).hexdigest()

    @contextlib.contextmanager
    def _fake_lock(_lock_dir: pathlib.Path, _gpu_uuid: str) -> Iterator[None]:
        yield

    ok_tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-18T00:00:00Z", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
        mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
    )
    monkeypatch.setattr(orch_mod, "verify_staged_harness", lambda **_kw: m_sha)
    monkeypatch.setattr(orch_mod, "query_resident_compute_apps", lambda _gpu: [])
    monkeypatch.setattr(orch_mod, "capture_gpu_telemetry", lambda _gpu: ok_tel)
    monkeypatch.setattr(orch_mod, "exclusive_gpu_lock", _fake_lock)

    arms_by_cell: dict[str, CodegenArmId] = {
        "A0_PTX_r0": "arm_a_ptx", "A1_PTX_r1": "arm_a_ptx",
        "B0_CUBIN_r0": "arm_b_cubin", "B1_CUBIN_r1": "arm_b_cubin",
    }
    for env_var in FORBIDDEN_CUDA_JIT_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)

    monkeypatch.setenv("CUDA_FORCE_PTX_JIT", "1")
    with pytest.raises(ValueError, match="CUDA_FORCE_PTX_JIT"):
        orch_main([
            "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
            "--harness-root", str(harness_root), "--harness-manifest", str(harness_manifest),
            "--expected-harness-manifest-sha256", m_sha, "--host", "diphtheria",
            "--scratch-root", str(scratch), "--assets-root", str(assets),
            "--out-dir", str(tmp_path / "out_env_fail"),
        ])
    monkeypatch.delenv("CUDA_FORCE_PTX_JIT")

    def _run_scenario(
        *,
        out_dir: pathlib.Path,
        a1_ulp_bump: int = 0,
        a1_nefc_bump: int = 0,
        b_ulp_bump: int = 0,
        fail_cell_rc: int | None = None,
    ) -> tuple[int, list[tuple[str, bool, bool]]]:
        launched: list[tuple[str, bool, bool]] = []

        def _fake_launch(
            *,
            cell: Stage4CellSpec,
            limits: HostVramLimits,
            venv_python: pathlib.Path,
            contract_path: pathlib.Path,
            expected_contract_sha256: str,
            harness_root: pathlib.Path,
            harness_manifest_path: pathlib.Path,
            expected_harness_manifest_sha256: str,
            scratch_root: pathlib.Path,
            assets_root: pathlib.Path,
            out_dir: pathlib.Path,
            cache_run_id: str,
            host_deadline_monotonic: float,
            refuse_cuda_jit_env: bool = False,
            warp_debug: bool = False,
        ) -> tuple[int, Stage4TimeoutReceipt | None, Stage4VramStopReceipt | None]:
            _ = (
                limits, venv_python, contract_path, expected_contract_sha256, harness_root,
                harness_manifest_path, expected_harness_manifest_sha256, assets_root, host_deadline_monotonic,
            )
            launched.append((cell.cell_id, refuse_cuda_jit_env, warp_debug))
            c_base = scratch_root / "caches" / cache_run_id / cell.host / cell.cache_cohort_id
            (c_base / "xdg").mkdir(parents=True, exist_ok=True)
            (c_base / "cuda").mkdir(parents=True, exist_ok=True)
            if fail_cell_rc is not None:
                (c_base / "xdg" / "partial.ptx").write_bytes(make_ptx_bytes(86))
                (c_base / "cuda" / "partial.bin").write_bytes(b"cuda-partial")
                return fail_cell_rc, None, None
            is_a1 = cell.cell_id == "A1_PTX_r1"
            is_b = cell.cell_id.startswith("B")
            write_codegen_cell_packet(
                tmp_path=tmp_path, run_dir=out_dir, cell=cell, arm_id=arms_by_cell[cell.cell_id],
                contract_sha=c_sha, manifest_sha=m_sha, bundle_sha=bundle_sha,
                ctrl_seq=ctrl_seq, lids=lids, lib_hashes=lib_hashes, cache_run_id=cache_run_id,
                qpos_ulp_bump=(a1_ulp_bump if is_a1 else (b_ulp_bump if is_b else 0)),
                nefc_bump=(a1_nefc_bump if is_a1 else 0),
            )
            return 0, None, None

        monkeypatch.setattr(orch_mod, "run_cell_with_guards", _fake_launch)
        rc = orch_main([
            "--contract", str(contract_p), "--expected-contract-sha256", c_sha,
            "--harness-root", str(harness_root), "--harness-manifest", str(harness_manifest),
            "--expected-harness-manifest-sha256", m_sha, "--host", "diphtheria",
            "--scratch-root", str(scratch), "--assets-root", str(assets),
            "--out-dir", str(out_dir),
        ])
        return rc, launched

    rc_stop, launched_stop = _run_scenario(out_dir=tmp_path / "out_arm_a_stop", a1_ulp_bump=1)
    assert rc_stop == 4
    assert launched_stop == [("A0_PTX_r0", True, True), ("A1_PTX_r1", True, True)]

    # R1 live gate: Arm A nefc_per_step diff stops BEFORE launching Arm B!
    rc_nefc, launched_nefc = _run_scenario(out_dir=tmp_path / "out_arm_a_nefc_stop", a1_nefc_bump=1)
    assert rc_nefc == 4
    assert launched_nefc == [("A0_PTX_r0", True, True), ("A1_PTX_r1", True, True)]

    # M4a: Worker failure archives XDG + CUDA failure cache snapshots and blobs before returning rc 2!
    out_fail = tmp_path / "out_worker_fail"
    rc_fail, launched_fail = _run_scenario(out_dir=out_fail, fail_cell_rc=2)
    assert rc_fail == 2
    assert launched_fail == [("A0_PTX_r0", True, True)]
    fail_xdg_tsv = out_fail / "cache_manifests" / "A0_PTX_r0_failure_xdg_leaves.tsv"
    fail_cuda_tsv = out_fail / "cache_manifests" / "A0_PTX_r0_failure_cuda_leaves.tsv"
    assert fail_xdg_tsv.is_file() and "partial.ptx" in fail_xdg_tsv.read_text(encoding="utf-8")
    assert fail_cuda_tsv.is_file() and "partial.bin" in fail_cuda_tsv.read_text(encoding="utf-8")

    out_ok = tmp_path / "out_ok"
    rc_ok, launched_ok = _run_scenario(out_dir=out_ok, b_ulp_bump=1)
    assert rc_ok == 0
    assert launched_ok == [
        ("A0_PTX_r0", True, True),
        ("A1_PTX_r1", True, True),
        ("B0_CUBIN_r0", True, True),
        ("B1_CUBIN_r1", True, True),
    ]
    summary = json.loads((out_ok / "host_run_summary_diphtheria.json").read_text(encoding="utf-8"))
    assert summary["host_wall_cap_s"] == 2400.0
    assert summary["completed_cells"] == 4
