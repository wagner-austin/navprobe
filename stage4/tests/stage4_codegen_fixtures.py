"""Reusable synthetic fixtures for Stage 4 CUDA PTX-vs-CUBIN output-path boundary tests."""

from __future__ import annotations

import hashlib
import pathlib
import struct

import numpy as np
from navprobe_harness.cache_store import (
    FORBIDDEN_CUDA_JIT_ENV_VARS,
    persist_cache_snapshot,
)
from navprobe_harness.cuda_artifact import (
    ELF_MAGIC,
    ELFCLASS64,
    ELFDATA2LSB,
    EM_CUDA,
    ConditionalHelperReport,
    CudaCompileRecipe,
    CudaOutputFormat,
    LoadedModuleArtifact,
    parse_cubin_elf_header,
    parse_ptx_header,
)
from navprobe_harness.runtime_probe import LoadedLibraryHash
from navprobe_stage4.codegen_schema import (
    CodegenArmId,
    CudaOutputPathArm,
    CudaOutputPathSpec,
    Stage4CodegenEvidence,
)
from navprobe_stage4.receipts import Stage4PreflightReceipt
from navprobe_stage4.schema import (
    PINNED_SCENE_CLOSURE_SHA256,
    SCENE_DIMS,
    GpuTelemetrySnapshot,
    PhysicalWitnessVerdict,
    RuntimeProvenanceRecord,
    Stage4CellRecord,
    Stage4CellSpec,
    Stage4EdgeSpec,
    VramGuardVerdict,
)
from navprobe_stage4.witness import (
    compute_eleven_field_state_sha256,
    compute_final_seven_field_sha256,
)
from stage4_contract_fixtures import common_wheels_19, stack_def
from stage4_trace_fixtures import zero_eleven_state, zero_trace


def make_cubin_bytes(sm_arch: int = 86, virtual_arch: int | None = None, tail: bytes = b"") -> bytes:
    """Build minimal valid ELF64 little-endian EM_CUDA CUBIN header bytes targeting sm_arch."""
    virt = sm_arch if virtual_arch is None else virtual_arch
    buf = bytearray(80)
    buf[0:4] = ELF_MAGIC
    buf[4] = ELFCLASS64
    buf[5] = ELFDATA2LSB
    buf[6] = 1
    buf[7] = 51
    buf[8] = 7
    struct.pack_into("<HHI", buf, 16, 2, EM_CUDA, 1)
    struct.pack_into("<I", buf, 48, (virt << 16) | (sm_arch & 0xFF))
    return bytes(buf) + tail


def make_ptx_bytes(sm_arch: int = 86, comment: str = "") -> bytes:
    """Build minimal valid UTF-8 PTX text targeting sm_arch."""
    extra = f"// {comment}\n" if comment else ""
    return f"{extra}.version 8.8\n.target sm_{sm_arch}\n.address_size 64\n.visible .entry k() {{ ret; }}\n".encode()


def make_cu_source_bytes(comment: str = "") -> bytes:
    """Build minimal valid generated CUDA C++ source bytes persisted beside each module binary."""
    extra = f"// {comment}\n" if comment else ""
    return f'{extra}extern "C" __global__ void wp_mjw_step_kernel() {{}}\n'.encode()


def build_4cell_codegen_contract(
    *,
    bundle_sha: str,
    expected_lib_sha: dict[str, str],
    steps: int = 600,
    nworld: int = 1,
    ptx_target_arch: int = 86,
) -> tuple[dict[str, object], tuple[Stage4CellSpec, ...]]:
    """Build a valid 4-cell (A0, A1, B0, B1) sharpa_n1_s0_600 PTX-vs-CUBIN contract dict."""
    cells = (
        Stage4CellSpec(
            execution_order=0, execution_phase="phase1a_diphtheria_baseline",
            cell_id="A0_PTX_r0", stack_id="S0_BASE", host="diphtheria",
            scene_key="sharpa_n1_s0_600", scene="sharpa_wave", window="s0_600",
            nworld=nworld, steps=steps, nconmax=64, njmax=256, variant="ALL_W", repeat="r0",
            witness_scope="full_grasp_lift_and_taxels", input_bundle_rel="frozen_inputs/sharpa.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id="codegen_A0", cache_role="cohort_first_empty",
            cuda_output="ptx", ptx_target_arch=ptx_target_arch,
        ),
        Stage4CellSpec(
            execution_order=1, execution_phase="phase1a_diphtheria_baseline",
            cell_id="A1_PTX_r1", stack_id="S0_BASE", host="diphtheria",
            scene_key="sharpa_n1_s0_600", scene="sharpa_wave", window="s0_600",
            nworld=nworld, steps=steps, nconmax=64, njmax=256, variant="ALL_W", repeat="r1",
            witness_scope="full_grasp_lift_and_taxels", input_bundle_rel="frozen_inputs/sharpa.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id="codegen_A1", cache_role="cohort_first_empty",
            cuda_output="ptx", ptx_target_arch=ptx_target_arch,
        ),
        Stage4CellSpec(
            execution_order=2, execution_phase="phase1b_diphtheria_interventions",
            cell_id="B0_CUBIN_r0", stack_id="S0_BASE", host="diphtheria",
            scene_key="sharpa_n1_s0_600", scene="sharpa_wave", window="s0_600",
            nworld=nworld, steps=steps, nconmax=64, njmax=256, variant="ALL_W", repeat="r0",
            witness_scope="full_grasp_lift_and_taxels", input_bundle_rel="frozen_inputs/sharpa.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id="codegen_B0", cache_role="cohort_first_empty",
            cuda_output="cubin", ptx_target_arch=ptx_target_arch,
        ),
        Stage4CellSpec(
            execution_order=3, execution_phase="phase1b_diphtheria_interventions",
            cell_id="B1_CUBIN_r1", stack_id="S0_BASE", host="diphtheria",
            scene_key="sharpa_n1_s0_600", scene="sharpa_wave", window="s0_600",
            nworld=nworld, steps=steps, nconmax=64, njmax=256, variant="ALL_W", repeat="r1",
            witness_scope="full_grasp_lift_and_taxels", input_bundle_rel="frozen_inputs/sharpa.npz",
            input_bundle_sha256=bundle_sha, watchdog_timeout_s=600,
            cache_cohort_id="codegen_B1", cache_role="cohort_first_empty",
            cuda_output="cubin", ptx_target_arch=ptx_target_arch,
        ),
    )
    edges = (
        Stage4EdgeSpec(
            edge_id="within_arm_a_ptx", stratum="within_stack_repeatability",
            cell_a="A0_PTX_r0", cell_b="A1_PTX_r1",
            expect_exact_match=True, triggers_stop_on_diff=True,
        ),
        Stage4EdgeSpec(
            edge_id="within_arm_b_cubin", stratum="within_stack_repeatability",
            cell_a="B0_CUBIN_r0", cell_b="B1_CUBIN_r1",
            expect_exact_match=True, triggers_stop_on_diff=True,
        ),
        Stage4EdgeSpec(
            edge_id="cross_path_r0", stratum="cross_path_cuda_output_observational",
            cell_a="A0_PTX_r0", cell_b="B0_CUBIN_r0",
            expect_exact_match=None, triggers_stop_on_diff=False,
        ),
        Stage4EdgeSpec(
            edge_id="cross_path_r1", stratum="cross_path_cuda_output_observational",
            cell_a="A1_PTX_r1", cell_b="B1_CUBIN_r1",
            expect_exact_match=None, triggers_stop_on_diff=False,
        ),
    )
    exp = CudaOutputPathSpec(
        arms={
            "arm_a_ptx": CudaOutputPathArm(arm_id="arm_a_ptx", cuda_output="ptx", ptx_target_arch=ptx_target_arch),
            "arm_b_cubin": CudaOutputPathArm(arm_id="arm_b_cubin", cuda_output="cubin", ptx_target_arch=ptx_target_arch),
        },
        cell_arms={
            "A0_PTX_r0": "arm_a_ptx",
            "A1_PTX_r1": "arm_a_ptx",
            "B0_CUBIN_r0": "arm_b_cubin",
            "B1_CUBIN_r1": "arm_b_cubin",
        },
        max_aggregate_wall_s=2400,
        expected_loaded_library_sha256=expected_lib_sha,
    )
    raw: dict[str, object] = {
        "schema_version": "stage4_contract_v5_1",
        "common_transitive_wheels_19": common_wheels_19(),
        "stacks": [stack_def("S0_BASE")],
        "planned_cells": [c.model_dump() for c in cells],
        "planned_edges": [e.model_dump() for e in edges],
        "cuda_output_path_experiment": exp.model_dump(),
    }
    return raw, cells


def write_frozen_sharpa_bundle(
    assets_dir: pathlib.Path,
    *,
    steps: int = 600,
    nworld: int = 1,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write a deterministic zero-valued sharpa_wave frozen input bundle under assets_dir."""
    dims = SCENE_DIMS["sharpa_wave"]
    (assets_dir / "frozen_inputs").mkdir(parents=True, exist_ok=True)
    bundle_p = assets_dir / "frozen_inputs/sharpa.npz"
    qpos0 = np.zeros((nworld, dims["nq"]), dtype=np.dtype("<f4"))
    qvel0 = np.zeros((nworld, dims["nv"]), dtype=np.dtype("<f4"))
    ctrl_seq = np.zeros((steps, nworld, dims["nu"]), dtype=np.dtype("<f4"))
    lids = np.arange(nworld, dtype=np.dtype("<i4"))
    np.savez(str(bundle_p), qpos0=qpos0, qvel0=qvel0, ctrl_seq=ctrl_seq, logical_env_ids=lids)
    return hashlib.sha256(bundle_p.read_bytes()).hexdigest(), qpos0, qvel0, ctrl_seq, lids


def write_codegen_cell_packet(
    *,
    tmp_path: pathlib.Path,
    run_dir: pathlib.Path,
    cell: Stage4CellSpec,
    arm_id: CodegenArmId,
    contract_sha: str,
    manifest_sha: str,
    bundle_sha: str,
    ctrl_seq: np.ndarray,
    lids: np.ndarray,
    lib_hashes: tuple[LoadedLibraryHash, ...],
    cache_run_id: str = "run_codegen_test",
    qpos_ulp_bump: int = 0,
    qvel_neg_zero: bool = False,
    t0_ctrl_bump: float = 0.0,
    nefc_bump: int = 0,
    geom_bump: float = 0.0,
    geom_nan: bool = False,
    raw_csr_swap: bool = False,
    include_two_contacts: bool = False,
    artifact_bytes: bytes | None = None,
    artifact_filename: str | None = None,
    effective_output_override: CudaOutputFormat | None = None,
    effective_arch_override: int | None = None,
    fast_math_override: bool = False,
    fallback_reason_override: str = "available",
    omit_recipe: bool = False,
    omit_source_meta: bool = False,
    skip_source_in_xdg_cache: bool = False,
    omit_codegen_evidence: bool = False,
    omit_logs: bool = False,
    skip_artifact_in_xdg_cache: bool = False,
    process_uuid_override: str | None = None,
) -> tuple[Stage4CellRecord, dict[str, object]]:
    """Persist one synthetic Stage 4 codegen cell packet using the real cache_store writer."""
    dims = SCENE_DIMS["sharpa_wave"]
    steps, nworld = cell.steps, cell.nworld
    tr_fields = zero_trace(scene="sharpa_wave", n_frames=steps + 1, nworld=nworld)
    if qpos_ulp_bump != 0:
        u32 = tr_fields["qpos"].view(np.uint32)
        u32[3, 0, 0] = np.uint32(int(u32[3, 0, 0]) + qpos_ulp_bump)
    if qvel_neg_zero:
        tr_fields["qvel"].view(np.uint32)[1, 0, 0] = np.uint32(0x80000000)

    nefc_arr = np.zeros((steps, nworld), dtype=np.dtype("<i4"))
    if nefc_bump != 0:
        nefc_arr[1, 0] = np.int32(nefc_bump)
    nacon_arr = np.zeros((steps,), dtype=np.dtype("<i4"))
    contact_offsets = np.zeros((steps + 1,), dtype=np.dtype("<i4"))
    contact_wids = np.zeros((0,), dtype=np.dtype("<i4"))
    contact_geoms = np.zeros((0, 2), dtype=np.dtype("<i4"))
    if include_two_contacts:
        nacon_arr[0] = 2
        contact_offsets[1:] = 2
        contact_wids = np.zeros((2,), dtype=np.dtype("<i4"))
        contact_geoms = np.asarray([[3, 4], [1, 2]] if raw_csr_swap else [[1, 2], [3, 4]], dtype=np.dtype("<i4"))

    bcom = np.ones((steps + 1, nworld, dims["nbody"] - 1), dtype=np.dtype("<f8"))
    if geom_bump != 0.0:
        bcom[1, 0, 0] = np.float64(1.0 + geom_bump)
    if geom_nan:
        bcom[1, 0, 0] = np.float64("nan")

    tr_p = run_dir / f"{cell.cell_id}_trace.npz"
    np.savez(
        str(tr_p),
        qpos=tr_fields["qpos"], qvel=tr_fields["qvel"], qacc=tr_fields["qacc"],
        qfrc_smooth=tr_fields["qfrc_smooth"], qfrc_constraint=tr_fields["qfrc_constraint"],
        qacc_warmstart=tr_fields["qacc_warmstart"], sensordata=tr_fields["sensordata"],
        logical_env_ids=lids, applied_ctrl_seq=ctrl_seq,
        mj_overflow_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
        warp_error_per_step=np.zeros((steps,), dtype=np.dtype("<i4")),
        nefc_per_step=nefc_arr,
        nacon_per_step=nacon_arr,
        contact_offsets=contact_offsets,
        contact_worldid_flat=contact_wids,
        contact_geom_flat=contact_geoms,
        body_com_z_kin=bcom,
        min_moving_coll_geom_z_tw=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
        mug_bottom_z_kin=np.ones((steps + 1, nworld), dtype=np.dtype("<f8")),
    )
    st_11 = zero_eleven_state(scene="sharpa_wave", nworld=nworld)
    if t0_ctrl_bump != 0.0:
        st_11["ctrl"][0, 0] = np.float32(t0_ctrl_bump)
    t0_sha11 = compute_eleven_field_state_sha256(st_11, scene="sharpa_wave", nworld=nworld)
    t0_p = run_dir / f"{cell.cell_id}_t0_state.npz"
    np.savez(
        str(t0_p),
        pre_qpos=st_11["qpos"], pre_qvel=st_11["qvel"], pre_qacc=st_11["qacc"],
        pre_qfrc_smooth=st_11["qfrc_smooth"], pre_qfrc_constraint=st_11["qfrc_constraint"],
        pre_qacc_warmstart=st_11["qacc_warmstart"], pre_ctrl=st_11["ctrl"],
        pre_time=st_11["time"], pre_qfrc_applied=st_11["qfrc_applied"],
        pre_xfrc_applied=st_11["xfrc_applied"], pre_sensordata=st_11["sensordata"],
        post_qpos=st_11["qpos"], post_qvel=st_11["qvel"], post_qacc=st_11["qacc"],
        post_qfrc_smooth=st_11["qfrc_smooth"], post_qfrc_constraint=st_11["qfrc_constraint"],
        post_qacc_warmstart=st_11["qacc_warmstart"], post_ctrl=st_11["ctrl"],
        post_time=st_11["time"], post_qfrc_applied=st_11["qfrc_applied"],
        post_xfrc_applied=st_11["xfrc_applied"], post_sensordata=st_11["sensordata"],
    )

    pre_rec = Stage4PreflightReceipt(
        cell_id=cell.cell_id, stack_id=cell.stack_id, host=cell.host, contract_sha256=contract_sha,
        harness_source_manifest_sha256=manifest_sha, navprobe_stage4_module_file="/src/navprobe_stage4/__init__.py",
        python_version="3.12.15", python_executable="/venv/bin/python", installed_tree_sha256="e" * 64,
        installed_distribution_count=21, warp_so_sha256="f" * 64, warp_clang_so_sha256="1" * 64,
        overlay_so_sha256=None, verified_utc_iso="2026-12-18T00:00:00Z",
    )
    pre_p = run_dir / f"{cell.cell_id}_preflight_receipt.json"
    pre_p.write_text(pre_rec.model_dump_json(indent=2) + "\n", encoding="utf-8")

    empty_dir = tmp_path / "cache_empty_src"
    empty_dir.mkdir(exist_ok=True)
    post_xdg_dir = tmp_path / f"cache_post_{cell.cell_id}"
    if post_xdg_dir.exists():
        for child in sorted(post_xdg_dir.rglob("*"), reverse=True):
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    post_xdg_dir.mkdir(parents=True, exist_ok=True)

    assert cell.cuda_output is not None and cell.ptx_target_arch is not None
    fmt: CudaOutputFormat = cell.cuda_output
    arch = cell.ptx_target_arch
    raw_bin = artifact_bytes if artifact_bytes is not None else (
        make_ptx_bytes(arch) if fmt == "ptx" else make_cubin_bytes(arch)
    )
    raw_src = make_cu_source_bytes()
    bin_name = artifact_filename if artifact_filename is not None else f"wp_mjw_step.sm{arch}.{fmt}"
    bin_rel = f"warp/1.20.0/{bin_name}"
    src_rel = "warp/1.20.0/wp_mjw_step.cu"
    if not skip_artifact_in_xdg_cache:
        bin_path = post_xdg_dir / bin_rel
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        bin_path.write_bytes(raw_bin)
    if not skip_source_in_xdg_cache:
        src_path_disk = post_xdg_dir / src_rel
        src_path_disk.parent.mkdir(parents=True, exist_ok=True)
        src_path_disk.write_bytes(raw_src)

    pre_x = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_xdg_leaves.tsv")
    pre_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_pre_cuda_leaves.tsv")
    post_x = persist_cache_snapshot(cache_dir=post_xdg_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_xdg_leaves.tsv")
    post_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_worker_post_cuda_leaves.tsv")
    orch_x = persist_cache_snapshot(cache_dir=post_xdg_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_xdg_leaves.tsv")
    orch_c = persist_cache_snapshot(cache_dir=empty_dir, out_dir=run_dir, manifest_rel=f"cache_manifests/{cell.cell_id}_orch_post_exit_cuda_leaves.tsv")

    logs_dir = run_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    stdout_rel = f"logs/{cell.cell_id}.stdout.log"
    stderr_rel = f"logs/{cell.cell_id}.stderr.log"
    if not omit_logs:
        (run_dir / stdout_rel).write_text("WARP_DEBUG=1 compile log\n", encoding="utf-8")
        (run_dir / stderr_rel).write_text("", encoding="utf-8")
    else:
        (run_dir / stdout_rel).unlink(missing_ok=True)
        (run_dir / stderr_rel).unlink(missing_ok=True)

    actual_fmt: CudaOutputFormat = "cubin" if bin_name.endswith(".cubin") else "ptx"
    ptx_meta = parse_ptx_header(raw_bin) if actual_fmt == "ptx" else None
    cubin_meta = parse_cubin_elf_header(raw_bin) if actual_fmt == "cubin" else None
    loaded_art = LoadedModuleArtifact(
        module_name="mujoco_warp.step",
        module_hash_hex="ab" * 16,
        block_dim=256,
        binary_path=f"/scratch/caches/{cache_run_id}/{cell.host}/{cell.cache_cohort_id}/xdg/{bin_rel}",
        binary_rel=bin_rel,
        binary_sha256=hashlib.sha256(raw_bin).hexdigest(),
        binary_bytes=len(raw_bin),
        output_format=actual_fmt,
        compile_arch=arch if effective_arch_override is None else effective_arch_override,
        arch_suffix="",
        source_path=(
            None
            if omit_source_meta
            else f"/scratch/caches/{cache_run_id}/{cell.host}/{cell.cache_cohort_id}/xdg/{src_rel}"
        ),
        source_filename=None if omit_source_meta else "wp_mjw_step.cu",
        source_rel=None if omit_source_meta else src_rel,
        source_sha256=None if omit_source_meta else hashlib.sha256(raw_src).hexdigest(),
        source_bytes=None if omit_source_meta else len(raw_src),
        fallback_reason=fallback_reason_override,
        recipe=(
            None
            if omit_recipe
            else CudaCompileRecipe(
                debug=False,
                optimization_level=3,
                verify_fp=False,
                fast_math=fast_math_override,
                fuse_fp=True,
                lineinfo=False,
            )
        ),
        ptx_meta=ptx_meta,
        cubin_meta=cubin_meta,
    )
    codegen_ev_rel: str | None = None
    codegen_ev_sha: str | None = None
    if not omit_codegen_evidence:
        ev = Stage4CodegenEvidence(
            cell_id=cell.cell_id,
            arm_id=arm_id,
            requested_cuda_output=fmt,
            requested_ptx_target_arch=arch,
            warp_config_cuda_output_before_init=fmt,
            warp_config_ptx_target_arch_before_init=arch,
            effective_cuda_output=fmt if effective_output_override is None else effective_output_override,
            effective_compile_arch=arch if effective_arch_override is None else effective_arch_override,
            warp_debug_enabled=True,
            forbidden_env_absent=FORBIDDEN_CUDA_JIT_ENV_VARS,
            loaded_libraries_pre=lib_hashes[:1],
            loaded_libraries_post=lib_hashes,
            loaded_modules=(loaded_art,),
            conditional_helpers=ConditionalHelperReport(warp_debug_enabled=True),
            stdout_log_rel=stdout_rel,
            stderr_log_rel=stderr_rel,
        )
        ev_p = run_dir / f"{cell.cell_id}_codegen_evidence.json"
        ev_bytes = (ev.model_dump_json(indent=2) + "\n").encode("utf-8")
        ev_p.write_bytes(ev_bytes)
        codegen_ev_rel = ev_p.name
        codegen_ev_sha = hashlib.sha256(ev_bytes).hexdigest()

    tel = GpuTelemetrySnapshot(
        captured_utc_iso="2026-12-18T00:00:00Z", gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4",
        sm_clock_mhz=1000, mem_clock_mhz=6000, temp_c=40, power_w=30.0, gpu_util_pct=5,
        mem_used_mib=500.0, mem_free_mib=11500.0, mem_total_mib=12288.0, telemetry_ok=True,
    )
    vg = VramGuardVerdict(
        passed=True, host="diphtheria", phase="post_cell", total_device_used_mib=500.0,
        total_device_free_mib=11500.0, wp_pool_highwater_mib=100.0,
        wp_pool_highwater_source="wp.get_mempool_used_mem_high", reasons=(),
    )
    rec = Stage4CellRecord(
        cell_id=cell.cell_id, execution_order=cell.execution_order, execution_phase=cell.execution_phase,
        stack_id=cell.stack_id, host=cell.host, scene_key=cell.scene_key, scene=cell.scene,
        window=cell.window, nworld=cell.nworld, steps=cell.steps, variant=cell.variant, repeat=cell.repeat,
        process_uuid=process_uuid_override if process_uuid_override is not None else f"proc-{cell.cell_id}",
        pid=123, start_utc_iso="2026-12-18T00:00:00Z", end_utc_iso="2026-12-18T00:00:01Z",
        elapsed_wall_s=1.0, compile_and_capture_wall_s=0.5, rollout_wall_s=0.5,
        input_bundle_sha256=bundle_sha, scene_closure_sha256=PINNED_SCENE_CLOSURE_SHA256,
        contract_sha256=contract_sha, harness_source_manifest_sha256=manifest_sha,
        preflight_receipt_rel=pre_p.name, preflight_receipt_sha256=hashlib.sha256(pre_p.read_bytes()).hexdigest(),
        cache_run_id=cache_run_id, cache_cohort_id=cell.cache_cohort_id, cache_role=cell.cache_role,
        xdg_cache_home=f"/scratch/caches/{cache_run_id}/{cell.host}/{cell.cache_cohort_id}/xdg",
        cuda_cache_path=f"/scratch/caches/{cache_run_id}/{cell.host}/{cell.cache_cohort_id}/cuda",
        xdg_cache_init_entries=pre_x.entries, cuda_cache_init_entries=pre_c.entries,
        xdg_cache_pre_sha256=pre_x.tree_sha256, cuda_cache_pre_sha256=pre_c.tree_sha256,
        xdg_cache_pre_manifest_rel=pre_x.manifest_rel, cuda_cache_pre_manifest_rel=pre_c.manifest_rel,
        xdg_cache_post_entries=post_x.entries, cuda_cache_post_entries=post_c.entries,
        xdg_cache_post_sha256=post_x.tree_sha256, cuda_cache_post_sha256=post_c.tree_sha256,
        xdg_cache_post_manifest_rel=post_x.manifest_rel, cuda_cache_post_manifest_rel=post_c.manifest_rel,
        trace_npz_rel=tr_p.name, trace_npz_sha256=hashlib.sha256(tr_p.read_bytes()).hexdigest(),
        t0_state_npz_rel=t0_p.name, t0_state_npz_sha256=hashlib.sha256(t0_p.read_bytes()).hexdigest(),
        t0_pre_capture_eleven_field_sha256=t0_sha11, t0_post_restore_eleven_field_sha256=t0_sha11,
        t0_restore_matched=True, final_seven_field_sha256=compute_final_seven_field_sha256(tr_fields),
        step_cursor=steps, mj_overflow_union=0, warp_error_union=0, all_finite=True,
        runtime_provenance=RuntimeProvenanceRecord(
            python_executable="/venv/bin/python", python_version="3.12.15", hostname="diphtheria",
            gpu_uuid="GPU-25e998e8-f489-3a3a-d1c4-de2bdcffd4b4", gpu_name="RTX A2000", gpu_arch="sm_86",
            driver_version="615.78.08", warp_version="1.20.0+cu12", warp_cuda_toolkit_version=12090,
            warp_nvrtc_version="12.9", warp_config_mode="release", warp_config_enable_backward=False,
            warp_config_verify_cuda=False, mujoco_version="4.1.0", mujoco_warp_version="4.1.0",
            numpy_version="2.5.5", loaded_cuda_nvrtc_maps=("/venv/warp/bin/warp.so", "/usr/lib/libcuda.so.1"),
            overlay_so_sha256=None, overlay_abi_version=None, effective_model_options_sha256="2" * 64,
            effective_model_options={"timestep": 0.002},
        ),
        physical_witness=PhysicalWitnessVerdict(
            passed=True, scene="sharpa_wave", witness_scope="full_grasp_lift_and_taxels",
            all_finite=True, min_body_com_z_m=0.5, min_moving_coll_geom_z_m=0.01,
            env0_mug_min_z_m=0.02, env0_mug_lift_delta_m=0.06, env0_max_distinct_active_taxels=220,
            min_world_cum_contacts=10, errors=(),
        ),
        telemetry_pre=tel, telemetry_post=tel, vram_pre=vg, vram_post=vg,
        codegen_evidence_rel=codegen_ev_rel, codegen_evidence_sha256=codegen_ev_sha,
        passed=True, failure_reason="",
    )
    (run_dir / f"{cell.cell_id}_record.json").write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    chain_row: dict[str, object] = {
        "execution_order": cell.execution_order, "cell_id": cell.cell_id, "cache_run_id": cache_run_id,
        "cache_cohort_id": cell.cache_cohort_id, "cache_role": cell.cache_role,
        "pre_xdg_entries": pre_x.entries, "pre_xdg_sha256": pre_x.tree_sha256, "pre_xdg_manifest_rel": pre_x.manifest_rel,
        "pre_cuda_entries": pre_c.entries, "pre_cuda_sha256": pre_c.tree_sha256, "pre_cuda_manifest_rel": pre_c.manifest_rel,
        "post_exit_xdg_entries": orch_x.entries, "post_exit_xdg_sha256": orch_x.tree_sha256, "post_exit_xdg_manifest_rel": orch_x.manifest_rel,
        "post_exit_cuda_entries": orch_c.entries, "post_exit_cuda_sha256": orch_c.tree_sha256, "post_exit_cuda_manifest_rel": orch_c.manifest_rel,
    }
    return rec, chain_row
