"""Valid Phase 0 capability-probe records and their parts, which tests change one field at a time."""

from __future__ import annotations

from typing import Literal

from navprobe_stage3b.phase0_compare import evaluate_stage_resource_guard
from navprobe_stage3b.phase0_constants import (
    COHORT_PACKAGE_PINS,
    PINNED_STAGE3A_SCENE_CLOSURE_FILES,
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    ProbeStageId,
    expected_trace_word_count,
)
from navprobe_stage3b.phase0_host_schema import (
    SlurmNodeContext,
    StageResourceCheck,
    VramReading,
    WarpRuntimeProvenance,
)
from navprobe_stage3b.phase0_schema import (
    CapabilityProbeRecord,
    CuptiProbeResult,
    OverlayBuildReceipt,
    SceneProbeParityResult,
    WitnessInjectionResult,
)
from stage2_pkg.schema import CuptiDropQueryResult, CuptiProfileReport, CuptiTopKernel

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
COMMIT_40 = "1" * 40


def make_vram(gpu_uuid: str = "GPU-111", gpu_name: str = "Tesla V100-PCIE-16GB", free_mib: float = 15500.0) -> VramReading:
    return VramReading(
        telemetry_ok=True,
        source="nvidia-smi:uuid_matched",
        expected_gpu_uuid=gpu_uuid,
        gpu_uuid=gpu_uuid,
        gpu_name=gpu_name,
        driver_version="570.124.06",
        total_mib=16384.0,
        used_mib=200.0,
        free_mib=free_mib,
    )


def make_guard(stage: ProbeStageId, vram: VramReading | None = None, pool_mib: float = 64.0) -> StageResourceCheck:
    return evaluate_stage_resource_guard(
        stage=stage, gpu_model="V100", vram=vram or make_vram(), wp_pool_highwater_mib=pool_mib
    )


def make_receipt(
    compiled_arch_symbol: int = 70,
    cudart_version_symbol: int = 12080,
    elf_sections: list[str] | None = None,
) -> OverlayBuildReceipt:
    return OverlayBuildReceipt(
        cohort="cu128",
        target_arch="sm_70",
        target_arch_int=70,
        compiled_arch_symbol=compiled_arch_symbol,
        cudart_version_symbol=cudart_version_symbol,
        warp_commit="40c0224dcff24eddfdccfc0dd74eaa04ef69c8e9",
        cccl_commit="5fb1013e3c6f72877a2ebd30f54fe5158d64eec4",
        nvcc_path="/usr/local/cuda/bin/nvcc",
        nvcc_version="release 12.8",
        gxx_version="g++ 13.3.0",
        command=["nvcc"],
        dep_command=["nvcc", "-M"],
        inputs_sha256={"det_overlay_cu": HEX_A},
        dep_raw_file="overlay_dep_raw_cu128_sm_70.txt",
        dep_raw_sha256=HEX_A,
        included_header_count=100,
        included_closure_digest_sha256=HEX_B,
        header_closure_tar_file="overlay_header_closure_cu128_sm_70.tar.gz",
        header_closure_tar_sha256=HEX_C,
        cuobjdump_elf_sections=elf_sections if elf_sections is not None else ["det_overlay.1.sm_70.cubin"],
        output_so_name="libwarp_det_overlay_cu128_sm_70.so",
        output_so_sha256=HEX_D,
        output_so_bytes=1024,
    )


def make_scene_probe(
    scene: Literal["sharpa_wave", "unitree_g1_with_hands"],
    *,
    passed: bool = True,
    t0_restore_matched: bool = True,
    step_cursor: int = 10,
    all_finite: bool = True,
    physical_witness_passed: bool = True,
) -> SceneProbeParityResult:
    sc_lit: Literal["sharpa_wave", "unitree_g1_with_hands"] = scene
    variants = ("W_eager", "W_graph", "U_graph", "PR_graph")
    return SceneProbeParityResult(
        scene=sc_lit,
        nworld=1,
        steps=10,
        capability_scope_note="s0..10 capability probe only",
        trace_npz_rel_by_variant={v: f"probe_trace_{sc_lit}_{v}.npz" for v in variants},
        trace_npz_sha256_by_variant={v: HEX_A for v in variants},
        t0_pre_capture_sha256=HEX_B,
        t0_post_restore_sha256_by_variant={v: (HEX_B if t0_restore_matched else HEX_C) for v in variants},
        t0_restore_matched=t0_restore_matched,
        step_cursor_by_variant={v: step_cursor for v in variants},
        all_finite=all_finite,
        physical_witness_passed=physical_witness_passed,
        min_moving_coll_geom_z_m=-0.010,
        min_body_com_z_m=0.100,
        compared_float32_words_per_pair=expected_trace_word_count(sc_lit, 1, 10),
        w_eager_vs_w_graph_unequal_words=0,
        w_graph_vs_u_graph_unequal_words=0,
        w_graph_vs_pr_graph_unequal_words=0,
        w_graph_final_seven_field_sha256=HEX_C,
        u_graph_final_seven_field_sha256=HEX_C,
        pr_graph_final_seven_field_sha256=HEX_C,
        mj_overflow_union=0,
        warp_error_union=0,
        passed=passed,
        errors=[] if passed else ["injected"],
    )


def make_cupti_report(health_ok: bool = True, dropped: int = 0) -> CuptiProfileReport:
    q = CuptiDropQueryResult(
        phase="measured", context_id=0, context_handle_hex="0x0", stream_id=0, ok=True, dropped=dropped, error=None
    )
    return CuptiProfileReport(
        raw_events_jsonl_gz="cupti_probe.jsonl.gz",
        raw_events_sha256=HEX_A,
        record_count=500,
        kernel_record_count=400,
        memset_record_count=90,
        memcpy_record_count=10,
        warmup_invalid_timestamp_count=0,
        invalid_timestamp_count=0,
        mapped_context_handles={"1": "0x1234"},
        drop_query_semantics_note="global zero-drop witness",
        warmup_drop_queries=[q],
        measured_drop_queries=[q],
        all_drop_queries_ok=health_ok,
        warmup_dropped_total=0,
        measured_dropped_total=dropped,
        health_ok=health_ok,
        health_errors=[] if health_ok else ["drop"],
        gpu_union_ms_per_step=1.2,
        gpu_sum_ms_per_step=1.3,
        gpu_overlap_ms_per_step=0.1,
        unattributed_wall_gap_ms_per_step=0.2,
        buckets_ms_per_step={"cub_radix_sort": 0.4},
        buckets_pct_of_gpu_union={"cub_radix_sort": 33.3},
        buckets_pct_of_gpu_sum={"cub_radix_sort": 30.8},
        top_kernels=[CuptiTopKernel(event="k", bucket="cub_radix_sort", count=10, total_ms=2.0, ms_per_step=0.4)],
    )


def make_cupti_probe_ok() -> CuptiProbeResult:
    return CuptiProbeResult(
        attempted=True,
        passed=True,
        steps=5,
        measured_wall_ms=14.2,
        t0_pre_capture_sha256=HEX_B,
        t0_post_restore_sha256=HEX_B,
        t0_restore_matched=True,
        step_cursor=5,
        mj_overflow_union=0,
        warp_error_union=0,
        final_state_all_finite=True,
        final_state_npz_rel="cupti_probe_cu128_V100.final_state.npz",
        final_state_npz_sha256=HEX_C,
        cupti_vs_pr_step_parity_checked=True,
        cupti_vs_pr_step_unequal_words=0,
        report=make_cupti_report(),
        error="",
    )


def make_slurm_ctx(
    *,
    restart_count: int = 0,
    env_git_commit: str = COMMIT_40,
    image_record_image_path: str = "/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
    image_record_image_sha256: str = HEX_A,
    image_record_build_job_id: str = "60488190",
) -> SlurmNodeContext:
    return SlurmNodeContext(
        hostname="hpc3-gpu-16-00",
        slurm_job_id="99999",
        slurm_restart_count=restart_count,
        slurm_partition="free-gpu",
        slurm_nodelist="hpc3-gpu-16-00",
        slurm_job_qos="low",
        slurm_job_qos_source="env",
        cuda_visible_devices="0",
        tmpdir="/tmp/99999",
        warp_cache_dir="/tmp/99999/warp_cache",
        image_record_path="/pub/wagnera3/navprobe-stage3b/pinned_refs/image_record.json",
        image_record_sha256=HEX_B,
        image_record_image_path=image_record_image_path,
        image_record_image_sha256=image_record_image_sha256,
        image_record_git_commit=COMMIT_40,
        image_record_build_job_id=image_record_build_job_id,
        container_env_git_commit=env_git_commit,
        apptainer_container_env="/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
        apptainer_container_source="APPTAINER_CONTAINER",
        container_image_path="/pub/wagnera3/images/navprobe-cu128-v2-a1/navprobe-cu128.sif",
        container_image_sha256=HEX_A,
        container_image_sha256_verified=True,
    )


def make_warp_rt() -> WarpRuntimeProvenance:
    return WarpRuntimeProvenance(
        warp_package_version="1.20.0+cu12",
        warp_toolkit_version="12.8",
        warp_driver_version="12.8",
        cuda_driver_api_version=12080,
        nvrtc_version="12.8",
        nvrtc_source="warp_runtime_wp_nvrtc_version",
        nvrtc_supported_archs=[70, 75, 80, 86, 89, 120],
        overlay_cudart_version=12080,
    )


def make_complete_positive_record() -> CapabilityProbeRecord:
    vram = make_vram()
    guards = [
        make_guard("prelaunch", vram),
        make_guard("synthetic", vram),
        make_guard("sharpa_wave", vram),
        make_guard("unitree_g1_with_hands", vram),
        make_guard("cupti", vram),
    ]
    return CapabilityProbeRecord(
        cohort="cu128",
        gpu_model_requested="V100",
        expected_arch="sm_70",
        detected_arch="sm_70",
        detected_sm_count=80,
        detected_gpu_name="Tesla V100-PCIE-16GB",
        detected_gpu_uuid="GPU-111",
        detected_driver_version="570.124.06",
        driver_major_ge_580_necessary_not_sufficient=False,
        warp_runtime=make_warp_rt(),
        python_version="3.12.3",
        installed_packages=dict(COHORT_PACKAGE_PINS["cu128"]),
        installed_package_record_sha256={k: HEX_A for k in COHORT_PACKAGE_PINS["cu128"]},
        slurm_context=make_slurm_ctx(),
        vram_pre=vram,
        vram_post=vram,
        stage_resource_guards=guards,
        overlay_so_path="/pub/wagnera3/navprobe-stage3b/libwarp_det_overlay_cu128_sm_70.so",
        overlay_so_sha256=HEX_D,
        overlay_build_receipt_path="/pub/wagnera3/navprobe-stage3b/overlay_build_manifest_cu128_sm_70.json",
        overlay_build_receipt_sha256=HEX_B,
        overlay_build_receipt_so_sha256=HEX_D,
        overlay_abi_version=2,
        overlay_compiled_arch=70,
        overlay_cudart_version=12080,
        scene_closure_sha256=PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
        scene_closure_file_count=PINNED_STAGE3A_SCENE_CLOSURE_FILES,
        synthetic_counterexamples_attempted=True,
        synthetic_counterexamples_passed=True,
        synthetic_raw_bits_sha256=HEX_C,
        witness_injection=WitnessInjectionResult(
            attempted=True, passed=True, step0_mj_or=6, step0_wp_err=5, step1_mj_or=0, step1_wp_err=0, cursor=2, error=""
        ),
        scene_probes=[make_scene_probe("sharpa_wave"), make_scene_probe("unitree_g1_with_hands")],
        cupti_probe=make_cupti_probe_ok(),
        failed_stage=None,
        overall_passed=True,
        errors=[],
    )
