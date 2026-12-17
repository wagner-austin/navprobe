"""The Phase 1 CLI's argument parser and the strict parsers for its required and enumerated arguments."""

from __future__ import annotations

import argparse
from typing import Literal

from navprobe_stage3b.phase0_constants import Hpc3GpuModel
from navprobe_stage3b.phase1_types import ExecutionLadderStage, SceneId


def require_arg(val: str | None, flag: str) -> str:
    if val is None or not val.strip():
        raise ValueError(f"Missing required argument: {flag}")
    return val.strip()


def parse_gpu_model(val: str | None) -> Hpc3GpuModel:
    s = require_arg(val, "--gpu-model")
    if s == "V100":
        return "V100"
    if s == "A30":
        return "A30"
    if s == "A100":
        return "A100"
    if s == "L40S":
        return "L40S"
    if s == "RTX6000":
        return "RTX6000"
    raise ValueError(f"Unsupported --gpu-model: {s!r}")


def parse_scene(val: str | None) -> SceneId:
    s = require_arg(val, "--scene")
    if s == "sharpa_wave":
        return "sharpa_wave"
    if s == "unitree_g1_with_hands":
        return "unitree_g1_with_hands"
    raise ValueError(f"Unsupported --scene: {s!r}")


def parse_ladder_stage(val: str | None) -> ExecutionLadderStage:
    s = require_arg(val, "--target-ladder-stage")
    if s == "ladder_n1":
        return "ladder_n1"
    if s == "ladder_n9":
        return "ladder_n9"
    if s == "ladder_n64":
        return "ladder_n64"
    if s == "ladder_large":
        return "ladder_large"
    if s == "ladder_timing":
        return "ladder_timing"
    raise ValueError(f"Unsupported --target-ladder-stage: {s!r}")


def parse_track1_stage(val: str | None) -> Literal["ladder_n1", "ladder_n9", "ladder_n64", "ladder_large"]:
    s = require_arg(val, "--target-ladder-stage")
    if s == "ladder_n1":
        return "ladder_n1"
    if s == "ladder_n9":
        return "ladder_n9"
    if s == "ladder_n64":
        return "ladder_n64"
    if s == "ladder_large":
        return "ladder_large"
    raise ValueError(f"Unsupported Track 3B-1 stage: {s!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3B Phase 1 v7 contract, audit, wrapper, and worker CLI")
    p.add_argument(
        "--mode",
        required=True,
        choices=[
            "export-contract",
            "freeze-inputs",
            "certify-prior-stages-cpu",
            "render-slurm-specs",
            "audit-rollout",
            "audit-edge",
            "audit-archive-ref-edge",
            "audit-cell-timing",
            "preflight-node-check",
            "run-track3b1-stage",
            "run-track3b1-single-cell",
            "run-track3b2-prewarm",
            "run-track3b2-job",
            "run-track3b2-single-trial",
        ],
    )
    p.add_argument("--frozen-contract-json")
    p.add_argument("--expected-contract-sha256")
    p.add_argument("--out", required=True)
    p.add_argument("--pinned-remote-paths-json")
    p.add_argument("--record-json")
    p.add_argument("--record-a-json")
    p.add_argument("--record-b-json")
    p.add_argument("--edge-id")
    p.add_argument("--ref-edge-id")
    p.add_argument("--cell-id")
    p.add_argument("--trial-spec-id")
    p.add_argument("--job-id-logical")
    p.add_argument("--trials-dir")
    p.add_argument("--artifacts-root")
    p.add_argument("--stage3a-archive-root")
    p.add_argument("--gpu-model")
    p.add_argument("--scene")
    p.add_argument("--nworld", type=int)
    p.add_argument("--target-ladder-stage")
    p.add_argument("--local-scenes-dir")
    p.add_argument("--scene-manifest")
    p.add_argument("--local-scenes-tar")
    p.add_argument("--image-record")
    p.add_argument("--expected-image-record-sha256")
    p.add_argument("--overlay-so")
    p.add_argument("--overlay-receipt")
    p.add_argument("--expected-overlay-receipt-sha256")
    p.add_argument("--input-manifest")
    p.add_argument("--expected-input-manifest-sha256")
    p.add_argument("--job-provenance-json")
    p.add_argument("--expected-job-provenance-sha256")
    p.add_argument("--certified-anchors-json")
    p.add_argument("--expected-certified-anchors-sha256")
    p.add_argument("--stage3a-t350-ckpt")
    p.add_argument("--prior-rollouts-dir")
    p.add_argument("--prior-rollouts-dirs", nargs="+")
    p.add_argument("--prior-cert-receipt")
    p.add_argument("--expected-prior-cert-receipt-sha256")
    p.add_argument("--expected-prior-cert-producer-image-sha256")
    p.add_argument("--expected-source-image-sha256")
    p.add_argument("--expected-certified-stages")
    p.add_argument("--bridge-source-image-sha256")
    p.add_argument("--bridge-additional-source-image-sha256", action="append")
    p.add_argument("--bridge-reason")
    p.add_argument("--approved-image-sha256")
    p.add_argument("--approved-overlay-sha256")
    p.add_argument("--approved-driver-version")
    p.add_argument("--approved-overlay-b-sha256")
    p.add_argument("--approved-driver-b-version")
    p.add_argument("--approved-self-t350-ckpt-sha256")
    p.add_argument("--no-require-slurm", action="store_true")
    p.add_argument("--allow-nonempty-cache", action="store_true")
    p.add_argument("--allow-unprobed-vram-profile", action="store_true")
    return p
