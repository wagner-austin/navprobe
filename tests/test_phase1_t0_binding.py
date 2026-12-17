"""V8-1 t0 binding: freeze CLI, preserved checkpoint, production pins builder and the NONE_W binder."""

from __future__ import annotations

import hashlib
import pathlib
import sys
import types
from typing import Literal

import numpy as np
import pytest
from test_phase1_runtime import build_consistent_state_and_fields

import navprobe_stage3b.phase1_exec_track1_stage as track1_stage_mod
import navprobe_stage3b.phase1_inputs as inputs_mod
import navprobe_stage3b.phase1_t0_binding as t0_binding_mod
from navprobe_stage3b.phase0_constants import PINNED_STAGE3A_SCENE_CLOSURE_SHA256
from navprobe_stage3b.phase1_cli import main as phase1_cli_main
from navprobe_stage3b.phase1_exec_track2_job import (
    build_approved_cell_timing_pins_from_job_anchors,
)
from navprobe_stage3b.phase1_inputs import (
    load_verified_input_manifest,
    validate_frozen_input_manifest_strict,
)
from navprobe_stage3b.phase1_schema import Phase1FrozenContract
from navprobe_stage3b.phase1_schema_trials import (
    Phase1CertifiedAnchorEntry,
    Phase1CertifiedJobAnchorsReceipt,
)
from navprobe_stage3b.phase1_stats import Float32Array
from navprobe_stage3b.phase1_t0_binding import verify_trial_initial_t0_binding
from navprobe_stage3b.phase1_types import (
    CONTINUATION_ELEVEN_FIELDS,
    SCENE_FIELD_DIMS,
    SceneId,
)


def test_v8_1_freeze_cli_shared_checkpoint_to_production_pins_and_none_binder(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V8-1: real freeze-inputs CLI -> preserved checkpoint -> production pins builder -> NONE_W binder + negatives."""
    c_path = tmp_path / "phase1_v9_contract.json"
    assert phase1_cli_main(["--mode", "export-contract", "--out", str(c_path)]) == 0
    c_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
    contract = Phase1FrozenContract.model_validate_json(c_path.read_text(encoding="utf-8"))

    # Build a valid 11-field native <f4 sharpa_wave n=1 checkpoint fixture and pin its SHA across the 3 modules.
    sh_n1 = next(c for c in contract.track3b1_cells if c.gpu_model == "V100" and c.scene == "sharpa_wave" and c.nworld == 1 and c.window == "t350_400_self")
    _, _, ckpt_state_n1 = build_consistent_state_and_fields(cell=sh_n1)
    src_ckpt_p = tmp_path / "staged_sharpa_t350_ckpt.npz"
    np.savez(str(src_ckpt_p), allow_pickle=False, **{k: np.ascontiguousarray(ckpt_state_n1[k], dtype=np.dtype("<f4")) for k in CONTINUATION_ELEVEN_FIELDS})
    ckpt_sha = hashlib.sha256(src_ckpt_p.read_bytes()).hexdigest()
    monkeypatch.setattr(track1_stage_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)
    monkeypatch.setattr(inputs_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)
    monkeypatch.setattr(t0_binding_mod, "STAGE3A_T350_CKPT_SHA256", ckpt_sha)

    # Stub ONLY mujoco/stage3_pkg.scenes scene loading & closure verification; exercise REAL CLI + freezer + pins + binder!
    scenes_stub = types.ModuleType("stage3_pkg.scenes")

    def _load_scene(_root: pathlib.Path, scene: str) -> tuple[str, str, None]:
        return scene, "fixture.xml", None

    def _build_inputs(
        _root: pathlib.Path,
        _model: object,
        scene: SceneId,
        nw: int,
        steps: int,
        _amp: float,
        *,
        perm: tuple[int, ...] | None = None,
        start_ctrl_idx: int = 0,
    ) -> tuple[Float32Array, Float32Array, Float32Array, np.ndarray[tuple[int, ...], np.dtype[np.int32]]]:
        _ = start_ctrl_idx
        dims = SCENE_FIELD_DIMS[scene]
        nu = 28 if scene == "sharpa_wave" else 43
        return (
            np.zeros((nw, dims["qpos"]), dtype=np.dtype("<f4")),
            np.zeros((nw, dims["qvel"]), dtype=np.dtype("<f4")),
            np.zeros((steps, nw, nu), dtype=np.dtype("<f4")),
            np.array(perm if perm is not None else tuple(range(nw)), dtype=np.dtype("<i4")),
        )

    monkeypatch.setattr(scenes_stub, "load_scene_mjmodel", _load_scene, raising=False)
    monkeypatch.setattr(scenes_stub, "build_frozen_inputs", _build_inputs, raising=False)
    monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    monkeypatch.setitem(sys.modules, "stage3_pkg.scenes", scenes_stub)
    monkeypatch.setattr(track1_stage_mod, "verify_scene_closure_manifest", lambda *_a: (PINNED_STAGE3A_SCENE_CLOSURE_SHA256, 194))

    out_dir = tmp_path / "frozen_out"
    # Negative 1: wrong-SHA checkpoint MUST fail closed at freeze-inputs!
    bad_ckpt = tmp_path / "wrong_ckpt.npz"
    bad_ckpt.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        phase1_cli_main([
            "--mode", "freeze-inputs", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
            "--local-scenes-dir", str(tmp_path), "--scene-manifest", str(tmp_path / "m.json"),
            "--stage3a-t350-ckpt", str(bad_ckpt), "--out", str(out_dir),
        ])

    # Positive: real freeze-inputs CLI preserves checkpoint under out_dir and populates ONLY t350_400_shared entries!
    rc = phase1_cli_main([
        "--mode", "freeze-inputs", "--frozen-contract-json", str(c_path), "--expected-contract-sha256", c_sha,
        "--local-scenes-dir", str(tmp_path), "--scene-manifest", str(tmp_path / "m.json"),
        "--stage3a-t350-ckpt", str(src_ckpt_p), "--out", str(out_dir),
    ])
    assert rc == 0
    man_p = out_dir / "input_manifest.json"
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
    man, _ = load_verified_input_manifest(man_p, man_sha, artifacts_root=out_dir)
    shared_ents = [e for e in man.entries if e.window == "t350_400_shared"]
    self_ents = [e for e in man.entries if e.window == "t350_400_self"]
    assert len(shared_ents) == 2 and len(self_ents) == 1
    assert all(e.checkpoint_rel_path == "frozen_inputs/stage3a_ac59348e_sharpa_t350_ckpt.npz" and e.checkpoint_sha256 == ckpt_sha for e in shared_ents)
    assert all(e.checkpoint_rel_path == "" and e.checkpoint_sha256 == "" for e in self_ents)
    assert (out_dir / shared_ents[0].checkpoint_rel_path).is_file()

    # Pass frozen manifest through PRODUCTION build_approved_cell_timing_pins_from_job_anchors -> NONE_W binder!
    sh_job = next(j for j in contract.track3b2_jobs if j.gpu_model == "V100" and j.scene == "sharpa_wave")
    sh_vram = next(p for p in contract.vram_guard_profiles if p.gpu_model == "V100")
    fake_ancs: list[Phase1CertifiedAnchorEntry] = []
    for nw in sh_job.nworlds:
        in_e = next(e for e in shared_ents if e.nworld == nw)
        for tv_a in ("ALL_W", "ALL_U", "ALL_PR"):
            tv_lit: Literal["ALL_W", "ALL_U", "ALL_PR"] = tv_a
            fake_ancs.append(Phase1CertifiedAnchorEntry(
                preflight_cell_id=f"pf_{nw}_{tv_a}", scene="sharpa_wave", window="t350_400_shared", nworld=nw,
                timing_variant=tv_lit, approved_input_bundle_sha256=in_e.sha256,
                verified_trace_npz_rel=f"rollouts/pf_{nw}_{tv_a}.npz", verified_trace_npz_sha256="a" * 64,
                verified_final_seven_field_sha256="b" * 64, verified_t0_state_npz_sha256="c" * 64,
                verified_t0_eleven_field_sha256="d" * 64,
            ))
    anc_rec = Phase1CertifiedJobAnchorsReceipt(
        job_id_logical=sh_job.job_id_logical, gpu_model="V100", expected_arch="sm_70", scene="sharpa_wave",
        contract_sha256=c_sha, input_manifest_sha256=man_sha, image_sha256="1" * 64,
        overlay_so_sha256="2" * 64, driver_version="580.82.07", anchors=tuple(fake_ancs),
    )
    prod_pins_by_nw = build_approved_cell_timing_pins_from_job_anchors(
        job=sh_job, vram_profile=sh_vram, anchors_rec=anc_rec, input_manifest=man,
    )
    sh_none_spec = next(
        s for s in contract.track3b2_trials
        if s.track == "timing" and s.gpu_model == "V100" and s.scene == "sharpa_wave" and s.nworld == 64 and s.timing_variant == "NONE_W"
    )
    # Broadcast n=1 checkpoint to n=64 (matching live sharpa_wave shared t350 init) -> NONE_W binder MUST PASS!
    t0_n64 = {
        k: np.ascontiguousarray(np.tile(ckpt_state_n1[k], (64,) + (1,) * (ckpt_state_n1[k].ndim - 1)), dtype=np.dtype("<f4"))
        for k in CONTINUATION_ELEVEN_FIELDS
    }
    ok_b, errs_b = verify_trial_initial_t0_binding(
        spec=sh_none_spec, timing_variant="NONE_W", approved_pins=prod_pins_by_nw[64],
        artifacts_root=out_dir, t0_pre=t0_n64, t0_post=t0_n64,
    )
    assert ok_b is True and errs_b == []

    # Negative 2 (binder not weakened): drifted qpos MUST FAIL NONE_W shared checkpoint binding!
    t0_bad = {k: v.copy() for k, v in t0_n64.items()}
    t0_bad["qpos"][0, 0] = np.float32(float(t0_bad["qpos"][0, 0]) + 1.0)
    ok_d, errs_d = verify_trial_initial_t0_binding(
        spec=sh_none_spec, timing_variant="NONE_W", approved_pins=prod_pins_by_nw[64],
        artifacts_root=out_dir, t0_pre=t0_bad, t0_post=t0_bad,
    )
    assert ok_d is False and any("checkpoint_vs_t0_bitwise_mismatch" in e for e in errs_d)

    # Negative 3: empty/traversal checkpoint_rel_path on shared OR stray checkpoint on self MUST FAIL manifest validation!
    bad_empty = man.model_copy(update={"entries": tuple(
        e.model_copy(update={"checkpoint_rel_path": ""}) if e.window == "t350_400_shared" else e for e in man.entries
    )})
    with pytest.raises(ValueError, match="invalid checkpoint_rel_path"):
        validate_frozen_input_manifest_strict(bad_empty)
    bad_self = man.model_copy(update={"entries": tuple(
        e.model_copy(update={"checkpoint_rel_path": "frozen_inputs/x.npz", "checkpoint_sha256": ckpt_sha}) if e.window == "t350_400_self" else e for e in man.entries
    )})
    with pytest.raises(ValueError, match="must not carry shared Stage 3A checkpoint"):
        validate_frozen_input_manifest_strict(bad_self)

    # Negative 4: missing preserved checkpoint file under artifacts_root MUST FAIL pre-launch manifest load!
    (out_dir / shared_ents[0].checkpoint_rel_path).unlink()
    with pytest.raises(ValueError, match="Shared checkpoint file missing"):
        load_verified_input_manifest(man_p, man_sha, artifacts_root=out_dir)
