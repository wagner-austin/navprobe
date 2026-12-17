"""Canonical frozen input-bundle manifest, checkpoint binding, and 11-field t0 continuation audit (V5-2, V6-2)."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from navprobe_stage3b.phase0_constants import (
    PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    is_hex64,
)
from navprobe_stage3b.phase1_runner import verify_frozen_input_bundle
from navprobe_stage3b.phase1_schema import Phase1RolloutCellSpec
from navprobe_stage3b.phase1_types import (
    CONTINUATION_ELEVEN_FIELDS,
    STAGE3A_T350_CKPT_SHA256,
    SceneId,
    StrictPhase1Model,
    WindowId,
)
from stage3_pkg.schema import SCENE_EXPECTED_SCHEMAS

StateArrayMap = dict[str, NDArray[np.generic]]
# Read-only form for functions that only read a state: Mapping is covariant in its
# values, so a dict of float32 arrays is accepted where generic arrays are declared.
StateArrayView = Mapping[str, NDArray[np.generic]]


class FrozenInputManifestEntry(StrictPhase1Model):
    bundle_key: str
    scene: SceneId
    window: WindowId
    nworld: int
    steps: int
    logical_env_ids: tuple[int, ...]
    rel_path: str
    sha256: str
    checkpoint_rel_path: str = ""
    checkpoint_sha256: str = ""


class FrozenInputManifest(StrictPhase1Model):
    schema_version: int = 2
    scene_closure_sha256: str
    entries: tuple[FrozenInputManifestEntry, ...]


def make_input_bundle_key(
    *,
    scene: SceneId,
    window: WindowId,
    nworld: int,
    steps: int,
    logical_env_ids: tuple[int, ...],
) -> str:
    layout = "id" if logical_env_ids == tuple(range(nworld)) else "perm"
    return f"{scene}__{window}__n{nworld}__s{steps}__{layout}"


def compute_eleven_field_state_sha256(state: StateArrayView) -> str:
    """Canonical SHA-256 over the 11 continuation fields matching stage3_pkg.scenes.sha256_state_dict."""
    h = hashlib.sha256()
    for key in sorted(CONTINUATION_ELEVEN_FIELDS):
        arr = np.ascontiguousarray(state[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def expected_continuation_shape(scene: SceneId, nworld: int, field: str) -> tuple[int, ...]:
    sc = SCENE_EXPECTED_SCHEMAS[scene]
    if field == "qpos":
        return (nworld, sc.nq)
    if field in ("qvel", "qacc", "qfrc_smooth", "qfrc_constraint", "qacc_warmstart", "qfrc_applied"):
        return (nworld, sc.nv)
    if field == "ctrl":
        return (nworld, sc.nu)
    if field == "time":
        return (nworld,)
    if field == "xfrc_applied":
        return (nworld, sc.nbody, 6)
    if field == "sensordata":
        return (nworld, sc.nsensordata)
    raise ValueError(f"Unknown continuation field: {field!r}")


def verify_saved_t0_continuation_npz(
    *,
    t0_npz_path: pathlib.Path,
    expected_t0_npz_sha256: str,
    scene: SceneId,
    nworld: int,
    expected_pre_sha256: str,
    expected_post_sha256: str,
) -> tuple[bool, list[str], StateArrayMap, StateArrayMap]:
    """Independently verify raw saved 11-field pre/post t0 NPZ and return both raw state dicts (V5-2, V6-2)."""
    errs: list[str] = []
    if not t0_npz_path.is_file():
        return False, [f"t0_state_npz_missing:{t0_npz_path}"], {}, {}
    actual_file_sha = hashlib.sha256(t0_npz_path.read_bytes()).hexdigest()
    if actual_file_sha != expected_t0_npz_sha256:
        errs.append(f"t0_state_npz_sha256_mismatch:{actual_file_sha}!={expected_t0_npz_sha256}")
    if not is_hex64(expected_pre_sha256) or not is_hex64(expected_post_sha256):
        errs.append("t0_expected_hashes_not_hex64")

    pre_state: StateArrayMap = {}
    post_state: StateArrayMap = {}
    with np.load(str(t0_npz_path), allow_pickle=False) as z:
        for prefix, bucket in (("pre_", pre_state), ("post_", post_state)):
            for field in CONTINUATION_ELEVEN_FIELDS:
                k = f"{prefix}{field}"
                if k not in z.files:
                    errs.append(f"t0_missing_array:{k}")
                    continue
                arr = np.ascontiguousarray(z[k])
                exp_shape = expected_continuation_shape(scene, nworld, field)
                if arr.dtype != np.dtype("<f4") or arr.shape != exp_shape:
                    errs.append(f"t0_bad_shape_dtype:{k}:{arr.shape}/{arr.dtype}!=({exp_shape},<f4)")
                    continue
                if not bool(np.all(np.isfinite(arr))):
                    errs.append(f"t0_nonfinite:{k}")
                    continue
                bucket[field] = arr
    if len(pre_state) == len(CONTINUATION_ELEVEN_FIELDS) and len(post_state) == len(CONTINUATION_ELEVEN_FIELDS):
        re_pre = compute_eleven_field_state_sha256(pre_state)
        re_post = compute_eleven_field_state_sha256(post_state)
        if re_pre != expected_pre_sha256:
            errs.append(f"t0_pre_recompute_mismatch:{re_pre}!={expected_pre_sha256}")
        if re_post != expected_post_sha256:
            errs.append(f"t0_post_recompute_mismatch:{re_post}!={expected_post_sha256}")
        if re_pre != re_post:
            errs.append("t0_pre_vs_post_recompute_differ")
    return len(errs) == 0, errs, pre_state, post_state


def save_t0_continuation_npz(
    path: pathlib.Path,
    *,
    pre_state: StateArrayMap,
    post_state: StateArrayMap,
) -> str:
    """Persist raw 11-field pre/post continuation states so t0 restore is independently recomputable."""
    payload: StateArrayMap = {}
    for f in CONTINUATION_ELEVEN_FIELDS:
        payload[f"pre_{f}"] = np.ascontiguousarray(pre_state[f], dtype=np.dtype("<f4"))
        payload[f"post_{f}"] = np.ascontiguousarray(post_state[f], dtype=np.dtype("<f4"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), allow_pickle=False, **payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_load_cell_input_bundle(
    *,
    cell: Phase1RolloutCellSpec,
    input_bundle_path: pathlib.Path,
    expected_sha256: str,
) -> tuple[bool, list[str], NDArray[np.float32] | None, NDArray[np.float32] | None, NDArray[np.float32] | None]:
    """Verify input bundle on disk and return raw float32 (qpos0, qvel0, ctrl_seq) for cross-artifact binding (V6-2)."""
    try:
        verify_frozen_input_bundle(
            input_bundle_path,
            expected_sha256,
            scene=cell.scene,
            nworld=cell.nworld,
            steps=cell.steps,
            expected_logical_env_ids=cell.logical_env_ids,
        )
        with np.load(str(input_bundle_path), allow_pickle=False) as z:
            qpos0: NDArray[np.float32] = np.ascontiguousarray(z["qpos0"], dtype=np.dtype("<f4"))
            qvel0: NDArray[np.float32] = np.ascontiguousarray(z["qvel0"], dtype=np.dtype("<f4"))
            ctrl_seq: NDArray[np.float32] = np.ascontiguousarray(z["ctrl_seq"], dtype=np.dtype("<f4"))
        return True, [], qpos0, qvel0, ctrl_seq
    except (OSError, ValueError) as exc:
        return False, [f"input_bundle_verification_failed:{exc}"], None, None, None


def verify_checkpoint_matches_t0_state(
    *,
    ckpt_path: pathlib.Path,
    expected_ckpt_sha256: str,
    scene: SceneId,
    nworld: int,
    allow_env0_broadcast: bool,
    t0_pre_state: StateArrayView,
) -> tuple[bool, list[str]]:
    """Verify raw 11-field checkpoint NPZ SHA and bitwise match against retained t0_pre_state (V6-2)."""
    errs: list[str] = []
    if not ckpt_path.is_file():
        return False, [f"checkpoint_npz_missing:{ckpt_path}"]
    actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    if actual_sha != expected_ckpt_sha256:
        errs.append(f"checkpoint_file_sha256_mismatch:{actual_sha}!={expected_ckpt_sha256}")
    with np.load(str(ckpt_path), allow_pickle=False) as cz:
        for field in CONTINUATION_ELEVEN_FIELDS:
            if field not in cz.files:
                errs.append(f"checkpoint_missing_field:{field}")
                continue
            raw_c = np.ascontiguousarray(cz[field], dtype=np.dtype("<f4"))
            exp_full = expected_continuation_shape(scene, nworld, field)
            exp_one = expected_continuation_shape(scene, 1, field)
            if raw_c.shape == exp_full:
                ckpt_arr = raw_c
            elif allow_env0_broadcast and raw_c.shape == exp_one:
                reps = (nworld,) + (1,) * (raw_c.ndim - 1)
                ckpt_arr = np.ascontiguousarray(np.tile(raw_c, reps), dtype=np.dtype("<f4"))
            else:
                errs.append(f"checkpoint_bad_shape:{field}:{raw_c.shape}!=({exp_full} or {exp_one})")
                continue
            if field not in t0_pre_state:
                continue
            t0_arr = np.ascontiguousarray(t0_pre_state[field], dtype=np.dtype("<f4"))
            if ckpt_arr.shape != t0_arr.shape:
                errs.append(f"checkpoint_t0_shape_mismatch:{field}")
                continue
            diffs = int(np.count_nonzero(ckpt_arr.view(np.uint32) != t0_arr.view(np.uint32)))
            if diffs != 0:
                errs.append(f"checkpoint_vs_t0_bitwise_mismatch:{field}:{diffs}")
    return len(errs) == 0, errs


def _resolve_contained_rel_path(root: pathlib.Path, rel_path: str) -> pathlib.Path | None:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return None
    parts = pathlib.PurePosixPath(rel_path).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    root_res = root.resolve()
    cand = (root_res / rel_path).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError:
        return None
    return cand


def validate_frozen_input_manifest_strict(
    manifest: FrozenInputManifest,
    expected_scene_closure_sha256: str = PINNED_STAGE3A_SCENE_CLOSURE_SHA256,
    *,
    artifacts_root: pathlib.Path | None = None,
) -> dict[str, FrozenInputManifestEntry]:
    """Validate frozen input manifest scene closure SHA, unique entries, and shared-checkpoint binding (V6-2, V8-1)."""
    if manifest.scene_closure_sha256 != expected_scene_closure_sha256:
        raise ValueError(
            f"Input manifest scene_closure_sha256 mismatch: {manifest.scene_closure_sha256} != {expected_scene_closure_sha256}"
        )
    by_key: dict[str, FrozenInputManifestEntry] = {}
    for ent in manifest.entries:
        if ent.bundle_key in by_key:
            raise ValueError(f"Duplicate bundle_key in input manifest: {ent.bundle_key}")
        if not is_hex64(ent.sha256):
            raise ValueError(f"Invalid entry SHA-256 for {ent.bundle_key}: {ent.sha256!r}")
        expected_key = make_input_bundle_key(
            scene=ent.scene, window=ent.window, nworld=ent.nworld,
            steps=ent.steps, logical_env_ids=ent.logical_env_ids,
        )
        if ent.bundle_key != expected_key:
            raise ValueError(f"Input manifest bundle_key mismatch: {ent.bundle_key!r} != {expected_key!r}")
        if ent.window == "t350_400_shared":
            if ent.checkpoint_sha256 != STAGE3A_T350_CKPT_SHA256:
                raise ValueError(
                    f"Shared checkpoint entry {ent.bundle_key} has wrong checkpoint_sha256: {ent.checkpoint_sha256!r}"
                )
            if not ent.checkpoint_rel_path or ent.checkpoint_rel_path.startswith("/") or "\\" in ent.checkpoint_rel_path:
                raise ValueError(
                    f"Shared checkpoint entry {ent.bundle_key} has invalid checkpoint_rel_path: {ent.checkpoint_rel_path!r}"
                )
            cparts = pathlib.PurePosixPath(ent.checkpoint_rel_path).parts
            if not cparts or any(p in ("", ".", "..") for p in cparts):
                raise ValueError(
                    f"Shared checkpoint entry {ent.bundle_key} escapes containment: {ent.checkpoint_rel_path!r}"
                )
            if artifacts_root is not None:
                ck_p = _resolve_contained_rel_path(artifacts_root, ent.checkpoint_rel_path)
                if ck_p is None or not ck_p.is_file():
                    raise ValueError(
                        f"Shared checkpoint file missing under artifacts_root for {ent.bundle_key}: {ent.checkpoint_rel_path!r}"
                    )
                actual_ck_sha = hashlib.sha256(ck_p.read_bytes()).hexdigest()
                if actual_ck_sha != STAGE3A_T350_CKPT_SHA256:
                    raise ValueError(
                        f"Shared checkpoint SHA-256 mismatch on disk for {ent.bundle_key}: {actual_ck_sha}!={STAGE3A_T350_CKPT_SHA256}"
                    )
        else:
            if ent.checkpoint_rel_path or ent.checkpoint_sha256:
                raise ValueError(
                    f"Non-shared window {ent.bundle_key} must not carry shared Stage 3A checkpoint fields"
                )
        by_key[ent.bundle_key] = ent
    return by_key


def resolve_approved_input_entry(
    manifest: FrozenInputManifest,
    *,
    scene: SceneId,
    window: WindowId,
    nworld: int,
    steps: int,
    logical_env_ids: tuple[int, ...],
) -> FrozenInputManifestEntry:
    """Resolve and strictly verify the exact approved input manifest entry for a cell or trial (V6-2)."""
    by_key = validate_frozen_input_manifest_strict(manifest)
    key = make_input_bundle_key(
        scene=scene, window=window, nworld=nworld, steps=steps, logical_env_ids=logical_env_ids
    )
    ent = by_key.get(key)
    if ent is None:
        raise KeyError(f"Approved input manifest missing required bundle_key: {key!r}")
    if (
        ent.scene != scene
        or ent.window != window
        or ent.nworld != nworld
        or ent.steps != steps
        or ent.logical_env_ids != logical_env_ids
    ):
        raise ValueError(f"Input manifest entry metadata mismatch for {key!r}")
    return ent


def load_verified_input_manifest(
    manifest_path: pathlib.Path,
    expected_manifest_sha256: str,
    *,
    artifacts_root: pathlib.Path | None = None,
) -> tuple[FrozenInputManifest, dict[str, FrozenInputManifestEntry]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen input manifest missing: {manifest_path}")
    actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if actual != expected_manifest_sha256:
        raise RuntimeError(f"Frozen input manifest SHA-256 mismatch: {actual} != {expected_manifest_sha256}")
    man = FrozenInputManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    by_key = validate_frozen_input_manifest_strict(man, artifacts_root=artifacts_root)
    return man, by_key
