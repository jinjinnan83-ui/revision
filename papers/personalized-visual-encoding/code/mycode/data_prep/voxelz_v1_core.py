#!/usr/bin/env python3
"""Pure-numpy core logic for the LAION voxel-z v1 response construction.

Everything here is free of nibabel/pandas so that it can be unit-tested on a
laptop with numpy only. The server pipeline (``prepare_laion_voxelz_v1.py``)
imports these functions and adds the NIfTI I/O.

Fixed protocol decisions (see ``LAION_voxelz_v1_预注册与执行清单.md``):

* split                : image-level; 500 validation images drawn from the
                         participant's own (non-shared) images; validation and
                         test targets are the mean of two fixed presentations.
* normalization pool    : "main" ROIs use training trials only; "face" ROIs
                         exclude the participant's holdout face/animals trials.
* step 1 (voxel z)      : per subject x ROI x session, per voxel, pool mean/SD.
* step 2 (ROI mean)     : mean of z-scored voxels over the *fixed support*.
* step 3 (ROI z)        : per subject x ROI x session z of the ROI scalar using
                         the same pool trials (train-only / non-holdout).
* support               : intersection over the 30 sessions of
                         (in ROI mask) & (cross-session NC >= threshold) &
                         (finite, main = all trials / sensitivity = pool only) &
                         (per-session pool SD > 1e-8).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np

SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
MAIN_ROIS = ("V1v", "FFA1", "EBA", "PPA")
FACE_ROIS = ("OFA", "FFA1", "FFA2")

N_VAL = 500
EXPECTED_N_VAL = 500
EXPECTED_N_TEST = 1492
EXPECTED_MIN_PRESENTATIONS = 2
VALIDATION_SEED = 0
SD_FLOOR = 1e-8
MIN_SUPPORT_VOXELS = 20
DEFAULT_COVERAGE_MIN = 0.9
GATE_TEST_TARGET_SD_RANGE = (0.75, 0.95)

# variant name -> (finite mode, noise-ceiling threshold, comparator)
# "gt" is required for the NC > 0 sensitivity: NC == 0 voxels are excluded.
VARIANTS = OrderedDict(
    [
        ("all_nc20", ("all", 20.0, "ge")),
        ("all_nc10", ("all", 10.0, "ge")),
        ("all_nc0", ("all", 0.0, "gt")),
        ("pool_nc20", ("pool", 20.0, "ge")),
    ]
)


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_int64(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    return sha256_bytes(array.tobytes())


def sha256_float64(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return sha256_bytes(array.tobytes())


def sha256_names(names) -> str:
    return sha256_bytes("\n".join(str(name) for name in names).encode("utf-8"))


def combine_digests(mapping: dict) -> str:
    payload = json.dumps(
        {key: str(mapping[key]) for key in sorted(mapping)}, sort_keys=True
    ).encode("utf-8")
    return sha256_bytes(payload)


# ---------------------------------------------------------------------------
# split (must reproduce exp_scratch_model.build_data exactly)
# ---------------------------------------------------------------------------


def unique_trials(labels) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    labels = np.asarray(labels).astype(str)
    uniq, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(uniq)).astype(np.int64)
    trials_of = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    return uniq, inverse, counts, trials_of


def split_sampling(
    labels,
    shared_names,
    n_val: int = N_VAL,
    seed: int = VALIDATION_SEED,
) -> dict:
    """Reproduce the frozen train/validation/test sampling.

    The sequence of RNG draws is identical to
    ``exp_scratch_model.build_data``: draw the 500 validation images, then draw
    two presentations per validation image, then draw two presentations per
    test image. Consuming the draws in the same order keeps the training and
    response-construction fingerprints aligned.
    """
    shared_names = set(str(name) for name in shared_names)
    uniq, inverse, counts, trials_of = unique_trials(labels)
    is_shared = np.array([name in shared_names for name in uniq], dtype=bool)
    is_shared_trial = is_shared[inverse]

    rng_val = np.random.default_rng(1000 + seed)
    own_images = np.flatnonzero(~is_shared)
    val_images = rng_val.choice(
        own_images, size=min(n_val, len(own_images)), replace=False
    )
    val_rows = np.asarray(
        [
            rng_val.choice(trials_of[int(image_index)], size=2, replace=False)
            for image_index in val_images
        ],
        dtype=np.int64,
    )

    train_image_mask = np.zeros(len(uniq), dtype=bool)
    train_image_mask[own_images] = True
    train_image_mask[val_images] = False
    train_rows = np.flatnonzero(
        ~is_shared_trial & train_image_mask[inverse]
    ).astype(np.int64)

    test_images = np.flatnonzero(is_shared & (counts >= 2))
    rng_test = np.random.default_rng(0)
    test_rows = np.asarray(
        [
            rng_test.choice(trials_of[int(image_index)], size=2, replace=False)
            for image_index in test_images
        ],
        dtype=np.int64,
    )

    return {
        "uniq": uniq,
        "inverse": inverse,
        "counts": counts,
        "is_shared": is_shared,
        "is_shared_trial": is_shared_trial,
        "val_images": val_images.astype(np.int64),
        "val_rows": val_rows,
        "train_rows": train_rows,
        "test_images": test_images.astype(np.int64),
        "test_rows": test_rows,
    }


def validate_split_counts(
    split: dict,
    labels,
    shared_names,
    *,
    n_val: int = EXPECTED_N_VAL,
    n_test: int = EXPECTED_N_TEST,
    min_presentations: int = EXPECTED_MIN_PRESENTATIONS,
) -> None:
    """Assert the frozen split sizes and presentation counts."""
    if len(split["val_images"]) != n_val:
        raise ValueError(
            f"expected {n_val} validation images, found {len(split['val_images'])}"
        )
    if len(split["test_images"]) != n_test:
        raise ValueError(
            f"expected {n_test} test images, found {len(split['test_images'])}"
        )
    uniq, inverse, counts, _ = unique_trials(labels)
    if (counts[split["val_images"]] < min_presentations).any():
        raise ValueError("a validation image has too few presentations")
    if (counts[split["test_images"]] < min_presentations).any():
        raise ValueError("a test image has too few presentations")
    train_images = set(inverse[split["train_rows"]].tolist())
    val_images = set(split["val_images"].tolist())
    test_images = set(split["test_images"].tolist())
    if train_images & val_images or train_images & test_images or val_images & test_images:
        raise ValueError("train/validation/test image sets overlap")
    shared_names = set(str(name) for name in shared_names)
    if any(str(uniq[index]) in shared_names for index in train_images):
        raise ValueError("a shared image leaked into training rows")
    if any(str(uniq[index]) not in shared_names for index in test_images):
        raise ValueError("a non-shared image entered the test set")
    if len(split["train_rows"]) == 0:
        raise ValueError("empty training split")


def split_fingerprints(
    labels,
    shared_names,
    n_val: int = N_VAL,
    seed: int = VALIDATION_SEED,
) -> dict:
    sample = split_sampling(labels, shared_names, n_val=n_val, seed=seed)
    uniq = sample["uniq"]
    hashes = {
        "train_rows_sha256": sha256_int64(sample["train_rows"]),
        "val_images_sha256": sha256_names(uniq[sample["val_images"]]),
        "val_trial_rows_sha256": sha256_int64(sample["val_rows"]),
        "test_images_sha256": sha256_names(uniq[sample["test_images"]]),
        "test_trial_rows_sha256": sha256_int64(sample["test_rows"]),
    }
    test_sampling_sha256 = combine_digests(
        {
            "test_images_sha256": hashes["test_images_sha256"],
            "test_trial_rows_sha256": hashes["test_trial_rows_sha256"],
        }
    )
    return {
        "n_trials": int(len(labels)),
        "n_unique_images": int(len(uniq)),
        "n_train_rows": int(len(sample["train_rows"])),
        "n_val_images": int(len(sample["val_images"])),
        "n_test_images": int(len(sample["test_images"])),
        **hashes,
        "test_sampling_sha256": test_sampling_sha256,
        "split_sha256": combine_digests(hashes),
    }


# ---------------------------------------------------------------------------
# trial <-> volume order
# ---------------------------------------------------------------------------


def session_pool_rows(sessions, pool_rows, session) -> np.ndarray:
    """Keep only the pool rows that belong to one session.

    The pools are defined over the whole trial table (all sessions). Mapping
    them into a session-local index requires filtering by session first;
    forgetting this is the classic off-by-session indexing bug.
    """
    sessions = np.asarray(sessions).astype(str)
    pool_rows = np.asarray(pool_rows, dtype=np.int64)
    if pool_rows.size == 0:
        return pool_rows
    if int(pool_rows.max()) >= len(sessions):
        raise ValueError("pool row index out of range")
    return pool_rows[sessions[pool_rows] == str(session)]


def local_positions(rows, global_rows) -> np.ndarray:
    """Map global trial rows to positions inside one session block."""
    rows = np.asarray(rows, dtype=np.int64)
    global_rows = np.asarray(global_rows, dtype=np.int64)
    if rows.size == 0:
        raise ValueError("empty session row block")
    lookup = np.full(int(rows.max()) + 1, -1, dtype=np.int64)
    lookup[rows] = np.arange(len(rows))
    if global_rows.size and int(global_rows.max()) >= len(lookup):
        raise ValueError(
            "global rows outside the session block; filter by session first"
        )
    local = lookup[global_rows]
    if (local < 0).any():
        raise ValueError("global rows are not a subset of the session rows")
    return local


def trial_order_diagnostics(beta_index, run, n_volumes: int) -> dict:
    """Check the trial-table schema against the 4D volume order.

    Accepted schemas (row order must equal volume order):
      * session_global : 0-based index counting over the whole session;
      * per_run_reset  : 0-based index restarting inside each contiguous run.

    Rejected: one-based indices, missing/duplicated indices, permuted
    sequences, and interleaved run blocks.  v1 never reorders; the first
    mismatch is reported.
    """
    beta_index = np.asarray(beta_index, dtype=np.int64)
    run = np.asarray(run).astype(str)
    n_rows = int(len(beta_index))
    expected = np.arange(n_volumes, dtype=np.int64)

    session_global = bool(
        n_rows == n_volumes and np.array_equal(beta_index, expected)
    )
    one_based = bool(
        n_rows == n_volumes
        and np.array_equal(beta_index, np.arange(1, n_volumes + 1, dtype=np.int64))
    )
    multiset_ok = bool(
        n_rows == n_volumes and np.array_equal(np.sort(beta_index), expected)
    )

    run_order = list(OrderedDict.fromkeys(run.tolist()))
    lookup = {name: position for position, name in enumerate(run_order)}
    codes = np.array([lookup[name] for name in run.tolist()], dtype=np.int64)
    run_blocks = bool(np.all(np.diff(codes) >= 0)) if n_rows else False

    per_run_ok = bool(run_order) and run_blocks
    per_run_first_mismatch = None
    for name in run_order:
        index = np.flatnonzero(run == name)
        values = beta_index[index]
        block_expected = np.arange(len(index), dtype=np.int64)
        if not np.array_equal(values, block_expected):
            per_run_ok = False
            if per_run_first_mismatch is None:
                mismatch = np.flatnonzero(values != block_expected)
                per_run_first_mismatch = int(index[mismatch[0]]) if mismatch.size else int(index[0])

    if session_global:
        schema = "session_global"
    elif per_run_ok:
        schema = "per_run_reset"
    elif one_based:
        schema = "one_based"
    elif multiset_ok:
        schema = "permuted"
    else:
        schema = "missing_or_duplicate"

    first_mismatch = None
    if not session_global and n_rows:
        length = min(n_rows, n_volumes)
        mismatch = np.flatnonzero(beta_index[:length] != expected[:length])
        if mismatch.size:
            first_mismatch = int(mismatch[0])
        elif n_rows != n_volumes:
            first_mismatch = int(length)

    valid = bool(
        n_rows == n_volumes and (session_global or per_run_ok) and run_blocks
    )

    return {
        "n_rows": n_rows,
        "n_volumes": int(n_volumes),
        "schema": schema,
        "session_global_index": session_global,
        "per_run_reset": per_run_ok,
        "one_based": one_based,
        "multiset_ok": multiset_ok,
        "run_blocks_contiguous": run_blocks,
        "first_mismatch_index": first_mismatch,
        "first_per_run_mismatch_index": per_run_first_mismatch,
        "row_order_equals_volume_order": valid,
        "valid": valid,
        "runs": run_order,
    }


# ---------------------------------------------------------------------------
# support
# ---------------------------------------------------------------------------


def support_mask(
    finite_all: np.ndarray,
    finite_pool: np.ndarray,
    sd_ok: np.ndarray,
    nc_values: np.ndarray,
    finite_mode: str,
    nc_threshold: float,
    comparator: str = "ge",
) -> np.ndarray:
    if finite_mode not in ("all", "pool"):
        raise ValueError(f"unknown finite mode: {finite_mode}")
    if comparator not in ("ge", "gt"):
        raise ValueError(f"unknown NC comparator: {comparator}")
    finite = finite_all if finite_mode == "all" else finite_pool
    finite = np.asarray(finite, dtype=bool)
    sd_ok = np.asarray(sd_ok, dtype=bool)
    nc_values = np.asarray(nc_values, dtype=np.float64)
    if not (finite.shape == sd_ok.shape == nc_values.shape):
        raise ValueError("support inputs have inconsistent shapes")
    threshold = float(nc_threshold)
    nc_pass = (
        nc_values > threshold
        if comparator == "gt"
        else nc_values >= threshold
    )
    return finite & sd_ok & nc_pass


# ---------------------------------------------------------------------------
# two-step normalization
# ---------------------------------------------------------------------------


def two_stage_normalize(
    voxel_responses: np.ndarray,
    pool_mask: np.ndarray,
    *,
    finite_mode: str = "all",
    coverage_min: float = DEFAULT_COVERAGE_MIN,
    sd_floor: float = SD_FLOOR,
) -> tuple[np.ndarray, dict]:
    """Step 1 + 2 + 3 normalization of one ROI in one session.

    ``voxel_responses`` is (n_support_voxels, n_session_trials) raw beta values.
    ``pool_mask`` marks the trials used for every normalization statistic
    (training trials for main ROIs; non-holdout trials for face ROIs).
    Returns the per-trial ROI z values and an audit dict.
    """
    vox = np.asarray(voxel_responses, dtype=np.float64)
    pool = np.asarray(pool_mask, dtype=bool)
    if vox.ndim != 2:
        raise ValueError("voxel_responses must be 2-D")
    if vox.shape[0] == 0:
        raise ValueError("empty support")
    if len(pool) != vox.shape[1]:
        raise ValueError("pool mask length does not match trials")
    if int(pool.sum()) < 2:
        raise ValueError("fewer than two pool trials")

    finite = np.isfinite(vox)
    if not finite[:, pool].all():
        raise ValueError("non-finite values in pool trials")
    if finite_mode == "all" and not finite.all():
        raise ValueError("non-finite values with finite_mode='all'")

    pool_values = vox[:, pool]
    voxel_mean = pool_values.mean(axis=1, dtype=np.float64)
    voxel_sd = pool_values.std(axis=1, ddof=0, dtype=np.float64)
    usable = (
        np.isfinite(voxel_mean)
        & np.isfinite(voxel_sd)
        & (voxel_sd > sd_floor)
    )
    if not usable.any():
        raise ValueError("no usable voxels after SD filtering")

    z = np.full_like(vox, np.nan)
    z[usable] = (vox[usable] - voxel_mean[usable, None]) / voxel_sd[usable, None]

    coverage = (
        np.isfinite(z[usable]).mean(axis=0)
        if usable.any()
        else np.zeros(vox.shape[1], dtype=np.float64)
    )
    roi_mean = np.full(vox.shape[1], np.nan, dtype=np.float64)
    for trial in range(vox.shape[1]):
        column = z[:, trial]
        column = column[np.isfinite(column)]
        if column.size:
            roi_mean[trial] = column.mean()

    pool_roi = roi_mean[pool]
    if not np.isfinite(pool_roi).all():
        raise ValueError("non-finite ROI response on a pool trial")
    step3_mean = float(pool_roi.mean())
    step3_sd = float(pool_roi.std(ddof=0))
    if not np.isfinite(step3_sd) or step3_sd <= sd_floor:
        raise ValueError("invalid step-3 SD")

    roi_z = (roi_mean - step3_mean) / step3_sd
    usable_trial = coverage >= float(coverage_min)
    roi_z[~usable_trial] = np.nan

    stats = {
        "n_support": int(vox.shape[0]),
        "n_usable_voxels": int(usable.sum()),
        "n_trials": int(vox.shape[1]),
        "n_pool_trials": int(pool.sum()),
        "step3_mean": step3_mean,
        "step3_sd": step3_sd,
        "coverage_min": float(coverage.min()),
        "n_below_coverage_min": int((~usable_trial).sum()),
        "voxel_mean_sha256": sha256_float64(voxel_mean[usable]),
        "voxel_sd_sha256": sha256_float64(voxel_sd[usable]),
    }
    return roi_z.astype(np.float32), stats


# ---------------------------------------------------------------------------
# variant parsing
# ---------------------------------------------------------------------------


def parse_variant(name: str) -> tuple[str, float, str]:
    if name not in VARIANTS:
        raise ValueError(
            f"unknown variant {name!r}; expected one of {list(VARIANTS)}"
        )
    return VARIANTS[name]


def variant_name(finite_mode: str, nc_threshold: float) -> str:
    for name, (mode, threshold, _) in VARIANTS.items():
        if mode == finite_mode and float(threshold) == float(nc_threshold):
            return name
    return f"{finite_mode}_nc{int(nc_threshold)}"
