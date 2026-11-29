#!/usr/bin/env python3
"""Audit the NSD individual-20K preprocessing against the paper protocol.

Checks, for all eight NSD subjects:
  * canonical session/run/trial order and the expected 750 trials per session;
  * the 8,500-image training namespace, 500-image validation set, and common
    766-image test set;
  * absence of train/validation/test image overlap;
  * single-presentation training rows and two-presentation averaged
    validation/test responses;
  * image, response, and feature-row correspondence;
  * ROI atlas labels and voxel counts;
  * sampled HDF5 images and recomputed ResNet-50 features.

The public behaviour TSVs are read over HTTPS when ``--behavior`` is supplied.
No files are modified.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import requests
import scipy.io as sio


SUBJECTS = tuple(range(1, 9))
ROIS = ("V1v", "FFA1", "EBA", "PPA")
SESSION_COUNTS = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}
ROI_SPECS = {
    "V1v": ("prf-visualrois.nii.gz", 1),
    "FFA1": ("floc-faces.nii.gz", 2),
    "EBA": ("floc-bodies.nii.gz", 1),
    "PPA": ("floc-places.nii.gz", 2),
}
BEHAVIOR_URL = (
    "https://natural-scenes-dataset.s3.amazonaws.com/"
    "nsddata/ppdata/subj{subject:02d}/behav/responses.tsv"
)


class Audit:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, subject: int, label: str, condition: bool) -> None:
        if not bool(condition):
            self.failures.append(f"S{subject}: {label}")


def read_behaviour(subject: int) -> tuple[str, str]:
    response = requests.get(BEHAVIOR_URL.format(subject=subject), timeout=90)
    response.raise_for_status()
    return subject, response.text


def parse_behavior(text: str) -> tuple[list[int], np.ndarray]:
    rows = [line.split("\t") for line in text.splitlines()]
    header = rows[0]
    columns = {name: header.index(name) for name in ("SESSION", "RUN", "TRIAL", "10KID")}
    data = [
        row
        for row in rows[1:]
        if len(row) > columns["10KID"] and row[columns["10KID"]] not in ("", "NaN", "nan")
    ]
    image_ids = [int(row[columns["10KID"]]) for row in data]
    structure = np.asarray(
        [
            (
                int(row[columns["SESSION"]]),
                int(row[columns["RUN"]]),
                int(row[columns["TRIAL"]]),
            )
            for row in data
        ],
        dtype=np.int64,
    )
    return image_ids, structure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nsd-root", type=Path, default=Path("/nfs/z1/zhenlab/NSD")
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects" / "revision",
    )
    parser.add_argument(
        "--behavior",
        action="store_true",
        help="Download the eight small public behaviour TSVs and verify session/run/trial order.",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(SUBJECTS),
        help="Subject IDs to audit (default: all eight).",
    )
    parser.add_argument(
        "--check-features",
        action="store_true",
        help="Recompute sampled ResNet-50 features on one GPU.",
    )
    parser.add_argument("--full", action="store_true", help="Enable all optional checks.")
    args = parser.parse_args()
    if args.full:
        args.behavior = True
        args.check_features = True
    if any(subject not in SUBJECTS for subject in args.subjects):
        parser.error("--subjects must contain only IDs 1 through 8")

    prepared = args.project_root / "data" / "nsd_preprocessed" / "nsddata"
    features = args.project_root / "data" / "nsd_preprocessed" / "features"
    design = sio.loadmat(
        args.nsd_root / "nsddata" / "experiments" / "nsd" / "nsd_expdesign.mat"
    )
    subject_image_1based = design["subjectim"].astype(np.int64)
    subject_image_0based = subject_image_1based - 1
    master = design["masterordering"].ravel().astype(np.int64)
    shared = set((design["sharedix"].ravel().astype(np.int64) - 1).tolist())

    sequences: dict[int, np.ndarray] = {}
    shared_eligible = []
    for subject in SUBJECTS:
        n_trials = 750 * SESSION_COUNTS[subject]
        sequence = subject_image_0based[subject - 1, master[:n_trials] - 1]
        unique, counts = np.unique(sequence, return_counts=True)
        repeats = {
            int(image_id): np.flatnonzero(sequence == image_id)
            for image_id in unique
        }
        sequences[subject] = sequence
        shared_eligible.append(
            {image_id for image_id in shared if len(repeats.get(image_id, ())) >= 2}
        )
    expected_test = np.asarray(
        sorted(set.intersection(*shared_eligible)), dtype=np.int64
    )

    manifest = json.loads((prepared / "manifest.json").read_text())
    audit = Audit()
    audit.check(0, "766 common shared test images", len(expected_test) == 766)
    audit.check(
        0,
        "manifest PPA is floc-places label 2",
        manifest.get("roi_labels", {}).get("PPA", {}).get("label") == 2,
    )

    behavior: dict[int, str] = {}
    if args.behavior:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(read_behaviour, subject) for subject in args.subjects
            ]
            for future in as_completed(futures):
                subject, text = future.result()
                behavior[subject] = text

    observed_test: np.ndarray | None = None
    for subject in args.subjects:
        split_path = prepared / f"S{subject}_splits.npz"
        if not split_path.exists():
            audit.check(subject, f"missing {split_path}", False)
            print(f"S{subject}: SKIP (missing splits)")
            continue

        split = np.load(split_path)
        train_trials = split["train_trials"].astype(np.int64)
        train_ids = split["train_image_ids"].astype(np.int64)
        train_trial_ids = split["train_trial_image_ids"].astype(np.int64)
        train_feature_rows = split["train_feature_rows"].astype(np.int64)
        val_ids = split["val_image_ids"].astype(np.int64)
        val_feature_rows = split["val_feature_rows"].astype(np.int64)
        val_pairs = split["val_pair_trials"].astype(np.int64)
        test_ids = split["test_image_ids"].astype(np.int64)
        test_feature_rows = split["test_feature_rows"].astype(np.int64)
        test_pairs = split["test_pair_trials"].astype(np.int64)

        sequence = sequences[subject]
        if observed_test is None:
            observed_test = test_ids

        audit.check(subject, "8,500-image training namespace", len(train_ids) == 8500)
        audit.check(subject, "500 validation images", len(val_ids) == 500)
        audit.check(subject, "766 test images", len(test_ids) == 766)
        audit.check(subject, "test IDs match common set", np.array_equal(test_ids, expected_test))
        audit.check(subject, "test IDs identical across subjects", np.array_equal(test_ids, observed_test))
        audit.check(subject, "no train/validation image overlap", not np.intersect1d(train_ids, val_ids).size)
        audit.check(subject, "no train/test image overlap", not np.intersect1d(train_ids, test_ids).size)
        audit.check(subject, "no validation/test image overlap", not np.intersect1d(val_ids, test_ids).size)
        audit.check(subject, "training images are nonshared", not set(train_ids.tolist()).intersection(shared))
        audit.check(subject, "validation images are nonshared", not set(val_ids.tolist()).intersection(shared))
        audit.check(subject, "test images are shared", set(test_ids.tolist()).issubset(shared))
        audit.check(
            subject,
            "stored training trial-image IDs match canonical sequence",
            np.array_equal(train_trial_ids, sequence[train_trials]),
        )
        audit.check(
            subject,
            "all observed training presentations are included exactly once",
            np.array_equal(train_trials, np.flatnonzero(np.isin(sequence, train_ids))),
        )

        for label, image_ids, pairs in (
            ("validation", val_ids, val_pairs),
            ("test", test_ids, test_pairs),
        ):
            audit.check(subject, f"{label} has two presentations per image", pairs.shape == (len(image_ids), 2))
            audit.check(subject, f"{label} pair trials are distinct", np.all(pairs[:, 0] != pairs[:, 1]))
            audit.check(subject, f"{label} first trial maps to image", np.array_equal(sequence[pairs[:, 0]], image_ids))
            audit.check(subject, f"{label} second trial maps to image", np.array_equal(sequence[pairs[:, 1]], image_ids))

        global_to_feature_row = np.full(73000, -1, dtype=np.int64)
        global_to_feature_row[subject_image_0based[subject - 1]] = np.arange(10000)
        audit.check(
            subject,
            "feature row maps training trial IDs",
            np.array_equal(
                global_to_feature_row[train_trial_ids],
                train_feature_rows,
            ),
        )
        audit.check(
            subject,
            "feature row maps validation IDs",
            np.array_equal(global_to_feature_row[val_ids], val_feature_rows),
        )
        audit.check(
            subject,
            "feature row maps test IDs",
            np.array_equal(global_to_feature_row[test_ids], test_feature_rows),
        )

        global_ids_file = np.load(
            features / f"S{subject}_global_image_ids.npy"
        ).astype(np.int64) - 1
        audit.check(
            subject,
            "feature-file global ID order matches subjectim",
            np.array_equal(global_ids_file, subject_image_0based[subject - 1]),
        )
        feature_array = np.load(
            features / f"S{subject}_resnet50_features.npy", mmap_mode="r"
        )
        audit.check(
            subject,
            "feature matrix shape and finiteness",
            feature_array.shape == (10000, 2048)
            and np.isfinite(feature_array[:]).all(),
        )

        all_responses = np.load(
            prepared / f"S{subject}_responses_all_trials.npy",
            allow_pickle=True,
        ).tolist()
        expected_trials = 750 * SESSION_COUNTS[subject]
        beta_dir = (
            args.nsd_root
            / "nsddata_betas"
            / "ppdata"
            / f"subj{subject:02d}"
            / "func1pt8mm"
            / "betas_fithrf_GLMdenoise_RR"
        )
        expected_beta_names = [
            f"betas_session{session:02d}.nii.gz"
            for session in range(1, SESSION_COUNTS[subject] + 1)
        ]
        actual_beta_names = sorted(
            path.name for path in beta_dir.glob("betas_session*.nii.gz")
        )
        audit.check(
            subject,
            "one contiguous beta file per session",
            actual_beta_names == expected_beta_names,
        )
        for roi in ROIS:
            response = np.asarray(all_responses[roi], dtype=np.float32).reshape(-1)
            audit.check(
                subject,
                f"{roi} trial-level response length and finiteness",
                len(response) == expected_trials and np.isfinite(response).all(),
            )
            audit.check(
                subject,
                f"{roi} finite in every 750-trial session",
                all(
                    np.isfinite(
                        response[
                            (session - 1) * 750 : session * 750
                        ]
                    ).all()
                    for session in range(1, SESSION_COUNTS[subject] + 1)
                ),
            )

        for split_name, trial_map in (
            ("train", train_trials),
            ("val", val_pairs),
            ("test", test_pairs),
        ):
            responses = np.load(
                prepared / f"S{subject}_{split_name}_responses.npy",
                allow_pickle=True,
            ).tolist()
            expected_rows = {
                "train": len(train_trials),
                "val": len(val_ids),
                "test": len(test_ids),
            }[split_name]
            for roi in ROIS:
                response = np.asarray(responses[roi], dtype=np.float32)
                audit.check(
                    subject,
                    f"{split_name}/{roi} response shape and finiteness",
                    response.shape == (expected_rows, 1) and np.isfinite(response).all(),
                )
                trial_response = np.asarray(
                    all_responses[roi], dtype=np.float32
                ).reshape(-1)
                if split_name == "train":
                    expected_response = trial_response[trial_map]
                else:
                    expected_response = trial_response[trial_map].mean(axis=1)
                audit.check(
                    subject,
                    f"{split_name}/{roi} exact single-presentation/average construction",
                    np.allclose(response.reshape(-1), expected_response),
                )

        roi_dir = (
            args.nsd_root
            / "nsddata"
            / "ppdata"
            / f"subj{subject:02d}"
            / "func1pt8mm"
            / "roi"
        )
        manifest_counts = manifest["subjects"][f"subj{subject:02d}"]["roi_voxel_counts"]
        for roi, (filename, label) in ROI_SPECS.items():
            n_voxels = int(
                (
                    np.asanyarray(nib.load(str(roi_dir / filename)).dataobj)
                    == label
                ).sum()
            )
            audit.check(subject, f"{roi} atlas label exists", n_voxels > 0)
            audit.check(
                subject,
                f"{roi} manifest voxel count matches {filename} label {label}",
                manifest_counts[roi] == n_voxels,
            )

        if behavior:
            image_ids, structure = parse_behavior(behavior[subject])
            global_to_local_1based = np.full(73000, -1, dtype=np.int64)
            global_to_local_1based[
                subject_image_0based[subject - 1]
            ] = np.arange(1, 10001)
            expected_local_ids = global_to_local_1based[
                sequence[:expected_trials]
            ]
            audit.check(
                subject,
                "behaviour TSV 10KID order matches masterordering",
                len(image_ids) == expected_trials
                and np.array_equal(np.asarray(image_ids), expected_local_ids),
            )
            session_values = structure[:, 0]
            run_values = structure[:, 1]
            audit.check(
                subject,
                "behaviour sessions are ordered 1..N",
                np.array_equal(session_values, np.repeat(np.arange(1, SESSION_COUNTS[subject] + 1), 750)),
            )
            run_structure_ok = True
            trial_structure_ok = True
            for session in range(1, SESSION_COUNTS[subject] + 1):
                session_run = run_values[session_values == session]
                session_trial = structure[session_values == session, 2]
                if not np.array_equal(np.unique(session_run), np.arange(1, 13)):
                    run_structure_ok = False
                    break
                if np.any(np.diff(session_run) < 0):
                    run_structure_ok = False
                    break
                for run in range(1, 13):
                    run_trials = session_trial[session_run == run]
                    if not np.array_equal(
                        run_trials, np.arange(1, len(run_trials) + 1)
                    ):
                        trial_structure_ok = False
                        break
            audit.check(subject, "behaviour has 12 ordered runs per session", run_structure_ok)
            audit.check(subject, "behaviour trial numbers restart within each run", trial_structure_ok)

        print(
            f"S{subject}: train_rows={len(train_trials)} "
            f"observed_train_ids={len(np.unique(train_trial_ids))} "
            f"val={len(val_ids)} test={len(test_ids)} "
            f"same_session_val_pairs={int(np.sum(val_pairs[:, 0] // 750 == val_pairs[:, 1] // 750))} "
            f"same_session_test_pairs={int(np.sum(test_pairs[:, 0] // 750 == test_pairs[:, 1] // 750))}"
        )

    if args.check_features:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = torch.nn.Sequential(
            *list(resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).children())[:-2]
        ).to(device).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        reference = {}
        sample_ids = expected_test[[0, 95, 192, 287, 383, 479, 575, 671, 765]]
        for subject in args.subjects:
            global_to_feature_row = np.full(73000, -1, dtype=np.int64)
            global_to_feature_row[subject_image_0based[subject - 1]] = np.arange(10000)
            rows = global_to_feature_row[sample_ids]
            stimulus_path = (
                args.nsd_root
                / "nsddata_stimuli"
                / "stimuli"
                / "nsd"
                / f"S{subject}_stimuli_227.h5py"
            )
            with h5py.File(stimulus_path, "r") as stream:
                sampled = np.asarray(stream["stimuli"][rows])
            if subject == 1:
                reference = {int(image_id): sampled[i] for i, image_id in enumerate(sample_ids)}
            else:
                audit.check(
                    subject,
                    "shared-image HDF5 pixels agree with subject 1",
                    all(
                        np.array_equal(sampled[i], reference[int(image_id)])
                        for i, image_id in enumerate(sample_ids)
                    ),
                )

            sample_rows = np.linspace(0, 9999, 8, dtype=np.int64)
            with h5py.File(stimulus_path, "r") as stream:
                images = torch.from_numpy(
                    np.asarray(stream["stimuli"][sample_rows])
                ).float().to(device)
            with torch.inference_mode():
                recomputed = model((images / 255.0 - mean) / std).amax((2, 3)).cpu().numpy()
            stored = np.load(
                features / f"S{subject}_resnet50_features.npy", mmap_mode="r"
            )[sample_rows]
            feature_correlation = np.corrcoef(
                recomputed.reshape(-1), stored.reshape(-1)
            )[0, 1]
            audit.check(
                subject,
                "sampled stored ResNet-50 features reproduce from HDF5",
                np.max(np.abs(recomputed - stored)) < 0.02
                and feature_correlation > 0.99999,
            )

    if audit.failures:
        print("\nFAILED CHECKS")
        for failure in audit.failures:
            print(f"  - {failure}")
        print(f"\nProtocol audit: FAIL ({len(audit.failures)} checks)")
        return 1

    print("\nProtocol audit: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
