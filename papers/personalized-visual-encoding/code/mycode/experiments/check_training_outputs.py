#!/usr/bin/env python3
"""Check whether a training cell is complete, retryable or terminally skipped.

Contract v2 states (analysis_units is the single source of truth):

    eligible + valid CSV/ckpt + matching provenance      -> 0 (complete)
    eligible + missing/empty results                     -> 10 (retry)
    eligible + provenance mismatch                       -> 20 (hard)
    non-eligible + matching terminal JSON                -> 0 (terminal)
    non-eligible + missing terminal JSON                 -> 20 (hard)
    non-eligible + model files in the main namespace     -> 20 (hard)

Without ``--analysis-units`` the checker keeps the legacy behaviour (0/10 only)
so old result trees remain inspectable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import analysis_units, provenance_v2  # noqa: E402

COMPLETE, RETRY, HARD = 0, 10, 20

MAIN_ROIS = ("V1v", "FFA1", "EBA", "PPA")
PAYLOAD_KEYS = (
    "provenance_version",
    "pipeline_version",
    "protocol_id",
    "manifest_sha256",
    "prep_code_sha256",
    "train_code_sha256",
    "train_orchestration_sha256",
    "gate_code_sha256",
    "response_sha256",
    "split_sha256",
    "test_sampling_sha256",
    "support_file_sha256",
    "support_bundle_sha256",
)


def suffix_for(kind: str) -> str:
    return "finetuned" if kind == "finetuned" else "imagenet"


def result_paths(out_dir: Path, subject: str, roi: str, kind: str) -> dict:
    suffix = suffix_for(kind)
    return {
        "csv": out_dir / f"res_{subject}_{roi}_{suffix}.csv",
        "ckpt": out_dir / f"ckpt_{subject}_{roi}_{suffix}.pt",
        "sidecar": out_dir / f"provenance_{subject}_{roi}_{suffix}.json",
    }


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv_safe(path: Path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def target_key_for(roi: str) -> str:
    group = "main" if roi in MAIN_ROIS else "face"
    return f"{group}:{roi}"


def terminal_path(out_dir: Path, subject: str, roi: str) -> Path:
    group = "main" if roi in MAIN_ROIS else "face"
    return out_dir / f"not_estimated_{subject}_{group}_{roi}.json"


def check_non_eligible(
    args,
    row: dict,
    out_dir: Path,
    paths: dict,
    manifest: dict,
    response_dir: Path | None = None,
) -> int:
    terminal = terminal_path(out_dir, args.subject, args.roi)
    if not terminal.is_file():
        print(f"HARD: missing terminal status {terminal}")
        return HARD
    model_files = list(out_dir.glob(f"res_{args.subject}_{args.roi}_*.csv"))
    model_files += list(out_dir.glob(f"ckpt_{args.subject}_{args.roi}_*.pt"))
    if model_files:
        print("HARD: non-eligible cell has model files in the main namespace")
        return HARD
    record = load_json(terminal)
    try:
        provenance_v2.validate_provenance_v2(record)
        provenance_v2.validate_payload_against_manifest(record, manifest)
    except provenance_v2.ProvenanceError as error:
        print(f"HARD: invalid terminal provenance: {error}")
        return HARD
    checks = {
        "manifest_sha256": manifest["manifest_sha256"],
        "response_sha256": row.get("response_sha256"),
        "split_sha256": row.get("split_sha256"),
        "support_file_sha256": row.get("support_file_sha256"),
        "status": row.get("analysis_status"),
        "subject": args.subject,
        "target_key": f"{'main' if args.roi in MAIN_ROIS else 'face'}:{args.roi}",
    }
    for key, expected in checks.items():
        if str(record.get(key)) != str(expected):
            print(f"HARD: terminal {key} {record.get(key)!r} != {expected!r}")
            return HARD
    if response_dir is not None:
        response_file = Path(response_dir) / f"{args.subject}.npz"
        if not response_file.is_file():
            print("HARD: response file missing")
            return HARD
        if provenance_v2.sha256_file(response_file) != row.get("response_sha256"):
            print("HARD: terminal response hash differs from current response")
            return HARD
    return COMPLETE


def check_eligible(args, row: dict, out_dir: Path, paths: dict, response_dir: Path | None) -> int:
    if not paths["csv"].is_file() or paths["csv"].stat().st_size == 0:
        print("RETRY: result CSV missing or empty")
        return RETRY
    if not paths["sidecar"].is_file():
        print("RETRY: provenance sidecar missing")
        return RETRY
    try:
        sidecar = load_json(paths["sidecar"])
        provenance_v2.validate_provenance_v2(sidecar)
    except Exception as error:
        print(f"HARD: invalid provenance sidecar: {error}")
        return HARD
    frame = read_csv_safe(paths["csv"])
    if frame is None or frame.empty:
        print("RETRY: result CSV unreadable")
        return RETRY
    expected_rows = 1 if args.kind == "individual" else 10
    if len(frame) != expected_rows:
        print(f"RETRY: {len(frame)} result rows, expected {expected_rows}")
        return RETRY
    if args.kind != "individual":
        expected_sizes = {10, 50, 100, 200, 300, 400, 500, 600, 700, 800}
        if "train_size" not in frame.columns:
            print("HARD: grid CSV missing train_size")
            return HARD
        observed = frame["train_size"].astype(int).tolist()
        if len(set(observed)) != len(observed) or set(observed) != expected_sizes:
            print(f"HARD: train sizes incomplete/duplicated: {sorted(observed)}")
            return HARD
    for position in range(len(frame)):
        row_values = frame.iloc[position]
        for key in PAYLOAD_KEYS:
            if str(row_values.get(key)) != str(sidecar.get(key)):
                print(f"HARD: CSV row {position} {key} differs from sidecar")
                return HARD
    if str(sidecar.get("response_sha256")) != str(row.get("response_sha256")):
        print("HARD: sidecar response hash differs from analysis_units")
        return HARD
    if str(sidecar.get("split_sha256")) != str(row.get("split_sha256")):
        print("HARD: sidecar split hash differs from analysis_units")
        return HARD
    if response_dir is not None:
        response_file = Path(response_dir) / f"{args.subject}.npz"
        if not response_file.is_file():
            print("HARD: response file missing")
            return HARD
        if provenance_v2.sha256_file(response_file) != sidecar.get("response_sha256"):
            print("HARD: current response file hash differs from the sidecar")
            return HARD
    if args.kind == "individual":
        if not paths["ckpt"].is_file():
            print("RETRY: checkpoint missing")
            return RETRY
        try:
            import torch

            checkpoint = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
            checkpoint_payload = checkpoint.get("provenance", {})
            provenance_v2.validate_provenance_v2(checkpoint_payload)
            for key in PAYLOAD_KEYS:
                if str(checkpoint_payload.get(key)) != str(sidecar.get(key)):
                    print(f"HARD: checkpoint {key} differs from sidecar")
                    return HARD
        except Exception as error:
            print(f"HARD: checkpoint unreadable or invalid: {error}")
            return HARD
    metrics = ("test_r", "train_r", "best_val_r")
    if not np.isfinite(frame[list(metrics)].to_numpy(dtype=float)).all():
        print("RETRY: non-finite metrics")
        return RETRY
    return COMPLETE


def legacy_check(args, out_dir: Path, paths: dict) -> int:
    if not paths["csv"].is_file() or paths["csv"].stat().st_size == 0:
        return RETRY
    frame = read_csv_safe(paths["csv"])
    if frame is None:
        return RETRY
    if args.kind == "individual":
        if (
            len(frame) != 1
            or not paths["ckpt"].is_file()
            or paths["ckpt"].stat().st_size == 0
            or "test_r" not in frame
            or not np.isfinite(frame["test_r"]).all()
        ):
            return RETRY
        return COMPLETE
    expected_sizes = {10, 50, 100, 200, 300, 400, 500, 600, 700, 800}
    observed = set(frame.get("train_size", pd.Series(dtype=int)).astype(int))
    if len(frame) != 10 or observed != expected_sizes:
        return RETRY
    columns = [c for c in ("test_r", "train_r", "best_val_r") if c in frame.columns]
    if not columns or not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        return RETRY
    return COMPLETE


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=("individual", "scratch", "finetuned"))
    parser.add_argument("--subject", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--analysis-units", type=Path, default=None)
    parser.add_argument("--response-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    paths = result_paths(out_dir, args.subject, args.roi, args.kind)

    if args.analysis_units is None:
        return legacy_check(args, out_dir, paths)

    rows = analysis_units.read(args.analysis_units)
    target = target_key_for(args.roi)
    try:
        row = analysis_units.get(rows, target)
    except KeyError:
        print(f"HARD: analysis_units has no row for {target}")
        return HARD
    status = row["analysis_status"]
    run_root = args.analysis_units.parent.parent
    try:
        manifest = provenance_v2.validate_manifest(
            load_json(run_root / "run_manifest.json")
        )
    except Exception as error:
        print(f"HARD: cannot load run manifest: {error}")
        return HARD
    if str(row.get("manifest_sha256")) != manifest["manifest_sha256"]:
        print("HARD: analysis_units manifest differs from run manifest")
        return HARD
    if status != "eligible":
        return check_non_eligible(
            args, row, out_dir, paths, manifest, args.response_dir
        )
    return check_eligible(args, row, out_dir, paths, args.response_dir)


if __name__ == "__main__":
    raise SystemExit(main())
