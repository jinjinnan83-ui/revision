#!/usr/bin/env python3
"""Train independent n=300 Scratch/Finetuned fits for repeated-subset ISC.

Each repeat changes the sampled training subset; the network initialization
seed is held fixed (v1 contract: the repeats estimate subset-sampling
variability only). Scratch and Finetuned always share the subset seed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from isc_repeat_utils import (
    completed_training_result,
    repeat_directory,
    repeat_seed,
)

HERE = Path(__file__).resolve().parent
SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
ROIS = ("V1v", "FFA1", "EBA", "PPA")
FAMILIES = ("scratch", "finetuned")


def log(message: str) -> None:
    print(f"[{time.strftime('%F %T')}] {message}", flush=True)


def result_paths(
    run_dir: Path,
    subject: str,
    roi: str,
    family: str,
) -> tuple[Path, Path]:
    suffix = "imagenet" if family == "scratch" else "finetuned"
    result = run_dir / family / f"res_{subject}_{roi}_{suffix}.csv"
    checkpoint = run_dir / family / f"ckpt_{subject}_{roi}_{suffix}.pt"
    return result, checkpoint


def command_for(
    python: Path,
    family: str,
    subject: str,
    roi: str,
    model_seed: int,
    subset_seed: int,
    run_dir: Path,
    response_dir: Path,
    individual_source: Path,
    epochs: int,
    workers: int,
) -> list[str]:
    common = [
        str(python),
        str(HERE / ("exp_scratch_model.py" if family == "scratch" else "exp_finetuned_model.py")),
        "--subject",
        subject,
        "--roi",
        roi,
        "--init",
        "imagenet",
        "--train_sizes",
        "300",
        "--seed",
        str(model_seed),
        "--subset_seed",
        str(subset_seed),
        "--epochs",
        str(epochs),
        "--gpu",
        "0",
        "--workers",
        str(workers),
        "--response_dir",
        str(response_dir),
        "--out_dir",
        str(run_dir / family),
        "--save_ckpt",
        "--deterministic",
    ]
    if family == "finetuned":
        common.extend(["--readout_source", str(individual_source)])
    return common


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "projects/revision",
    )
    parser.add_argument(
        "--repeat-root",
        type=Path,
        default=None,
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--variant", default="all_nc20")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.nshards < 1 or not (0 <= args.shard < args.nshards):
        parser.error("require 0 <= --shard < --nshards")

    root = args.project_root.resolve()
    data_root = args.data_root or root / "data/laion_voxelz_v1/main"
    results_root = args.results_root or root / "results/laion_voxelz_v1/main"
    repeat_root = args.repeat_root or results_root / "isc_training_repeats"
    response_dir = data_root / args.variant / "main/roi_responses"
    individual_source = results_root / "individual20k"
    python = Path(sys.executable)
    if not args.dry_run:
        if not response_dir.is_dir():
            raise FileNotFoundError(f"Missing response directory: {response_dir}")
        if not individual_source.is_dir():
            raise FileNotFoundError(
                f"Missing individual-20K checkpoint root: {individual_source}"
            )

    units_rows = {}
    units_dir = data_root / "analysis_units"
    if units_dir.is_dir():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from common import analysis_units

        for subject in SUBJECTS:
            path = units_dir / f"{subject}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing analysis units: {path}")
            rows = analysis_units.read(path)
            if not rows:
                raise RuntimeError(f"{path}: no analysis_units rows")
            analysis_units.validate(rows, final_only=True)
            row_keys = {
                row["target_key"] for row in rows if row["group"] == "main"
            }
            missing_rois = set(ROIS) - {
                key.split(":", 1)[1] for key in row_keys
            }
            if missing_rois:
                raise RuntimeError(
                    f"{path}: missing main ROI rows {sorted(missing_rois)}"
                )
            units_rows[subject] = rows
    elif not args.dry_run:
        raise FileNotFoundError(f"Missing analysis units directory: {units_dir}")
    tasks = []
    task_index = 0
    for repeat in range(args.repeats):
        run_dir = repeat_directory(repeat_root, repeat)
        model_seed = args.base_seed
        subset_seed = repeat_seed(repeat, args.base_seed) + 7
        for family in FAMILIES:
            for subject in SUBJECTS:
                for roi in ROIS:
                    if subject in units_rows:
                        try:
                            status = analysis_units.get(
                                units_rows[subject], f"main:{roi}"
                            )["analysis_status"]
                        except KeyError:
                            status = "pending"
                        if status != "eligible":
                            task_index += 1
                            continue
                    if task_index % args.nshards != args.shard:
                        task_index += 1
                        continue
                    result, checkpoint = result_paths(
                        run_dir, subject, roi, family
                    )
                    tasks.append(
                        {
                            "repeat": repeat,
                            "model_seed": model_seed,
                            "subset_seed": subset_seed,
                            "family": family,
                            "subject": subject,
                            "roi": roi,
                            "run_dir": run_dir,
                            "result": result,
                            "checkpoint": checkpoint,
                        }
                    )
                    task_index += 1

    log(
        f"shard {args.shard}/{args.nshards}: {len(tasks)} training tasks "
        f"across {args.repeats} repeats"
    )
    os.environ.setdefault(
        "TMPDIR",
        f"/dev/shm/laion_isc_training_repeats_{os.environ.get('USER', 'user')}",
    )
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", "0")

    for position, task in enumerate(tasks, start=1):
        run_dir = task["run_dir"]
        family_dir = run_dir / task["family"]
        family_dir.mkdir(parents=True, exist_ok=True)
        result = task["result"]
        checkpoint = task["checkpoint"]
        if (
            completed_training_result(
                result, task["model_seed"], task["subset_seed"]
            )
            and checkpoint.is_file()
        ):
            log(
                f"[{position}/{len(tasks)}] skip repeat={task['repeat']:02d} "
                f"{task['family']} {task['subject']} {task['roi']}"
            )
            continue
        if result.exists() and not checkpoint.is_file():
            result.unlink()
        command = command_for(
            python,
            task["family"],
            task["subject"],
            task["roi"],
            task["model_seed"],
            task["subset_seed"],
            run_dir,
            response_dir,
            individual_source,
            args.epochs,
            args.workers,
        )
        log(
            f"[{position}/{len(tasks)}] repeat={task['repeat']:02d} "
            f"model_seed={task['model_seed']} "
            f"subset_seed={task['subset_seed']} {task['family']} "
            f"{task['subject']} {task['roi']}"
        )
        if args.dry_run:
            print(" ".join(command))
            continue
        log_path = (
            family_dir
            / f"log_{task['subject']}_{task['roi']}_{task['family']}.log"
        )
        with log_path.open("a", encoding="utf-8") as stream:
            process = subprocess.run(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=os.environ,
                check=False,
            )
        if process.returncode != 0:
            raise RuntimeError(
                f"training failed with code {process.returncode}; see {log_path}"
            )
        if not (
            completed_training_result(
                result, task["model_seed"], task["subset_seed"]
            )
            and checkpoint.is_file()
        ):
            raise RuntimeError(
                f"training finished without complete result/checkpoint: {result}"
            )
    log(f"shard {args.shard}/{args.nshards}: complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
