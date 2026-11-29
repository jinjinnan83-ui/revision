#!/usr/bin/env python3
"""Write terminal status files for non-eligible cells.

Training grids must not create model results for ``insufficient`` or
``unestimable`` cells.  This tool reads ``analysis_units`` and writes one
``not_estimated_<subject>_<group>_<roi>.json`` per non-eligible cell, which
``check_training_outputs.py`` treats as a terminal (non-retryable) state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import analysis_units, provenance_v2  # noqa: E402

PRIMARY_VARIANT = "all_nc20"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-units", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    args = parser.parse_args()

    rows = analysis_units.read(args.analysis_units)
    run_root = args.analysis_units.parent.parent
    manifest = provenance_v2.validate_manifest(
        json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for row in rows:
        if row["analysis_status"] == "eligible":
            continue
        target = row["target_key"]
        group, roi = target.split(":", 1)
        model_files = list(args.out_dir.glob(f"res_{args.subject}_{roi}_*.csv"))
        model_files += list(args.out_dir.glob(f"ckpt_{args.subject}_{roi}_*.pt"))
        if model_files:
            raise RuntimeError(
                f"{target}: non-eligible but model files exist in {args.out_dir}"
            )
        response_manifest_path = (
            run_root
            / PRIMARY_VARIANT
            / group
            / "manifests"
            / f"{args.subject}.json"
        )
        if not response_manifest_path.is_file():
            raise FileNotFoundError(response_manifest_path)
        response_record = json.loads(
            response_manifest_path.read_text(encoding="utf-8")
        )
        response_provenance = response_record["provenance"]
        payload = provenance_v2.provenance_payload(
            manifest,
            response_sha256=row["response_sha256"],
            split_sha256=row["split_sha256"],
            test_sampling_sha256=response_provenance["test_sampling_sha256"],
            support_file_sha256=row.get("support_file_sha256"),
            support_bundle_sha256=response_provenance.get(
                "support_bundle_sha256"
            ),
            stimuli_sha256=manifest["assets"].get("stimuli_227"),
        )
        payload.update(
            {
                "status": row["analysis_status"],
                "reason": row.get("reason", ""),
                "n_support": row.get("n_support", ""),
                "subject": args.subject,
                "target_key": target,
            }
        )
        provenance_v2.validate_payload_against_manifest(payload, manifest)
        provenance_v2.atomic_write_json(
            args.out_dir / f"not_estimated_{args.subject}_{group}_{roi}.json",
            payload,
        )
        written += 1
    print(f"wrote {written} terminal status file(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
