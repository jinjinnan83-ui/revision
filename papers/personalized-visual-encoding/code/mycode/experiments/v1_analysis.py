#!/usr/bin/env python3
"""Shared v1 analysis helpers.

All v1 analysis/figure entry points resolve their inputs through this module:

    data/laion_voxelz_v1/<scope>/<variant>/<group>/roi_responses
    results/laion_voxelz_v1/<scope>/...

Legacy ``laion_session_z`` / pilot paths are rejected at runtime, and every
analysis writes an ``analysis_manifest.json`` next to its outputs with the
analysis code hash, the protocol manifest hash and the resolved input roots.
Old scripts keep their old defaults; the v1 entry points use these helpers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import provenance_v2  # noqa: E402

PROJECT = Path(
    os.environ.get("REVISION_PROJECT", Path(__file__).resolve().parents[3])
)
DATA_BASE = PROJECT / "data" / "laion_voxelz_v1"
RESULTS_BASE = PROJECT / "results" / "laion_voxelz_v1"
DEFAULT_SCOPE = "main"
DEFAULT_VARIANT = "all_nc20"
DEFAULT_SEED = 20261119
LEGACY_MARKERS = ("laion_session_z", "laion_voxelz_pilot")


def scope_root(scope: str = DEFAULT_SCOPE) -> Path:
    return DATA_BASE / scope


def results_root(scope: str = DEFAULT_SCOPE) -> Path:
    return RESULTS_BASE / scope


def response_dir(
    scope: str = DEFAULT_SCOPE,
    variant: str = DEFAULT_VARIANT,
    group: str = "main",
) -> Path:
    return scope_root(scope) / variant / group / "roi_responses"


def analysis_units_path(subject: str, scope: str = DEFAULT_SCOPE) -> Path:
    return scope_root(scope) / "analysis_units" / f"{subject}.csv"


def stimuli_path() -> Path:
    return PROJECT / "data" / "laion" / "stimuli_227.npy"


def assert_v1_path(path: Path, role: str) -> Path:
    text = str(Path(path).resolve())
    for marker in LEGACY_MARKERS:
        if marker in text:
            raise RuntimeError(
                f"{role} resolves to the legacy path {path}; v1 entry points "
                "must use the laion_voxelz_v1 namespace"
            )
    return Path(path)


def protocol_manifest(scope: str = DEFAULT_SCOPE) -> dict:
    path = scope_root(scope) / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} missing; build the v1 responses before running analysis"
        )
    return provenance_v2.validate_manifest(
        provenance_v2.load_json(path)
    )


def write_analysis_manifest(
    out_dir: Path,
    script: Path | list[Path],
    *,
    scope: str = DEFAULT_SCOPE,
    variant: str = DEFAULT_VARIANT,
    seed: int = DEFAULT_SEED,
    inputs: dict | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = protocol_manifest(scope)
    scripts = [Path(item) for item in script] if isinstance(script, list) else [Path(script)]
    payload = {
        "provenance_version": provenance_v2.PROVENANCE_VERSION,
        "pipeline_version": provenance_v2.PIPELINE_VERSION,
        "protocol_id": manifest["protocol_id"],
        "protocol_manifest_sha256": manifest["manifest_sha256"],
        "analysis_code_sha256": provenance_v2.role_hash(PROJECT, "analysis"),
        "script": [path.name for path in scripts],
        "script_sha256": {
            path.name: provenance_v2.sha256_file(path) for path in scripts
        },
        "scope": scope,
        "variant": variant,
        "seed": int(seed),
        "seed_schedule": {
            "permutation_seed": 20261119,
            "bootstraps_seed": 20261119,
            "reliability_seed": 20261119,
        },
        "inputs": {name: str(Path(value)) for name, value in (inputs or {}).items()},
    }
    path = out_dir / "analysis_manifest.json"
    provenance_v2.atomic_write_json(path, payload)
    return path
