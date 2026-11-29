"""Provenance v2 contract for laion-voxelz-v1.

Implements the frozen contract:
  * role-scoped code hashes over a canonical file list;
  * a protocol manifest hashed over stable fields only;
  * environment snapshots recorded but excluded from the manifest hash;
  * canonical multi-file containers keyed by "subject/group:roi";
  * provenance validation shared by every checkpoint / CSV / response loader.

No third-party imports: usable from data-prep, training and gate scripts alike.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

PROVENANCE_VERSION = 2
PIPELINE_VERSION = "laion-voxelz-v1"
HASH_SCHEMA = "role-files-v2"
CONTAINER_SCHEMA = "canonical-map-v2"

ROLE_KEYS = (
    "prep_code_sha256",
    "train_code_sha256",
    "train_orchestration_sha256",
    "gate_code_sha256",
)

# Project-relative POSIX paths.  Missing files are an error for prep/train/gate;
# the analysis role is allowed to be empty (it is only used in analysis manifests).
ROLE_FILES = {
    "prep": [
        "code/mycode/common/analysis_units.py",
        "code/mycode/common/provenance_v2.py",
        "code/mycode/common/selector.py",
        "code/mycode/data_prep/prepare_laion_voxelz_v1.py",
        "code/mycode/data_prep/voxelz_v1_core.py",
    ],
    "train": [
        "code/mycode/experiments/exp_finetuned_model.py",
        "code/mycode/experiments/exp_scratch_model.py",
        "code/mycode/experiments/training_utils.py",
    ],
    "train_orchestration": [
        "code/mycode/experiments/check_isc_repeats_v1.py",
        "code/mycode/experiments/check_training_outputs.py",
        "code/mycode/experiments/exp_ensemble.py",
        "code/mycode/experiments/gen_individual_predictions.py",
        "code/mycode/experiments/isc_repeat_utils.py",
        "code/mycode/experiments/prep_stimuli_227.py",
        "code/mycode/experiments/write_not_estimated.py",
        "code/mycode/experiments/run_v1_individual_grid.sh",
        "code/mycode/experiments/run_v1_small_grid.sh",
        "code/mycode/experiments/run_v1_ensemble_pipeline.sh",
        "code/mycode/experiments/run_v1_isc_repeats.sh",
        "code/mycode/experiments/run_v1_isc_repeat_analysis.sh",
    ],
    "gate": [
        "code/mycode/data_prep/audit_laion_voxelz_v1.py",
        "code/mycode/data_prep/gate1b_check.py",
        "code/mycode/data_prep/run_gate1b_minipilot.sh",
        "code/mycode/data_prep/run_laion_voxelz_v1.sh",
    ],
    "analysis": [
        "code/mycode/experiments/v1_analysis.py",
        "code/mycode/common/status_tables.py",
        "code/mycode/experiments/analyze_laion_isc_v1.py",
        "code/mycode/experiments/analyze_laion_paper_significance_v1.py",
        "code/mycode/experiments/compute_laion_noise_ceiling_v1.py",
        "code/mycode/experiments/check_face_complete_v1.py",
        "code/mycode/experiments/make_laion_paper_figures_v1.py",
        "code/mycode/experiments/make_laion_paper_significance_report_v1.py",
        "code/mycode/experiments/make_generated_preference_counts_v1.py",
        "code/mycode/experiments/make_model_comparison_v1.py",
        "code/mycode/experiments/make_fig5_v1.py",
        "code/mycode/experiments/make_nsd_to_laion_figure_v1.py",
        "code/mycode/experiments/summarize_laion_isc_repeats_v1.py",
        "code/mycode/experiments/fit_face_ensemble_v1.py",
        "code/mycode/experiments/refit_face_ensemble_v1.py",
        "code/mycode/experiments/compute_face_t_v1.py",
        "code/mycode/experiments/run_v1_analysis.sh",
        "code/mycode/experiments/run_v1_face_pipeline.sh",
        "code/mycode/biggan/preflight_biggan.py",
        "code/mycode/biggan/rank_biggan_classes.py",
        "code/mycode/biggan/generate_top10.py",
        "code/mycode/biggan/linear_ensemble_predictor.py",
    ],
}

MANIFEST_REQUIRED = (
    "provenance_version",
    "pipeline_version",
    "protocol_id",
    "prep_code_sha256",
    "train_code_sha256",
    "train_orchestration_sha256",
    "gate_code_sha256",
    "assets",
    "seed_schedule",
    "prereg_sha256",
    "manifest_sha256",
)


class ProvenanceError(RuntimeError):
    """Raised when a provenance payload is missing, stale or inconsistent."""


# ---------------------------------------------------------------------------
# canonical serialization
# ---------------------------------------------------------------------------


def canonical_json(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_object(value) -> str:
    return sha256_bytes(canonical_json(value))


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# role hashes
# ---------------------------------------------------------------------------


def role_hash(root: Path, role: str, files: list[str] | None = None) -> str:
    files = ROLE_FILES[role] if files is None else files
    entries = []
    missing = []
    for relative in sorted(files):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        entries.append({"path": relative, "sha256": sha256_file(path)})
    if missing and role != "analysis":
        raise FileNotFoundError(
            f"role {role}: missing required files {missing}"
        )
    payload = {"hash_schema": HASH_SCHEMA, "role": role, "files": entries}
    return sha256_object(payload)


def compute_role_hashes(root: Path) -> dict:
    return {
        "prep_code_sha256": role_hash(root, "prep"),
        "train_code_sha256": role_hash(root, "train"),
        "train_orchestration_sha256": role_hash(root, "train_orchestration"),
        "gate_code_sha256": role_hash(root, "gate"),
        "analysis_code_sha256": role_hash(root, "analysis"),
    }


# ---------------------------------------------------------------------------
# canonical containers
# ---------------------------------------------------------------------------


def canonical_container(mapping: dict[str, str]) -> str:
    entries = [
        {"key": str(key), "sha256": str(mapping[key])}
        for key in sorted(mapping)
    ]
    payload = {"container_schema": CONTAINER_SCHEMA, "entries": entries}
    return sha256_object(payload)


def cell_key(subject: str, target_key: str) -> str:
    return f"{subject}/{target_key}"


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------


def asset_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in sorted(paths.items())}


def cached_asset_hashes(paths: dict[str, Path], cache_path: Path) -> dict[str, str]:
    """Hash assets, reusing entries whose size+mtime match the cache."""
    cache: dict = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    updated: dict = {}
    result: dict[str, str] = {}
    for name, path in sorted(paths.items()):
        stat = path.stat()
        signature = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        entry = cache.get(name)
        if (
            isinstance(entry, dict)
            and entry.get("signature") == signature
            and isinstance(entry.get("sha256"), str)
        ):
            digest = entry["sha256"]
        else:
            digest = sha256_file(path)
        updated[name] = {"signature": signature, "sha256": digest}
        result[name] = digest
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cache_path, updated)
    return result


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def build_protocol_manifest(
    protocol_id: str,
    root: Path,
    assets: dict[str, str],
    seed_schedule: dict,
    prereg_path: Path,
) -> dict:
    roles = compute_role_hashes(root)
    manifest = {
        "provenance_version": PROVENANCE_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "protocol_id": str(protocol_id),
        "prep_code_sha256": roles["prep_code_sha256"],
        "train_code_sha256": roles["train_code_sha256"],
        "train_orchestration_sha256": roles["train_orchestration_sha256"],
        "gate_code_sha256": roles["gate_code_sha256"],
        "assets": dict(sorted(assets.items())),
        "seed_schedule": dict(sorted(seed_schedule.items())),
        "prereg_sha256": sha256_file(prereg_path),
    }
    manifest["manifest_sha256"] = sha256_object(manifest)
    return manifest


def manifest_sha256(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_object(payload)


def validate_manifest(manifest: dict, *, verify_hash: bool = True) -> dict:
    missing = [key for key in MANIFEST_REQUIRED if key not in manifest]
    if missing:
        raise ProvenanceError(f"manifest missing fields: {missing}")
    if manifest["provenance_version"] != PROVENANCE_VERSION:
        raise ProvenanceError(
            f"unsupported provenance_version {manifest['provenance_version']}"
        )
    if manifest["pipeline_version"] != PIPELINE_VERSION:
        raise ProvenanceError(
            f"unexpected pipeline_version {manifest['pipeline_version']}"
        )
    if verify_hash and manifest_sha256(manifest) != manifest["manifest_sha256"]:
        raise ProvenanceError("manifest_sha256 does not match manifest content")
    return manifest


def environment_snapshot() -> dict:
    snapshot = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for module, key in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("nibabel", "nibabel"),
        ("torch", "torch"),
    ):
        try:
            imported = __import__(module)
            snapshot[key] = getattr(imported, "__version__", "unknown")
        except Exception:
            snapshot[key] = None
    try:
        import torch

        snapshot["cuda"] = getattr(torch.version, "cuda", None)
        snapshot["cudnn"] = torch.backends.cudnn.version()
        snapshot["cuda_devices"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    except Exception:
        snapshot.setdefault("cuda", None)
        snapshot.setdefault("cudnn", None)
        snapshot.setdefault("cuda_devices", [])
    stable = {
        key: snapshot.get(key)
        for key in ("python", "numpy", "pandas", "nibabel", "torch", "cuda", "cudnn", "cuda_devices")
    }
    snapshot["environment_sha256"] = sha256_object(stable)
    return snapshot


# ---------------------------------------------------------------------------
# provenance payloads in artifacts
# ---------------------------------------------------------------------------


PROVENANCE_FIELDS = (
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
)


def provenance_payload(
    manifest: dict,
    *,
    response_sha256: str,
    split_sha256: str,
    test_sampling_sha256: str,
    support_sha256: str | None = None,
    support_file_sha256: str | None = None,
    support_bundle_sha256: str | None = None,
    stimuli_sha256: str | None = None,
    analysis_sha256: str | None = None,
    environment: dict | None = None,
) -> dict:
    payload = {
        "provenance_version": PROVENANCE_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "prep_code_sha256": manifest["prep_code_sha256"],
        "train_code_sha256": manifest["train_code_sha256"],
        "train_orchestration_sha256": manifest["train_orchestration_sha256"],
        "gate_code_sha256": manifest["gate_code_sha256"],
        "response_sha256": response_sha256,
        "split_sha256": split_sha256,
        "test_sampling_sha256": test_sampling_sha256,
    }
    for key, value in (
        ("support_sha256", support_sha256),
        ("support_file_sha256", support_file_sha256),
        ("support_bundle_sha256", support_bundle_sha256),
        ("stimuli_sha256", stimuli_sha256),
        ("analysis_sha256", analysis_sha256),
    ):
        if value is not None:
            payload[key] = value
    if environment is not None:
        payload["environment_sha256"] = environment["environment_sha256"]
    return payload


def validate_provenance_v2(payload: dict, *, require: tuple = PROVENANCE_FIELDS) -> dict:
    """Validate an artifact payload; old schema is rejected outright."""
    if not isinstance(payload, dict):
        raise ProvenanceError("provenance payload must be a mapping")
    if payload.get("provenance_version") != PROVENANCE_VERSION:
        raise ProvenanceError(
            "artifact predates provenance v2; regenerate it instead of reusing"
        )
    missing = [key for key in require if not payload.get(key)]
    if missing:
        raise ProvenanceError(f"provenance payload missing fields: {missing}")
    hex_keys = (
        "manifest_sha256",
        "prep_code_sha256",
        "train_code_sha256",
        "train_orchestration_sha256",
        "gate_code_sha256",
        "response_sha256",
        "split_sha256",
        "test_sampling_sha256",
    ) + tuple(
        key
        for key in (
            "support_sha256",
            "support_file_sha256",
            "support_bundle_sha256",
            "stimuli_sha256",
        )
        if payload.get(key)
    )
    for key in hex_keys:
        value = str(payload[key])
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ProvenanceError(f"{key} is not a sha256 hex digest")
    return payload


def manifest_summary(manifest: dict) -> dict:
    validate_manifest(manifest)
    return {
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "prep_code_sha256": manifest["prep_code_sha256"],
        "train_code_sha256": manifest["train_code_sha256"],
        "train_orchestration_sha256": manifest["train_orchestration_sha256"],
        "gate_code_sha256": manifest["gate_code_sha256"],
        "pipeline_version": manifest["pipeline_version"],
        "provenance_version": manifest["provenance_version"],
    }


def validate_payload_against_manifest(payload: dict, manifest: dict) -> dict:
    """Bind an artifact payload to the manifest it claims to belong to."""
    validate_manifest(manifest)
    validate_provenance_v2(payload)
    pairs = {
        "manifest_sha256": "manifest_sha256",
        "protocol_id": "protocol_id",
        "prep_code_sha256": "prep_code_sha256",
        "train_code_sha256": "train_code_sha256",
        "train_orchestration_sha256": "train_orchestration_sha256",
        "gate_code_sha256": "gate_code_sha256",
    }
    for payload_key, manifest_key in pairs.items():
        if str(payload.get(payload_key)) != str(manifest.get(manifest_key)):
            raise ProvenanceError(
                f"payload {payload_key} does not match the manifest"
            )
    return payload


def gate_result_hash(result: dict) -> str:
    """Canonical hash of a Gate result, excluding volatile self fields."""
    payload = {
        key: value
        for key, value in result.items()
        if key not in ("generated_at", "result_sha256")
    }
    return sha256_object(payload)


def finalize_gate_result(result: dict) -> dict:
    finalized = dict(result)
    finalized.pop("result_sha256", None)
    finalized["result_sha256"] = gate_result_hash(finalized)
    return finalized


def validate_gate_result(value: dict, *, require_passed: bool = True) -> dict:
    """Validate an immutable Gate result and its embedded manifest."""
    if not isinstance(value, dict):
        raise ProvenanceError("Gate result must be a mapping")
    if value.get("provenance_version") != PROVENANCE_VERSION:
        raise ProvenanceError("Gate result has an unsupported provenance version")
    if value.get("pipeline_version") != PIPELINE_VERSION:
        raise ProvenanceError("Gate result has an unsupported pipeline version")
    if require_passed and value.get("passed") is not True:
        raise ProvenanceError("Gate result is not passed")
    if require_passed and value.get("hard_failures"):
        raise ProvenanceError("Gate result contains hard failures")
    manifest_value = value.get("manifest")
    if not isinstance(manifest_value, dict):
        raise ProvenanceError("Gate result has no embedded manifest")
    manifest = validate_manifest(manifest_value)
    if str(value.get("manifest_sha256")) != manifest["manifest_sha256"]:
        raise ProvenanceError("Gate result manifest SHA disagrees with embedded manifest")
    expected = value.get("result_sha256")
    if not expected or expected != gate_result_hash(value):
        raise ProvenanceError("Gate result hash is missing or invalid")
    return value


def assert_same_roles(manifest: dict, gate_manifest: dict) -> None:
    """Production start check: roles and protocol must equal the Gate record."""
    validate_manifest(manifest)
    validate_manifest(gate_manifest)
    for key in (
        "protocol_id",
        "prep_code_sha256",
        "train_code_sha256",
        "train_orchestration_sha256",
        "gate_code_sha256",
    ):
        if str(manifest[key]) != str(gate_manifest[key]):
            raise ProvenanceError(f"protocol role {key} differs from the Gate run")


def assert_same_manifest(manifest: dict, other: dict) -> None:
    validate_manifest(manifest)
    validate_manifest(other)
    if manifest["manifest_sha256"] != other["manifest_sha256"]:
        raise ProvenanceError(
            "manifest mismatch: "
            f"{manifest['manifest_sha256']} != {other['manifest_sha256']}"
        )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: str | Path, value) -> None:
    atomic_write_bytes(path, canonical_json(value) + b"\n")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_publish_dir(staging: Path, final: Path) -> None:
    """Move a fully-written staging directory into place."""
    staging = Path(staging)
    final = Path(final)
    if not staging.is_dir():
        raise FileNotFoundError(staging)
    final.parent.mkdir(parents=True, exist_ok=True)
    trash = None
    if final.exists():
        trash = final.with_name(final.name + f".trash-{int(time.time())}")
        os.replace(final, trash)
    os.replace(staging, final)
    if trash is not None and trash.exists():
        shutil.rmtree(trash, ignore_errors=True)
