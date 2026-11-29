"""Shared integrity helpers for training outputs and prediction caches."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file_sample(
    path: str | Path,
    *,
    chunks: int = 64,
    chunk_size: int = 64 * 1024,
) -> str:
    """Hash evenly spaced file blocks plus the exact file length."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode("ascii"))
    if size == 0:
        return digest.hexdigest()
    block = min(chunk_size, size)
    if chunks <= 1 or size <= block:
        offsets = [0]
    else:
        offsets = sorted(
            {
                round(index * (size - block) / (chunks - 1))
                for index in range(chunks)
            }
        )
    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            digest.update(offset.to_bytes(8, "little", signed=True))
            digest.update(handle.read(block))
    return digest.hexdigest()


def sha256_array(values, dtype: str = "<i8") -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.tobytes()).hexdigest()


def sha256_names(names) -> str:
    payload = "\n".join(str(name) for name in names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def combine_digests(mapping: dict) -> str:
    payload = json.dumps(
        {key: str(mapping[key]) for key in sorted(mapping)}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_manifest_path_for_responses(response_dir: str | Path) -> Path:
    """Return ``<run-root>/run_manifest.json`` for a response directory."""
    response_dir = Path(response_dir).resolve()
    # <run-root>/<variant>/<group>/roi_responses
    if response_dir.name != "roi_responses":
        raise ValueError(f"expected a roi_responses directory, got {response_dir}")
    return response_dir.parents[2] / "run_manifest.json"


def validate_stimuli_assets(
    stimuli_path: str | Path,
    metadata_path: str | Path,
    order_path: str | Path,
    manifest: dict,
    *,
    size: int = 227,
) -> dict:
    """Prove that the current image cache and metadata match the run manifest."""
    stimuli_path = Path(stimuli_path)
    metadata_path = Path(metadata_path)
    order_path = Path(order_path)
    assets = manifest.get("assets", {})
    expected = {
        "stimuli_227": assets.get("stimuli_227"),
        "stimuli_order": assets.get("stimuli_order"),
        "metadata": assets.get("metadata"),
    }
    actual_paths = {
        "stimuli_227": stimuli_path,
        "stimuli_order": order_path,
        "metadata": metadata_path,
    }
    for name, expected_sha in expected.items():
        if not expected_sha:
            raise ValueError(f"run manifest has no {name} asset hash")
        path = actual_paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata_sha = sha256_file(metadata_path)
    order_sha = sha256_file(order_path)
    if metadata_sha != str(expected["metadata"]):
        raise ValueError(
            f"metadata hash mismatch: {metadata_sha} != {expected['metadata']}"
        )
    if order_sha != str(expected["stimuli_order"]):
        raise ValueError(
            f"stimuli_order hash mismatch: {order_sha} != "
            f"{expected['stimuli_order']}"
        )

    cache_key = sha256_names(
        [str(stimuli_path.resolve()), str(manifest.get("manifest_sha256", ""))]
    )
    cache_path = (
        Path(tempfile.gettempdir())
        / "laion_voxelz_v1_stimuli_verification"
        / f"{cache_key}.json"
    )
    stat = stimuli_path.stat()
    signature = {
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sample_sha256": sha256_file_sample(stimuli_path),
    }
    cache = load_json(cache_path) if cache_path.is_file() else {}
    if (
        cache.get("manifest_sha256") == manifest.get("manifest_sha256")
        and cache.get("stimuli_signature") == signature
        and cache.get("stimuli_sha256") == str(expected["stimuli_227"])
    ):
        stimuli_sha = str(expected["stimuli_227"])
    else:
        stimuli_sha = sha256_file(stimuli_path)
        if stimuli_sha != str(expected["stimuli_227"]):
            raise ValueError(
                f"stimuli_227 hash mismatch: {stimuli_sha} != "
                f"{expected['stimuli_227']}"
            )
        atomic_write_json(
            cache_path,
            {
                "manifest_sha256": manifest.get("manifest_sha256"),
                "stimuli_signature": signature,
                "stimuli_sha256": stimuli_sha,
            },
        )

    with metadata_path.open(newline="", encoding="utf-8") as handle:
        names = [str(row["image_name"]) for row in csv.DictReader(handle)]
    order = json.loads(order_path.read_text(encoding="utf-8"))
    if int(order.get("n", -1)) != len(names):
        raise ValueError("stimuli order manifest row count differs from metadata")
    if order.get("sha256") != sha256_names(names):
        raise ValueError("stimuli order manifest differs from metadata order")

    stimuli = np.load(stimuli_path, mmap_mode="r")
    expected_shape = (len(names), 3, size, size)
    if tuple(stimuli.shape) != expected_shape or stimuli.dtype != np.uint8:
        raise ValueError(
            f"stimuli cache must be uint8 {expected_shape}, got "
            f"{stimuli.dtype} {tuple(stimuli.shape)}"
        )
    return {
        "n_images": len(names),
        "stimuli_sha256": stimuli_sha,
        "metadata_sha256": metadata_sha,
        "stimuli_order_sha256": order_sha,
    }
