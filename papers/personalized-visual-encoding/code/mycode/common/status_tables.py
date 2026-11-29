"""Small, schema-stable CSV writers for status sidecars."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from common import provenance_v2


def write_csv(
    path: str | Path,
    rows: list[dict],
    fields: tuple[str, ...],
) -> None:
    """Write a header even when ``rows`` is empty."""
    unexpected = {
        key for row in rows for key in row if key not in fields
    }
    if unexpected:
        raise ValueError(f"{path}: unexpected status columns {sorted(unexpected)}")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    provenance_v2.atomic_write_bytes(Path(path), buffer.getvalue().encode("utf-8"))


def read_csv(
    path: str | Path,
    fields: tuple[str, ...],
    *,
    tolerate_empty_file: bool = True,
    missing_ok: bool = False,
) -> list[dict]:
    """Read a status table, rejecting schema drift while accepting old empty files."""
    path = Path(path)
    if not path.is_file():
        if missing_ok:
            return []
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        if tolerate_empty_file:
            return []
        raise ValueError(f"{path}: empty status table")
    reader = csv.DictReader(io.StringIO(text))
    missing = [field for field in fields if field not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{path}: missing status columns {missing}")
    return [{field: (row.get(field) or "") for field in fields} for row in reader]
