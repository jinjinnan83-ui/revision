"""analysis_units.csv: the single source of truth for cell eligibility.

Only prepare writes the file (scan creates rows, freeze fills support fields,
responses fills response hashes).  Training, ensemble, ISC, statistics and
figures are read-only consumers.

Frozen schema (contract v2, P8):

    subject, group, roi, target_key, analysis_status, reason, n_support,
    n_mask, n_trials, n_sessions, response_path, response_sha256,
    split_sha256, support_path, support_file_sha256, support_index_sha256,
    manifest_sha256
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from common import provenance_v2, selector

FIELDS = (
    "subject",
    "group",
    "roi",
    "target_key",
    "analysis_status",
    "reason",
    "n_support",
    "n_mask",
    "n_trials",
    "n_sessions",
    "response_path",
    "response_sha256",
    "split_sha256",
    "support_path",
    "support_file_sha256",
    "support_index_sha256",
    "manifest_sha256",
)

STATUS = ("eligible", "insufficient", "unestimable")
INTERMEDIATE_STATUS = ("pending",) + STATUS
FINAL = STATUS


class AnalysisUnitsError(RuntimeError):
    pass


def path_for(root: Path, subject: str) -> Path:
    return Path(root) / "analysis_units" / f"{subject}.csv"


def initial_rows(subject: str, selection: selector.Selection) -> list[dict]:
    rows = []
    for target in selection.targets:
        group, roi = selector.split_target(target)
        rows.append(
            {
                "subject": subject,
                "group": group,
                "roi": roi,
                "target_key": target,
                "analysis_status": "pending",
                "reason": "",
                "n_support": "",
                "n_mask": "",
                "n_trials": "",
                "n_sessions": "",
                "response_path": "",
                "response_sha256": "",
                "split_sha256": "",
                "support_path": "",
                "support_file_sha256": "",
                "support_index_sha256": "",
                "manifest_sha256": "",
            }
        )
    return rows


def _stringify(row: dict) -> dict:
    return {field: ("" if row.get(field) is None else str(row.get(field, ""))) for field in FIELDS}


def write(path: Path, rows: list[dict]) -> None:
    ordered = _sort_rows(rows)
    validate(ordered, final_only=False)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in ordered:
        writer.writerow(_stringify(row))
    provenance_v2.atomic_write_bytes(Path(path), buffer.getvalue().encode("utf-8"))


def read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise AnalysisUnitsError(f"{path}: missing columns {missing}")
        return [{field: (row.get(field) or "") for field in FIELDS} for row in reader]


def read_path(path: Path) -> list[dict]:
    """Read one participant file or a directory of per-participant files.

    Validation is performed per participant because target_key is unique
    within a participant, not across the cohort.
    """
    path = Path(path)
    paths = (
        sorted(path.glob("sub-*.csv"))
        if path.is_dir()
        else [path]
    )
    if not paths:
        raise AnalysisUnitsError(f"{path}: no analysis_units files")
    rows = []
    for csv_path in paths:
        participant_rows = read(csv_path)
        if not participant_rows:
            raise AnalysisUnitsError(f"{csv_path}: no analysis_units rows")
        validate(participant_rows, final_only=True)
        rows.extend(participant_rows)
    return rows


def upsert(path: Path, updates: list[dict]) -> list[dict]:
    path = Path(path)
    current = {}
    if path.is_file():
        for row in read(path):
            current[row["target_key"]] = row
    for update in updates:
        key = update.get("target_key")
        if not key:
            raise AnalysisUnitsError("update row missing target_key")
        row = dict(current.get(key) or {field: "" for field in FIELDS})
        row.update(update)
        current[key] = row
    rows = _sort_rows(list(current.values()))
    write(path, rows)
    return rows


def update_checked(path: Path, updates: list[dict], *, manifest_sha256: str) -> list[dict]:
    """Upsert rows, refusing to touch a file written under another manifest."""
    path = Path(path)
    if path.is_file():
        for row in read(path):
            stored = row.get("manifest_sha256")
            if stored and stored != manifest_sha256:
                raise AnalysisUnitsError(
                    f"{path}: row {row['target_key']} belongs to manifest "
                    f"{stored}, expected {manifest_sha256}"
                )
    updates = [dict(update, manifest_sha256=manifest_sha256) for update in updates]
    return upsert(path, updates)


def _sort_rows(rows: list[dict]) -> list[dict]:
    def order(row):
        group, roi = selector.split_target(row["target_key"])
        return selector.GROUP_ORDER[group], selector.ROI_ORDER[group][roi]

    return sorted(rows, key=order)


def validate(rows: list[dict], *, final_only: bool = True) -> None:
    seen = set()
    allowed = FINAL if final_only else INTERMEDIATE_STATUS
    for row in rows:
        key = row.get("target_key", "")
        if not key:
            raise AnalysisUnitsError("row missing target_key")
        if key in seen:
            raise AnalysisUnitsError(f"duplicate target_key {key!r}")
        seen.add(key)
        group, roi = selector.split_target(key)
        if row.get("group") != group or row.get("roi") != roi:
            raise AnalysisUnitsError(
                f"{key}: group/roi columns disagree with target_key"
            )
        status = row.get("analysis_status")
        if status not in allowed:
            raise AnalysisUnitsError(f"{key}: invalid status {status!r}")
        if not final_only:
            continue
        if status == "eligible":
            required = ("n_support", "response_sha256", "support_file_sha256")
            missing = [field for field in required if not row.get(field)]
            if missing:
                raise AnalysisUnitsError(f"{key}: eligible row missing {missing}")
        elif status == "insufficient":
            if not row.get("n_support"):
                raise AnalysisUnitsError(f"{key}: insufficient row missing n_support")
        elif status == "unestimable":
            if row.get("n_support") not in ("0", 0):
                raise AnalysisUnitsError(
                    f"{key}: unestimable row must have n_support=0"
                )


def status_of(rows: list[dict], target_key: str) -> str:
    for row in rows:
        if row["target_key"] == target_key:
            return row["analysis_status"]
    raise KeyError(target_key)


def get(rows: list[dict], target_key: str) -> dict:
    for row in rows:
        if row["target_key"] == target_key:
            return row
    raise KeyError(target_key)
