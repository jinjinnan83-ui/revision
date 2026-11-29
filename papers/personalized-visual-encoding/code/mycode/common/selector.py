"""Target selector for laion-voxelz-v1.

Only group-qualified targets are legal in v1:

    main:V1v  main:FFA1  main:EBA  main:PPA
    face:OFA  face:FFA1  face:FFA2

Bare ROI names (notably "FFA1") are rejected because the ROI exists in both
groups with different normalization pools.  "main", "face" and "all" are the
only complete scopes.
"""

from __future__ import annotations

from dataclasses import dataclass

GROUPS = ("main", "face")
TARGETS = {
    "main": ("V1v", "FFA1", "EBA", "PPA"),
    "face": ("OFA", "FFA1", "FFA2"),
}
GROUP_ORDER = {group: index for index, group in enumerate(GROUPS)}
ROI_ORDER = {
    group: {roi: index for index, roi in enumerate(rois)}
    for group, rois in TARGETS.items()
}


class SelectorError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    scope: str
    targets: tuple[str, ...]

    @property
    def partial(self) -> bool:
        return self.scope == "custom"

    def by_group(self) -> dict[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = {group: [] for group in GROUPS}
        for target in self.targets:
            group, roi = split_target(target)
            grouped[group].append(roi)
        return {group: tuple(rois) for group, rois in grouped.items() if rois}


def _canonical_order(key: str) -> tuple[int, int]:
    group, roi = split_target(key)
    return GROUP_ORDER[group], ROI_ORDER[group][roi]


def split_target(key: str) -> tuple[str, str]:
    if ":" not in str(key):
        raise SelectorError(
            f"target {key!r} must be group-qualified, e.g. 'main:FFA1' or "
            "'face:FFA1' (bare ROI names are ambiguous)"
        )
    group, roi = str(key).split(":", 1)
    group, roi = group.strip(), roi.strip()
    if group not in TARGETS:
        raise SelectorError(f"unknown group {group!r}; expected one of {GROUPS}")
    if roi not in TARGETS[group]:
        raise SelectorError(
            f"ROI {roi!r} is not defined for group {group!r}; "
            f"expected one of {TARGETS[group]}"
        )
    return group, roi


def target_key(group: str, roi: str) -> str:
    return f"{group}:{roi}"


def parse_selector(expression: str) -> Selection:
    expression = str(expression).strip()
    if not expression:
        raise SelectorError("empty selector")
    if expression in ("main", "face", "all"):
        groups = GROUPS if expression == "all" else (expression,)
        targets = tuple(
            target_key(group, roi)
            for group in groups
            for roi in TARGETS[group]
        )
        return Selection(scope=expression, targets=targets)

    parts = [part.strip() for part in expression.split(",") if part.strip()]
    if not parts:
        raise SelectorError("empty selector")
    if any(":" not in part for part in parts):
        raise SelectorError(
            "custom selectors must use group-qualified targets "
            "(e.g. 'main:V1v,main:EBA')"
        )
    targets = []
    for part in parts:
        split_target(part)
        if part in targets:
            raise SelectorError(f"duplicate target {part!r}")
        targets.append(part)
    ordered = tuple(sorted(targets, key=_canonical_order))
    return Selection(scope="custom", targets=ordered)


def expand(selection: Selection, group: str) -> tuple[str, ...]:
    return tuple(
        roi for roi in selection.by_group().get(group, ())
    )


def iter_cells(subjects, selection: Selection):
    for subject in subjects:
        for target in selection.targets:
            yield subject, target


def selection_manifest(selection: Selection) -> dict:
    return {
        "scope": selection.scope,
        "requested_targets": list(selection.targets),
        "scope_partial": bool(selection.partial),
    }
