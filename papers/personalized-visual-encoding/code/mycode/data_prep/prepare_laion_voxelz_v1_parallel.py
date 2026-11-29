#!/usr/bin/env python3
"""Session-parallel response pass with the production output contract.

This is a runtime optimizer around the unchanged, gated preprocessing module.
Each session performs the same support verification, normalization and audit
record construction as ``prepare_laion_voxelz_v1.responses_subject``. Only the
independent session reads are scheduled in a thread pool.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import prepare_laion_voxelz_v1 as p


def load_context(
    subject: str,
    out_root: Path,
    selection,
    variant: str,
    metadata: Path,
    holdout_manifest: Path,
    asset_subjects: list[str],
    gate_result: Path | None,
) -> dict:
    p.ensure_scope(out_root, selection, "freeze", write=False)
    manifest = p.build_manifest(out_root, selection, asset_subjects)
    if gate_result is not None:
        gate = p.provenance_v2.validate_gate_result(
            json.loads(gate_result.read_text(encoding="utf-8"))
        )
        p.provenance_v2.assert_same_roles(manifest, gate["manifest"])
    scan = p.load_scan(out_root, subject)
    p.verify_scan(scan, manifest, selection)
    if (out_root / "run_manifest.json").is_file():
        p.require_same_manifest(
            manifest,
            p.provenance_v2.validate_manifest(p.load_run_manifest(out_root)),
            "run_manifest",
        )

    source = p.load_source(subject)
    shared, metadata_names = p.read_shared_names(metadata)
    holdout = p.read_holdout(subject, holdout_manifest)
    built = p.build_pools(source, shared, holdout, metadata_names)
    finite_mode, threshold, comparator = p.core.parse_variant(variant)
    units_rows = p.analysis_units.read(
        p.analysis_units.path_for(out_root, subject)
    )
    states = {}
    for target in selection.targets:
        group, roi = p.selector.split_target(target)
        support_path = (
            out_root / "support" / subject / group / roi / f"{variant}.npz"
        )
        if not support_path.is_file():
            raise FileNotFoundError(f"{support_path} missing; run --stage freeze")
        inputs = np.load(
            p.resolve(scan["inputs"][target]["path"]),
            allow_pickle=True,
        )
        index, index_sha = p.verify_support(
            subject,
            target,
            group,
            roi,
            variant,
            support_path,
            inputs,
            p.analysis_units.get(units_rows, target),
            manifest,
            scan["inputs"][target]["sha256"],
            require_units_hash=True,
        )
        states[target] = {
            "group": group,
            "roi": roi,
            "row": p.analysis_units.get(units_rows, target),
            "index_sha": index_sha,
            "support_flat": inputs["mask_flat_index"][index],
            "records": [],
            "status": p.analysis_units.get(units_rows, target)["analysis_status"],
        }
    return {
        "manifest": manifest,
        "scan": scan,
        "source": source,
        "pools": built["pools"],
        "fingerprint": p.core.split_fingerprints(
            source["labels"], shared, n_val=p.EXPECTED_N_VAL
        ),
        "finite_mode": finite_mode,
        "states": states,
    }


def process_session(task: dict, source: dict, pools: dict, states: dict, finite_mode: str):
    session = task["session"]
    func_dir = task["func_dir"]
    rows = task["rows"]
    image = p.nib.load(str(p.beta_path(func_dir)))
    n_volumes = int(image.shape[3])
    if len(rows) != n_volumes:
        raise RuntimeError(f"{session}: source rows != beta volumes")
    data = np.asanyarray(image.dataobj, dtype=np.float32)
    flat = data.reshape(-1, n_volumes)
    values = {}
    records = {}
    for target, state in states.items():
        session_pool = p.core.session_pool_rows(
            source["sessions"], pools[state["group"]], session
        )
        pool = np.zeros(len(rows), dtype=bool)
        pool[p.core.local_positions(rows, session_pool)] = True
        if state["status"] == "unestimable":
            records[target] = {"session": session, "unestimable": True}
            continue
        vox = flat[state["support_flat"], :]
        roi_z, stats = p.core.two_stage_normalize(
            vox,
            pool,
            finite_mode=finite_mode,
            coverage_min=p.core.DEFAULT_COVERAGE_MIN,
        )
        values[target] = roi_z
        records[target] = {"session": session, **stats}
    del data, flat
    return session, values, records


def validate_existing(
    out_root: Path,
    subject: str,
    variant: str,
    session: str,
    rows: np.ndarray,
    groups: dict[str, list[str]],
    values_by_target: dict[str, np.ndarray],
) -> None:
    existing_path = (
        out_root / variant / "face" / "roi_responses" / f"{subject}.npz"
    )
    existing = np.load(existing_path, allow_pickle=True)
    existing_targets = existing["target_keys"].astype(str).tolist()
    for group, targets in groups.items():
        for target in targets:
            column = existing_targets.index(target)
            expected = existing["responses"][rows, column]
            actual = values_by_target[target][rows]
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=0,
                atol=0,
                equal_nan=True,
                err_msg=f"{subject}/{session}/{target}",
            )
    print(f"validated {subject}/{session} against {existing_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True, choices=list(p.core.SUBJECTS))
    parser.add_argument("--select", required=True)
    parser.add_argument("--variant", default=p.PRIMARY_VARIANT)
    parser.add_argument("--out-root", type=Path, default=p.DEFAULT_OUT)
    parser.add_argument("--metadata", type=Path, default=p.METADATA)
    parser.add_argument("--holdout", type=Path, default=p.HOLDOUT_MANIFEST)
    parser.add_argument("--asset-subjects", default=",".join(p.core.SUBJECTS))
    parser.add_argument("--gate-result", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sessions", default=None)
    parser.add_argument("--validate-existing", action="store_true")
    args = parser.parse_args()

    selection = p.selector.parse_selector(args.select)
    asset_subjects = [
        item.strip() for item in args.asset_subjects.split(",") if item.strip()
    ]
    context = load_context(
        args.subject,
        args.out_root,
        selection,
        args.variant,
        args.metadata,
        args.holdout,
        asset_subjects,
        args.gate_result,
    )
    source = context["source"]
    states = context["states"]
    groups: dict[str, list[str]] = {}
    for target, state in states.items():
        groups.setdefault(state["group"], []).append(target)

    sessions = p.session_dirs(args.subject)
    rows_of = {
        session: np.flatnonzero(source["sessions"] == session)
        for session in np.unique(source["sessions"])
    }
    if set(rows_of) != {name for name, _ in sessions}:
        raise RuntimeError(f"{args.subject}: session mismatch")
    if args.sessions:
        keep = {item.strip() for item in args.sessions.split(",") if item.strip()}
        sessions = [item for item in sessions if item[0] in keep]
        if len(sessions) != len(keep):
            raise RuntimeError("unknown sessions requested")

    tasks = [
        {"session": session, "func_dir": func_dir, "rows": rows_of[session]}
        for session, func_dir in sessions
    ]
    started = time.time()
    outputs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                process_session,
                task,
                source,
                context["pools"],
                states,
                context["finite_mode"],
            )
            for task in tasks
        ]
        for future in as_completed(futures):
            session, values, records = future.result()
            outputs.append((session, values, records))
            print(f"[{time.strftime('%F %T')}] completed {args.subject}/{session}", flush=True)

    values_by_target = {
        target: np.full(len(source["labels"]), np.nan, dtype=np.float32)
        for target in states
    }
    record_by_target = {target: [] for target in states}
    for session, values, records in sorted(outputs):
        rows = rows_of[session]
        for target, value in values.items():
            values_by_target[target][rows] = value
        for target, record in records.items():
            record_by_target[target].append(record)

    if args.validate_existing:
        if len(sessions) != 1:
            raise RuntimeError("--validate-existing requires exactly one session")
        validate_existing(
            args.out_root,
            args.subject,
            args.variant,
            sessions[0][0],
            rows_of[sessions[0][0]],
            groups,
            values_by_target,
        )
        return 0
    if len(sessions) != p.EXPECTED_SESSIONS:
        raise RuntimeError(
            f"production response pass requires all {p.EXPECTED_SESSIONS} sessions"
        )

    for target, state in states.items():
        state["records"] = sorted(
            record_by_target[target], key=lambda row: row["session"]
        )
    environment = p.provenance_v2.environment_snapshot()
    for group, targets in groups.items():
        output_dir = args.out_root / args.variant / group / "roi_responses"
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"{args.subject}.npz"
        values = np.column_stack([values_by_target[target] for target in targets])
        statuses = [states[target]["status"] for target in targets]
        roi_names = [states[target]["roi"] for target in targets]
        if context["finite_mode"] == "all":
            for column, target in enumerate(targets):
                if states[target]["status"] == "unestimable":
                    continue
                if not np.isfinite(values[:, column]).all():
                    raise RuntimeError(
                        f"{args.subject}/{target}: non-finite response under finite_mode=all"
                    )
        support_bundle = p.provenance_v2.canonical_container(
            {
                f"{args.subject}/{group}:{states[target]['roi']}": states[target]["row"]["support_file_sha256"]
                for target in targets
            }
        )
        temporary = output.with_name(
            f"{output.stem}.tmp-{os.getpid()}{output.suffix}"
        )
        np.savez_compressed(
            temporary,
            responses=values,
            roi_names=np.asarray(roi_names),
            target_keys=np.asarray(targets),
            analysis_status=np.asarray(statuses),
            session=source["sessions"],
            run=source["run"],
            beta_index=source["beta_index"],
            image_label=source["labels"],
            subject=np.asarray(args.subject),
            group=np.asarray(group),
            variant=np.asarray(args.variant),
            finite_mode=np.asarray(context["finite_mode"]),
            nc_threshold=np.asarray(float(p.core.parse_variant(args.variant)[1])),
            nc_comparator=np.asarray(p.core.parse_variant(args.variant)[2]),
            support_sha256=np.asarray(
                [states[target]["row"]["support_file_sha256"] for target in targets]
            ),
            support_bundle_sha256=np.asarray(support_bundle),
            n_support=np.asarray(
                [states[target]["row"]["n_support"] for target in targets],
                dtype=np.int64,
            ),
            manifest_sha256=np.asarray(context["manifest"]["manifest_sha256"]),
            normalization=np.asarray(
                "step1 per-voxel session z (pool) -> step2 ROI mean over fixed "
                "support -> step3 session z of ROI scalar (same pool)"
            ),
            normalization_pool=np.asarray(
                "training trials" if group == "main" else "non-holdout trials"
            ),
        )
        temporary.replace(output)
        response_sha = p.provenance_v2.sha256_file(output)
        payload = p.provenance_v2.provenance_payload(
            context["manifest"],
            response_sha256=response_sha,
            split_sha256=context["fingerprint"]["split_sha256"],
            test_sampling_sha256=context["fingerprint"]["test_sampling_sha256"],
            support_sha256=support_bundle,
            support_bundle_sha256=support_bundle,
            stimuli_sha256=context["manifest"]["assets"].get("stimuli_227"),
            environment=environment,
        )
        p.provenance_v2.validate_provenance_v2(payload)
        manifest_dir = args.out_root / args.variant / group / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "provenance": payload,
            "subject": args.subject,
            "group": group,
            "variant": args.variant,
            "scope": selection.scope,
            "requested_targets": list(targets),
            "completed_targets": list(targets),
            "scope_partial": bool(selection.partial),
            "response_path": p.rel(output),
            "response_sha256": response_sha,
            "split_fingerprints": context["fingerprint"],
            "test_sampling_sha256": context["fingerprint"]["test_sampling_sha256"],
            "support_bundle_sha256": support_bundle,
            "n_trials": int(len(source["labels"])),
            "roi_names": roi_names,
            "analysis_status": statuses,
            "n_support": {
                target: states[target]["row"]["n_support"] for target in targets
            },
            "support_sha256": {
                target: states[target]["row"]["support_file_sha256"]
                for target in targets
            },
            "session_records": {
                target: states[target]["records"] for target in targets
            },
            "sessions_expected": p.EXPECTED_SESSIONS,
            "sessions_recorded": len(sessions),
            "environment": environment,
            "generated_at": time.strftime("%F %T"),
            "seconds": round(time.time() - started, 1),
        }
        p.provenance_v2.atomic_write_json(
            manifest_dir / f"{args.subject}.json",
            record,
        )
        print(f"wrote {output}")

    updates = []
    response_sha_by_group = {}
    for target in selection.targets:
        state = states[target]
        group = state["group"]
        output = args.out_root / args.variant / group / "roi_responses" / f"{args.subject}.npz"
        response_sha_by_group.setdefault(
            group, p.provenance_v2.sha256_file(output)
        )
        updates.append(
            {
                "subject": args.subject,
                "group": group,
                "roi": state["roi"],
                "target_key": target,
                "analysis_status": state["status"],
                "reason": state["row"].get("reason", ""),
                "n_support": state["row"]["n_support"],
                "n_mask": state["row"].get("n_mask", ""),
                "n_trials": p.EXPECTED_TRIALS,
                "n_sessions": p.EXPECTED_SESSIONS,
                "response_path": p.rel(output),
                "response_sha256": response_sha_by_group[group],
                "split_sha256": context["fingerprint"]["split_sha256"],
                "support_path": state["row"].get("support_path", ""),
                "support_file_sha256": state["row"].get("support_file_sha256", ""),
                "support_index_sha256": state["row"]["support_index_sha256"],
            }
        )
    rows = p.analysis_units.update_checked(
        p.analysis_units.path_for(args.out_root, args.subject),
        updates,
        manifest_sha256=context["manifest"]["manifest_sha256"],
    )
    p.analysis_units.validate(rows, final_only=True)
    print(f"{args.subject}: complete in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
