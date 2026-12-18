"""Write the local Phase 3b classifier artifacts from the audited labels.

Revised labels come from the blinded re-audit when those files exist. A label
changes only when the re-audit disagrees with Phase 3. Both labels are kept.
Ambiguous cases stay out of the binary fit. This script does not call a model.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_phase3b import fit_models, hop1_records, summarize
from src.common import dump_json
from src.phase3b import MODEL_FEATURES, SUFFICIENCY_FEATURES

OUT = REPO_ROOT / "artifacts" / "phase3b"


def audited_labels() -> dict[str, dict]:
    found = {}
    directory = OUT / "_audit_packets"
    for path in sorted(directory.glob("labels_*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            label = row["label"]
            if label not in {"sufficient", "insufficient", "ambiguous"}:
                raise SystemExit(f"Bad label {label} for {row.get('question_id')}")
            found[row["question_id"]] = row
    return found


# Accepted only where the blinded re-audit matches the written definition better
# than the Phase 3 label. Multi-answer contexts stay ambiguous: stating several
# teams or employers does not make one of them the unambiguous answer.
ACCEPTED_REVISIONS = {
    "2hop__136505_4632": (
        "ambiguous",
        "The same passage uses G.O.R.A. both as a film and as a planet, so the requested place is not unambiguous.",
    ),
    "2hop__304567_556534": (
        "ambiguous",
        "A birthplace is stated for Ahmed III, and the passages do not unambiguously identify that person as Sultan Ahmed.",
    ),
    "2hop__446714_84477": (
        "ambiguous",
        "The passage names the Merchant Navy, the Royal Naval Reserve, and the White Star Line, so one employer is not unambiguous.",
    ),
}


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    records = hop1_records()
    audit = audited_labels()
    changes = []
    for row in records:
        reviewed = audit.get(row["question_id"])
        if reviewed is None:
            row["revised_evidence"] = row["original_evidence"]
            row["revision_explanation"] = ""
            row["provenance"] = "phase3_provisional_not_reaudited"
            continue
        accepted = ACCEPTED_REVISIONS.get(row["question_id"])
        if accepted is not None:
            row["revised_evidence"], row["revision_explanation"] = accepted
            row["provenance"] = "phase3b_reaudit_revised"
            changes.append(row["question_id"])
        elif reviewed["label"] == row["original_evidence"]:
            row["revised_evidence"] = row["original_evidence"]
            row["revision_explanation"] = reviewed.get("justification") or ""
            row["provenance"] = "phase3b_reaudit_confirmed"
        else:
            row["revised_evidence"] = row["original_evidence"]
            row["revision_explanation"] = (
                f"Re-audit suggested {reviewed['label']}: {reviewed.get('justification') or ''} "
                "Original label retained because several stated answers do not establish one answer, "
                "or the required relation is still absent."
            )
            row["provenance"] = "phase3b_reaudit_disagreement_original_kept"
        row["label"] = row["revised_evidence"]
    for row in records:
        if "label" not in row:
            row["label"] = row["revised_evidence"]
    fitted = fit_models(records, "label")
    original = fit_models([{**row, "label": row["original_evidence"]} for row in records], "label")
    _write_annotations(records)
    _write_features(records)
    _write_predictions(records, fitted)
    _write_spec(records, fitted)
    dump_json(
        OUT / "_local_summary.json",
        {
            "n_reaudited": len(audit),
            "n_revised": len(changes),
            "revised_ids": changes,
            "revised_metrics": summarize(fitted),
            "original_metrics": summarize(original),
            "label_status": "provisional_coding_agent",
            "researcher_review_pending": True,
        },
    )
    print("reaudited", len(audit), "revised", len(changes))


def _write_annotations(records: list[dict]) -> None:
    fields = [
        "dataset",
        "question_id",
        "hop",
        "original_evidence",
        "revised_evidence",
        "revision_explanation",
        "provenance",
        "original_justification",
        "semantic_correctness",
        "semantic_error_flag",
        "question_quality",
        "reference_answer_quality",
        "support_recall_at_3",
        "annotation_status",
    ]
    with (OUT / "phase3b_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "dataset": row["dataset"],
                    "question_id": row["question_id"],
                    "hop": 1,
                    "original_evidence": row["original_evidence"],
                    "revised_evidence": row["revised_evidence"],
                    "revision_explanation": row["revision_explanation"],
                    "provenance": row["provenance"],
                    "original_justification": row["evidence_justification"],
                    "semantic_correctness": row["semantic_correctness"],
                    "semantic_error_flag": int(row["semantic_correctness"] == "incorrect"),
                    "question_quality": row["question_quality"],
                    "reference_answer_quality": row["reference_answer_quality"],
                    "support_recall_at_3": row["support_recall_at_3"],
                    "annotation_status": "provisional",
                }
            )


def _write_features(records: list[dict]) -> None:
    fields = ["dataset", "question_id", "hop", "group_later", *SUFFICIENCY_FEATURES, "raw_sufficiency_score", "revised_evidence"]
    with (OUT / "phase3b_features.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in fields})


def _write_predictions(records: list[dict], fitted: dict) -> None:
    fields = [
        "dataset",
        "question_id",
        "split_role",
        "fold_id",
        "group_id",
        "label",
        "raw_score",
        "S0",
        "S1",
        "S2",
        "S3",
    ]
    by_id = {row["question_id"]: row for row in records}
    rows = []
    for index, row in enumerate(fitted["eligible"]):
        item = by_id[row["question_id"]]
        rows.append(
            {
                "dataset": item["dataset"],
                "question_id": item["question_id"],
                "split_role": "calibration_out_of_fold",
                "fold_id": int(fitted["models"]["S1"]["fold_ids"][index]),
                "group_id": fitted["groups"][item["question_id"]],
                "label": item["revised_evidence"],
                "raw_score": item["raw_sufficiency_score"],
                "S0": fitted["models"]["S1"]["s0"][index],
                "S1": fitted["models"]["S1"]["oof"][index],
                "S2": fitted["models"]["S2"]["oof"][index],
                "S3": fitted["models"]["S3"]["oof"][index],
            }
        )
    dev_index = {row["question_id"]: index for index, row in enumerate(fitted["development"])}
    for row in records:
        if row["dataset"] != "development" or row["question_id"] not in dev_index:
            continue
        index = dev_index[row["question_id"]]
        rows.append(
            {
                "dataset": "development",
                "question_id": row["question_id"],
                "split_role": "fit_on_calibration",
                "fold_id": "",
                "group_id": fitted["groups"].get(row["question_id"], ""),
                "label": row["revised_evidence"],
                "raw_score": row["raw_sufficiency_score"],
                "S0": fitted["s0_development"],
                "S1": fitted["dev_predictions"]["S1"][index],
                "S2": fitted["dev_predictions"]["S2"][index],
                "S3": fitted["dev_predictions"]["S3"][index],
            }
        )
    with (OUT / "phase3b_classifier_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_spec(records: list[dict], fitted: dict) -> None:
    calibration_ids = [row["question_id"] for row in records if row["dataset"] == "calibration"]
    spec = {
        "target": "P(evidence sufficient | pre-answer features)",
        "excluded_label": "ambiguous",
        "logistic": {"penalty": "l2", "C": 0.1, "class_weight": None, "standardize": "training_fold_only"},
        "features": MODEL_FEATURES,
        "folds": {name: fitted["models"][name]["folds"] for name in MODEL_FEATURES},
        "development_fit": fitted["specs"],
        "groups_built_before_ambiguous_filter": True,
        "n_calibration_groups": len(set(fitted["groups"][item] for item in calibration_ids)),
        "metrics": summarize(fitted),
    }
    dump_json(OUT / "phase3b_model_spec.json", spec)


if __name__ == "__main__":
    main()
