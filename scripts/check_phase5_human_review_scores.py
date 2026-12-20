"""Confirm key-file probabilities match the frozen Phase 4 calibration map."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase4 import calibrated_probability

OUT = REPO_ROOT / "artifacts" / "phase5"
SPEC = json.loads((REPO_ROOT / "artifacts" / "phase4" / "phase4_model_spec.json").read_text(encoding="utf-8"))


def main() -> None:
    trajectories = {}
    for line in (OUT / "phase5_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["trajectory"] == "R00":
                trajectories[record["question_id"]] = record
    justifications = {}
    with (OUT / "phase5_evidence_annotations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            justifications[row["context_key"]] = row.get("justification") or ""
    with (OUT / "phase5_human_evidence_review.csv").open(encoding="utf-8-sig", newline="") as handle:
        review = {row["review_id"]: row for row in csv.DictReader(handle)}
    problems = []
    with (OUT / "phase5_human_evidence_review_key.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            hop = next(item for item in trajectories[row["question_id"]]["hops"] if int(item["hop"]) == int(row["hop"]))
            logit = float(hop["features_preview"]["sufficiency_logit"])
            s1 = calibrated_probability(SPEC, logit, int(row["hop"]), 0.0)
            if abs(float(row["s1_probability"]) - s1) > 1e-12:
                problems.append(f"{row['review_id']} S1 {row['s1_probability']} != {s1}")
            if int(row["hop"]) == 2:
                adjusted = calibrated_probability(SPEC, logit, 2, float(SPEC["hop2_delta"]))
                if abs(float(row["s1_adjusted_probability"]) - adjusted) > 1e-12:
                    problems.append(f"{row['review_id']} adjusted {row['s1_adjusted_probability']} != {adjusted}")
            justification = justifications[row["context_key"]].strip()
            blob = "\n".join(review[row["review_id"]].values())
            if justification and justification in blob:
                problems.append(f"{row['review_id']} contains the provisional justification")
    if problems:
        print("SCORE_CHECK_FAILED")
        for item in problems:
            print(item)
        raise SystemExit(1)
    print("SCORE_CHECK_OK")


if __name__ == "__main__":
    main()
