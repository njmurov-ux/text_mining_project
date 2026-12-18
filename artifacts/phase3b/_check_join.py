import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(".").resolve()))
from scripts.analyze_phase3b import hop1_records

records = [row for row in hop1_records() if row["dataset"] == "calibration" and row["original_evidence"] in {"sufficient", "insufficient"}]
y = np.array([1 if row["original_evidence"] == "sufficient" else 0 for row in records])
score = np.array([row["raw_sufficiency_score"] for row in records])
print("records", len(records), roc_auc_score(y, score))

features = {
    row["question_id"]: row
    for row in csv.DictReader(open("artifacts/phase3/phase3_features.csv", encoding="utf-8"))
    if row["dataset"] == "calibration"
}
mismatch = 0
for row in records:
    other = features[row["question_id"]]
    if other["evidence_sufficiency"] != row["original_evidence"]:
        mismatch += 1
        if mismatch < 5:
            print("label", row["question_id"], row["original_evidence"], other["evidence_sufficiency"])
    if abs(float(other["evidence_sufficiency_score"]) - row["raw_sufficiency_score"]) > 1e-9:
        print("score", row["question_id"], row["raw_sufficiency_score"], other["evidence_sufficiency_score"])
print("label mismatches", mismatch)
