import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

rows = list(csv.DictReader(open("artifacts/phase3/phase3_features.csv", encoding="utf-8")))
cal = [row for row in rows if row["dataset"] == "calibration" and row["evidence_sufficiency"] in {"sufficient", "insufficient"}]
y = np.array([1 if row["evidence_sufficiency"] == "sufficient" else 0 for row in cal])
score = np.array([float(row["evidence_sufficiency_score"]) for row in cal])
print("features", len(cal), roc_auc_score(y, score), roc_auc_score(1 - y, 1 - score))

preds = {}
for line in open("artifacts/phase3/phase3_predictions.jsonl", encoding="utf-8"):
    item = json.loads(line)
    if item.get("stage") == "calibration" and item.get("prompt_version") == "reader_v2_best_effort":
        preds[item["question_id"]] = item["hops"][0]["evidence_sufficiency"]["score"]
joined = np.array([preds[row["question_id"]] for row in cal])
print("joined", roc_auc_score(y, joined), np.max(np.abs(joined - score)))
print("unique scores", len(set(np.round(score, 6))), "min", score.min(), "max", score.max())
print("near 0/1", int(((score < 1e-3) | (score > 1 - 1e-3)).sum()))
