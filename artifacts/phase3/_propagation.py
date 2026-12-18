"""Final-answer association with provisional first-hop labels."""

import csv
import json
from collections import defaultdict
from pathlib import Path

rows = []
with Path("artifacts/phase3/phase3_features.csv").open(encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        if row["dataset"] in {"calibration", "development"} and row["prompt_version"] == "reader_v2_best_effort":
            rows.append(row)
probs = {}
with Path("artifacts/phase3/phase3_classifier_predictions.csv").open(encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        if row["estimator"] == "U5" and row["probability"]:
            probs[(row["dataset"], row["question_id"])] = float(row["probability"])


def summarize(name, chosen):
    if not chosen:
        return {"group": name, "n": 0}
    em = [float(row["final_exact_match"]) for row in chosen]
    f1 = [float(row["final_token_f1"]) for row in chosen]
    return {"group": name, "n": len(chosen), "final_exact_match": sum(em) / len(em), "final_token_f1": sum(f1) / len(f1)}


groups = [
    summarize("semantically_correct", [row for row in rows if row["semantic_correctness"] == "correct"]),
    summarize("semantically_incorrect", [row for row in rows if row["semantic_correctness"] == "incorrect"]),
    summarize("grounded", [row for row in rows if row["grounding"] == "supported"]),
    summarize("unsupported", [row for row in rows if row["grounding"] == "unsupported"]),
    summarize("usable_bridge", [row for row in rows if row["bridge_suitability"] == "usable"]),
    summarize("requires_normalization", [row for row in rows if row["bridge_suitability"] == "requires_normalization"]),
    summarize("unusable_bridge", [row for row in rows if row["bridge_suitability"] == "unusable"]),
]
scored = [row for row in rows if (row["dataset"], row["question_id"]) in probs and row["semantic_correctness"] in {"correct", "incorrect"}]
values = sorted(probs[(row["dataset"], row["question_id"])] for row in scored)
if values:
    cuts = [values[len(values) // 3], values[2 * len(values) // 3]]
    bands = [
        ("low", [row for row in scored if probs[(row["dataset"], row["question_id"])] <= cuts[0]]),
        ("middle", [row for row in scored if cuts[0] < probs[(row["dataset"], row["question_id"])] <= cuts[1]]),
        ("high", [row for row in scored if probs[(row["dataset"], row["question_id"])] > cuts[1]]),
    ]
    groups.extend(summarize(f"confidence_{name}", chosen) for name, chosen in bands)
    print("cuts", cuts)
for item in groups:
    print(item)
Path("artifacts/phase3/_propagation.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
