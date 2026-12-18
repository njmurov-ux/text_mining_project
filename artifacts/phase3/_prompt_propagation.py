"""Error propagation and abstention-pair summary for the prompt comparison."""

import csv
import json
from collections import defaultdict
from pathlib import Path

OUT = Path("artifacts/phase3")
sheet = {row["question_id"]: row for row in json.loads((OUT / "_stage_b_sheet.json").read_text(encoding="utf-8"))}
labels = defaultdict(dict)
with (OUT / "phase3_prompt_annotations.csv").open(encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        labels[row["prompt_version"]][row["question_id"]] = row


def mean(values):
    return None if not values else float(sum(values) / len(values))


def group(prompt, key):
    buckets = defaultdict(lambda: {"n": 0, "final_em": [], "final_f1": []})
    for qid, item in sheet.items():
        label = labels[prompt][qid][key]
        slot = buckets[label]
        slot["n"] += 1
        slot["final_em"].append(float(item["final_em_v2" if prompt == "reader_v2" else "final_em_be"]))
        slot["final_f1"].append(float(item["final_f1_v2" if prompt == "reader_v2" else "final_f1_be"]))
    return {
        name: {"n": slot["n"], "final_exact_match": mean(slot["final_em"]), "final_token_f1": mean(slot["final_f1"])}
        for name, slot in sorted(buckets.items())
    }


pairs = []
for qid, item in sheet.items():
    left = labels["reader_v2"][qid]
    right = labels["reader_v2_best_effort"][qid]
    if left["semantic_correctness"] != "abstention":
        continue
    pairs.append(
        {
            "question_id": qid,
            "best_effort_semantic": right["semantic_correctness"],
            "best_effort_grounding": right["grounding"],
            "best_effort_prediction": item["pred_be"],
            "final_em_best_effort": item["final_em_be"],
            "hop2_attempted_best_effort": item["hop2_attempted_be"],
            "hop2_recall_best_effort": item["hop2_recall_be"],
        }
    )

result = {
    "reader_v2": {key: group("reader_v2", key) for key in ("semantic_correctness", "grounding", "bridge_suitability")},
    "reader_v2_best_effort": {
        key: group("reader_v2_best_effort", key) for key in ("semantic_correctness", "grounding", "bridge_suitability")
    },
    "conservative_abstains_best_effort_answers": {
        "n": len(pairs),
        "best_effort_semantic_counts": dict(
            (name, sum(row["best_effort_semantic"] == name for row in pairs))
            for name in ("correct", "incorrect", "uncertain", "abstention")
        ),
        "final_exact_match": mean([row["final_em_best_effort"] for row in pairs]),
        "hop2_attempted": sum(bool(row["hop2_attempted_best_effort"]) for row in pairs),
        "hop2_support_recall_when_attempted": mean(
            [float(row["hop2_recall_best_effort"]) for row in pairs if row["hop2_attempted_best_effort"]]
        ),
    },
}
(OUT / "_prompt_propagation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result["conservative_abstains_best_effort_answers"], indent=2))
print("v2 semantic", json.dumps(result["reader_v2"]["semantic_correctness"]))
print("be semantic", json.dumps(result["reader_v2_best_effort"]["semantic_correctness"]))
