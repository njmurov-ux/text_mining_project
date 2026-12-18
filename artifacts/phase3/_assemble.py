"""Assemble provisional annotations, features, and the review queue."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/phase3")
FEATURES = [
    "generation_mean_logprob",
    "generation_min_logprob",
    "dense_max_score",
    "dense_score_margin",
    "retriever_agreement",
    "answer_occurrence",
    "question_token_recall",
    "evidence_sufficiency_score",
]


def load_prompt_annotations() -> list[dict]:
    with (ROOT / "phase3_prompt_annotations.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_split_annotations() -> list[dict]:
    labels = {}
    for path in sorted((ROOT / "_cal_stage_b").glob("labels_*.json")):
        labels.update(json.loads(path.read_text(encoding="utf-8")))
    evidence = {}
    for path in sorted((ROOT / "_cal_stage_a").glob("labels_*.json")):
        evidence.update(json.loads(path.read_text(encoding="utf-8")))
    packets = []
    for path in sorted((ROOT / "_cal_stage_b").glob("chunk_*.json")):
        packets.extend(json.loads(path.read_text(encoding="utf-8")))
    rows = []
    for item in packets:
        label = labels[item["question_id"]]
        sufficiency, why = evidence[item["question_id"]]
        rows.append(
            {
                "dataset": item["dataset"],
                "question_id": item["question_id"],
                "prompt_version": "reader_v2_best_effort",
                "subquestion": item["subquestion"],
                "prediction": item["prediction"],
                "gold_answer": item["gold_answer"],
                "evidence_sufficiency": sufficiency,
                "evidence_justification": why,
                "semantic_correctness": label["semantic_correctness"],
                "grounding": label["grounding"],
                "bridge_suitability": label["bridge_suitability"],
                "reference_answer_quality": label["reference_answer_quality"],
                "question_quality": label["question_quality"],
                "answer_justification": label["justification"],
                "annotation_status": "provisional",
                "annotator": "coding_agent",
            }
        )
    return rows


def main() -> None:
    annotations = load_prompt_annotations() + load_split_annotations()
    ann_fields = list(annotations[0])
    with (ROOT / "phase3_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ann_fields)
        writer.writeheader()
        writer.writerows(annotations)
    by_key = {(row["dataset"], row["question_id"], row["prompt_version"]): row for row in annotations}
    predictions = [json.loads(line) for line in (ROOT / "phase3_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    feature_rows = []
    for row in predictions:
        key = (row["stage"] if row["stage"] != "prompt_comparison" else "prompt_comparison", row["question_id"], row["prompt_version"])
        # prompt comparison dataset name in annotations is prompt_comparison; stage is prompt_comparison.
        label = by_key.get((row["stage"], row["question_id"], row["prompt_version"]))
        if label is None:
            raise SystemExit(f"missing annotation {key}")
        hop = row["hops"][0]
        preview = hop.get("features_preview") or {}
        evaluation = row["evaluation"]
        record = {
            "dataset": row["stage"],
            "question_id": row["question_id"],
            "prompt_version": row["prompt_version"],
            "semantic_correctness": label["semantic_correctness"],
            "grounding": label["grounding"],
            "bridge_suitability": label["bridge_suitability"],
            "evidence_sufficiency": label["evidence_sufficiency"],
            "reference_answer_quality": label["reference_answer_quality"],
            "question_quality": label["question_quality"],
            "exact_match": evaluation["hop1_exact_match"],
            "token_f1": evaluation["hop1_token_f1"],
            "final_exact_match": evaluation["final_exact_match"],
            "final_token_f1": evaluation["final_token_f1"],
            "hop2_attempted": int(bool(evaluation["hop2_attempted"])),
            "hop2_support_recall_at_3": "" if evaluation["hop2_support_recall_at_3"] is None else evaluation["hop2_support_recall_at_3"],
            "support_retrieved": evaluation["hop1_support_recall_at_3"],
            "answer_characters": preview.get("answer_characters"),
            "generated_tokens": preview.get("generated_tokens"),
            "abstention_indicator": int(label["semantic_correctness"] == "abstention"),
            "evidence_context_characters": sum(len(item.get("text") or "") for item in hop.get("retrieved") or []),
        }
        for name in FEATURES:
            value = preview.get(name)
            record[name] = "" if value is None else value
        feature_rows.append(record)
    with (ROOT / "phase3_features.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0]))
        writer.writeheader()
        writer.writerows(feature_rows)
    rng = np.random.default_rng(20261217)
    correct = [row for row in annotations if row["dataset"] in {"calibration", "development"} and row["semantic_correctness"] == "correct"]
    sample_index = set(rng.choice(len(correct), size=20, replace=False).tolist())
    queue = []
    for index, row in enumerate(annotations):
        if row["dataset"] not in {"calibration", "development"}:
            continue
        reasons = []
        if row["semantic_correctness"] in {"incorrect", "uncertain"}:
            reasons.append(row["semantic_correctness"])
        if row["reference_answer_quality"] != "valid":
            reasons.append("reference_" + row["reference_answer_quality"])
        if row["evidence_sufficiency"] != "sufficient":
            reasons.append("evidence_" + row["evidence_sufficiency"])
        if row in correct and correct.index(row) in sample_index:
            reasons.append("sampled_correct")
        if reasons:
            queue.append({**row, "review_reason": "|".join(reasons)})
    with (ROOT / "phase3_review_queue.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    print("annotations", len(annotations), "features", len(feature_rows), "queue", len(queue))


if __name__ == "__main__":
    main()
