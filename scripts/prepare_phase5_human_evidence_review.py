"""Prepare the blinded Phase 5 human evidence-review sample.

The review file contains only the hop question and the passages shown to the
sufficiency verifier. The key file keeps the sampling map and provisional labels.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase3 import connected_group_ids
from src.phase4 import calibrated_probability

OUT = REPO_ROOT / "artifacts" / "phase5"
SEED = 20261217
STRATA = [
    (1, "sufficient", 12),
    (1, "insufficient", 12),
    (1, "ambiguous", 6),
    (2, "sufficient", 12),
    (2, "insufficient", 12),
    (2, "ambiguous", 6),
]
EXPECTED_POPULATION = {
    (1, "sufficient"): 255,
    (1, "insufficient"): 88,
    (1, "ambiguous"): 57,
    (2, "sufficient"): 139,
    (2, "insufficient"): 131,
    (2, "ambiguous"): 47,
}


def context_key(question_id: str, hop: dict) -> str:
    ids = ",".join(item["global_id"] for item in hop["retrieved"])
    return f"{question_id}||{hop['hop']}||{hop['question']}||{ids}"


def load_r00() -> dict[str, dict]:
    rows = {}
    for line in (OUT / "phase5_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["trajectory"] == "R00":
            rows[row["question_id"]] = row
    return rows


def load_labels() -> dict[str, dict]:
    labels = {}
    with (OUT / "phase5_evidence_annotations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["context_key"]] = row
    return labels


def main() -> None:
    spec_path = OUT / "phase5_model_spec.json"
    if not spec_path.exists():
        spec_path = REPO_ROOT / "artifacts" / "phase4" / "phase4_model_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    trajectories = load_r00()
    labels = load_labels()
    if len(trajectories) != 400:
        raise SystemExit(f"Expected 400 R00 trajectories, found {len(trajectories)}.")
    groups = connected_group_ids(list(trajectories))

    population: dict[tuple[int, str], list[dict]] = {key: [] for key in EXPECTED_POPULATION}
    for question_id, record in trajectories.items():
        for hop in record["hops"]:
            if hop["hop"] == 2 and (record.get("terminated") or len(record["hops"]) < 2):
                continue
            key = context_key(question_id, hop)
            if key not in labels:
                raise SystemExit(f"Missing provisional label for {key}")
            label = labels[key]["evidence"]
            stratum = (int(hop["hop"]), label)
            if stratum not in population:
                raise SystemExit(f"Unexpected stratum {stratum}")
            passages = hop["retrieved"]
            if len(passages) != 3:
                raise SystemExit(f"Expected 3 passages for {key}, found {len(passages)}")
            logit = float(hop["features_preview"]["sufficiency_logit"])
            raw = float(hop["evidence_sufficiency"]["score"])
            s1 = calibrated_probability(spec, logit, 1 if hop["hop"] == 1 else 2, 0.0)
            adjusted = "" if hop["hop"] == 1 else calibrated_probability(spec, logit, 2, float(spec["hop2_delta"]))
            population[stratum].append(
                {
                    "question_id": question_id,
                    "group_id": groups[question_id],
                    "context_key": key,
                    "trajectory": "R00",
                    "hop": int(hop["hop"]),
                    "hop_question": hop["question"],
                    "passages": passages,
                    "provisional_evidence_label": label,
                    "raw_probability": raw,
                    "s1_probability": s1,
                    "s1_adjusted_probability": adjusted,
                }
            )

    observed = {stratum: len(rows) for stratum, rows in population.items()}
    if observed != EXPECTED_POPULATION:
        raise SystemExit(f"Stratum populations do not match the brief: {observed}")

    rng = np.random.default_rng(SEED)
    selected = []
    for hop, label, sample_size in STRATA:
        rows = sorted(population[(hop, label)], key=lambda item: item["context_key"])
        chosen = rng.choice(len(rows), size=sample_size, replace=False)
        for index in chosen:
            item = dict(rows[int(index)])
            item["stratum_population_size"] = len(rows)
            item["stratum_sample_size"] = sample_size
            item["sampling_weight"] = len(rows) / sample_size
            selected.append(item)

    order = rng.permutation(len(selected))
    selected = [selected[int(index)] for index in order]
    review_ids = []
    used = set()
    while len(review_ids) < len(selected):
        candidate = f"H{int(rng.integers(0, 16**7)):07X}"
        if candidate not in used:
            used.add(candidate)
            review_ids.append(candidate)

    review_path = OUT / "phase5_human_evidence_review.csv"
    key_path = OUT / "phase5_human_evidence_review_key.csv"
    review_fields = [
        "review_id",
        "hop",
        "hop_question",
        "passage_1_title",
        "passage_1_text",
        "passage_2_title",
        "passage_2_text",
        "passage_3_title",
        "passage_3_text",
        "human_answer",
        "human_evidence_label",
        "human_confidence",
        "human_justification",
    ]
    key_fields = [
        "review_id",
        "question_id",
        "group_id",
        "context_key",
        "trajectory",
        "hop",
        "provisional_evidence_label",
        "raw_probability",
        "s1_probability",
        "s1_adjusted_probability",
        "stratum_population_size",
        "stratum_sample_size",
        "sampling_weight",
    ]
    with review_path.open("w", encoding="utf-8-sig", newline="") as review_handle, key_path.open(
        "w", encoding="utf-8", newline=""
    ) as key_handle:
        review_writer = csv.DictWriter(review_handle, fieldnames=review_fields, quoting=csv.QUOTE_MINIMAL)
        key_writer = csv.DictWriter(key_handle, fieldnames=key_fields, quoting=csv.QUOTE_MINIMAL)
        review_writer.writeheader()
        key_writer.writeheader()
        for review_id, item in zip(review_ids, selected):
            passages = item["passages"]
            review_writer.writerow(
                {
                    "review_id": review_id,
                    "hop": item["hop"],
                    "hop_question": item["hop_question"],
                    "passage_1_title": passages[0]["title"],
                    "passage_1_text": passages[0]["text"],
                    "passage_2_title": passages[1]["title"],
                    "passage_2_text": passages[1]["text"],
                    "passage_3_title": passages[2]["title"],
                    "passage_3_text": passages[2]["text"],
                    "human_answer": "",
                    "human_evidence_label": "",
                    "human_confidence": "",
                    "human_justification": "",
                }
            )
            key_writer.writerow(
                {
                    "review_id": review_id,
                    "question_id": item["question_id"],
                    "group_id": item["group_id"],
                    "context_key": item["context_key"],
                    "trajectory": "R00",
                    "hop": item["hop"],
                    "provisional_evidence_label": item["provisional_evidence_label"],
                    "raw_probability": item["raw_probability"],
                    "s1_probability": item["s1_probability"],
                    "s1_adjusted_probability": item["s1_adjusted_probability"],
                    "stratum_population_size": item["stratum_population_size"],
                    "stratum_sample_size": item["stratum_sample_size"],
                    "sampling_weight": item["sampling_weight"],
                }
            )

    print("populations", observed)
    print("sample", dict(Counter((item["hop"], item["provisional_evidence_label"]) for item in selected)))
    print("unique_questions", len({item["question_id"] for item in selected}))
    print("both_hops", sum(1 for qid, count in Counter(item["question_id"] for item in selected).items() if count > 1))
    print("wrote", review_path.name, key_path.name)


if __name__ == "__main__":
    main()
