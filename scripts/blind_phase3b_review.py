"""Build the blinded human-review file for the 123 evidence cases.

The shuffle seed is recorded in artifacts/phase3b/phase3b_human_review_blinded_seed.json.
review_reason, answers, and prior labels are omitted because they reveal the
original annotation.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "phase3b"
SEED = 20261217


def shown_contexts() -> dict[tuple[str, str], list[dict]]:
    contexts = {}
    path = REPO / "artifacts" / "phase3" / "phase3_predictions.jsonl"
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("stage") not in {"calibration", "development"}:
            continue
        if row.get("prompt_version") != "reader_v2_best_effort":
            continue
        hop = row["hops"][0]
        contexts[(row["stage"], row["question_id"])] = hop["retrieved"]
    return contexts


def main() -> None:
    source = list(csv.DictReader((OUT / "phase3b_annotation_review.csv").open(encoding="utf-8")))
    evidence = [row for row in source if row["review_track"] == "evidence"]
    if len(evidence) != 123:
        raise SystemExit(f"Expected 123 evidence rows, found {len(evidence)}.")
    contexts = shown_contexts()
    mismatches = []
    for row in evidence:
        shown = contexts.get((row["dataset"], row["question_id"]))
        if shown is None or len(shown) != 3:
            mismatches.append((row["question_id"], "missing context"))
            continue
        for index, passage in enumerate(shown, start=1):
            if row[f"passage_{index}_title"] != passage["title"] or row[f"passage_{index}_text"] != passage["text"]:
                mismatches.append((row["question_id"], f"passage {index}"))
    if mismatches:
        raise SystemExit(f"Passage mismatch: {mismatches[:5]}")

    evidence.sort(key=lambda row: (row["dataset"], row["question_id"]))
    random.Random(SEED).shuffle(evidence)
    fields = [
        "question_id",
        "dataset",
        "subquestion",
        "passage_1_title",
        "passage_1_text",
        "passage_2_title",
        "passage_2_text",
        "passage_3_title",
        "passage_3_text",
        "reviewer_label",
        "reviewer_notes",
    ]
    target = OUT / "phase3b_human_review_blinded.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in evidence:
            writer.writerow({field: "" if field.startswith("reviewer_") else row[field] for field in fields})
    (OUT / "phase3b_human_review_blinded_seed.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "n_rows": 123,
                "source": "artifacts/phase3b/phase3b_annotation_review.csv",
                "shuffle": "sorted by dataset and question_id, then random.Random(seed).shuffle",
                "passage_check": "each of the three displayed passages matched the hop-1 context shown to the reader",
                "omitted": ["review_track", "review_reason", "prediction", "gold_answer", "original_semantic_label"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("wrote", target.name, "rows", len(evidence), "seed", SEED, "mismatches", len(mismatches))


if __name__ == "__main__":
    main()
