"""Build the blinded Phase 4 semantic-review sheet for P0/P5 disagreements."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "artifacts" / "phase4"
METRICS = OUT / "phase4_question_metrics.csv"
DATASET = Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl")
SEED = 20261217

FIELDS = [
    "review_id",
    "question_id",
    "original_question",
    "reference_answer",
    "reference_aliases",
    "generated_answer",
    "human_semantic_label",
    "human_confidence",
    "human_justification",
]


def load_questions(ids: set[str]) -> dict[str, dict]:
    questions = {}
    for line in DATASET.open(encoding="utf-8"):
        row = json.loads(line)
        if row["id"] in ids:
            questions[row["id"]] = row
    missing = ids - set(questions)
    if missing:
        raise SystemExit(f"Missing dataset rows: {sorted(missing)}")
    return questions


def alias_text(question: dict) -> str:
    aliases = question.get("answer_aliases") or []
    return " | ".join(str(alias) for alias in aliases)


def main() -> None:
    metrics = list(csv.DictReader(METRICS.open(encoding="utf-8")))
    selected = [row for row in metrics if row["P0_semantic"] != row["P5_semantic"]]
    if len(selected) != 11:
        raise SystemExit(f"Expected 11 semantic disagreements, found {len(selected)}")

    questions = load_questions({row["question_id"] for row in selected})
    records = []
    for row in selected:
        question = questions[row["question_id"]]
        answers = [row["P0_answer"], row["P5_answer"]]
        if answers[0] == answers[1]:
            answers = answers[:1]
        for answer in answers:
            records.append(
                {
                    "question_id": row["question_id"],
                    "original_question": question["question"],
                    "reference_answer": question["answer"],
                    "reference_aliases": alias_text(question),
                    "generated_answer": answer,
                }
            )

    rng = random.Random(SEED)
    rng.shuffle(records)
    review_ids = [f"S{rng.randrange(16**6):06X}" for _ in records]
    if len(set(review_ids)) != len(review_ids):
        raise SystemExit("Review identifiers were not unique.")

    path = OUT / "phase4_human_semantic_review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for review_id, record in zip(review_ids, records):
            writer.writerow(
                {
                    "review_id": review_id,
                    **record,
                    "human_semantic_label": "",
                    "human_confidence": "",
                    "human_justification": "",
                }
            )
    print(f"questions {len(selected)} rows {len(records)}")
    print(path)


if __name__ == "__main__":
    main()
