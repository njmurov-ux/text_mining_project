"""Build the blinded Phase 4 evidence-review sheet from cached trajectories."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORIES = REPO_ROOT / "artifacts" / "phase4" / "phase4_trajectories.jsonl"
OUT = REPO_ROOT / "artifacts" / "phase4"
SEED = 20261217

# Each case is one question and hop. Ordinary and recovered contexts are both shown.
CASES = [
    {"question_id": "2hop__414653_90697", "hop": 1, "reason": "hop1_recovered", "ordinary": "R00", "recovered": "R10"},
    {"question_id": "2hop__159005_88700", "hop": 1, "reason": "hop1_recovered", "ordinary": "R00", "recovered": "R10"},
    {"question_id": "2hop__20875_261307", "hop": 1, "reason": "hop1_recovered", "ordinary": "R00", "recovered": "R10"},
    {"question_id": "2hop__756789_61463", "hop": 2, "reason": "hop2_recovered", "ordinary": "R00", "recovered": "R01"},
    {"question_id": "2hop__656795_55584", "hop": 2, "reason": "hop2_recovered", "ordinary": "R00", "recovered": "R01"},
    {"question_id": "2hop__144908_351187", "hop": 2, "reason": "hop2_recovered", "ordinary": "R00", "recovered": "R01"},
    {"question_id": "2hop__157763_297392", "hop": 2, "reason": "hop2_recovered", "ordinary": "R00", "recovered": "R01"},
    {"question_id": "2hop__665127_66282", "hop": 2, "reason": "hop2_regressed", "ordinary": "R00", "recovered": "R01"},
    {"question_id": "2hop__92702_731379", "hop": 1, "reason": "reordered_label_conflict", "ordinary": "R00", "recovered": "R10"},
    # Hop-1 recovery changed this second-hop query. The conflicting labels are on the
    # ordinary and recovered contexts of that recovered first-hop trajectory.
    {"question_id": "2hop__159005_88700", "hop": 2, "reason": "reordered_label_conflict", "ordinary": "R10", "recovered": "R11"},
]

REVIEW_FIELDS = [
    "review_id",
    "question_id",
    "hop",
    "hop_question",
    "passage_1",
    "passage_2",
    "passage_3",
    "human_evidence_label",
    "human_confidence",
    "human_justification",
]
MAP_FIELDS = [
    "review_id",
    "question_id",
    "hop",
    "selection_reason",
    "context_role",
    "trajectory",
    "equivalent_trajectories",
    "passage_ids",
    "hop_question",
]


def load_trajectories() -> dict[tuple[str, str], dict]:
    rows = {}
    for line in TRAJECTORIES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row["question_id"], row["trajectory"])] = row
    return rows


def passage_text(passage: dict) -> str:
    title = (passage.get("title") or "").strip()
    text = (passage.get("text") or "").strip()
    if title and text:
        return f"{title}\n\n{text}"
    return title or text


def context(record: dict, hop: int) -> dict:
    if len(record["hops"]) < hop:
        raise SystemExit(f"{record['question_id']} {record['trajectory']} did not reach hop {hop}")
    hop_row = record["hops"][hop - 1]
    passages = hop_row["retrieved"]
    if len(passages) != 3:
        raise SystemExit(f"{record['question_id']} hop {hop} does not have 3 passages")
    return {
        "hop_question": hop_row["question"],
        "passage_ids": [passage["global_id"] for passage in passages],
        "passages": [passage_text(passage) for passage in passages],
    }


def equivalent_trajectories(trajectories: dict, question_id: str, hop: int, passage_ids: list[str], hop_question: str) -> list[str]:
    matches = []
    for trajectory in ("R00", "R10", "R01", "R11"):
        record = trajectories.get((question_id, trajectory))
        if record is None or len(record["hops"]) < hop:
            continue
        current = context(record, hop)
        if current["passage_ids"] == passage_ids and current["hop_question"] == hop_question:
            matches.append(trajectory)
    return matches


def main() -> None:
    trajectories = load_trajectories()
    selected = []
    seen = set()
    for case in CASES:
        key = (case["question_id"], case["hop"])
        if key in seen:
            continue
        seen.add(key)
        for role, trajectory in (("ordinary", case["ordinary"]), ("recovered", case["recovered"])):
            record = trajectories[(case["question_id"], trajectory)]
            item = context(record, case["hop"])
            selected.append(
                {
                    "question_id": case["question_id"],
                    "hop": case["hop"],
                    "selection_reason": case["reason"],
                    "context_role": role,
                    "trajectory": trajectory,
                    "equivalent_trajectories": equivalent_trajectories(
                        trajectories,
                        case["question_id"],
                        case["hop"],
                        item["passage_ids"],
                        item["hop_question"],
                    ),
                    **item,
                }
            )

    # Collapse exact duplicate presentations, keeping every selection reason.
    collapsed = []
    index = {}
    for item in selected:
        key = (item["question_id"], item["hop"], item["hop_question"], tuple(item["passage_ids"]))
        if key in index:
            previous = collapsed[index[key]]
            reasons = previous["selection_reason"].split("|")
            if item["selection_reason"] not in reasons:
                previous["selection_reason"] = "|".join(reasons + [item["selection_reason"]])
            continue
        index[key] = len(collapsed)
        collapsed.append(item)

    rng = random.Random(SEED)
    rng.shuffle(collapsed)
    review_ids = [f"E{rng.randrange(16**6):06X}" for _ in collapsed]
    if len(set(review_ids)) != len(review_ids):
        raise SystemExit("Review identifiers were not unique.")

    review_path = OUT / "phase4_human_evidence_review.csv"
    map_path = OUT / "phase4_human_evidence_review_map.csv"
    with review_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for review_id, item in zip(review_ids, collapsed):
            writer.writerow(
                {
                    "review_id": review_id,
                    "question_id": item["question_id"],
                    "hop": item["hop"],
                    "hop_question": item["hop_question"],
                    "passage_1": item["passages"][0],
                    "passage_2": item["passages"][1],
                    "passage_3": item["passages"][2],
                    "human_evidence_label": "",
                    "human_confidence": "",
                    "human_justification": "",
                }
            )
    with map_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MAP_FIELDS)
        writer.writeheader()
        for review_id, item in zip(review_ids, collapsed):
            writer.writerow(
                {
                    "review_id": review_id,
                    "question_id": item["question_id"],
                    "hop": item["hop"],
                    "selection_reason": item["selection_reason"],
                    "context_role": item["context_role"],
                    "trajectory": item["trajectory"],
                    "equivalent_trajectories": " ".join(item["equivalent_trajectories"]),
                    "passage_ids": " ".join(item["passage_ids"]),
                    "hop_question": item["hop_question"],
                }
            )
    print(f"cases {len(seen)} rows {len(collapsed)}")
    print(review_path)
    print(map_path)


if __name__ == "__main__":
    main()
