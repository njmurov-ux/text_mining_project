import csv
import json
from collections import Counter
from pathlib import Path

review = list(csv.DictReader(open("artifacts/phase4/phase4_human_evidence_review.csv", encoding="utf-8")))
mapping = list(csv.DictReader(open("artifacts/phase4/phase4_human_evidence_review_map.csv", encoding="utf-8")))
print("review rows", len(review), "map rows", len(mapping))
print("review cols", list(review[0]))
print("empty human", all(not row["human_evidence_label"] and not row["human_confidence"] and not row["human_justification"] for row in review))
print("ids unique", len({row["review_id"] for row in review}) == len(review))
print("map ids match", [row["review_id"] for row in review] == [row["review_id"] for row in mapping])
print("reasons", Counter(row["selection_reason"] for row in mapping))
print("cases", sorted({(row["question_id"], row["hop"]) for row in review}))

trajectories = {}
for line in Path("artifacts/phase4/phase4_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    trajectories[(row["question_id"], row["trajectory"])] = row

for review_row, map_row in zip(review, mapping):
    record = trajectories[(map_row["question_id"], map_row["trajectory"])]
    hop = record["hops"][int(map_row["hop"]) - 1]
    ids = [p["global_id"] for p in hop["retrieved"]]
    if ids != map_row["passage_ids"].split():
        raise SystemExit(f"passage mismatch {map_row['review_id']}")
    if hop["question"] != review_row["hop_question"]:
        raise SystemExit(f"question mismatch {map_row['review_id']}")
    for index, passage in enumerate(hop["retrieved"], start=1):
        shown = review_row[f"passage_{index}"]
        if passage["text"].strip() not in shown or passage["title"].strip() not in shown:
            raise SystemExit(f"text mismatch {map_row['review_id']} passage {index}")

# reordered pairs
for qid, hop in (("2hop__92702_731379", "1"), ("2hop__159005_88700", "2")):
    rows = [row for row in mapping if row["question_id"] == qid and row["hop"] == hop]
    left, right = rows[0]["passage_ids"].split(), rows[1]["passage_ids"].split()
    print(qid, "same set", set(left) == set(right), "same order", left == right, left, right)

forbidden = ["sufficient", "insufficient", "ambiguous", "R00", "R10", "ordinary", "recovered"]
# these words can appear in passages; just confirm they are not columns
print("forbidden columns absent", not any(name in review[0] for name in ("evidence", "trajectory", "score", "answer", "gold")))
print("ok")
