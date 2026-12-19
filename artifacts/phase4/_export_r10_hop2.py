import json
from pathlib import Path

def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows

base = load("artifacts/phase3b/phase3b_baseline_predictions.jsonl")
rec = load("artifacts/phase3b/phase3b_recovery_predictions.jsonl")
packets = []
for qid, row in rec.items():
    if len(row["hops"]) < 2:
        continue
    left = base[qid]
    same = (
        len(left["hops"]) > 1
        and left["hops"][1]["question"] == row["hops"][1]["question"]
        and [p["global_id"] for p in left["hops"][1]["retrieved"]] == [p["global_id"] for p in row["hops"][1]["retrieved"]]
    )
    if same:
        continue
    hop = row["hops"][1]
    packets.append(
        {
            "question_id": qid,
            "trajectory": "R10",
            "subquestion": hop["question"],
            "passages": [{"title": item["title"], "text": item["text"]} for item in hop["retrieved"]],
            "passage_ids": [item["global_id"] for item in hop["retrieved"]],
        }
    )
dest = Path("artifacts/phase4/_hop2_packets/r10_ordinary.json")
dest.write_text(json.dumps(packets, indent=2), encoding="utf-8")
print(len(packets))
