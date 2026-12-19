import json

def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows

base = load("artifacts/phase3b/phase3b_baseline_predictions.jsonl")
rec = load("artifacts/phase3b/phase3b_recovery_predictions.jsonl")
diff = []
for qid, row in rec.items():
    if len(row["hops"]) < 2:
        continue
    left = base[qid]
    same = (
        len(left["hops"]) > 1
        and left["hops"][1]["question"] == row["hops"][1]["question"]
        and [p["global_id"] for p in left["hops"][1]["retrieved"]] == [p["global_id"] for p in row["hops"][1]["retrieved"]]
    )
    if not same:
        diff.append(qid)
print("R10 hop2 needing labels", len(diff))
print("R10 hop2", sum(len(row["hops"]) > 1 for row in rec.values()))
