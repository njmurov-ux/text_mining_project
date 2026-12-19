import csv
import json
from collections import Counter
from pathlib import Path

ids = [json.loads(line)["question_id"] for line in Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
validated = list(csv.DictReader(open("artifacts/phase3b/phase3b_validated_annotations.csv", encoding="utf-8")))
dev = [row for row in validated if row["dataset"] == "development"]
print("validated development", len(dev), Counter(row["hop"] for row in dev), Counter(row["validated_evidence"] for row in dev))
ann = list(csv.DictReader(open("artifacts/phase3b/phase3b_annotations.csv", encoding="utf-8")))
print("ann datasets", Counter((row["dataset"], row["hop"]) for row in ann))
rec = [row for row in ann if row["dataset"] == "development_recovery" and row["hop"] == "1"]
print("recovery hop1", len(rec), Counter((row["revised_evidence"] or row["original_evidence"]) for row in rec))

r00 = {json.loads(line)["question_id"]: json.loads(line) for line in Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines()}
r10 = {json.loads(line)["question_id"]: json.loads(line) for line in Path("artifacts/phase3b/phase3b_recovery_predictions.jsonl").read_text(encoding="utf-8").splitlines()}
r10_labels = {row["question_id"] for row in json.loads(Path("artifacts/phase4/_hop2_packets/r10_ordinary_labels.json").read_text(encoding="utf-8"))}
need = []
for qid in ids:
    if len(r10[qid]["hops"]) < 2:
        continue
    base = r00[qid]
    same = (
        len(base["hops"]) > 1
        and base["hops"][1]["question"] == r10[qid]["hops"][1]["question"]
        and [p["global_id"] for p in base["hops"][1]["retrieved"]] == [p["global_id"] for p in r10[qid]["hops"][1]["retrieved"]]
    )
    if not same:
        need.append(qid)
print("r10 hop2 changed", len(need), "labeled", len(r10_labels), "missing", sorted(set(need) - r10_labels))

changed_h1 = [qid for qid in ids if not r10[qid]["hops"][0].get("same_context_as_baseline")]
print("r10 hop1 changed", len(changed_h1), "recovery labels", len({row["question_id"] for row in rec}))
print("missing hop1 recovery labels", sorted(set(changed_h1) - {row["question_id"] for row in rec}))

# sufficiency seconds availability
for name, path in [("R00", "artifacts/phase3b/phase3b_baseline_predictions.jsonl"), ("R01", "artifacts/phase4/phase4_r01_predictions.jsonl")]:
    row = json.loads(Path(path).read_text(encoding="utf-8").splitlines()[0])
    print(name, "hop0 suff seconds", row["hops"][0].get("sufficiency_seconds"), "gen", row["hops"][0]["generation"].get("seconds"))
    if len(row["hops"]) > 1:
        print(name, "hop1 keys seconds", row["hops"][1].get("sufficiency_seconds"), row["hops"][1].get("rerank_seconds"))
