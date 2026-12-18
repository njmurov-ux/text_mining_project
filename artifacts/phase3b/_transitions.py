import csv
import json
from collections import Counter
from pathlib import Path

base_labels = {
    row["question_id"]: row["revised_evidence"]
    for row in csv.DictReader(open("artifacts/phase3b/phase3b_annotations.csv", encoding="utf-8"))
    if row["dataset"] == "development"
}
recovered = {}
for name in ("recovery_0_labels.json", "recovery_1_labels.json"):
    for row in json.loads(Path("artifacts/phase3b/_new_packets") .joinpath(name).read_text(encoding="utf-8")):
        recovered[row["question_id"]] = row["label"]
same = 0
for line in Path("artifacts/phase3b/phase3b_recovery_predictions.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    if row["hops"][0].get("same_context_as_baseline"):
        recovered[row["question_id"]] = base_labels[row["question_id"]]
        same += 1
print("recovered", len(recovered), "same copied", same)
counts = Counter()
for qid, old in base_labels.items():
    counts[(old, recovered[qid])] += 1
for pair, n in sorted(counts.items()):
    print(pair, n)
