import csv
import json
from collections import Counter
from pathlib import Path

original = {
    row["question_id"]: row["evidence_sufficiency"]
    for row in csv.DictReader(open("artifacts/phase3/phase3_annotations.csv", encoding="utf-8"))
    if row["dataset"] in {"calibration", "development"} and row["prompt_version"] == "reader_v2_best_effort"
}
audit = {}
for path in sorted(Path("artifacts/phase3b/_audit_packets").glob("labels_*.json")):
    for row in json.loads(path.read_text(encoding="utf-8")):
        audit[row["question_id"]] = row
print("audited", len(audit))
changes = Counter()
pairs = Counter()
examples = []
for qid, row in audit.items():
    old = original[qid]
    new = row["label"]
    pairs[(old, new)] += 1
    if old != new:
        changes[f"{old}->{new}"] += 1
        if len(examples) < 12:
            examples.append((qid, old, new, row.get("justification", "")[:180]))
print("changes", dict(changes), "of", len(audit))
print("pairs", dict(pairs))
for item in examples:
    print("---")
    print(item[0], item[1], "->", item[2])
    print(item[3])
