import csv
import json
from collections import Counter
from pathlib import Path

packets = []
labels = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
    labels += json.loads(Path(f"artifacts/phase4/_hop2_packets/labels_{index}.json").read_text(encoding="utf-8"))
print("packets", len(packets), "labels", len(labels))
print(Counter(row["label"] for row in labels))
bad = [row for row in labels if row["label"] not in {"sufficient", "insufficient", "ambiguous"}]
print("bad", len(bad))

base = {}
for row in csv.DictReader(open("artifacts/phase3b/phase3b_annotations.csv", encoding="utf-8")):
    if row["dataset"] == "development" and row["hop"] == "2":
        base[row["question_id"]] = row["revised_evidence"] or row["original_evidence"]

# same question, label changed
print("--- R01 label vs baseline hop2 label ---")
for packet, label in zip(packets, labels):
    if packet["trajectory"] != "R01":
        continue
    before = base.get(packet["question_id"])
    if before and before != label["label"]:
        print(packet["question_id"], before, "->", label["label"], "|", packet["subquestion"][:80])
        print("   ", label["justification"][:180])
