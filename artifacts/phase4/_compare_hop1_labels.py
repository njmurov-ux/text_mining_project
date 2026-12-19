import csv
from collections import Counter

validated = {
    row["question_id"]: row
    for row in csv.DictReader(open("artifacts/phase3b/phase3b_validated_annotations.csv", encoding="utf-8"))
    if row["dataset"] == "development" and row["hop"] == "1"
}
ann = list(csv.DictReader(open("artifacts/phase3b/phase3b_annotations.csv", encoding="utf-8")))
dev = {(row["question_id"], row["hop"]): row for row in ann if row["dataset"] == "development"}
rec = {(row["question_id"], row["hop"]): row for row in ann if row["dataset"] == "development_recovery"}
phase4 = list(csv.DictReader(open("artifacts/phase4/phase4_evidence_annotations.csv", encoding="utf-8")))
p4 = {(row["question_id"], row["trajectory"], row["hop"]): row for row in phase4}

diffs = []
for qid, row in validated.items():
    old = dev[(qid, "1")]
    used = p4[(qid, "R00", "1")]["evidence"]
    if row["validated_evidence"] != used or row["validated_evidence"] != (old["revised_evidence"] or old["original_evidence"]):
        diffs.append((qid, "R00", old["original_evidence"], old["revised_evidence"], row["validated_evidence"], used, row["label_source"]))
print("R00 mismatches vs validated or revised", len(diffs))
for item in diffs:
    print(item)

print("--- recovery vs R10 phase4 ---")
for qid, row in rec.items():
    if row["hop"] != "1":
        continue
    used = p4[(qid, "R10", "1")]["evidence"]
    label = row["revised_evidence"] or row["original_evidence"]
    if used != label:
        print("R10 differs from phase3b recovery file", qid, label, used)
print("R10 vs R00 when same evidence?")
same_diff = 0
for qid in validated:
    if p4[(qid, "R00", "1")]["evidence"] != p4[(qid, "R10", "1")]["evidence"]:
        same_diff += 1
print("label differs R00 vs R10", same_diff)

fail = list(csv.DictReader(open("artifacts/phase4/phase4_failure_analysis.csv", encoding="utf-8")))
print("failure hop1 transitions", Counter(row["transition"] for row in fail if row["hop"] == "1"))
print("hop1 recovered", [row["question_id"] for row in fail if row["hop"] == "1" and row["transition"] == "recovered"])
