import csv
import json
from collections import Counter

import numpy as np

rows = list(csv.DictReader(open("artifacts/phase3b/phase3b_failure_analysis.csv", encoding="utf-8")))
hop2 = [row for row in rows if row["hop2_attempted"] == "1"]
print("hop2", len(hop2), Counter(row["hop2_evidence"] for row in hop2))
retrieval = extraction = 0
for row in hop2:
    if row["hop2_evidence"] != "insufficient":
        continue
    support = float(row["hop2_support"])
    if support == 0:
        retrieval += 1
    elif support == 1:
        extraction += 1
    else:
        print("partial support", row["question_id"], support)
print("retrieval", retrieval, "extraction", extraction)

# reach hop2 under recovery
rec = {}
for line in open("artifacts/phase3b/phase3b_recovery_predictions.jsonl", encoding="utf-8"):
    item = json.loads(line)
    rec[item["question_id"]] = item
base = {}
for line in open("artifacts/phase3b/phase3b_baseline_predictions.jsonl", encoding="utf-8"):
    item = json.loads(line)
    base[item["question_id"]] = item
print("R00 hop2", sum(len(item["hops"]) > 1 for item in base.values()))
print("R10 hop2", sum(len(item["hops"]) > 1 for item in rec.values()))
same_query = 0
diff_query = 0
for qid, item in base.items():
    if len(item["hops"]) < 2 or len(rec[qid]["hops"]) < 2:
        continue
    if item["hops"][1]["question"] == rec[qid]["hops"][1]["question"]:
        same_query += 1
    else:
        diff_query += 1
print("both reach hop2 same query", same_query, "diff query", diff_query)
print("R00 only", sum(len(base[q]["hops"]) > 1 and len(rec[q]["hops"]) < 2 for q in base))
print("R10 only", sum(len(base[q]["hops"]) < 2 and len(rec[q]["hops"]) > 1 for q in base))
