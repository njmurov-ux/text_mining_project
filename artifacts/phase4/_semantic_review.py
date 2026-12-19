import csv
import json
from pathlib import Path

questions = {}
for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    questions[row["id"]] = row
labels = {row["answer_id"]: row for row in csv.DictReader(open("artifacts/phase4/phase4_final_answer_annotations.csv", encoding="utf-8"))}
for row in csv.DictReader(open("artifacts/phase4/phase4_question_metrics.csv", encoding="utf-8")):
    if row["P5_answer"] == row["P0_answer"]:
        continue
    qid = row["question_id"]
    print(qid)
    print("Q:", questions[qid]["question"])
    print("ref:", questions[qid]["answer"], questions[qid].get("answer_aliases"))
    for policy in ("P0", "P5"):
        answer = row[f"{policy}_answer"]
        label = labels[f"{qid}::{answer}"]
        print(policy, row[f"{policy}_em"], label["semantic_label"], answer)
        print(" ", label["justification"][:220])
    print()
