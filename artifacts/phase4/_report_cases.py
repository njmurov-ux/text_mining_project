import csv
import json
from collections import Counter
from pathlib import Path

questions = {}
for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    questions[row["id"]] = row

pairs = list(csv.DictReader(open("artifacts/phase4/phase4_failure_analysis.csv", encoding="utf-8")))
hop2 = [row for row in pairs if row["hop"] == "2"]
print("hop2 transitions", Counter(row["transition"] for row in hop2))
print("recovered")
for row in hop2:
    if row["transition"] == "recovered":
        print(row["question_id"], "retr", row["retrieval_failure"], "extr", row["extraction_type_failure"], "em", row["final_em_change"])
print("regressed")
for row in hop2:
    if row["transition"] == "regressed":
        print(row)

metrics = list(csv.DictReader(open("artifacts/phase4/phase4_question_metrics.csv", encoding="utf-8")))
print("P5 gains")
for row in metrics:
    if int(row["P5_em"]) > int(row["P0_em"]):
        print(row["question_id"], row["P5_trajectory"], row["P0_answer"], "->", row["P5_answer"], "ref", questions[row["question_id"]]["answer"])
print("P5 losses")
for row in metrics:
    if int(row["P5_em"]) < int(row["P0_em"]):
        print(row["question_id"], row["P5_trajectory"], row["P0_answer"], "->", row["P5_answer"], "ref", questions[row["question_id"]]["answer"])

decisions = {row["question_id"]: row for row in csv.DictReader(open("artifacts/phase4/phase4_policy_decisions.csv", encoding="utf-8"))}
evidence = list(csv.DictReader(open("artifacts/phase4/phase4_evidence_annotations.csv", encoding="utf-8")))
ev = {(row["question_id"], row["trajectory"], row["hop"]): row["evidence"] for row in evidence}

# P5 interventions on originally sufficient ordinary contexts, and recovered insufficient contexts
suff_interventions = 0
insuff_recovered = 0
insuff_intervened = 0
for row in metrics:
    qid = row["question_id"]
    traj = row["P5_trajectory"]
    dec = decisions[qid]
    if int(dec["hop1_intervene_p5"]):
        before = ev[(qid, "R00", "1")]
        after = ev[(qid, traj, "1")]
        if before == "sufficient":
            suff_interventions += 1
        if before == "insufficient":
            insuff_intervened += 1
            if after == "sufficient":
                insuff_recovered += 1
    if int(dec["hop2_intervene_p5"] or 0):
        parent = "R10" if int(dec["hop1_intervene_p5"]) else "R00"
        before = ev.get((qid, parent, "2"))
        after = ev.get((qid, traj, "2"))
        if before == "sufficient":
            suff_interventions += 1
        if before == "insufficient":
            insuff_intervened += 1
            if after == "sufficient":
                insuff_recovered += 1
print("p5 sufficient interventions", suff_interventions)
print("p5 insufficient intervened", insuff_intervened, "recovered", insuff_recovered)

# semantic cross
print("P0 semantic", Counter(row["P0_semantic"] for row in metrics))
print("P5 semantic", Counter(row["P5_semantic"] for row in metrics))
print("P5 semantic gains", sum(row["P5_semantic"] == "correct" and row["P0_semantic"] != "correct" for row in metrics))
print("P5 semantic losses", sum(row["P0_semantic"] == "correct" and row["P5_semantic"] != "correct" for row in metrics))

# examples: print hop2 question and answers for recovered and one unsuccessful extraction
r00 = {json.loads(line)["question_id"]: json.loads(line) for line in Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines()}
r01 = {json.loads(line)["question_id"]: json.loads(line) for line in Path("artifacts/phase4/phase4_r01_predictions.jsonl").read_text(encoding="utf-8").splitlines()}
for row in hop2:
    if row["transition"] in {"recovered", "regressed"} or (row["extraction_type_failure"] == "1" and row["transition"] == "unsuccessful"):
        qid = row["question_id"]
        print("---", row["transition"], qid)
        print("Q", questions[qid]["question"])
        print("hop2", r00[qid]["hops"][1]["question"])
        print("before", r00[qid]["final_prediction"], "after", r01[qid]["final_prediction"], "ref", questions[qid]["answer"])
        print("titles before", [p["title"] for p in r00[qid]["hops"][1]["retrieved"]])
        print("titles after", [p["title"] for p in r01[qid]["hops"][1]["retrieved"]])
