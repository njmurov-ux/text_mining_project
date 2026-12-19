"""Select candidate qualitative cases from cached Phase 5 results."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
questions = {}
for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    questions[row["id"]] = row

metrics = list(csv.DictReader((ROOT / "phase5_question_metrics.csv").open(encoding="utf-8")))
failures = list(csv.DictReader((ROOT / "phase5_failure_analysis.csv").open(encoding="utf-8")))
by_id = {row["question_id"]: row for row in metrics}

print("P5 gains")
for row in metrics:
    if int(row["P5_em"]) > int(row["P0_em"]):
        q = questions[row["question_id"]]
        print(row["question_id"], "|", q["question"], "| P0", row["P0_answer"], "| P5", row["P5_answer"], "| ref", q["answer"], "|", row["P5_trajectory"])

print("\nP5 losses")
for row in metrics:
    if int(row["P5_em"]) < int(row["P0_em"]):
        q = questions[row["question_id"]]
        print(row["question_id"], "|", q["question"], "| P0", row["P0_answer"], "| P5", row["P5_answer"], "| ref", q["answer"], "|", row["P5_trajectory"])

print("\nRecovered sufficient and correct")
for row in failures:
    if row["transition"] == "insufficient_to_sufficient" and row["final_em_after"] == "1":
        q = questions[row["question_id"]]
        print(row["question_id"], "hop", row["hop"], "|", q["question"], "|", row["ordinary_trajectory"], "->", row["recovered_trajectory"])

print("\nExtraction unrecovered")
shown = 0
for row in failures:
    if row["extraction_type_failure"] == "1" and row["transition"] != "insufficient_to_sufficient":
        q = questions[row["question_id"]]
        print(row["question_id"], "hop", row["hop"], "|", q["question"])
        shown += 1
        if shown >= 5:
            break

print("\nRegression")
for row in failures:
    if row["transition"] == "sufficient_to_insufficient":
        q = questions[row["question_id"]]
        print(row["question_id"], "hop", row["hop"], "|", q["question"], "| EM", row["final_em_before"], "->", row["final_em_after"])
