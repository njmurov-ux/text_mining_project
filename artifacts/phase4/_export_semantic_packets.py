import json
from pathlib import Path

def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows

sources = {
    "R00": load("artifacts/phase3b/phase3b_baseline_predictions.jsonl"),
    "R10": load("artifacts/phase3b/phase3b_recovery_predictions.jsonl"),
    "R01": load("artifacts/phase4/phase4_r01_predictions.jsonl"),
    "R11": load("artifacts/phase4/phase4_r11_predictions.jsonl"),
}
# Question text and reference answers come from the saved evaluation gold only after
# the unique answers are collected. The packet itself will include the original
# question and the reference, because semantic judging needs both. It will not
# include the trajectory name.
questions = {}
import csv
# Original questions are not in the trajectory. Load them from MuSiQue train.
for line in open(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl", encoding="utf-8"):
    row = json.loads(line)
    if row["id"] in sources["R00"]:
        questions[row["id"]] = row

unique = {}
for trajectory, rows in sources.items():
    for qid, row in rows.items():
        answer = row.get("final_prediction") or ""
        key = (qid, answer)
        unique.setdefault(key, {"question_id": qid, "final_answer": answer, "trajectories": []})
        unique[key]["trajectories"].append(trajectory)

packets = []
for item in unique.values():
    example = questions[item["question_id"]]
    packets.append(
        {
            "answer_id": f"{item['question_id']}::{item['final_answer']}",
            "question_id": item["question_id"],
            "question": example["question"],
            "final_answer": item["final_answer"],
            "reference_answer": example["answer"],
            "reference_aliases": example.get("answer_aliases") or [],
        }
    )
packets.sort(key=lambda row: (row["question_id"], row["final_answer"]))
dest = Path("artifacts/phase4/_semantic_packets")
dest.mkdir(exist_ok=True)
(dest / "answers.json").write_text(json.dumps(packets, indent=2), encoding="utf-8")
print("unique answers", len(packets))
# keep trajectory map separately so the annotator file stays free of conditions
mapping = [
    {"answer_id": f"{item['question_id']}::{item['final_answer']}", "trajectories": item["trajectories"]}
    for item in unique.values()
]
(dest / "answer_trajectories.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
