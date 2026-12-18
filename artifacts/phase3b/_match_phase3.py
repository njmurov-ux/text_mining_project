import json
from pathlib import Path

phase3 = {}
for line in Path("artifacts/phase3/phase3_predictions.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    if row.get("stage") == "development" and row.get("prompt_version") == "reader_v2_best_effort":
        hop = row["hops"][0]
        phase3[row["question_id"]] = {
            "ids": [item["global_id"] for item in hop["retrieved"]],
            "question": hop["question"],
            "yes": hop["evidence_sufficiency"]["yes_logprob"],
            "no": hop["evidence_sufficiency"]["no_logprob"],
        }
mismatch = 0
logit_mismatch = 0
for line in Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    hop = row["hops"][0]
    prior = phase3[row["question_id"]]
    ids = [item["global_id"] for item in hop["retrieved"]]
    if ids != prior["ids"] or hop["question"] != prior["question"]:
        mismatch += 1
    if abs(hop["evidence_sufficiency"]["yes_logprob"] - prior["yes"]) > 1e-6 or abs(hop["evidence_sufficiency"]["no_logprob"] - prior["no"]) > 1e-6:
        logit_mismatch += 1
print("id mismatches", mismatch, "logit mismatches", logit_mismatch, "n", len(phase3))
