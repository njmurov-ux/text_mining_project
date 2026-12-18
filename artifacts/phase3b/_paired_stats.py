import csv
import json
from pathlib import Path

import numpy as np

from src.phase2d import constituent_ids_from_question_id
from src.phase3 import connected_group_ids, grouped_resample_indices

def load(path):
    return {json.loads(line)["question_id"]: json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()}

base = load("artifacts/phase3b/phase3b_baseline_predictions.jsonl")
rec = load("artifacts/phase3b/phase3b_recovery_predictions.jsonl")
ids = list(base)
groups = connected_group_ids(ids)
spec = json.loads(Path("artifacts/phase3b/phase3b_model_spec.json").read_text(encoding="utf-8"))["development_fit"]["S1"]
mean, scale = spec["scaler_mean"][0], spec["scaler_scale"][0]
coef, intercept = spec["coefficients"][0], spec["intercept"]

def s1(row):
    logit = row["hops"][0]["features_preview"]["sufficiency_logit"]
    z = (logit - mean) / scale
    return 1 / (1 + np.exp(-(intercept + coef * z)))

scores = {qid: s1(row) for qid, row in base.items()}
order = sorted(ids, key=lambda qid: scores[qid])
lowest = set(order[:20])

def metric(row, key):
    return float(row["evaluation"][key])

keys = ["hop1_exact_match", "hop1_token_f1", "hop1_support_recall_at_3", "final_exact_match", "final_token_f1", "hop1_abstained_or_unusable"]
rng = np.random.default_rng(20261217)
group_labels = [groups[qid] for qid in ids]
summary = {}
for key in keys:
    diff = np.array([metric(rec[qid], key) - metric(base[qid], key) for qid in ids])
    draws = []
    for _ in range(5000):
        take = grouped_resample_indices(group_labels, rng)
        draws.append(float(diff[take].mean()))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    summary[key] = {"mean_change": float(diff.mean()), "ci95": [float(lo), float(hi)], "improved": int((diff > 0).sum()), "regressed": int((diff < 0).sum())}

low_diff = np.array([metric(rec[qid], "final_exact_match") - metric(base[qid], "final_exact_match") for qid in ids if qid in lowest])
all_diff = np.array([metric(rec[qid], "final_exact_match") - metric(base[qid], "final_exact_match") for qid in ids])
support_gain = 0
support_miss = 0
for qid in ids:
    if metric(base[qid], "hop1_support_recall_at_3") == 0:
        support_miss += 1
        support_gain += int(metric(rec[qid], "hop1_support_recall_at_3") == 1)
summary["selective_final_em"] = {
    "lowest_20_mean_change": float(low_diff.mean()),
    "lowest_20_improved": int((low_diff > 0).sum()),
    "lowest_20_regressed": int((low_diff < 0).sum()),
    "all_mean_change": float(all_diff.mean()),
    "support_missing_baseline": support_miss,
    "support_recovered": support_gain,
}
print(json.dumps(summary, indent=2))
