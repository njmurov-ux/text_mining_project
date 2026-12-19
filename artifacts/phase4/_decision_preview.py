import csv
import json

from src.phase4 import calibrated_probability, intervene

spec = json.load(open("artifacts/phase4/phase4_model_spec.json", encoding="utf-8"))
delta = spec["hop2_delta"]


def logit(hop):
    return float(hop["features_preview"]["sufficiency_logit"])


def load(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows


base = load("artifacts/phase3b/phase3b_baseline_predictions.jsonl")
rec = load("artifacts/phase3b/phase3b_recovery_predictions.jsonl")
p3_h1 = p5_h1 = 0
p4_h2 = p5_h2 = 0
raw_h1 = s1_rawcut_h2 = 0
for qid, row in base.items():
    p1 = calibrated_probability(spec, logit(row["hops"][0]), 1)
    raw1 = float(row["hops"][0]["evidence_sufficiency"]["score"])
    if intervene(p1):
        p3_h1 += 1
        p5_h1 += 1
    if raw1 < 0.5:
        raw_h1 += 1
    parent = rec[qid] if intervene(p1) else row
    if len(row["hops"]) > 1:
        p2 = calibrated_probability(spec, logit(row["hops"][1]), 2, delta)
        if intervene(p2):
            p4_h2 += 1
    if len(parent["hops"]) > 1:
        p2 = calibrated_probability(spec, logit(parent["hops"][1]), 2, delta)
        p2_plain = calibrated_probability(spec, logit(parent["hops"][1]), 2, 0.0)
        raw2 = float(parent["hops"][1]["evidence_sufficiency"]["score"])
        if intervene(p2):
            p5_h2 += 1
        if intervene(p2_plain):
            s1_rawcut_h2 += 1
print("P3/P5 hop1 interventions", p5_h1)
print("raw hop1 interventions", raw_h1)
print("P4 hop2 interventions", p4_h2)
print("P5 hop2 interventions", p5_h2)
print("unadjusted S1 hop2 interventions on P5 paths", s1_rawcut_h2)
print("R00 hop2", sum(len(row["hops"]) > 1 for row in base.values()))
print("R10 hop2", sum(len(row["hops"]) > 1 for row in rec.values()))
