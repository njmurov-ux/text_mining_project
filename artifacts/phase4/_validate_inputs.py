import csv
import json
from pathlib import Path

r00 = json.loads(Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
r10 = json.loads(Path("artifacts/phase3b/phase3b_recovery_predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
r01 = json.loads(Path("artifacts/phase4/phase4_r01_predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
print("r00 keys", sorted(r00))
print("r00 hop keys", sorted(r00["hops"][0]))
print("r00 eval", sorted(r00.get("evaluation") or {}))
print("r00 hop0 feature", sorted((r00["hops"][0].get("features_preview") or {})))
print("r00 hop0 gen", sorted(r00["hops"][0]["generation"]))
print("r00 hop0 suff", sorted((r00["hops"][0].get("evidence_sufficiency") or {})))
print("r00 terminated", r00.get("terminated"), "final", r00.get("final_prediction"))
print("r10 hop0 keys", sorted(r10["hops"][0]))
print("r01 keys", sorted(r01))
print("r01 hop1 keys", sorted(r01["hops"][1]) if len(r01["hops"]) > 1 else None)
print("r01 same", r01.get("same_context_as_ordinary"), r01["hops"][1].get("same_context_as_ordinary") if len(r01["hops"]) > 1 else None)
print("r01 eval", r01.get("evaluation"))
print("r01 hop1 rerank", r01["hops"][1].get("rerank_seconds") if len(r01["hops"]) > 1 else None)
print("r01 gen seconds", r01["hops"][0]["generation"].get("seconds"))
print("r01 suff seconds", (r01["hops"][0].get("evidence_sufficiency") or {}).get("seconds"))

validated = next(csv.DictReader(open("artifacts/phase3b/phase3b_validated_annotations.csv", encoding="utf-8")))
print("validated cols", list(validated))
ann = next(csv.DictReader(open("artifacts/phase3b/phase3b_annotations.csv", encoding="utf-8")))
print("ann cols", list(ann))
fail = next(csv.DictReader(open("artifacts/phase3b/phase3b_failure_analysis.csv", encoding="utf-8")))
print("fail cols", list(fail))
manifest = json.loads(Path("artifacts/phase3b/phase3b_run_manifest.json").read_text(encoding="utf-8"))
print("phase3b stats", manifest.get("stats"))

# coverage checks
ids = []
for line in Path("artifacts/phase3b/phase3b_baseline_predictions.jsonl").read_text(encoding="utf-8").splitlines():
    ids.append(json.loads(line)["question_id"])
print("n", len(ids))

labels = {}
for i in range(9):
    for row in json.loads(Path(f"artifacts/phase4/_hop2_packets/labels_{i}.json").read_text(encoding="utf-8")):
        labels[(row["question_id"], row["trajectory"])] = row["label"]
print("recovery labels", len(labels), set(labels.values()))
r10_labels = json.loads(Path("artifacts/phase4/_hop2_packets/r10_ordinary_labels.json").read_text(encoding="utf-8"))
print("r10 labels", len(r10_labels), r10_labels[0].keys())

semantic = {}
for i in range(4):
    for row in json.loads(Path(f"artifacts/phase4/_semantic_packets/labels_{i}.json").read_text(encoding="utf-8")):
        semantic[row["answer_id"]] = row["label"]
print("semantic", len(semantic), set(semantic.values()))

missing_sem = []
missing_hop2 = []
for name, path in [
    ("R00", "artifacts/phase3b/phase3b_baseline_predictions.jsonl"),
    ("R10", "artifacts/phase3b/phase3b_recovery_predictions.jsonl"),
    ("R01", "artifacts/phase4/phase4_r01_predictions.jsonl"),
    ("R11", "artifacts/phase4/phase4_r11_predictions.jsonl"),
]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        final = row.get("final_prediction") or ""
        if row.get("terminated"):
            final = "insufficient evidence"
        answer_id = f"{row['question_id']}::{final}"
        if answer_id not in semantic:
            missing_sem.append((name, answer_id, row.get("final_prediction"), row.get("terminated")))
        if name in {"R01", "R11"} and len(row["hops"]) > 1 and not row.get("same_context_as_ordinary") and not row["hops"][1].get("same_context_as_ordinary"):
            if (row["question_id"], name) not in labels:
                missing_hop2.append((name, row["question_id"]))
        hop0 = row["hops"][0]
        if "sufficiency_logit" not in (hop0.get("features_preview") or {}):
            print("missing logit", name, row["question_id"])
            break
print("missing semantic", len(missing_sem))
print(missing_sem[:12])
print("missing hop2 labels", missing_hop2[:12], "count", len(missing_hop2))
