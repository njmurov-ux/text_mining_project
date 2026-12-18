import json
data = json.loads(open("artifacts/phase3b/_local_summary.json", encoding="utf-8").read())
cal = data["revised_metrics"]["calibration"]
dev = data["revised_metrics"]["development"]
for split, block in (("cal", cal), ("dev", dev)):
    for name, row in block.items():
        if not isinstance(row, dict) or "auroc" not in row:
            continue
        print(split, name, "n", row.get("n"), "auroc", round(row["auroc"], 3) if row["auroc"] else None, "brier", round(row["brier"], 3), "ap", None if row.get("average_precision_insufficient") is None else round(row["average_precision_insufficient"], 3), "skill", None if row.get("brier_skill_vs_s0") is None else round(row["brier_skill_vs_s0"], 3), "w", None if row.get("weighted_within_fold_auroc") is None else round(row["weighted_within_fold_auroc"], 3))
