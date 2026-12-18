"""Build a Stage B review sheet. Uncertainty scores are omitted."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
rows = [json.loads(line) for line in (root / "artifacts/phase3/phase3_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
labels = json.loads((root / "artifacts/phase3/_stage_a_labels.json").read_text(encoding="utf-8"))
by = {}
for row in rows:
    by.setdefault(row["question_id"], {})[row["prompt_version"]] = row

lines = []
for qid in sorted(by):
    left = by[qid]["reader_v2"]
    right = by[qid]["reader_v2_best_effort"]
    ev = left["evaluation"]["hops"][0]
    bev = right["evaluation"]["hops"][0]
    lines.append(
        {
            "question_id": qid,
            "subquestion": left["hops"][0]["question"],
            "evidence": labels[qid][0],
            "gold": ev["gold"],
            "pred_v2": ev["prediction"],
            "pred_be": bev["prediction"],
            "em_v2": ev["exact_match"],
            "em_be": bev["exact_match"],
            "f1_v2": round(ev["token_f1"], 3),
            "f1_be": round(bev["token_f1"], 3),
            "abstain_v2": ev["abstained"],
            "malformed_v2": ev["malformed"],
            "malformed_be": bev["malformed"],
            "same_prediction": ev["prediction"] == bev["prediction"],
            "final_v2": left["final_prediction"],
            "final_be": right["final_prediction"],
            "final_em_v2": left["evaluation"]["final_exact_match"],
            "final_em_be": right["evaluation"]["final_exact_match"],
            "final_f1_v2": round(left["evaluation"]["final_token_f1"], 3),
            "final_f1_be": round(right["evaluation"]["final_token_f1"], 3),
            "hop2_attempted_v2": left["evaluation"]["hop2_attempted"],
            "hop2_attempted_be": right["evaluation"]["hop2_attempted"],
            "hop2_recall_v2": left["evaluation"]["hop2_support_recall_at_3"],
            "hop2_recall_be": right["evaluation"]["hop2_support_recall_at_3"],
            "hop2_pred_v2": None if not left["evaluation"]["hop2_attempted"] else left["evaluation"]["hops"][1]["prediction"],
            "hop2_pred_be": None if not right["evaluation"]["hop2_attempted"] else right["evaluation"]["hops"][1]["prediction"],
            "hop2_gold": None if not left["evaluation"]["hop2_attempted"] and not right["evaluation"]["hop2_attempted"] else (left["evaluation"]["hops"][1]["gold"] if left["evaluation"]["hop2_attempted"] else right["evaluation"]["hops"][1]["gold"]),
            "gold_aliases_final": None,
        }
    )

out = root / "artifacts/phase3/_stage_b_sheet.json"
out.write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding="utf-8")
differ = [row for row in lines if not row["same_prediction"]]
non_em = [row for row in lines if row["em_v2"] != 1 or row["em_be"] != 1]
print("differ", len(differ), "non_em_either", len(non_em), "both_em", sum(row["em_v2"] == 1 and row["em_be"] == 1 for row in lines))
