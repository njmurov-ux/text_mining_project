import csv
import json
from pathlib import Path

original = {
    row["question_id"]: row
    for row in csv.DictReader(open("artifacts/phase3/phase3_annotations.csv", encoding="utf-8"))
    if row["dataset"] in {"calibration", "development"} and row["prompt_version"] == "reader_v2_best_effort"
}
audit = {}
for path in Path("artifacts/phase3b/_audit_packets").glob("labels_*.json"):
    for row in json.loads(path.read_text(encoding="utf-8")):
        audit[row["question_id"]] = row
out = []
for qid, row in sorted(audit.items()):
    old = original[qid]["evidence_sufficiency"]
    if old == row["label"]:
        continue
    out.append(
        {
            "question_id": qid,
            "dataset": original[qid]["dataset"],
            "subquestion": original[qid]["subquestion"],
            "original": old,
            "revised": row["label"],
            "new_justification": row.get("justification"),
            "old_justification": original[qid]["evidence_justification"],
        }
    )
Path("artifacts/phase3b/_label_changes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(len(out))
