"""Attach answers to the Stage A labels. Scores are omitted."""

import json
from collections import Counter
from pathlib import Path

root = Path("artifacts/phase3")
labels = {}
for path in sorted((root / "_cal_stage_a").glob("labels_*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    overlap = set(payload) & set(labels)
    if overlap:
        raise SystemExit(f"overlap {path.name} {len(overlap)}")
    labels.update(payload)
packets = []
for path in sorted((root / "_cal_stage_a").glob("chunk_*.json")):
    packets.extend(json.loads(path.read_text(encoding="utf-8")))
missing = [item["question_id"] for item in packets if item["question_id"] not in labels]
bad = [key for key, value in labels.items() if value[0] not in {"sufficient", "insufficient", "ambiguous"}]
print("labels", len(labels), "packets", len(packets), "missing", len(missing), "bad", bad[:5], Counter(value[0] for value in labels.values()))
rows = [json.loads(line) for line in (root / "phase3_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by_id = {row["question_id"]: row for row in rows if row["stage"] in {"calibration", "development"}}
stage_b = []
for item in packets:
    row = by_id[item["question_id"]]
    hop = row["evaluation"]["hops"][0]
    label, why = labels[item["question_id"]]
    stage_b.append(
        {
            "dataset": item["dataset"],
            "question_id": item["question_id"],
            "subquestion": item["subquestion"],
            "evidence_sufficiency": label,
            "evidence_justification": why,
            "passages": item["passages"],
            "prediction": hop["prediction"],
            "gold_answer": hop["gold"],
            "exact_match": hop["exact_match"],
        }
    )
out = root / "_cal_stage_b"
out.mkdir(exist_ok=True)
for start in range(0, len(stage_b), 50):
    chunk = stage_b[start : start + 50]
    path = out / f"chunk_{start:03d}.json"
    path.write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
    print(path.name, path.stat().st_size)
