"""Stage A packets for calibration and development. No answers or scores."""

import json
from collections import Counter
from pathlib import Path

root = Path("artifacts/phase3")
rows = [json.loads(line) for line in (root / "phase3_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
counts = Counter((row["stage"], row["prompt_version"]) for row in rows)
print(dict(counts))
ids = [row["question_id"] for row in rows if row["stage"] in {"calibration", "development"}]
print("unique", len(set(ids)), "rows", len(ids))
banned = set(json.loads(Path("artifacts/manifests/splits_v1.json").read_text(encoding="utf-8"))["splits"]["evaluation"]["ids"])
print("held_out_overlap", len(set(ids) & banned))
packets = []
for row in rows:
    if row["stage"] not in {"calibration", "development"}:
        continue
    hop = row["hops"][0]
    packets.append(
        {
            "dataset": row["stage"],
            "question_id": row["question_id"],
            "subquestion": hop["question"],
            "passages": [{"title": item.get("title") or "", "text": item.get("text") or ""} for item in hop["retrieved"][:3]],
        }
    )
out = root / "_cal_stage_a"
out.mkdir(exist_ok=True)
for start in range(0, len(packets), 50):
    chunk = packets[start : start + 50]
    path = out / f"chunk_{start:03d}.json"
    path.write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
    print(path.name, path.stat().st_size, chunk[0]["dataset"], chunk[-1]["dataset"])
