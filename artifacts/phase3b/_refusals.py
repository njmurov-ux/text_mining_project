import json
from collections import Counter
from pathlib import Path

rows = [json.loads(line) for line in Path("artifacts/phase3/phase3_predictions.jsonl").open(encoding="utf-8") if line.strip()]
long = []
for row in rows:
    if row["stage"] not in {"calibration", "development", "prompt_comparison"}:
        continue
    gen = row["hops"][0]["generation"]
    text = gen.get("parsed_answer") or ""
    if gen.get("answer_state") != "valid" or len(text) > 80 or "passage" in text.lower() or text.strip().lower() in {"unknown", "n/a"}:
        long.append((row["stage"], row["prompt_version"], gen.get("answer_state"), gen.get("truncated"), gen.get("parse_ok"), text[:180]))
print("flagged", len(long))
for item in long[:25]:
    print("---")
    print(item[0], item[1], "state", item[2], "trunc", item[3], "parse", item[4])
    print(item[5])
