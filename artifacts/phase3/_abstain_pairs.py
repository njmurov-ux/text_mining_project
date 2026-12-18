import json
from pathlib import Path

rows = [json.loads(line) for line in Path("artifacts/phase3/phase3_predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
by = {}
for row in rows:
    by.setdefault(row["question_id"], {})[row["prompt_version"]] = row
n = 0
for qid, pair in sorted(by.items()):
    left = pair["reader_v2"]
    right = pair["reader_v2_best_effort"]
    if not left["evaluation"]["hops"][0]["abstained"]:
        continue
    n += 1
    gen = right["hops"][0]["generation"]
    print("=" * 20)
    print(qid, "state", gen.get("answer_state"), "parse", gen.get("parse_ok"), "hop2", right["evaluation"]["hop2_attempted"])
    print(gen.get("parsed_answer"))
print("n", n)
