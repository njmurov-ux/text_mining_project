import json
from pathlib import Path

out = Path("artifacts/phase3b/_new_packets")
out.mkdir(exist_ok=True)

def packets(path, hop_index, skip_same=False):
    rows = []
    for line in Path(path).open(encoding="utf-8"):
        row = json.loads(line)
        if hop_index >= len(row["hops"]):
            continue
        hop = row["hops"][hop_index]
        if skip_same and hop.get("same_context_as_baseline"):
            continue
        rows.append(
            {
                "question_id": row["question_id"],
                "hop": hop_index + 1,
                "subquestion": hop["question"],
                "passages": [{"title": item["title"], "text": item["text"]} for item in hop["retrieved"][:3]],
            }
        )
    return rows

def dump(name, rows):
    size = (len(rows) + 1) // 2
    for index, chunk in enumerate((rows[:size], rows[size:])):
        path = out / f"{name}_{index}.json"
        path.write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
        print(name, index, len(chunk))

dump("hop2", packets("artifacts/phase3b/phase3b_baseline_predictions.jsonl", 1))
dump("recovery", packets("artifacts/phase3b/phase3b_recovery_predictions.jsonl", 0, skip_same=True))
