import json
from pathlib import Path

out = Path("artifacts/phase4")
packets = []
seen = set()
for name, trajectory in (("phase4_r01_predictions.jsonl", "R01"), ("phase4_r11_predictions.jsonl", "R11")):
    for line in (out / name).open(encoding="utf-8"):
        row = json.loads(line)
        if not row.get("hop2_recovery_attempted"):
            continue
        hop = row["hops"][1]
        key = (row["question_id"], trajectory)
        if key in seen:
            continue
        seen.add(key)
        packets.append(
            {
                "question_id": row["question_id"],
                "trajectory": trajectory,
                "same_context_as_ordinary": bool(row.get("same_context_as_ordinary")),
                "subquestion": hop["question"],
                "passages": [{"title": item["title"], "text": item["text"]} for item in hop["retrieved"]],
                "passage_ids": [item["global_id"] for item in hop["retrieved"]],
            }
        )

changed = [row for row in packets if not row["same_context_as_ordinary"]]
print("attempted", len(packets), "changed", len(changed), "same", len(packets) - len(changed))
# unique contexts
unique = {}
for row in changed:
    unique.setdefault((row["subquestion"], tuple(row["passage_ids"])), []).append(row["trajectory"] + ":" + row["question_id"])
print("unique changed contexts", len(unique))
dest = out / "_hop2_packets"
dest.mkdir(exist_ok=True)
chunk = []
index = 0
for number, row in enumerate(changed):
    chunk.append(row)
    if len(chunk) == 20 or number == len(changed) - 1:
        (dest / f"chunk_{index}.json").write_text(json.dumps(chunk, indent=2), encoding="utf-8")
        index += 1
        chunk = []
print("chunks", index)
