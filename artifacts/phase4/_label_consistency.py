import json
from collections import defaultdict
from pathlib import Path

packets = []
labels = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
    labels += json.loads(Path(f"artifacts/phase4/_hop2_packets/labels_{index}.json").read_text(encoding="utf-8"))

by_context = defaultdict(list)
for packet, label in zip(packets, labels):
    key = (packet["subquestion"], tuple(packet["passage_ids"]))
    by_context[key].append((packet["question_id"], packet["trajectory"], label["label"]))

conflicts = 0
for key, rows in by_context.items():
    if len({row[2] for row in rows}) > 1:
        conflicts += 1
        print("conflict", rows)
print("conflicts", conflicts)

for packet, label in zip(packets, labels):
    if packet["question_id"] in {"2hop__103706_52230", "2hop__72949_62561"}:
        print(packet["trajectory"], packet["question_id"], label["label"])
