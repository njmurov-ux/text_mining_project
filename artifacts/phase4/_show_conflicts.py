import json
from pathlib import Path

wanted = {
    "2hop__80508_313216",
    "2hop__104387_58554",
    "2hop__656795_55584",
    "2hop__131380_555599",
    "2hop__92702_731379",
}
packets = []
labels = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
    labels += json.loads(Path(f"artifacts/phase4/_hop2_packets/labels_{index}.json").read_text(encoding="utf-8"))
seen = set()
for packet, label in zip(packets, labels):
    if packet["question_id"] not in wanted:
        continue
    print(packet["trajectory"], packet["question_id"], label["label"], label["justification"][:160])
    key = packet["question_id"]
    if key in seen:
        continue
    seen.add(key)
    print("Q:", packet["subquestion"])
    for passage in packet["passages"]:
        print("-", passage["title"], ":", passage["text"][:280])
    print()
