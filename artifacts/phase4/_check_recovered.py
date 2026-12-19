import json
from pathlib import Path

wanted = {
    "2hop__144908_351187",
    "2hop__157763_297392",
    "2hop__665127_66282",
    "2hop__756789_61463",
}
labels = {}
for index in range(9):
    for row in json.loads(Path(f"artifacts/phase4/_hop2_packets/labels_{index}.json").read_text(encoding="utf-8")):
        if row["question_id"] in wanted and row["trajectory"] == "R01":
            labels[row["question_id"]] = row
packets = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
for packet in packets:
    if packet["question_id"] in wanted and packet["trajectory"] == "R01":
        print(packet["question_id"], labels[packet["question_id"]]["label"])
        print(labels[packet["question_id"]]["justification"])
        print("Q", packet["subquestion"])
        for passage in packet["passages"]:
            print("-", passage["title"], ":", passage["text"][:320])
        print()
