import json
from pathlib import Path

packets = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
for packet in packets:
    if packet["question_id"] == "2hop__157763_297392":
        print(packet["trajectory"], [p["title"] for p in packet["passages"]])
        for passage in packet["passages"]:
            if "Kumasi" in passage["text"] or "Ashanti" in passage["text"]:
                print(passage["title"], passage["text"][:500])
        print()
