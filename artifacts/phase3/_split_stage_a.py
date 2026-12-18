"""Split Stage A packets into readable chunks of 10 questions."""

import json
from pathlib import Path

src = Path(__file__).with_name("_stage_a_packets.json")
packets = json.loads(src.read_text(encoding="utf-8"))
out = Path(__file__).with_name("_stage_a_chunks")
out.mkdir(exist_ok=True)
for start in range(0, len(packets), 10):
    chunk = packets[start : start + 10]
    path = out / f"chunk_{start:03d}.json"
    path.write_text(json.dumps(chunk, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path.name, path.stat().st_size)
