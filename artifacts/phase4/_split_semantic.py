import json
from pathlib import Path

rows = json.loads(Path("artifacts/phase4/_semantic_packets/answers.json").read_text(encoding="utf-8"))
dest = Path("artifacts/phase4/_semantic_packets")
for index in range(0, len(rows), 35):
    chunk = rows[index:index + 35]
    (dest / f"chunk_{index // 35}.json").write_text(json.dumps(chunk, indent=2), encoding="utf-8")
    print(index // 35, len(chunk))
