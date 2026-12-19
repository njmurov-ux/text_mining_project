"""Split Phase 5 annotation packets into fixed chunks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "phase5" / "_annotation_packets"


def split(name: str, n_chunks: int) -> None:
    rows = json.loads((ROOT / name).read_text(encoding="utf-8"))
    size = (len(rows) + n_chunks - 1) // n_chunks
    for index in range(n_chunks):
        chunk = rows[index * size : (index + 1) * size]
        path = ROOT / f"{name.replace('.json', '')}_chunk_{index}.json"
        path.write_text(json.dumps(chunk, indent=2), encoding="utf-8")
        print(path.name, len(chunk))


if __name__ == "__main__":
    split("evidence_packets.json", 16)
    split("answer_packets.json", 8)
