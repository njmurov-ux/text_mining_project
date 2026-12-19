"""Confirm held-out ids live in the validation file. Does not print answers."""

import json
from pathlib import Path

splits = json.loads(Path("artifacts/manifests/splits_v1.json").read_text(encoding="utf-8"))
held = set(splits["splits"]["evaluation"]["ids"])
dev = set(splits["splits"]["development"]["ids"])


def ids_in(path: Path) -> set[str]:
    found = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                found.add(json.loads(line)["id"])
    return found


train = ids_in(Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl"))
validation = ids_in(Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl"))
print("held_out", len(held))
print("held_in_train", len(held & train))
print("held_in_validation", len(held & validation))
print("development_in_train", len(dev & train))
print("evaluation_source", splits["splits"]["evaluation"].get("source"))
