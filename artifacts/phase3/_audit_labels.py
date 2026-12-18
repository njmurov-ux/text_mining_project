"""List labels that need a manual check before fitting."""

import json
from collections import Counter
from pathlib import Path

root = Path("artifacts/phase3/_cal_stage_b")
labels = {}
for path in sorted(root.glob("labels_*.json")):
    labels.update(json.loads(path.read_text(encoding="utf-8")))
packets = []
for path in sorted(root.glob("chunk_*.json")):
    packets.extend(json.loads(path.read_text(encoding="utf-8")))
by_id = {item["question_id"]: item for item in packets}
print("n", len(labels), Counter(row["semantic_correctness"] for row in labels.values()))
by_split = Counter()
for item in packets:
    label = labels[item["question_id"]]["semantic_correctness"]
    by_split[(item["dataset"], label)] += 1
print(dict(by_split))
print("\nDISAGREE OR NOT CORRECT")
for item in packets:
    label = labels[item["question_id"]]
    semantic = label["semantic_correctness"]
    em = item["exact_match"] == 1
    if semantic == "correct" and em:
        continue
    print(
        f"{item['dataset']}\t{item['question_id']}\t{item['evidence_sufficiency']}\t{semantic}\t"
        f"{label['grounding']}\tEM {int(em)}\tGOLD={item['gold_answer']!r}\tPRED={item['prediction']!r}"
    )
    print(" ", label["justification"])
