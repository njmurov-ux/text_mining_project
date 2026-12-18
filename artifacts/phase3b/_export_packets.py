import csv
import json
from pathlib import Path

rows = list(csv.DictReader(open("artifacts/phase3b/phase3b_annotation_review.csv", encoding="utf-8")))
evidence = [row for row in rows if row["review_track"] == "evidence"]
packets = []
for row in evidence:
    packets.append(
        {
            "question_id": row["question_id"],
            "subquestion": row["subquestion"],
            "passages": [
                {"title": row[f"passage_{index}_title"], "text": row[f"passage_{index}_text"]}
                for index in (1, 2, 3)
                if row[f"passage_{index}_title"] or row[f"passage_{index}_text"]
            ],
        }
    )
out = Path("artifacts/phase3b/_audit_packets")
out.mkdir(exist_ok=True)
size = (len(packets) + 3) // 4
for index in range(4):
    chunk = packets[index * size : (index + 1) * size]
    (out / f"chunk_{index}.json").write_text(json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
    print(index, len(chunk))
