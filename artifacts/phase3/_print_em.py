import json
from pathlib import Path

rows = json.loads(Path("artifacts/phase3/_stage_b_sheet.json").read_text(encoding="utf-8"))
print("BOTH EM sufficient")
for row in rows:
    if row["em_v2"] == 1 and row["em_be"] == 1 and row["evidence"] == "sufficient":
        print(f"{row['question_id']}\t{row['gold']}")
