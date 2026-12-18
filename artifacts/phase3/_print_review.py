import json
from pathlib import Path

rows = json.loads(Path("artifacts/phase3/_stage_b_sheet.json").read_text(encoding="utf-8"))


def show(title, selected):
    print("\n====", title, len(selected))
    for row in selected:
        print(
            f"{row['question_id']}\t{row['evidence']}\tEM {row['em_v2']}/{row['em_be']}\t"
            f"GOLD={row['gold']!r}\tV2={row['pred_v2']!r}\tBE={row['pred_be']!r}"
        )
        print(f"  Q: {row['subquestion']}")


both = [row for row in rows if row["em_v2"] == 1 and row["em_be"] == 1]
show("BOTH EM, evidence not sufficient", [row for row in both if row["evidence"] != "sufficient"])
show("NOT BOTH EM", [row for row in rows if not (row["em_v2"] == 1 and row["em_be"] == 1)])
