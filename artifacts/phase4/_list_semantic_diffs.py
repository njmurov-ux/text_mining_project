import csv

rows = list(csv.DictReader(open("artifacts/phase4/phase4_question_metrics.csv", encoding="utf-8")))
diffs = [row for row in rows if row["P0_semantic"] != row["P5_semantic"]]
print("n", len(diffs))
for row in diffs:
    same = row["P0_answer"] == row["P5_answer"]
    print(row["question_id"], row["P0_semantic"], "->", row["P5_semantic"], "same_answer", same)
    print("  P0:", row["P0_answer"][:120])
    print("  P5:", row["P5_answer"][:120])
