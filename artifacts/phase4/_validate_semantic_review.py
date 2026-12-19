import csv
from collections import Counter

review = list(csv.DictReader(open("artifacts/phase4/phase4_human_semantic_review.csv", encoding="utf-8")))
metrics = {
    row["question_id"]: row
    for row in csv.DictReader(open("artifacts/phase4/phase4_question_metrics.csv", encoding="utf-8"))
}
print("rows", len(review))
print("cols", list(review[0]))
print("questions", len({row["question_id"] for row in review}))
print("ids unique", len({row["review_id"] for row in review}) == 22)
print("human empty", all(not row["human_semantic_label"] and not row["human_confidence"] and not row["human_justification"] for row in review))
print("counts", Counter(row["question_id"] for row in review))

for qid, count in Counter(row["question_id"] for row in review).items():
    metric = metrics[qid]
    if metric["P0_semantic"] == metric["P5_semantic"]:
        raise SystemExit(f"{qid} does not differ")
    answers = {row["generated_answer"] for row in review if row["question_id"] == qid}
    expected = {metric["P0_answer"], metric["P5_answer"]}
    if answers != expected or count != 2:
        raise SystemExit(f"{qid} answers {answers} expected {expected}")
    sample = next(row for row in review if row["question_id"] == qid)
    if not sample["original_question"] or not sample["reference_answer"]:
        raise SystemExit(f"{qid} missing question or reference")

print("aliases nonempty", sum(1 for row in review if row["reference_aliases"]))
print("ok")
print("first ids", [row["review_id"] for row in review[:5]])
