"""Extract Stage A packets and automatic prompt metrics.

Stage A packets contain the rendered subquestion and the passages shown to
the reader. They do not contain the prediction, the reference answer, or
uncertainty scores.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "artifacts" / "phase3" / "phase3_predictions.jsonl"
OUT = ROOT / "artifacts" / "phase3"


def main() -> None:
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {}
    for row in rows:
        by_key.setdefault(row["question_id"], {})[row["prompt_version"]] = row
    ids = sorted(by_key)
    mismatched = []
    packets = []
    for question_id in ids:
        pair = by_key[question_id]
        left = pair["reader_v2"]["hops"][0]
        right = pair["reader_v2_best_effort"]["hops"][0]
        left_ids = left["dense_ids"][:3]
        right_ids = right["dense_ids"][:3]
        if left_ids != right_ids or left["question"] != right["question"]:
            mismatched.append(question_id)
        passages = []
        for item in left["retrieved"][:3]:
            passages.append({"title": item.get("title") or "", "text": item.get("text") or ""})
        packets.append({"question_id": question_id, "subquestion": left["question"], "passages": passages})

    def rate(prompt: str, field: str) -> float:
        values = [by_key[qid][prompt]["evaluation"][field] for qid in ids]
        return float(sum(values) / len(values))

    summary = {"n_rows": len(rows), "n_questions": len(ids), "passage_mismatches": mismatched}
    for prompt in ("reader_v2", "reader_v2_best_effort"):
        abstained = 0
        malformed = 0
        hop2 = []
        hop2_n = 0
        states = Counter()
        for qid in ids:
            row = by_key[qid][prompt]
            hop = row["evaluation"]["hops"][0]
            if hop["abstained"]:
                abstained += 1
            if hop["malformed"]:
                malformed += 1
            states[row.get("termination_reason") or "completed"] += 1
            if row["evaluation"]["hop2_attempted"]:
                hop2.append(row["evaluation"]["hop2_support_recall_at_3"])
                hop2_n += 1
        summary[prompt] = {
            "hop1_exact_match": rate(prompt, "hop1_exact_match"),
            "hop1_token_f1": rate(prompt, "hop1_token_f1"),
            "final_exact_match": rate(prompt, "final_exact_match"),
            "final_token_f1": rate(prompt, "final_token_f1"),
            "abstention_rate": abstained / len(ids),
            "malformed_rate": malformed / len(ids),
            "coverage": 1.0 - (abstained + malformed) / len(ids),
            "hop2_attempted": hop2_n,
            "hop2_support_recall_at_3": None if not hop2 else float(sum(hop2) / len(hop2)),
            "termination": dict(states),
        }
    (OUT / "_stage_a_packets.json").write_text(json.dumps(packets, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "_prompt_automatic.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chars = [sum(len(item["text"]) for item in packet["passages"]) for packet in packets]
    print(json.dumps({k: summary[k] if k in summary else None for k in ("n_rows", "n_questions")}, indent=2))
    print("chars", min(chars), int(sum(chars) / len(chars)), max(chars), sum(chars))
    print("mismatches", len(mismatched))


if __name__ == "__main__":
    main()
