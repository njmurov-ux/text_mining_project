"""Merge provisional Phase 5 annotations and write the required CSV files."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKETS = REPO / "artifacts" / "phase5" / "_annotation_packets"
OUT = REPO / "artifacts" / "phase5"
EVIDENCE_LABELS = {"sufficient", "insufficient", "ambiguous"}
SEMANTIC_LABELS = {"correct", "incorrect", "partial_ambiguous", "abstention", "malformed"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    evidence_packets = load(PACKETS / "evidence_packets.json")
    answer_packets = load(PACKETS / "answer_packets.json")
    evidence_labels = []
    for index in range(16):
        evidence_labels.extend(load(PACKETS / f"evidence_labels_chunk_{index}.json"))
    answer_labels = []
    for index in range(8):
        answer_labels.extend(load(PACKETS / f"answer_labels_chunk_{index}.json"))

    evidence_by_key = {}
    for row in evidence_labels:
        if row["label"] not in EVIDENCE_LABELS:
            raise SystemExit(f"Bad evidence label {row}")
        if row["context_key"] in evidence_by_key:
            raise SystemExit(f"Duplicate evidence key {row['context_key']}")
        evidence_by_key[row["context_key"]] = row
    missing_evidence = [row["context_key"] for row in evidence_packets if row["context_key"] not in evidence_by_key]
    extra_evidence = sorted(set(evidence_by_key) - {row["context_key"] for row in evidence_packets})
    if missing_evidence or extra_evidence or len(evidence_labels) != len(evidence_packets):
        raise SystemExit(f"Evidence coverage failed missing={len(missing_evidence)} extra={len(extra_evidence)}")

    answer_by_id = {}
    for row in answer_labels:
        label = row.get("semantic_label") or row.get("label")
        if label not in SEMANTIC_LABELS:
            raise SystemExit(f"Bad semantic label {row}")
        row["semantic_label"] = label
        if row["answer_id"] in answer_by_id:
            raise SystemExit(f"Duplicate answer {row['answer_id']}")
        answer_by_id[row["answer_id"]] = row
    missing_answers = [row["answer_id"] for row in answer_packets if row["answer_id"] not in answer_by_id]
    if missing_answers or len(answer_labels) != len(answer_packets):
        raise SystemExit(f"Answer coverage failed missing={len(missing_answers)}")

    packet_by_key = {row["context_key"]: row for row in evidence_packets}
    with (OUT / "phase5_evidence_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "context_key",
                "question_id",
                "hop",
                "question",
                "evidence",
                "justification",
                "reason",
                "annotation_status",
                "provenance",
            ],
        )
        writer.writeheader()
        for packet in evidence_packets:
            label = evidence_by_key[packet["context_key"]]
            writer.writerow(
                {
                    "context_key": packet["context_key"],
                    "question_id": packet["question_id"],
                    "hop": packet["hop"],
                    "question": packet["question"],
                    "evidence": label["label"],
                    "justification": label.get("justification") or "",
                    "reason": packet["reason"],
                    "annotation_status": "provisional",
                    "provenance": label.get("provenance") or "coding_agent_provisional",
                }
            )

    packet_by_answer = {row["answer_id"]: row for row in answer_packets}
    with (OUT / "phase5_final_answer_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "answer_id",
                "question_id",
                "question",
                "final_answer",
                "reference_answer",
                "semantic_label",
                "justification",
                "annotation_status",
                "provenance",
            ],
        )
        writer.writeheader()
        for packet in answer_packets:
            label = answer_by_id[packet["answer_id"]]
            writer.writerow(
                {
                    "answer_id": packet["answer_id"],
                    "question_id": packet["question_id"],
                    "question": packet["question"],
                    "final_answer": packet["final_answer"],
                    "reference_answer": packet["reference_answer"],
                    "semantic_label": label["semantic_label"],
                    "justification": label.get("justification") or "",
                    "annotation_status": "provisional",
                    "provenance": label.get("provenance") or "coding_agent_provisional",
                }
            )

    print("evidence", len(evidence_packets), dict(Counter(row["label"] for row in evidence_labels)))
    print("answers", len(answer_packets), dict(Counter(row["semantic_label"] for row in answer_by_id.values())))
    print("r00", sum(1 for row in evidence_packets if row["reason"] == "r00_calibration"))
    print("MERGE_OK")


if __name__ == "__main__":
    main()
