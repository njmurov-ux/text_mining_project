"""Print a compact join of the completed Phase 5 human review."""

from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "phase5"
LABELS = {"sufficient", "insufficient", "ambiguous"}


def read_csv(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig")
    first = raw.splitlines()[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def main() -> None:
    completed = read_csv(OUT / "phase5_human_evidence_review_completed.csv")
    key = {row["review_id"]: row for row in read_csv(OUT / "phase5_human_evidence_review_key.csv")}
    notes = {row["context_key"]: row for row in read_csv(OUT / "phase5_evidence_annotations.csv")}
    print("n_completed", len(completed))
    print("fields", list(completed[0].keys()) if completed else [])
    missing = []
    bad = []
    for row in completed:
        review_id = (row.get("review_id") or "").strip()
        label = (row.get("human_evidence_label") or "").strip().lower()
        if review_id not in key:
            missing.append(review_id)
            continue
        if label not in LABELS:
            bad.append((review_id, row.get("human_evidence_label")))
        mapped = key[review_id]
        note = notes[mapped["context_key"]]
        agree = "AGREE" if label == mapped["provisional_evidence_label"] else "DISAGREE"
        print("=" * 80)
        print(
            review_id,
            "hop",
            mapped["hop"],
            "prov",
            mapped["provisional_evidence_label"],
            "human",
            label,
            "conf",
            (row.get("human_confidence") or "").strip(),
            agree,
        )
        print("Q:", (row.get("hop_question") or "").strip())
        print("human_answer:", (row.get("human_answer") or "").strip())
        print("human_justification:", (row.get("human_justification") or "").strip())
        print("provisional_justification:", (note.get("justification") or "").strip())
        print("provisional_reason:", (note.get("reason") or "").strip())
    print("missing_ids", missing)
    print("bad_labels", bad)
    print("key_ids_not_in_completed", sorted(set(key) - {row["review_id"].strip() for row in completed}))


if __name__ == "__main__":
    main()
