"""Verify the blinded Phase 5 human-review sample against the held-out artifacts."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase3 import connected_group_ids

OUT = REPO_ROOT / "artifacts" / "phase5"
REVIEW = OUT / "phase5_human_evidence_review.csv"
KEY = OUT / "phase5_human_evidence_review_key.csv"
FORBIDDEN_REVIEW_COLUMNS = {
    "question_id",
    "group_id",
    "context_key",
    "trajectory",
    "provisional_evidence_label",
    "raw_probability",
    "s1_probability",
    "s1_adjusted_probability",
    "justification",
    "gold",
    "prediction",
    "support_global_id",
    "recovered",
}
EXPECTED = {
    (1, "sufficient"): (255, 12),
    (1, "insufficient"): (88, 12),
    (1, "ambiguous"): (57, 6),
    (2, "sufficient"): (139, 12),
    (2, "insufficient"): (131, 12),
    (2, "ambiguous"): (47, 6),
}


def context_key(question_id: str, hop: dict) -> str:
    ids = ",".join(item["global_id"] for item in hop["retrieved"])
    return f"{question_id}||{hop['hop']}||{hop['question']}||{ids}"


def load_original_questions() -> dict[str, str]:
    splits = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    wanted = set(splits["splits"]["evaluation"]["ids"])
    questions = {}
    path = Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in wanted:
                questions[row["id"]] = row["question"]
    return questions


def main() -> None:
    with REVIEW.open(encoding="utf-8-sig", newline="") as handle:
        review_rows = list(csv.DictReader(handle))
        review_fields = list(review_rows[0].keys()) if review_rows else []
    with KEY.open(encoding="utf-8", newline="") as handle:
        key_rows = list(csv.DictReader(handle))

    problems = []
    if len(review_rows) != 60 or len(key_rows) != 60:
        problems.append(f"row counts review={len(review_rows)} key={len(key_rows)}")
    if [row["review_id"] for row in review_rows] != [row["review_id"] for row in key_rows]:
        problems.append("review_id order differs between review and key files")
    if len({row["review_id"] for row in review_rows}) != 60:
        problems.append("review_id values are not unique")
    leaked = FORBIDDEN_REVIEW_COLUMNS.intersection(review_fields)
    if leaked:
        problems.append(f"review file exposes columns {sorted(leaked)}")
    for row in review_rows:
        if any(row[field] for field in ("human_answer", "human_evidence_label", "human_confidence", "human_justification")):
            problems.append(f"{row['review_id']} has a filled human field")
        if row["hop"] not in {"1", "2"}:
            problems.append(f"{row['review_id']} has unexpected hop {row['hop']}")

    trajectories = {}
    for line in (OUT / "phase5_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["trajectory"] == "R00":
                trajectories[record["question_id"]] = record
    labels = {}
    with (OUT / "phase5_evidence_annotations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            labels[row["context_key"]] = row
    policy = {}
    with (OUT / "phase5_policy_decisions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            policy[row["question_id"]] = row
    groups = connected_group_ids(list(trajectories))
    originals = load_original_questions()

    hop1 = hop2 = 0
    reached_hop2 = set()
    for question_id, record in trajectories.items():
        hops = {hop["hop"]: hop for hop in record["hops"]}
        if 1 in hops:
            hop1 += 1
        if 2 in hops:
            hop2 += 1
            reached_hop2.add(question_id)
    if hop1 != 400 or hop2 != 317:
        problems.append(f"R00 hop counts hop1={hop1} hop2={hop2}")

    stratum_counts = Counter()
    original_question_leaks = []
    reader_truncated = 0
    max_passage_chars = 0
    for review, key in zip(review_rows, key_rows):
        question_id = key["question_id"]
        record = trajectories[question_id]
        hop = next(item for item in record["hops"] if int(item["hop"]) == int(key["hop"]))
        expected_key = context_key(question_id, hop)
        if key["context_key"] != expected_key:
            problems.append(f"{key['review_id']} context_key mismatch")
        if int(key["hop"]) == 2 and question_id not in reached_hop2:
            problems.append(f"{key['review_id']} hop-2 context was not reached under R00")
        if key["trajectory"] != "R00":
            problems.append(f"{key['review_id']} trajectory is not R00")
        if key["group_id"] != groups[question_id] or key["group_id"] != policy[question_id]["group_id"]:
            problems.append(f"{key['review_id']} group_id mismatch")
        label = labels[expected_key]["evidence"]
        if key["provisional_evidence_label"] != label:
            problems.append(f"{key['review_id']} provisional label mismatch")
        stratum = (int(key["hop"]), label)
        stratum_counts[stratum] += 1
        population, sample = EXPECTED[stratum]
        if int(key["stratum_population_size"]) != population or int(key["stratum_sample_size"]) != sample:
            problems.append(f"{key['review_id']} stratum sizes mismatch")
        if abs(float(key["sampling_weight"]) - population / sample) > 1e-12:
            problems.append(f"{key['review_id']} sampling weight mismatch")
        raw = float(hop["evidence_sufficiency"]["score"])
        if abs(float(key["raw_probability"]) - raw) > 1e-15:
            problems.append(f"{key['review_id']} raw probability mismatch")
        if int(key["hop"]) == 1:
            if abs(float(key["s1_probability"]) - float(policy[question_id]["hop1_s1"])) > 1e-12:
                problems.append(f"{key['review_id']} hop-1 S1 mismatch")
            if key["s1_adjusted_probability"] != "":
                problems.append(f"{key['review_id']} hop-1 adjusted probability should be blank")
        else:
            if key["s1_adjusted_probability"] == "":
                problems.append(f"{key['review_id']} hop-2 adjusted probability missing")
            parent_is_r00 = policy[question_id]["p5_parent"] == "R00"
            if parent_is_r00:
                if abs(float(key["s1_probability"]) - float(policy[question_id]["hop2_s1"])) > 1e-12:
                    problems.append(f"{key['review_id']} hop-2 S1 mismatch")
                if abs(float(key["s1_adjusted_probability"]) - float(policy[question_id]["hop2_s1_adjusted"])) > 1e-12:
                    problems.append(f"{key['review_id']} hop-2 adjusted mismatch")
        if review["hop_question"] != hop["question"]:
            problems.append(f"{key['review_id']} hop question mismatch")
        for index, passage in enumerate(hop["retrieved"], start=1):
            if review[f"passage_{index}_title"] != passage["title"] or review[f"passage_{index}_text"] != passage["text"]:
                problems.append(f"{key['review_id']} passage {index} mismatch")
            max_passage_chars = max(max_passage_chars, len(passage["text"]))
        if (hop.get("generation") or {}).get("passages_truncated"):
            reader_truncated += 1
        original = originals.get(question_id, "")
        blob = "\n".join(review.values())
        if question_id in blob:
            problems.append(f"{key['review_id']} review text contains question_id")
        if original and original != hop["question"] and original in blob:
            original_question_leaks.append(key["review_id"])
        for forbidden in (label, key["raw_probability"], key["s1_probability"]):
            if forbidden and forbidden in {review["human_evidence_label"], review["hop_question"]}:
                problems.append(f"{key['review_id']} forbidden value landed in a reviewer field")

    if dict(stratum_counts) != {key: sample for key, (_, sample) in EXPECTED.items()}:
        problems.append(f"sample stratum counts {dict(stratum_counts)}")
    if original_question_leaks:
        problems.append(f"original multi-hop question leaked into {original_question_leaks}")

    print("review_rows", len(review_rows))
    print("strata", dict(stratum_counts))
    print("reader_truncated_among_sample", reader_truncated)
    print("max_passage_chars", max_passage_chars)
    print("original_questions_loaded", len(originals))
    if problems:
        print("VERIFY_FAILED")
        for item in problems:
            print(item)
        raise SystemExit(1)
    print("VERIFY_OK")


if __name__ == "__main__":
    main()
