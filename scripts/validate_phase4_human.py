"""Apply the targeted Phase 4 human review and recalculate affected statistics.

The review sample is enriched with recovery, regression, and disagreement cases.
Agreement on that sample is not an estimate of annotation reliability. The S1
model, the hop-2 intercept, and the 0.5 threshold are not refit here.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json
from src.evaluation import exact_match, token_f1

OUT = REPO_ROOT / "artifacts" / "phase4"
PHASE3B = REPO_ROOT / "artifacts" / "phase3b"
DATASET = Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl")
EVIDENCE_LABELS = ("sufficient", "insufficient", "ambiguous")
SEMANTIC_LABELS = ("correct", "incorrect", "partial_ambiguous", "abstention", "malformed")
OUTDATED_HOP1 = (
    "2hop__180158_92444",
    "2hop__251426_55948",
    "2hop__64129_25092",
    "2hop__752834_90536",
)


def read_csv(path: Path, delimiter: str = ",") -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_trajectories() -> dict[tuple[str, str], dict]:
    rows = {}
    for line in (OUT / "phase4_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row["question_id"], row["trajectory"])] = row
    return rows


def context_key(record: dict, hop: int) -> tuple[str, tuple[str, ...]] | None:
    if len(record["hops"]) < hop:
        return None
    hop_row = record["hops"][hop - 1]
    return hop_row["question"], tuple(passage["global_id"] for passage in hop_row["retrieved"])


def transition_of(before: str, after: str) -> str:
    if before == "insufficient" and after == "sufficient":
        return "recovered"
    if before == "insufficient" and after == "insufficient":
        return "unsuccessful"
    if before == "sufficient" and after == "sufficient":
        return "retained"
    if before == "sufficient" and after == "insufficient":
        return "regressed"
    return "ambiguous_context"


def kappa(left: list[str], right: list[str], labels: tuple[str, ...]) -> float | None:
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    expected = 0.0
    for label in labels:
        expected += (sum(a == label for a in left) / n) * (sum(b == label for b in right) / n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def confusion(left: list[str], right: list[str], labels: tuple[str, ...]) -> dict:
    table = {row: {column: 0 for column in labels} for row in labels}
    for provisional, human in zip(left, right):
        table[provisional][human] += 1
    return table


def main() -> None:
    evidence_review = read_csv(OUT / "phase4_human_evidence_review_completed.csv", delimiter=";")
    semantic_review = read_csv(OUT / "phase4_human_semantic_review_completed.csv", delimiter=";")
    evidence_map = {row["review_id"]: row for row in read_csv(OUT / "phase4_human_evidence_review_map.csv")}
    if len(evidence_review) != 20 or len(semantic_review) != 22:
        raise SystemExit(f"Unexpected review sizes: {len(evidence_review)} evidence, {len(semantic_review)} semantic")

    trajectories = load_trajectories()
    evidence_rows = read_csv(OUT / "phase4_evidence_annotations.csv")
    evidence = {(row["question_id"], row["trajectory"], row["hop"]): row for row in evidence_rows}
    semantic_rows = read_csv(OUT / "phase4_final_answer_annotations.csv")
    semantic = {(row["question_id"], row["final_answer"]): row for row in semantic_rows}

    questions = {}
    for line in DATASET.open(encoding="utf-8"):
        row = json.loads(line)
        questions[row["id"]] = row

    phase3b_source = {
        row["question_id"]: row["label_source"]
        for row in read_csv(PHASE3B / "phase3b_validated_annotations.csv")
        if row["dataset"] == "development" and row["hop"] == "1"
    }

    reviewed_evidence = []
    human_by_context: dict[tuple[str, str, str, tuple[str, ...]], dict] = {}
    for row in evidence_review:
        label = (row.get("human_evidence_label") or "").strip().lower()
        if label not in EVIDENCE_LABELS:
            raise SystemExit(f"Missing evidence label for {row['review_id']}")
        mapped = evidence_map[row["review_id"]]
        record = trajectories[(mapped["question_id"], mapped["trajectory"])]
        key_context = context_key(record, int(mapped["hop"]))
        provisional = evidence[(mapped["question_id"], mapped["trajectory"], mapped["hop"])]["evidence"]
        item = {
            "review_id": row["review_id"],
            "question_id": mapped["question_id"],
            "hop": mapped["hop"],
            "trajectory": mapped["trajectory"],
            "equivalent_trajectories": mapped["equivalent_trajectories"].split(),
            "hop_question": key_context[0],
            "passage_ids": list(key_context[1]),
            "provisional_evidence": provisional,
            "human_evidence": label,
            "human_confidence": (row.get("human_confidence") or "").strip(),
            "human_justification": (row.get("human_justification") or "").strip(),
            "agrees": provisional == label,
            "selection_reason": mapped["selection_reason"],
        }
        reviewed_evidence.append(item)
        human_by_context[(mapped["question_id"], mapped["hop"], key_context[0], key_context[1])] = item

    # If every reviewed ordering of the same passage set received the same human
    # label, that label can be applied to an unreviewed reordering. If the human
    # labels disagree across orderings, only the exact ordering is updated.
    set_labels: dict[tuple[str, str, str, frozenset[str]], set[str]] = {}
    for item in reviewed_evidence:
        key = (item["question_id"], item["hop"], item["hop_question"], frozenset(item["passage_ids"]))
        set_labels.setdefault(key, set()).add(item["human_evidence"])

    validated_evidence = []
    for row in evidence_rows:
        record = trajectories[(row["question_id"], row["trajectory"])]
        hop = int(row["hop"])
        key_context = context_key(record, hop)
        provisional = row["evidence"]
        human = ""
        review_id = ""
        confidence = ""
        justification = ""
        source = "provisional_unreviewed"
        validated = provisional
        if key_context is not None:
            exact = human_by_context.get((row["question_id"], row["hop"], key_context[0], key_context[1]))
            if exact is not None:
                human = exact["human_evidence"]
                review_id = exact["review_id"]
                confidence = exact["human_confidence"]
                justification = exact["human_justification"]
                validated = human
                source = "human_review" if row["trajectory"] == exact["trajectory"] else "propagated_identical_context"
            else:
                set_key = (row["question_id"], row["hop"], key_context[0], frozenset(key_context[1]))
                labels = set_labels.get(set_key)
                if labels and len(labels) == 1:
                    validated = next(iter(labels))
                    human = validated
                    source = "propagated_identical_passage_set"
        if row["hop"] == "1" and row["trajectory"] in {"R00", "R01"} and phase3b_source.get(row["question_id"]) == "human_review":
            if source == "provisional_unreviewed":
                source = "phase3b_human_review"
        validated_evidence.append(
            {
                "question_id": row["question_id"],
                "trajectory": row["trajectory"],
                "hop": row["hop"],
                "hop_question": "" if key_context is None else key_context[0],
                "passage_ids": "" if key_context is None else " ".join(key_context[1]),
                "provisional_evidence": provisional,
                "human_evidence": human,
                "validated_evidence": validated,
                "support_recall_at_3": row["support_recall_at_3"],
                "label_source": source,
                "review_id": review_id,
                "human_confidence": confidence,
                "human_justification": justification,
                "annotation_status": "human_validated" if source != "provisional_unreviewed" else "provisional_unreviewed",
            }
        )

    evidence_lookup = {
        (row["question_id"], row["trajectory"], row["hop"]): row["validated_evidence"]
        for row in validated_evidence
    }

    reviewed_semantic = []
    human_semantic = {}
    for row in semantic_review:
        label = (row.get("human_semantic_label") or "").strip().lower()
        if label not in SEMANTIC_LABELS:
            raise SystemExit(f"Missing semantic label for {row['review_id']}")
        provisional_row = semantic[(row["question_id"], row["generated_answer"])]
        item = {
            "review_id": row["review_id"],
            "question_id": row["question_id"],
            "generated_answer": row["generated_answer"],
            "provisional_semantic": provisional_row["semantic_label"],
            "human_semantic": label,
            "human_confidence": (row.get("human_confidence") or "").strip(),
            "human_justification": (row.get("human_justification") or "").strip(),
            "agrees": provisional_row["semantic_label"] == label,
            "reference_answer": row["reference_answer"],
            "reference_aliases": row.get("reference_aliases") or "",
        }
        reviewed_semantic.append(item)
        human_semantic[(row["question_id"], row["generated_answer"])] = item

    validated_semantic = []
    for row in semantic_rows:
        reviewed = human_semantic.get((row["question_id"], row["final_answer"]))
        validated_semantic.append(
            {
                "answer_id": row["answer_id"],
                "question_id": row["question_id"],
                "question": row["question"],
                "final_answer": row["final_answer"],
                "reference_answer": row["reference_answer"],
                "provisional_semantic": row["semantic_label"],
                "human_semantic": "" if reviewed is None else reviewed["human_semantic"],
                "validated_semantic": row["semantic_label"] if reviewed is None else reviewed["human_semantic"],
                "provisional_justification": row["justification"],
                "human_justification": "" if reviewed is None else reviewed["human_justification"],
                "human_confidence": "" if reviewed is None else reviewed["human_confidence"],
                "review_id": "" if reviewed is None else reviewed["review_id"],
                "exact_match": row["exact_match"],
                "label_source": "provisional_unreviewed" if reviewed is None else "human_review",
                "annotation_status": "provisional_unreviewed" if reviewed is None else "human_validated",
            }
        )
    semantic_lookup = {
        (row["question_id"], row["final_answer"]): row["validated_semantic"]
        for row in validated_semantic
    }

    old_failure = read_csv(OUT / "phase4_failure_analysis.csv")
    old_by_key = {(row["hop"], row["question_id"]): row for row in old_failure}
    question_metrics = read_csv(OUT / "phase4_question_metrics.csv")
    metrics_by_id = {row["question_id"]: row for row in question_metrics}
    decisions = {row["question_id"]: row for row in read_csv(OUT / "phase4_policy_decisions.csv")}
    ids = [row["question_id"] for row in question_metrics]

    failure_rows = []
    for qid in ids:
        before = evidence_lookup[(qid, "R00", "1")]
        after = evidence_lookup[(qid, "R10", "1")]
        support_before = float(evidence[(qid, "R00", "1")]["support_recall_at_3"] or 0)
        old = old_by_key[("1", qid)]
        failure_rows.append(
            {
                "hop": "1",
                "question_id": qid,
                "transition": transition_of(before, after),
                "retrieval_failure": int(before == "insufficient" and support_before == 0),
                "extraction_type_failure": int(before == "insufficient" and support_before == 1),
                "evidence_before": before,
                "evidence_after": after,
                "final_em_change": "",
                "provisional_transition": old["transition"],
                "provisional_evidence_before": old["evidence_before"],
                "provisional_evidence_after": old["evidence_after"],
                "transition_changed": int(old["transition"] != transition_of(before, after) or old["evidence_before"] != before or old["evidence_after"] != after),
                "outdated_first_hop_annotation": int(qid in OUTDATED_HOP1),
            }
        )
        record = trajectories[(qid, "R00")]
        if len(record["hops"]) < 2:
            continue
        before = evidence_lookup[(qid, "R00", "2")]
        after = evidence_lookup[(qid, "R01", "2")]
        support_before = float(evidence[(qid, "R00", "2")]["support_recall_at_3"] or 0)
        old = old_by_key[("2", qid)]
        failure_rows.append(
            {
                "hop": "2",
                "question_id": qid,
                "transition": transition_of(before, after),
                "retrieval_failure": int(before == "insufficient" and support_before == 0),
                "extraction_type_failure": int(before == "insufficient" and support_before == 1),
                "evidence_before": before,
                "evidence_after": after,
                "final_em_change": "",
                "provisional_transition": old["transition"],
                "provisional_evidence_before": old["evidence_before"],
                "provisional_evidence_after": old["evidence_after"],
                "transition_changed": int(
                    old["transition"] != transition_of(before, after)
                    or old["evidence_before"] != before
                    or old["evidence_after"] != after
                ),
                "outdated_first_hop_annotation": 0,
            }
        )

    # The placeholder above left hop-2 final_em_change unset. Fill it from the
    # cached baseline and recovered trajectories.
    for row in failure_rows:
        if row["hop"] != "2":
            continue
        qid = row["question_id"]
        before_em = int(metrics_by_id[qid]["P0_em"])
        # R01 is the paired hop-2 recovery trajectory, not necessarily a policy column.
        after_record = trajectories[(qid, "R01")]
        refs = [questions[qid]["answer"], *(questions[qid].get("answer_aliases") or [])]
        after_answer = after_record.get("final_prediction") or ""
        if after_record.get("terminated"):
            after_answer = "insufficient evidence"
        row["final_em_change"] = str(int(exact_match(after_answer, refs)) - before_em)

    def hop_summary(hop: str) -> dict:
        rows = [row for row in failure_rows if row["hop"] == hop]
        return {
            "n": len(rows),
            "transitions": dict(Counter(row["transition"] for row in rows)),
            "retrieval_failure": {
                "n": sum(int(row["retrieval_failure"]) for row in rows),
                "recovered": sum(int(row["retrieval_failure"]) and row["transition"] == "recovered" for row in rows),
            },
            "extraction_type_failure": {
                "n": sum(int(row["extraction_type_failure"]) for row in rows),
                "recovered": sum(int(row["extraction_type_failure"]) and row["transition"] == "recovered" for row in rows),
            },
            "changed_rows": sum(int(row["transition_changed"]) for row in rows),
        }

    policy_semantic = {}
    for policy in ("P0", "P1", "P3", "P4", "P5"):
        labels = []
        em_miss_correct = 0
        for row in question_metrics:
            label = semantic_lookup[(row["question_id"], row[f"{policy}_answer"])]
            labels.append(label)
            if int(row[f"{policy}_em"]) == 0 and label == "correct":
                em_miss_correct += 1
        policy_semantic[policy] = {
            "semantic_accuracy": sum(label == "correct" for label in labels) / len(labels),
            "semantic_counts": dict(Counter(labels)),
            "em_failures_semantically_correct": em_miss_correct,
        }

    p5_semantic_gains = 0
    p5_semantic_losses = 0
    for row in question_metrics:
        before = semantic_lookup[(row["question_id"], row["P0_answer"])]
        after = semantic_lookup[(row["question_id"], row["P5_answer"])]
        p5_semantic_gains += int(after == "correct" and before != "correct")
        p5_semantic_losses += int(before == "correct" and after != "correct")

    sufficient_interventions = 0
    insufficient_intervened = 0
    insufficient_recovered = 0
    for qid in ids:
        decision = decisions[qid]
        trajectory = metrics_by_id[qid]["P5_trajectory"]
        checks = []
        if int(decision["hop1_intervene_p5"]):
            checks.append((evidence_lookup[(qid, "R00", "1")], evidence_lookup[(qid, trajectory, "1")]))
        if int(decision["hop2_intervene_p5"] or 0):
            parent = "R10" if int(decision["hop1_intervene_p5"]) else "R00"
            checks.append((evidence_lookup[(qid, parent, "2")], evidence_lookup[(qid, trajectory, "2")]))
        for before, after in checks:
            if before == "sufficient":
                sufficient_interventions += 1
            if before == "insufficient":
                insufficient_intervened += 1
                insufficient_recovered += int(after == "sufficient")

    alias_checks = []
    em_mismatches = []
    for row in question_metrics:
        qid = row["question_id"]
        refs = [questions[qid]["answer"], *(questions[qid].get("answer_aliases") or [])]
        for policy in ("P0", "P1", "P3", "P4", "P5"):
            recomputed = int(exact_match(row[f"{policy}_answer"], refs))
            if recomputed != int(row[f"{policy}_em"]):
                em_mismatches.append({"question_id": qid, "policy": policy, "stored": row[f"{policy}_em"], "recomputed": recomputed})
    for item in reviewed_semantic:
        question = questions[item["question_id"]]
        aliases = question.get("answer_aliases") or []
        refs = [question["answer"], *aliases]
        alias_checks.append(
            {
                "question_id": item["question_id"],
                "generated_answer": item["generated_answer"],
                "reference_answer": question["answer"],
                "aliases": aliases,
                "exact_match": int(exact_match(item["generated_answer"], refs)),
                "token_f1": float(token_f1(item["generated_answer"], refs)),
                "matches_primary_only": int(exact_match(item["generated_answer"], [question["answer"]])),
                "human_semantic": item["human_semantic"],
            }
        )

    evidence_provisional = [row["provisional_evidence"] for row in reviewed_evidence]
    evidence_human = [row["human_evidence"] for row in reviewed_evidence]
    semantic_provisional = [row["provisional_semantic"] for row in reviewed_semantic]
    semantic_human = [row["human_semantic"] for row in reviewed_semantic]

    metrics = {
        "review_sample_note": "The review sample is enriched with recovery, regression, reordered-label, and P0/P5 semantic-disagreement cases. Agreement is not a representative estimate of annotation reliability.",
        "model_unchanged": {
            "s1_refit": False,
            "hop2_intercept_reestimated": False,
            "threshold_changed": False,
        },
        "evidence_review": {
            "n": len(reviewed_evidence),
            "agree": sum(row["agrees"] for row in reviewed_evidence),
            "percentage_agreement": sum(row["agrees"] for row in reviewed_evidence) / len(reviewed_evidence),
            "cohens_kappa": kappa(evidence_provisional, evidence_human, EVIDENCE_LABELS),
            "confusion_provisional_by_human": confusion(evidence_provisional, evidence_human, EVIDENCE_LABELS),
            "disagreements": [row for row in reviewed_evidence if not row["agrees"]],
            "justification_anomalies": [
                row for row in reviewed_evidence
                if row["review_id"] == "E062D5D"
            ],
        },
        "semantic_review": {
            "n": len(reviewed_semantic),
            "agree": sum(row["agrees"] for row in reviewed_semantic),
            "percentage_agreement": sum(row["agrees"] for row in reviewed_semantic) / len(reviewed_semantic),
            "cohens_kappa": kappa(semantic_provisional, semantic_human, SEMANTIC_LABELS),
            "confusion_provisional_by_human": confusion(semantic_provisional, semantic_human, SEMANTIC_LABELS),
            "disagreements": [row for row in reviewed_semantic if not row["agrees"]],
        },
        "outdated_first_hop_annotations": [
            {
                "question_id": row["question_id"],
                "provisional_evidence_before": row["provisional_evidence_before"],
                "validated_evidence_before": row["evidence_before"],
                "provisional_transition": row["provisional_transition"],
                "validated_transition": row["transition"],
            }
            for row in failure_rows
            if row["hop"] == "1" and row["outdated_first_hop_annotation"]
        ],
        "hop1_recovery": hop_summary("1"),
        "hop2_paired_recovery": hop_summary("2"),
        "policy_semantic": policy_semantic,
        "p5_effectiveness": {
            "semantic_gains": p5_semantic_gains,
            "semantic_losses": p5_semantic_losses,
            "interventions_on_sufficient_contexts": sufficient_interventions,
            "insufficient_contexts_intervened": insufficient_intervened,
            "insufficient_contexts_recovered": insufficient_recovered,
        },
        "alias_handling": {
            "rule": "Exact match and token F1 use the official answer plus official answer_aliases. A human semantic label of correct does not add an alias.",
            "stored_policy_em_mismatches": em_mismatches,
            "reviewed_answers": alias_checks,
        },
        "held_out_questions_executed": False,
    }

    write_csv(
        OUT / "phase4_evidence_annotations_validated.csv",
        validated_evidence,
        list(validated_evidence[0]),
    )
    write_csv(
        OUT / "phase4_final_answer_annotations_validated.csv",
        validated_semantic,
        list(validated_semantic[0]),
    )
    write_csv(
        OUT / "phase4_failure_analysis_validated.csv",
        failure_rows,
        list(failure_rows[0]),
    )
    dump_json(OUT / "phase4_validation_metrics.json", metrics)
    print("evidence agree", metrics["evidence_review"]["agree"], "/", metrics["evidence_review"]["n"])
    print("semantic agree", metrics["semantic_review"]["agree"], "/", metrics["semantic_review"]["n"])
    print("hop1", metrics["hop1_recovery"])
    print("hop2", metrics["hop2_paired_recovery"])
    print("semantic", {name: policy_semantic[name]["semantic_accuracy"] for name in policy_semantic})
    print("em mismatches", len(em_mismatches))
    print("p5", metrics["p5_effectiveness"])


if __name__ == "__main__":
    main()
