"""Apply the frozen prompt rule to the provisional comparison labels."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.phase2d import paired_bootstrap
from src.phase3 import apply_prompt_selection

OUT = ROOT / "artifacts" / "phase3"


def main() -> None:
    sheet = {row["question_id"]: row for row in json.loads((OUT / "_stage_b_sheet.json").read_text(encoding="utf-8"))}
    labels = {prompt: {} for prompt in ("reader_v2", "reader_v2_best_effort")}
    with (OUT / "phase3_prompt_annotations.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels[row["prompt_version"]][row["question_id"]] = row
    ids = sorted(sheet)
    summary = {}
    for prompt in labels:
        semantic = []
        operational_coverage = []
        annotated_coverage = []
        factual = []
        unsupported_correct = []
        incorrect_sufficient = []
        incorrect_insufficient = []
        for qid in ids:
            label = labels[prompt][qid]
            item = sheet[qid]
            semantic.append(1.0 if label["semantic_correctness"] == "correct" else 0.0)
            parser_abstained = bool(item["abstain_v2"] if prompt == "reader_v2" else False)
            malformed = bool(item["malformed_v2"] if prompt == "reader_v2" else item["malformed_be"])
            if prompt == "reader_v2_best_effort":
                parser_abstained = False
            operational_coverage.append(0.0 if parser_abstained or malformed else 1.0)
            annotated_coverage.append(0.0 if label["semantic_correctness"] == "abstention" or malformed else 1.0)
            incorrect = label["semantic_correctness"] == "incorrect"
            factual.append(1.0 if incorrect else 0.0)
            unsupported_correct.append(1.0 if label["semantic_correctness"] == "correct" and label["grounding"] == "unsupported" else 0.0)
            incorrect_sufficient.append(1.0 if incorrect and label["evidence_sufficiency"] == "sufficient" else 0.0)
            incorrect_insufficient.append(1.0 if incorrect and label["evidence_sufficiency"] == "insufficient" else 0.0)
        prefix = "v2" if prompt == "reader_v2" else "be"
        summary[prompt] = {
            "coverage": float(sum(operational_coverage) / len(ids)),
            "annotated_coverage": float(sum(annotated_coverage) / len(ids)),
            "semantic_success": float(sum(semantic) / len(ids)),
            "final_exact_match": float(sum(sheet[qid]["final_em_" + ("v2" if prompt == "reader_v2" else "be")] for qid in ids) / len(ids)),
            "hop1_exact_match": float(sum(sheet[qid]["em_" + prefix] for qid in ids) / len(ids)),
            "factual_error_rate": float(sum(factual) / len(ids)),
            "unsupported_but_correct": float(sum(unsupported_correct) / len(ids)),
            "incorrect_despite_sufficient_evidence": float(sum(incorrect_sufficient) / len(ids)),
            "incorrect_with_insufficient_evidence": float(sum(incorrect_insufficient) / len(ids)),
            "semantic_counts": dict(Counter(labels[prompt][qid]["semantic_correctness"] for qid in ids)),
            "grounding_counts": dict(Counter(labels[prompt][qid]["grounding"] for qid in ids)),
        }
    decision_operational = apply_prompt_selection(summary["reader_v2"], summary["reader_v2_best_effort"])
    annotated_inputs = {
        prompt: {
            "coverage": summary[prompt]["annotated_coverage"],
            "semantic_success": summary[prompt]["semantic_success"],
            "final_exact_match": summary[prompt]["final_exact_match"],
        }
        for prompt in summary
    }
    decision_annotated = apply_prompt_selection(annotated_inputs["reader_v2"], annotated_inputs["reader_v2_best_effort"])
    chosen = decision_operational
    chosen["coverage_definition"] = "parser abstention or malformed output"
    chosen["annotated_abstention_sensitivity"] = decision_annotated
    chosen["rates"] = summary
    chosen["labels"] = "provisional_coding_agent"
    # Paired differences: best-effort minus conservative.
    metrics = ["semantic", "final_em", "hop1_em", "hop1_f1", "final_f1"]
    values = {name: ({}, {}) for name in metrics}
    for qid in ids:
        values["semantic"][0][qid] = 1.0 if labels["reader_v2"][qid]["semantic_correctness"] == "correct" else 0.0
        values["semantic"][1][qid] = 1.0 if labels["reader_v2_best_effort"][qid]["semantic_correctness"] == "correct" else 0.0
        values["final_em"][0][qid] = float(sheet[qid]["final_em_v2"])
        values["final_em"][1][qid] = float(sheet[qid]["final_em_be"])
        values["hop1_em"][0][qid] = float(sheet[qid]["em_v2"])
        values["hop1_em"][1][qid] = float(sheet[qid]["em_be"])
        values["hop1_f1"][0][qid] = float(sheet[qid]["f1_v2"])
        values["hop1_f1"][1][qid] = float(sheet[qid]["f1_be"])
        values["final_f1"][0][qid] = float(sheet[qid]["final_f1_v2"])
        values["final_f1"][1][qid] = float(sheet[qid]["final_f1_be"])
    intervals = {
        name: paired_bootstrap(ids, pair[0], pair[1])
        for name, pair in values.items()
    }
    both_hop2 = [
        qid
        for qid in ids
        if sheet[qid]["hop2_attempted_v2"] and sheet[qid]["hop2_attempted_be"]
    ]
    intervals["hop2_support_recall_both_attempted"] = paired_bootstrap(
        both_hop2,
        {qid: float(sheet[qid]["hop2_recall_v2"]) for qid in both_hop2},
        {qid: float(sheet[qid]["hop2_recall_be"]) for qid in both_hop2},
    )
    chosen["paired_bootstrap_best_effort_minus_conservative"] = intervals
    (OUT / "selected_prompt.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision": chosen["decision"],
        "selected": chosen["selected_prompt"],
        "reason": chosen["reason"],
        "semantic": [summary["reader_v2"]["semantic_success"], summary["reader_v2_best_effort"]["semantic_success"]],
        "coverage": [summary["reader_v2"]["coverage"], summary["reader_v2_best_effort"]["coverage"]],
        "annotated_coverage": [summary["reader_v2"]["annotated_coverage"], summary["reader_v2_best_effort"]["annotated_coverage"]],
        "final_em": [summary["reader_v2"]["final_exact_match"], summary["reader_v2_best_effort"]["final_exact_match"]],
        "counts": [summary["reader_v2"]["semantic_counts"], summary["reader_v2_best_effort"]["semantic_counts"]],
        "annotated_decision": decision_annotated["decision"],
        "factual": [summary["reader_v2"]["factual_error_rate"], summary["reader_v2_best_effort"]["factual_error_rate"]],
        "incorrect_sufficient": [summary["reader_v2"]["incorrect_despite_sufficient_evidence"], summary["reader_v2_best_effort"]["incorrect_despite_sufficient_evidence"]],
        "unsupported_correct": [summary["reader_v2"]["unsupported_but_correct"], summary["reader_v2_best_effort"]["unsupported_but_correct"]],
    }, indent=2))


if __name__ == "__main__":
    main()
