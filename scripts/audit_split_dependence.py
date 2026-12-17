"""Constituent-question overlap among the frozen splits.

Evaluation rows contribute identifiers and normalized sub-question text only.
Their answers are not written to the audit and are not used to choose a method.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json, load_config, resolve_data_dir
from src.data import load_examples_by_ids
from src.evaluation import normalize_answer


def _components(example) -> list[dict]:
    return [
        {
            "source_id": str(step.source_id),
            "normalized_question": normalize_answer(step.question),
            "support_idx": step.paragraph_support_idx,
        }
        for step in example.decomposition
    ]


def main() -> None:
    config = load_config("configs/pilot.yaml")
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    data_dir = resolve_data_dir()
    by_split = {}
    for name, spec in manifest["splits"].items():
        filename = config["dataset"]["train_file"] if spec["source"] == "train" else config["dataset"]["validation_file"]
        found = load_examples_by_ids(data_dir / filename, set(spec["ids"]))
        by_split[name] = [found[question_id] for question_id in spec["ids"]]
    constituents = {
        name: {str(step.source_id) for example in rows for step in example.decomposition} for name, rows in by_split.items()
    }
    evaluation_ids = constituents["evaluation"]
    shared_with_calibration = evaluation_ids & constituents["calibration"]
    shared_with_development = evaluation_ids & constituents["development"]
    shared_with_pilot = evaluation_ids & constituents["pilot"]
    questions_touching = 0
    for example in by_split["evaluation"]:
        ids = {str(step.source_id) for step in example.decomposition}
        if ids & (constituents["calibration"] | constituents["development"] | constituents["pilot"]):
            questions_touching += 1
    within = defaultdict(list)
    for example in by_split["evaluation"]:
        for step in example.decomposition:
            within[str(step.source_id)].append(example.id)
    repeated = {key: value for key, value in within.items() if len(value) > 1}
    parent = {name: {} for name in by_split}
    for name, rows in by_split.items():
        index = {}
        for example in rows:
            for step in example.decomposition:
                index.setdefault(str(step.source_id), set()).add(example.id)
        parent[name] = index
    # Connected groups inside the evaluation split only.
    groups = []
    seen = set()
    neighbors = defaultdict(set)
    for ids in within.values():
        for left in ids:
            neighbors[left].update(other for other in ids if other != left)
    for start in [example.id for example in by_split["evaluation"]]:
        if start in seen:
            continue
        stack = [start]
        group = set()
        while stack:
            node = stack.pop()
            if node in group:
                continue
            group.add(node)
            stack.extend(neighbors[node] - group)
        seen.update(group)
        groups.append(len(group))
    payload = {
        "constituent_id_field": "question_decomposition.id stored as SubQuestion.source_id",
        "id_format_note": "MuSiQue constituent ids are the single-hop source ids embedded in 2hop__id1_id2. They are stable within this release.",
        "unique_constituent_ids": {name: len(values) for name, values in constituents.items()},
        "shared_constituent_ids": {
            "evaluation_calibration": len(shared_with_calibration),
            "evaluation_development": len(shared_with_development),
            "evaluation_pilot": len(shared_with_pilot),
            "calibration_development": len(constituents["calibration"] & constituents["development"]),
            "pilot_calibration": len(constituents["pilot"] & constituents["calibration"]),
            "pilot_development": len(constituents["pilot"] & constituents["development"]),
        },
        "evaluation_questions": len(by_split["evaluation"]),
        "evaluation_questions_sharing_a_constituent_with_pilot_calibration_or_development": questions_touching,
        "evaluation_constituents_repeated_inside_evaluation": len(repeated),
        "evaluation_connected_group_sizes": dict(sorted(Counter_sizes(groups).items())),
        "answers_written": False,
    }
    out = REPO_ROOT / "artifacts" / "metrics" / "split_dependence_audit.json"
    dump_json(out, payload)
    print(json.dumps(payload, indent=2))


def Counter_sizes(groups: list[int]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for size in groups:
        counts[str(size)] = counts.get(str(size), 0) + 1
    return counts


if __name__ == "__main__":
    main()
