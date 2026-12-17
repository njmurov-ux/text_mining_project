"""Re-score the original pilot predictions without generating new answers.

The original JSONL is read and left unchanged. Corrected scores are written to
artifacts/metrics/phase2b_rescore.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import dump_json, load_config, resolve_data_dir
from src.data import load_examples_by_ids
from src.evaluation import is_abstention
from src.pipeline import score_trajectory, usable_answer


def main() -> None:
    config = load_config("configs/pilot.yaml")
    manifest = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    data_dir = resolve_data_dir()
    ids = set(manifest["splits"]["pilot"]["ids"])
    examples = load_examples_by_ids(data_dir / config["dataset"]["train_file"], ids)
    source = REPO_ROOT / "artifacts" / "predictions" / "pilot_reader_v1_for_subject_v1.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    changes = []
    by_system = {}
    for row in rows:
        example = examples[row["question_id"]]
        trajectory = dict(row["trajectory"])
        trajectory.setdefault("final_prediction", None)
        if row["system"] == "sequential":
            state = usable_answer(trajectory["hops"][0]["generation"])
            if state != "valid":
                trajectory["hops"] = [trajectory["hops"][0]]
                trajectory["terminated"] = True
                trajectory["termination_reason"] = f"hop1_{state}"
                trajectory["skipped_hops"] = [2]
                trajectory["second_hop_attempted"] = False
                trajectory["final_prediction"] = "insufficient evidence"
            else:
                trajectory["terminated"] = False
                trajectory["second_hop_attempted"] = True
                trajectory["skipped_hops"] = []
                trajectory["final_prediction"] = trajectory["hops"][-1]["generation"]["parsed_answer"]
        else:
            trajectory["second_hop_attempted"] = any(hop.get("hop") == 2 for hop in trajectory["hops"])
            trajectory["final_prediction"] = trajectory["hops"][-1]["generation"]["parsed_answer"]
        corrected = score_trajectory(example, trajectory, depth=3)
        old = row["scores"]
        alias_changed = corrected["final_exact_match"] != old["final_exact_match"]
        if alias_changed or corrected.get("terminated"):
            changes.append(
                {
                    "question_id": row["question_id"],
                    "system": row["system"],
                    "old_final_em": old["final_exact_match"],
                    "new_final_em": corrected["final_exact_match"],
                    "terminated": corrected["terminated"],
                    "termination_reason": corrected["termination_reason"],
                    "old_prediction": old["hops"][-1]["prediction"],
                    "new_final_prediction": corrected["final_prediction"],
                }
            )
        bucket = by_system.setdefault(row["system"], [])
        bucket.append(corrected)
    summary = {}
    for system, scored in by_system.items():
        n = len(scored)
        summary[system] = {
            "n": n,
            "final_em": sum(row["final_exact_match"] for row in scored) / n,
            "final_f1": sum(row["final_token_f1"] for row in scored) / n,
            "abstentions": sum(row["final_abstained"] for row in scored),
            "terminated": sum(row["terminated"] for row in scored),
            "second_hop_attempted": sum(row["second_hop_attempted"] for row in scored),
        }
        if system == "sequential":
            hop1 = [row["hops"][0] for row in scored]
            summary[system]["hop1_em"] = sum(row["exact_match"] for row in hop1) / n
            summary[system]["hop1_abstained"] = sum(is_abstention(row["prediction"]) for row in hop1)
            attempted = [row for row in scored if row["second_hop_attempted"]]
            summary[system]["hop2_support_recall_given_attempt"] = (
                sum(row["hops"][1]["support_recall"] for row in attempted) / len(attempted) if attempted else None
            )
    payload = {
        "source_predictions": str(source.relative_to(REPO_ROOT)),
        "source_unchanged": True,
        "n_records": len(rows),
        "systems": summary,
        "changed_rows": changes,
        "n_changed_final_em": sum(row["old_final_em"] != row["new_final_em"] for row in changes),
        "termination_reasons": dict(Counter(row["termination_reason"] for row in changes if row["terminated"])),
    }
    out = REPO_ROOT / "artifacts" / "metrics" / "phase2b_rescore.json"
    dump_json(out, payload)
    print(json.dumps(summary, indent=2))
    print("final EM changes", payload["n_changed_final_em"], "terminations", payload["termination_reasons"])


if __name__ == "__main__":
    main()
