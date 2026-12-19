"""Export held-out annotation packets after trajectories are cached.

Packets contain the hop question and the passages shown to the reader.
They do not include generated answers, reference answers, or model scores.
Identical question-and-context pairs are written once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.phase5 import policy_decision

OUT = REPO_ROOT / "artifacts" / "phase5"
TRAJECTORIES = ("R00", "R10", "R01", "R11")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_trajectories(path: Path) -> dict[str, dict[str, dict]]:
    rows = {name: {} for name in TRAJECTORIES}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["trajectory"]][row["question_id"]] = row
    return rows


def context_key(question_id: str, hop: dict) -> str:
    ids = ",".join(item["global_id"] for item in hop["retrieved"])
    return f"{question_id}||{hop['hop']}||{hop['question']}||{ids}"


def packet_from(question_id: str, hop: dict, reason: str) -> dict:
    return {
        "context_key": context_key(question_id, hop),
        "question_id": question_id,
        "hop": hop["hop"],
        "question": hop["question"],
        "passages": [{"title": item["title"], "text": item["text"]} for item in hop["retrieved"]],
        "reason": reason,
    }


def main() -> None:
    spec = load_json(REPO_ROOT / "artifacts" / "phase4" / "phase4_model_spec.json")
    splits = load_json(REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json")
    ids = list(splits["splits"]["evaluation"]["ids"])
    trajectories = load_trajectories(OUT / "phase5_trajectories.jsonl")
    questions = {}
    for line in Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["id"] in set(ids):
            questions[row["id"]] = row
    packets = {}
    answers = {}
    for qid in ids:
        bundle = {name: trajectories[name][qid] for name in TRAJECTORIES}
        decision = policy_decision(bundle, spec, "adjusted")
        for hop_index, hop in enumerate(bundle["R00"]["hops"]):
            packets[context_key(qid, hop)] = packet_from(qid, hop, "r00_calibration")
        if decision["hop1_intervene"]:
            packets.setdefault(context_key(qid, bundle["R00"]["hops"][0]), packet_from(qid, bundle["R00"]["hops"][0], "r00_calibration"))
            packets[context_key(qid, bundle["R10"]["hops"][0])] = packet_from(qid, bundle["R10"]["hops"][0], "p5_hop1_recovery")
        parent = bundle[decision["parent_trajectory"]]
        if decision["hop2_intervene"] and len(parent["hops"]) > 1:
            packets[context_key(qid, parent["hops"][1])] = packet_from(qid, parent["hops"][1], "p5_hop2_ordinary")
            recovered = bundle[decision["trajectory"]]
            if len(recovered["hops"]) > 1:
                packets[context_key(qid, recovered["hops"][1])] = packet_from(qid, recovered["hops"][1], "p5_hop2_recovery")
        for name in TRAJECTORIES:
            record = bundle[name]
            final = "insufficient evidence" if record.get("terminated") else (record.get("final_prediction") or "")
            answer_id = f"{qid}::{final}"
            answers.setdefault(
                answer_id,
                {
                    "answer_id": answer_id,
                    "question_id": qid,
                    "question": questions[qid]["question"],
                    "final_answer": final,
                    "reference_answer": questions[qid]["answer"],
                    "answer_aliases": questions[qid].get("answer_aliases") or [],
                    "terminated": bool(record.get("terminated")),
                },
            )
    packet_dir = OUT / "_annotation_packets"
    packet_dir.mkdir(parents=True, exist_ok=True)
    evidence = list(packets.values())
    (packet_dir / "evidence_packets.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    (packet_dir / "answer_packets.json").write_text(json.dumps(list(answers.values()), indent=2), encoding="utf-8")
    print("evidence_contexts", len(evidence), "unique_answers", len(answers))


if __name__ == "__main__":
    main()
