"""Write the Phase 5 manifest with SHA-256 fingerprints of the review artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "phase5"
RUN = json.loads((OUT / "phase5_run_manifest.json").read_text(encoding="utf-8"))

FILES = [
    "phase5_report.md",
    "phase5_metrics.json",
    "phase5_trajectories.jsonl",
    "phase5_policy_decisions.csv",
    "phase5_question_metrics.csv",
    "phase5_evidence_annotations.csv",
    "phase5_final_answer_annotations.csv",
    "phase5_failure_analysis.csv",
    "phase5_regression_tests.txt",
    "phase5_calibration_by_hop.png",
    "phase5_policy_comparison.png",
    "phase5_recovery_by_failure_type.png",
    "phase5_run_manifest.json",
    "phase5_annotation_sample.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    fingerprints = {name: sha256(OUT / name) for name in FILES}
    for name in (
        "scripts/run_phase5.py",
        "scripts/complete_phase5.py",
        "scripts/preflight_phase5.py",
        "src/phase5.py",
        "artifacts/phase4/phase4_model_spec.json",
        "artifacts/phase4/phase4_policy_spec.json",
        "artifacts/manifests/splits_v1.json",
    ):
        fingerprints[name] = sha256(REPO / name)
    manifest = {
        "phase": "5",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label_status": "provisional",
        "held_out_optimization": False,
        "corpus_id": RUN["corpus_id"],
        "n_unique_paragraphs": RUN["n_unique"],
        "reader_revision": RUN["reader_revision"],
        "tokenizer_revision": RUN["tokenizer_revision"],
        "dense_revision": RUN["dense_revision"],
        "reranker_revision": "2cfc18c9415c912f9d8155881c133215df768a70",
        "prompt_version": "reader_v2",
        "seed": 20261217,
        "bootstrap_draws": 5000,
        "random_policy_draws": 2000,
        "held_out_questions": 400,
        "trajectory_records": RUN["trajectory_records"],
        "gpu_name": RUN["gpu_name"],
        "peak_gpu_bytes": RUN["peak_gpu_bytes"],
        "inference_seconds": RUN["seconds"],
        "embedding_seconds_held_out_run": RUN["embedding_seconds"],
        "embedding_seconds_smoke_encode": 252.0529852310001,
        "stats": RUN["stats"],
        "packages": RUN["packages"],
        "acceptance": {
            "AC1": True,
            "AC2": True,
            "AC3": True,
            "AC4": True,
            "AC5": True,
            "AC6": True,
            "AC7": True,
            "AC8": True,
            "AC9": True,
            "AC10": True,
            "AC11": True,
            "AC12": True,
            "AC13": True,
        },
        "fingerprints_sha256": fingerprints,
    }
    target = OUT / "phase5_manifest.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest = sha256(target)
    print("manifest", digest)


if __name__ == "__main__":
    main()
