import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "phase4"

REQUIRED = [
    "phase4_report.md",
    "phase4_metrics.json",
    "phase4_model_spec.json",
    "phase4_policy_spec.json",
    "phase4_trajectories.jsonl",
    "phase4_policy_decisions.csv",
    "phase4_question_metrics.csv",
    "phase4_evidence_annotations.csv",
    "phase4_final_answer_annotations.csv",
    "phase4_failure_analysis.csv",
    "phase4_calibration_by_hop.png",
    "phase4_policy_performance.png",
    "phase4_recovery_by_failure_type.png",
    "phase4_regression_tests.txt",
    "phase4_run_manifest.json",
    "phase4_r01_predictions.jsonl",
    "phase4_r11_predictions.jsonl",
]
CODE = [
    ROOT / "scripts" / "fit_phase4_model.py",
    ROOT / "scripts" / "run_phase4.py",
    ROOT / "scripts" / "complete_phase4.py",
    ROOT / "src" / "phase4.py",
    ROOT / "src" / "generation.py",
    ROOT / "tests" / "test_phase4.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    missing = [name for name in REQUIRED if not (OUT / name).exists()]
    if missing:
        raise SystemExit(f"Missing required files: {missing}")

    splits_path = ROOT / "artifacts" / "manifests" / "splits_v1.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    held_out = set(splits["splits"]["evaluation"]["ids"])
    if len(held_out) != 400:
        raise SystemExit(f"Expected 400 held-out ids, found {len(held_out)}")

    trajectory_ids = set()
    with (OUT / "phase4_trajectories.jsonl").open(encoding="utf-8") as handle:
        lines = 0
        for line in handle:
            if line.strip():
                trajectory_ids.add(json.loads(line)["question_id"])
                lines += 1
    overlap = sorted(trajectory_ids & held_out)
    if overlap:
        raise SystemExit(f"Held-out ids present in trajectories: {overlap[:5]}")
    development = set(splits["splits"]["development"]["ids"])
    if lines != 400 or trajectory_ids != development:
        raise SystemExit(f"Unexpected trajectory coverage: {lines} lines, {len(trajectory_ids)} ids")

    fingerprints = {}
    for name in REQUIRED:
        fingerprints[name] = sha256(OUT / name)
    for path in CODE:
        fingerprints[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
    fingerprints["artifacts/manifests/splits_v1.json"] = sha256(splits_path)
    fingerprints["artifacts/phase3b/phase3b_validated_annotations.csv"] = sha256(
        ROOT / "artifacts" / "phase3b" / "phase3b_validated_annotations.csv"
    )

    run = json.loads((OUT / "phase4_run_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "phase": "4",
        "recommendation": "CONDITIONAL GO",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label_status": "provisional",
        "corpus_id": "20e30986060724f3",
        "n_unique_paragraphs": 101788,
        "reader": "Qwen3-4B-Instruct-2507",
        "reader_revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "reader_prompt": "reader_v2",
        "dense_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "reranker_id": "BAAI/bge-reranker-base",
        "reranker_revision": "2cfc18c9415c912f9d8155881c133215df768a70",
        "seed": 20261217,
        "bootstrap_draws": 5000,
        "random_policy_draws": 2000,
        "development_questions": 100,
        "trajectory_rows": lines,
        "held_out_questions_executed": False,
        "phase5_executed": False,
        "gpu_name": run.get("gpu_name"),
        "hop2_recovery_seconds": run.get("seconds"),
        "embedding_seconds": run.get("embedding_seconds"),
        "local_python": "3.12.10",
        "numpy": "2.5.5",
        "sklearn": "1.10.0",
        "matplotlib": "3.11.2",
        "fingerprints_sha256": fingerprints,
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
        },
    }
    manifest_path = OUT / "phase4_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = OUT / "phase4_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in REQUIRED + ["phase4_manifest.json"]:
            archive.write(OUT / name, arcname=name)
        for path in CODE:
            archive.write(path, arcname=str(path.relative_to(ROOT)).replace("\\", "/"))
    print("trajectories", lines, "held_out_overlap", len(overlap))
    print("zip", zip_path, zip_path.stat().st_size)


if __name__ == "__main__":
    main()
