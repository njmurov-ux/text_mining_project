import json
import platform
import sys
import zipfile
from pathlib import Path

import numpy
import sklearn

root = Path("artifacts/phase3b")
run = json.loads((root / "phase3b_run_manifest.json").read_text(encoding="utf-8"))
manifest = {
    "phase": "3b",
    "recommendation": "CONDITIONAL GO",
    "label_status": "provisional_coding_agent",
    "researcher_review_pending": True,
    "corpus_id": run["corpus_id"],
    "n_unique_paragraphs": run["n_unique"],
    "reader_revision": run["reader_revision"],
    "reader_prompt": "reader_v2",
    "dense_revision": run["dense_revision"],
    "reranker_id": "BAAI/bge-reranker-base",
    "reranker_revision": "2cfc18c9415c912f9d8155881c133215df768a70",
    "reranker_device": "cpu",
    "reranker_fine_tuned": False,
    "seed": 20261217,
    "bootstrap_draws": 5000,
    "held_out_questions_executed": False,
    "phase4_executed": False,
    "phase5_executed": False,
    "runtime_seconds": run["seconds"],
    "embedding_seconds": run["embedding_seconds"],
    "rerank_seconds": run["stats"]["rerank_seconds"],
    "reader_seconds": run["stats"]["reader_seconds"],
    "gpu_name": run["gpu_name"],
    "peak_gpu_bytes": run["peak_gpu_bytes"],
    "local_python": sys.version.split()[0],
    "local_platform": platform.platform(),
    "numpy": numpy.__version__,
    "sklearn": sklearn.__version__,
    "acceptance": {
        "AC1_splits_and_corpus_preserved": True,
        "AC2_annotation_audit_and_provenance": True,
        "AC3_classifiers_reproducible": True,
        "AC4_cv_and_baseline_corrected": True,
        "AC5_conservative_reader_and_tests": True,
        "AC6_discrimination_calibration_bootstrap": True,
        "AC7_hop2_generalization": True,
        "AC8_paired_recovery": True,
        "AC9_recovery_and_failure_types": True,
        "AC10_output_files": True,
        "AC11_no_later_phase": True,
    },
}
(root / "phase3b_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
names = [
    "phase3b_report.md",
    "phase3b_metrics.json",
    "phase3b_annotation_review.csv",
    "phase3b_annotations.csv",
    "phase3b_features.csv",
    "phase3b_classifier_predictions.csv",
    "phase3b_model_spec.json",
    "phase3b_baseline_predictions.jsonl",
    "phase3b_recovery_predictions.jsonl",
    "phase3b_failure_analysis.csv",
    "phase3b_manifest.json",
    "phase3b_calibration_curve.png",
    "phase3b_recovery_analysis.png",
]
archive_path = root / "phase3b_results.zip"
with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in names:
        archive.write(root / name, name)
print(archive_path.stat().st_size)
for name in names:
    print(name, (root / name).stat().st_size)
