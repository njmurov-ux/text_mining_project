"""Package the Phase 3 review files. Embeddings stay out of the zip."""

import zipfile
from pathlib import Path

root = Path("artifacts/phase3")
dest = root / "phase3_artifacts.zip"
names = [
    "phase3_report.md",
    "phase3_metrics.json",
    "phase3_predictions.jsonl",
    "phase3_annotations.csv",
    "phase3_features.csv",
    "phase3_classifier_predictions.csv",
    "phase3_model_spec.json",
    "phase3_manifest.json",
    "phase3_feature_ablation.png",
    "phase3_calibration_curve.png",
    "phase3_risk_coverage.png",
    "phase3_review_queue.csv",
]
with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in names:
        path = root / name
        if not path.exists() or path.stat().st_size == 0:
            raise SystemExit(f"missing {name}")
        archive.write(path, name)
print(dest.stat().st_size)
print("predictions", sum(1 for _ in (root / "phase3_predictions.jsonl").open(encoding="utf-8")))
