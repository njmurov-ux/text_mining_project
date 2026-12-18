"""Collect the Phase 3 numbers into one metrics file."""

import json
from pathlib import Path

root = Path("artifacts/phase3")
spec = json.loads((root / "phase3_model_spec.json").read_text(encoding="utf-8"))
features = json.loads((root / "_feature_quality.json").read_text(encoding="utf-8"))
selection = json.loads((root / "selected_prompt.json").read_text(encoding="utf-8"))
propagation = json.loads((root / "_propagation.json").read_text(encoding="utf-8"))
prompt_runtime = json.loads((root / "phase3_run_manifest.json").read_text(encoding="utf-8"))
generate_runtime = json.loads((root / "phase3_generate_manifest.json").read_text(encoding="utf-8"))
verification = json.loads((root / "phase3_index_verification.json").read_text(encoding="utf-8"))
metrics = {
    "status": "exploratory_provisional_annotations",
    "recommendation": "NO-GO",
    "selected_prompt": selection["selected_prompt"],
    "prompt_selection": {
        "decision": selection["decision"],
        "reason": selection["reason"],
        "coverage_gain_parser": selection["coverage_gain"],
        "semantic_drop": selection["semantic_drop"],
        "final_exact_match_drop": selection["final_exact_match_drop"],
        "annotated_coverage_sensitivity": {
            "decision": selection["annotated_abstention_sensitivity"]["decision"],
            "coverage_gain": selection["annotated_abstention_sensitivity"]["coverage_gain"],
        },
        "rates": selection["rates"],
        "paired_bootstrap_best_effort_minus_conservative": selection["paired_bootstrap_best_effort_minus_conservative"],
    },
    "index_verification": verification,
    "label_counts": {
        "calibration": spec["calibration_counts"],
        "development": spec["development_counts"],
    },
    "feature_quality": features,
    "classifier": {
        "fit_status": spec["fit_status"],
        "reason": spec["reason"],
        "regularization_C": spec["regularization_C"],
        "metrics": spec["metrics"],
        "comparisons_u5_minus_other": spec["comparisons_u5_minus_other"],
        "development_link_sensitivity": spec["development_link_sensitivity"],
        "u5_coefficients": {
            "features": spec["model_spec"]["U5"]["features"],
            "coefficients": spec["model_spec"]["U5"]["coefficients"],
            "intercept": spec["model_spec"]["U5"]["intercept"],
            "converged": spec["model_spec"]["U5"]["converged"],
        },
    },
    "error_propagation": propagation,
    "runtime": {
        "prompt_comparison": prompt_runtime.get("prompt_comparison_runtime"),
        "generate": generate_runtime.get("generate_runtime"),
        "gpu_name": generate_runtime.get("gpu_name"),
        "corpus_id": generate_runtime.get("corpus_id"),
    },
}
(root / "phase3_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("metrics", (root / "phase3_metrics.json").stat().st_size)
