import json
from pathlib import Path

spec = json.loads(Path("artifacts/phase3/phase3_model_spec.json").read_text(encoding="utf-8"))
print("status", spec["fit_status"], "C", spec["regularization_C"], "minority", spec["minority_class_calibration"])
print("counts", spec["calibration_counts"], spec["development_counts"])
for name, block in spec["metrics"].items():
    print(name, "OOF", {k: block["calibration_oof"].get(k) for k in ("n", "n_positive", "n_negative", "auroc", "average_precision", "brier", "log_loss")})
    print("   DEV", {k: block["development"].get(k) for k in ("n", "n_positive", "n_negative", "auroc", "average_precision", "brier", "log_loss")})
print("sensitivity", json.dumps(spec["development_link_sensitivity"], indent=2)[:1500])
for name, block in spec["comparisons_u5_minus_other"].items():
    print(name)
    for split in ("calibration_oof", "development"):
        item = block[split]
        print(" ", split, "brier", item["brier_difference_ci95"], "auroc", item["auroc_difference_ci95"], "excluded", item["auroc_one_class_draws_excluded"])
u5 = spec["model_spec"]["U5"]
print("U5 features", u5["features"])
print("coef", u5["coefficients"], "intercept", u5["intercept"], "converged", u5["converged"], "n_iter", u5["n_iter"])
for name, block in spec["model_spec"].items():
    if name == "U0":
        continue
    print(name, block.get("features"), "converged", block.get("converged"), "coef", block.get("coefficients"))
