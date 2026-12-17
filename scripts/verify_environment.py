"""Report the runtime that an experiment would actually use."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import cli_args, configure_cache_env, dump_json, environment_report, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--quant-smoke", action="store_true")
    args = parser.parse_args(cli_args())
    configure_cache_env()
    report = environment_report()
    if args.quant_smoke:
        config = load_config(args.config)
        from src.generation import quant_smoke

        reader_cfg = config["reader"]
        try:
            report["quantized_inference"] = quant_smoke(
                reader_cfg["model_id"],
                reader_cfg.get("revision"),
                reader_cfg["quantization"],
            )
        except Exception as exc:
            report["quantized_inference"] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
    destination = REPO_ROOT / "artifacts" / "metrics" / "environment_report.json"
    dump_json(destination, report)
    print(f"Wrote {destination}")
    gpus = report["gpus"] or [{"name": "none"}]
    print("Python", report["dependencies"].get("python"))
    print("Torch", report["dependencies"].get("torch"), "CUDA", report["dependencies"].get("cuda_compiled"))
    print("GPUs", gpus)
    ram = report["ram_bytes"]
    if ram.get("total"):
        print(f"RAM total GiB {ram['total'] / 2**30:.2f} available GiB {ram['available'] / 2**30:.2f}")
    print("Dataset", report["dataset_files_present"])
    print("Quantized inference", report["quantized_inference"]["status"])


if __name__ == "__main__":
    main()
