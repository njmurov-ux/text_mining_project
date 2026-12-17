"""Scan MuSiQue-Ans, write the dataset profile, and freeze the split manifest."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import cli_args, configure_cache_env, dump_json, file_sha256, load_config, resolve_data_dir
from src.data import build_manifest, load_examples_by_ids, representative_examples, scan_split
from src.dataset_report import render_dataset_analysis, render_examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--force", action="store_true", help="Replace an existing split manifest.")
    args = parser.parse_args(cli_args())
    configure_cache_env()
    config = load_config(args.config)
    data_dir = resolve_data_dir(config.get("paths", {}).get("data_dir") if isinstance(config.get("paths"), dict) else None)
    train_path = data_dir / config["dataset"]["train_file"]
    validation_path = data_dir / config["dataset"]["validation_file"]
    if not train_path.exists() or not validation_path.exists():
        raise SystemExit(
            f"MuSiQue files were not found in {data_dir}. "
            "Download musique_ans_v1.0_train.jsonl and musique_ans_v1.0_dev.jsonl into that directory."
        )
    manifest_path = REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json"
    if manifest_path.exists() and not args.force:
        print(f"Manifest already exists at {manifest_path}. Refusing to rewrite it.")
        return
    print("Scanning train...")
    train_refs, train_stats = scan_split(train_path, "train")
    print(f"Eligible train questions: {len(train_refs)}")
    print("Scanning validation...")
    validation_refs, validation_stats = scan_split(validation_path, "validation")
    print(f"Eligible validation questions: {len(validation_refs)}")
    sizes = {name: int(count) for name, count in config["splits"].items()}
    dataset = {
        "repo": config["dataset"]["repo"],
        "revision": config["dataset"]["revision"],
        "license": config["dataset"]["license"],
        "train_sha256": file_sha256(train_path),
        "validation_sha256": file_sha256(validation_path),
        "train_file": train_path.name,
        "validation_file": validation_path.name,
    }
    manifest = build_manifest(train_refs, validation_refs, sizes, int(config["seed"]), dataset)
    id_blob = "\n".join(question_id for split in manifest["splits"].values() for question_id in split["ids"])
    manifest["id_list_sha256"] = hashlib.sha256(id_blob.encode("utf-8")).hexdigest()
    dump_json(manifest_path, manifest)
    stats = {"dataset": dataset, "train": train_stats, "validation": validation_stats, "seed": config["seed"]}
    stats_path = REPO_ROOT / "artifacts" / "metrics" / "dataset_statistics.json"
    dump_json(stats_path, stats)
    analysis_path = REPO_ROOT / "research" / "dataset_analysis.md"
    analysis_path.write_text(render_dataset_analysis(stats, manifest), encoding="utf-8")
    pilot_ids = set(manifest["splits"]["pilot"]["ids"])
    pilot_examples = load_examples_by_ids(train_path, pilot_ids)
    ordered = [pilot_examples[question_id] for question_id in manifest["splits"]["pilot"]["ids"]]
    examples = representative_examples(ordered, limit_per_type=1)
    examples_path = REPO_ROOT / "artifacts" / "tables" / "representative_examples.json"
    dump_json(examples_path, examples)
    (REPO_ROOT / "artifacts" / "tables" / "representative_examples.md").write_text(
        render_examples(examples), encoding="utf-8"
    )
    print(f"Wrote {manifest_path}")
    print(f"Wrote {stats_path}")
    print(f"Wrote {analysis_path}")


if __name__ == "__main__":
    main()
