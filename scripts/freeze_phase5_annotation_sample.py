"""Freeze a held-out annotation subset before any held-out outcomes are inspected."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 20261217
N_SAMPLE = 200


def main() -> None:
    splits = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    ids = list(splits["splits"]["evaluation"]["ids"])
    if len(ids) != 400:
        raise SystemExit("Held-out split does not contain 400 ids.")
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(ids, size=N_SAMPLE, replace=False).tolist())
    out = REPO_ROOT / "artifacts" / "phase5" / "phase5_annotation_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED,
        "n_held_out": 400,
        "n_sample": N_SAMPLE,
        "selection": "numpy Generator(seed).choice without replacement, then sorted",
        "chosen_before_inspecting_held_out_outcomes": True,
        "purpose": "Fallback calibration sample if full R00 annotation is impractical. Full R00 coverage remains preferred.",
        "ids": chosen,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote", out.name, len(chosen))


if __name__ == "__main__":
    main()
