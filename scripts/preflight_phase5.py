"""Local Phase 5 preflight. Does not run held-out inference."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import exact_match
from src.phase3b import bridge_usability
from src.phase5 import policy_decision, random_budget

OUT = REPO_ROOT / "artifacts" / "phase5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    splits = json.loads((REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
    calibration = set(splits["splits"]["calibration"]["ids"])
    development = set(splits["splits"]["development"]["ids"])
    held_out = set(splits["splits"]["evaluation"]["ids"])
    checks = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": passed, "detail": detail})
        if not passed:
            raise SystemExit(f"Preflight failed: {name}: {detail}")

    record("split_sizes", len(calibration) == 300 and len(development) == 100 and len(held_out) == 400, "300/100/400")
    record(
        "splits_disjoint",
        not (calibration & development or calibration & held_out or development & held_out),
        "calibration, development, and held-out ids are disjoint",
    )

    manifest = json.loads((REPO_ROOT / "artifacts" / "phase4" / "phase4_manifest.json").read_text(encoding="utf-8"))
    model_path = REPO_ROOT / "artifacts" / "phase4" / "phase4_model_spec.json"
    policy_path = REPO_ROOT / "artifacts" / "phase4" / "phase4_policy_spec.json"
    record(
        "splits_fingerprint",
        sha256(REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json") == manifest["fingerprints_sha256"]["artifacts/manifests/splits_v1.json"],
        sha256(REPO_ROOT / "artifacts" / "manifests" / "splits_v1.json"),
    )
    record("corpus_id", manifest["corpus_id"] == "20e30986060724f3", manifest["corpus_id"])
    record("n_unique", manifest["n_unique_paragraphs"] == 101788, str(manifest["n_unique_paragraphs"]))
    record(
        "model_spec_fingerprint",
        sha256(model_path) == manifest["fingerprints_sha256"]["phase4_model_spec.json"],
        sha256(model_path),
    )
    record(
        "policy_spec_fingerprint",
        sha256(policy_path) == manifest["fingerprints_sha256"]["phase4_policy_spec.json"],
        sha256(policy_path),
    )
    model = json.loads(model_path.read_text(encoding="utf-8"))
    record("hop2_delta", abs(float(model["hop2_delta"]) - (-0.9392949771033211)) < 1e-15, str(model["hop2_delta"]))
    record("threshold", float(model["threshold"]) == 0.5, str(model["threshold"]))
    record("reader_revision", manifest["reader_revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554", manifest["reader_revision"])
    record("dense_revision", manifest["dense_revision"] == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", manifest["dense_revision"])
    record("reranker_revision", manifest["reranker_revision"] == "2cfc18c9415c912f9d8155881c133215df768a70", manifest["reranker_revision"])

    record("truncated_bridge_rejected", bridge_usability("Paris", True, True) == "malformed", "truncated output is malformed")
    record("abstention_bridge_rejected", bridge_usability("insufficient evidence", True, False) == "abstention", "abstention is not a bridge")
    record("alias_exact_match", exact_match("NOR", ["Norway", "NO", "NOR", "no"]) == 1, "official alias NOR matches")
    record("non_alias_rejected", exact_match("Voyager 2", ["Voyager probes"]) == 0, "Voyager 2 is not an official alias")

    budget = random_budget(400, 50, 80, 330, 345)
    record("random_budget_n400", budget["n"] == 400 and 0 < budget["q1"] < 1, json.dumps(budget))

    trajectories = {
        "R00": {
            "terminated": False,
            "hops": [
                {"features_preview": {"sufficiency_logit": -20.0}, "evidence_sufficiency": {"score": 0.1}},
                {"features_preview": {"sufficiency_logit": 20.0}, "evidence_sufficiency": {"score": 0.9}},
            ],
        },
        "R10": {
            "terminated": False,
            "hops": [
                {"features_preview": {"sufficiency_logit": 20.0}, "evidence_sufficiency": {"score": 0.9}},
                {"features_preview": {"sufficiency_logit": 20.0}, "evidence_sufficiency": {"score": 0.9}},
            ],
        },
        "R01": {"terminated": False, "hops": [{}, {}]},
        "R11": {"terminated": False, "hops": [{}, {}]},
    }
    decision = policy_decision(trajectories, model, "adjusted")
    record("ordinary_context_decision", decision["hop1_intervene"] is True and decision["parent_trajectory"] == "R10", decision["trajectory"])
    record("evaluation_source", splits["splits"]["evaluation"].get("source") == "validation", str(splits["splits"]["evaluation"].get("source")))
    validation_path = Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl")
    if validation_path.exists():
        present = set()
        with validation_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    present.add(json.loads(line)["id"])
        record("held_out_ids_in_validation", held_out <= present, f"{len(held_out & present)} / {len(held_out)}")

    env = dict(**{key: value for key, value in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(REPO_ROOT)
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_phase4.py", "tests/test_phase3b.py", "tests/test_phase5.py", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    dots = next((line for line in completed.stdout.splitlines() if "[100%]" in line), "")
    passed = dots.split()[0].count(".") if dots else 0
    summary = f"{passed} passed" if completed.returncode == 0 else (completed.stdout + completed.stderr)
    record("regression_tests", completed.returncode == 0 and passed == 11, summary)

    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["Phase 5 preflight", "Held-out inference was not started by this check.", ""]
    for check in checks:
        lines.append(f"{'PASS' if check['passed'] else 'FAIL'} {check['check']}: {check['detail']}")
    lines.append("")
    lines.append(completed.stdout)
    (OUT / "phase5_regression_tests.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[: 3 + len(checks)]))


if __name__ == "__main__":
    main()
