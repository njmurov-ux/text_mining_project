"""Verify held-out trajectory completeness and construction. Does not score policies."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data import load_examples_by_ids
from src.phase3b import bridge_usability
from src.prompts import resolve_subquestion

ROOT = Path(__file__).resolve().parent
splits = json.loads((REPO / "artifacts" / "manifests" / "splits_v1.json").read_text(encoding="utf-8"))
held = list(splits["splits"]["evaluation"]["ids"])
rows = [json.loads(line) for line in (ROOT / "phase5_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
manifest = json.loads((ROOT / "phase5_run_manifest.json").read_text(encoding="utf-8"))
by_q = defaultdict(dict)
dupes = 0
for row in rows:
    key = (row["question_id"], row["trajectory"])
    if row["trajectory"] in by_q[row["question_id"]]:
        dupes += 1
    by_q[row["question_id"]][row["trajectory"]] = row

print("records", len(rows), "questions", len(by_q), "dupes", dupes)
print("ids_match", set(by_q) == set(held))
print("manifest", manifest["split"], manifest["questions"], manifest["trajectory_records"], manifest["held_out_questions_executed"])
print("gpu", manifest.get("gpu_name"), "peak", manifest.get("peak_gpu_bytes"), "seconds", round(manifest["seconds"], 1))
print("revisions", manifest["reader_revision"], manifest.get("tokenizer_revision"), manifest["dense_revision"], manifest["prompt_version"])
print("stats", manifest["stats"])

examples = load_examples_by_ids(Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_dev.jsonl"), set(held))
problems = []
states = Counter()
for qid in held:
    group = by_q.get(qid) or {}
    if set(group) != {"R00", "R10", "R01", "R11"}:
        problems.append(f"missing {qid}")
        continue
    view = examples[qid].inference_view()
    first = resolve_subquestion(view["subquestions"][0], {})
    r00, r01, r10, r11 = group["R00"], group["R01"], group["R10"], group["R11"]
    if [p["global_id"] for p in r00["hops"][0]["retrieved"]] != [p["global_id"] for p in r01["hops"][0]["retrieved"]]:
        problems.append(f"hop1 ordinary mismatch {qid}")
    if [p["global_id"] for p in r10["hops"][0]["retrieved"]] != [p["global_id"] for p in r11["hops"][0]["retrieved"]]:
        problems.append(f"hop1 recovered mismatch {qid}")
    for name, record in group.items():
        if record["prompt_version"] != "reader_v2" or record["corpus_id"] != "20e30986060724f3":
            problems.append(f"metadata {qid} {name}")
        hop1 = record["hops"][0]
        if hop1["question"] != first:
            problems.append(f"hop1 query {qid} {name}")
        state = bridge_usability(
            hop1["generation"].get("parsed_answer"),
            bool(hop1["generation"].get("parse_ok")),
            bool(hop1["generation"].get("truncated")),
        )
        states[f"{name}:{state}"] += 1
        if hop1["generation"].get("truncated") and (state != "malformed" or not record["terminated"]):
            problems.append(f"truncated bridge {qid} {name}")
        if state != "valid":
            if not record["terminated"] or len(record["hops"]) != 1 or record["final_prediction"] != "insufficient evidence":
                problems.append(f"unterminated {qid} {name}")
        else:
            expected = resolve_subquestion(view["subquestions"][1], {1: hop1["generation"]["parsed_answer"]})
            if len(record["hops"]) != 2 or record["hops"][1]["question"] != expected:
                problems.append(f"hop2 query {qid} {name}")
            if record["hops"][1]["bridge_answer_from_hop1"] != hop1["generation"]["parsed_answer"]:
                problems.append(f"bridge store {qid} {name}")
        for hop in record["hops"]:
            if hop["generation"].get("prompt_version") != "reader_v2":
                problems.append(f"prompt {qid} {name}")
            if "raw_output" not in hop["generation"] or "truncated" not in hop["generation"]:
                problems.append(f"raw fields {qid} {name}")

print("bridge_states", dict(states))
print("problems", len(problems))
for item in problems[:20]:
    print(item)
if problems or dupes or set(by_q) != set(held) or len(rows) != 1600:
    raise SystemExit("HELDOUT_VERIFY_FAILED")
print("HELDOUT_VERIFY_OK")
