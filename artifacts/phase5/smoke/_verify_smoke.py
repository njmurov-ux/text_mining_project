"""Check the development smoke trajectories before the held-out run."""

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.data import load_examples_by_ids
from src.phase3b import bridge_usability
from src.prompts import resolve_subquestion

ROOT = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (ROOT / "phase5_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
manifest = json.loads((ROOT / "phase5_run_manifest.json").read_text(encoding="utf-8"))
by_q = defaultdict(dict)
for row in rows:
    by_q[row["question_id"]][row["trajectory"]] = row

examples = load_examples_by_ids(Path(r"D:\text_mining_cache\musique\musique_ans_v1.0_train.jsonl"), set(by_q))
print("records", len(rows), "questions", len(by_q))
print("manifest", manifest["split"], manifest["trajectory_records"], manifest["reader_revision"], manifest["tokenizer_revision"], manifest["prompt_version"])
print("gpu", manifest.get("gpu_name"), "seconds", round(manifest["seconds"], 1))

for qid, group in by_q.items():
    if set(group) != {"R00", "R10", "R01", "R11"}:
        raise SystemExit(f"Missing trajectories for {qid}")
    view = examples[qid].inference_view()
    first = resolve_subquestion(view["subquestions"][0], {})
    for name, record in group.items():
        if record["prompt_version"] != "reader_v2" or record["corpus_id"] != "20e30986060724f3":
            raise SystemExit(f"Frozen metadata mismatch on {qid} {name}")
        hop1 = record["hops"][0]
        if hop1["question"] != first:
            raise SystemExit(f"Hop-1 query mismatch on {qid} {name}")
        state = bridge_usability(
            hop1["generation"].get("parsed_answer"),
            bool(hop1["generation"].get("parse_ok")),
            bool(hop1["generation"].get("truncated")),
        )
        if hop1["generation"].get("truncated") and state != "malformed":
            raise SystemExit("Truncated output was not rejected.")
        if state != "valid":
            if not record["terminated"] or len(record["hops"]) != 1:
                raise SystemExit(f"Unusable bridge continued on {qid} {name}")
        else:
            expected = resolve_subquestion(view["subquestions"][1], {1: hop1["generation"]["parsed_answer"]})
            if len(record["hops"]) != 2 or record["hops"][1]["question"] != expected:
                raise SystemExit(f"Hop-2 query was not built from the generated bridge on {qid} {name}")
            if record["hops"][1]["bridge_answer_from_hop1"] != hop1["generation"]["parsed_answer"]:
                raise SystemExit(f"Stored bridge mismatch on {qid} {name}")
        for hop in record["hops"]:
            if hop["generation"].get("prompt_version") != "reader_v2":
                raise SystemExit("Reader prompt version was not reader_v2.")
            if hop["generation"].get("truncated") is None or "raw_output" not in hop["generation"]:
                raise SystemExit("Raw generation fields were not retained.")
    r00, r01, r10, r11 = group["R00"], group["R01"], group["R10"], group["R11"]
    if [p["global_id"] for p in r00["hops"][0]["retrieved"]] != [p["global_id"] for p in r01["hops"][0]["retrieved"]]:
        raise SystemExit("R00 and R01 do not share the ordinary hop-1 context.")
    if [p["global_id"] for p in r10["hops"][0]["retrieved"]] != [p["global_id"] for p in r11["hops"][0]["retrieved"]]:
        raise SystemExit("R10 and R11 do not share the recovered hop-1 context.")
    print(qid, "ok", "terminated", int(r00["terminated"]), int(r10["terminated"]))

print("SMOKE_OK")
