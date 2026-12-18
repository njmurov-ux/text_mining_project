import json
from collections import Counter
from pathlib import Path

def load(name):
    rows = [json.loads(line) for line in Path(name).open(encoding="utf-8") if line.strip()]
    return {row["question_id"]: row for row in rows}

base = load("artifacts/phase3b/phase3b_baseline_predictions.jsonl")
rec = load("artifacts/phase3b/phase3b_recovery_predictions.jsonl")
print("n", len(base), len(rec), "overlap", len(set(base) & set(rec)))
same = 0
hop2_b = hop2_r = 0
states = Counter()
for qid, row in base.items():
    other = rec[qid]
    ids_b = [p["global_id"] for p in row["hops"][0]["retrieved"]]
    ids_r = [p["global_id"] for p in other["hops"][0]["retrieved"]]
    same += ids_b == ids_r
    hop2_b += len(row["hops"]) > 1
    hop2_r += len(other["hops"]) > 1
    states[(row["evaluation"]["hop1_bridge_state"], other["evaluation"]["hop1_bridge_state"])] += 1
print("same context", same)
print("hop2", hop2_b, hop2_r)
print("states", states)
for name, rows in (("R0", base), ("R1", rec)):
    vals = list(rows.values())
    def mean(key):
        return sum(row["evaluation"][key] for row in vals) / len(vals)
    print(name, "hop1 EM", mean("hop1_exact_match"), "hop1 F1", mean("hop1_token_f1"), "final EM", mean("final_exact_match"), "final F1", mean("final_token_f1"))
    print(" ", "support", mean("hop1_support_recall_at_3"), "abstain_or_unusable", mean("hop1_abstained_or_unusable"))
    hop2 = [row for row in vals if row["evaluation"]["hop2_attempted"]]
    if hop2:
        print(" ", "hop2 n", len(hop2), "support", sum(row["evaluation"]["hop2_support_recall_at_3"] for row in hop2) / len(hop2))
    suff = vals[0]["hops"][0]["evidence_sufficiency"]
    print(" ", "suff keys", suff.keys(), "logit sample", suff["yes_logprob"], suff["no_logprob"])
    if len(vals[0]["hops"]) > 1:
        print(" ", "hop2 suff", vals[0]["hops"][1]["evidence_sufficiency"]["score"])
