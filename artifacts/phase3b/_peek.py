import json
from pathlib import Path

path = Path("artifacts/phase3/phase3_predictions.jsonl")
row = None
for line in path.open(encoding="utf-8"):
    item = json.loads(line)
    if item["stage"] == "calibration":
        row = item
        break
hop = row["hops"][0]
print("keys", sorted(hop.keys()))
print("suff", hop.get("evidence_sufficiency"))
print("preview", {k: hop["features_preview"].get(k) for k in hop["features_preview"]})
print("gen keys", sorted((hop.get("generation") or {}).keys()))
print("dense_ids", hop.get("dense_ids")[:3] if hop.get("dense_ids") else None)
print("bm25", hop.get("bm25_ids")[:3] if hop.get("bm25_ids") else None)
print("scores", hop.get("dense_scores_top2"))
print("stage", row["stage"], "prompt", row["prompt_version"])
