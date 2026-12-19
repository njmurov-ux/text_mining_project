"""Print passage titles and answers for selected qualitative cases."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
wanted = {
    "2hop__494659_5385",
    "2hop__13548_13529",
    "2hop__37097_86208",
    "2hop__80834_148696",
    "2hop__198650_84856",
    "2hop__75207_46837",
}
rows = {}
for line in (ROOT / "phase5_trajectories.jsonl").open(encoding="utf-8"):
    row = json.loads(line)
    if row["question_id"] in wanted:
        rows[(row["question_id"], row["trajectory"])] = row

for qid in wanted:
    print("=" * 80)
    print(qid)
    for name in ("R00", "R10", "R01", "R11"):
        record = rows[(qid, name)]
        print(name, "terminated", record["terminated"], "final", record["final_prediction"])
        for hop in record["hops"]:
            titles = [item["title"] for item in hop["retrieved"]]
            print(" ", "hop", hop["hop"], hop["question"])
            print("   titles", titles)
            print("   answer", hop["generation"].get("parsed_answer"), "trunc", hop["generation"].get("truncated"))
            print("   score", hop["evidence_sufficiency"].get("score"))
