import json
from pathlib import Path

wanted = {
    "2hop__414653_90697",
    "2hop__159005_88700",
    "2hop__20875_261307",
    "2hop__756789_61463",
    "2hop__656795_55584",
    "2hop__144908_351187",
    "2hop__157763_297392",
    "2hop__665127_66282",
    "2hop__92702_731379",
}
rows = {}
for line in Path("artifacts/phase4/phase4_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    if row["question_id"] in wanted:
        rows[(row["question_id"], row["trajectory"])] = row

def ids(record, hop):
    if len(record["hops"]) < hop:
        return None
    return [p["global_id"] for p in record["hops"][hop - 1]["retrieved"]]

def titles(record, hop):
    if len(record["hops"]) < hop:
        return None
    return [p.get("title") for p in record["hops"][hop - 1]["retrieved"]]

for qid in sorted(wanted):
    print("====", qid)
    for traj in ("R00", "R10", "R01", "R11"):
        record = rows[(qid, traj)]
        print(traj, "hops", len(record["hops"]), "terminated", record.get("terminated"))
        for hop in (1, 2):
            if len(record["hops"]) < hop:
                continue
            hop_row = record["hops"][hop - 1]
            print(" ", hop, hop_row["question"])
            print("   ", ids(record, hop), titles(record, hop))
            print("   keys", sorted(hop_row["retrieved"][0]))
