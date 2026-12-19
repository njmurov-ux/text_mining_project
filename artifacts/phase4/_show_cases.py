import json
from pathlib import Path

wanted = {
    "2hop__103706_52230",
    "2hop__72949_62561",
    "2hop__64210_377721",
    "2hop__95552_417288",
    "2hop__823272_297038",
    "2hop__50509_228553",
    "2hop__656795_55584",
    "2hop__665127_66282",
    "2hop__144908_351187",
    "2hop__157763_297392",
    "2hop__25478_69291",
    "2hop__377365_61952",
    "2hop__756789_61463",
}
packets = []
for index in range(9):
    packets += json.loads(Path(f"artifacts/phase4/_hop2_packets/chunk_{index}.json").read_text(encoding="utf-8"))
for row in packets:
    if row["question_id"] in wanted and row["trajectory"] == "R01":
        print("=" * 80)
        print(row["question_id"], row["subquestion"])
        for passage in row["passages"]:
            print("-", passage["title"])
            print(passage["text"][:500])
