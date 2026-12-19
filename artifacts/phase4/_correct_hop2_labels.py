import json
from pathlib import Path

# Align recovered labels with the Phase 3b hop-2 standard where the same
# evidence is present, and keep one label for identical contexts.
CORRECTIONS = {
    ("2hop__103706_52230", "R01"): (
        "insufficient",
        "The Mau Mau passage dates a state of emergency to 20 October 1952 and names Nairobi, but no passage names Kenya.",
    ),
    ("2hop__103706_52230", "R11"): (
        "insufficient",
        "The Mau Mau passage dates a state of emergency to 20 October 1952 and names Nairobi, but no passage names Kenya.",
    ),
    ("2hop__72949_62561", "R01"): (
        "sufficient",
        "The Academic term passage states that in South Korea the second term runs until mid-February, which Phase 3b treated as answering the Korea school-year question.",
    ),
    ("2hop__72949_62561", "R11"): (
        "sufficient",
        "The Academic term passage states that in South Korea the second term runs until mid-February, which Phase 3b treated as answering the Korea school-year question.",
    ),
    ("2hop__50509_228553", "R01"): (
        "sufficient",
        "The Billy Joel Band passage states that the band backs Billy Joel, which Phase 3b treated as answering the membership slot.",
    ),
    ("2hop__80508_313216", "R11"): (
        "ambiguous",
        "The Dean passage places the community on the Halifax Regional Municipality/Colchester County line in Nova Scotia, so more than one administrative entity is supported.",
    ),
    ("2hop__104387_58554", "R11"): (
        "sufficient",
        "The Capital punishment in Ireland passage says the only woman executed after independence was Annie Walsh in 1925.",
    ),
    ("2hop__656795_55584", "R01"): (
        "sufficient",
        "The Parliament of Ghana infobox lists Aaron Mike Oquaye as Speaker since 7 January 2017; the other named speakers have completed terms.",
    ),
    ("2hop__131380_555599", "R11"): (
        "ambiguous",
        "The Robinson passage places the community in both Delaware County and Iowa, so the administrative slot is not unique.",
    ),
    ("2hop__92702_731379", "R11"): (
        "sufficient",
        "The Sawyer Point passage places the parks on the riverfront of downtown Cincinnati, Ohio.",
    ),
}

changed = 0
for index in range(9):
    path = Path(f"artifacts/phase4/_hop2_packets/labels_{index}.json")
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        key = (row["question_id"], row["trajectory"])
        if key in CORRECTIONS:
            label, justification = CORRECTIONS[key]
            if row["label"] != label:
                changed += 1
            row["label"] = label
            row["justification"] = justification
            row["review_correction"] = True
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("corrected", changed)
