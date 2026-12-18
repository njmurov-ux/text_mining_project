"""Provisional Stage B labels for the Phase 3 prompt comparison.

Evidence labels were assigned before these answers were inspected. Recognizable
refusals are abstentions even when the output parser did not use that label.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "phase3"

# question-level reference and question quality, plus per-prompt answer labels
# when they are not the exact-match default.
SPECIAL = {
    "2hop__106336_64929": ("valid", "ambiguous", "incorrect", "unsupported", "unusable", "Turkey is inferred from Ankara. The page names Romania and does not name Turkey."),
    "2hop__107223_19132": ("valid", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline to answer. The best-effort text is a prose refusal, not the canonical abstention string."),
    "2hop__121794_834952": ("valid", "ambiguous", "correct", "supported", "usable", "Amherst College is one of two schools named in the page and matches the reference."),
    "2hop__129380_158277": ("valid", "ambiguous", None, None, None, "The page places the county in Fars Province, Iran. The question asks for a state."),
    "2hop__130914_59196": ("questionable", "well_specified", "correct", "unsupported", "usable", "Tennessee matches the reference, but the lake page does not name a state."),
    "2hop__131398_370960": ("questionable", "ambiguous", "correct", "supported", "unusable", "The answer lists all ten states named in the page, including the reference state. It is not a single bridge."),
    "2hop__134523_83697": ("questionable", "well_specified", "correct", "supported", "requires_normalization", "The page says he is currently in the Texas Rangers organization and previously played for the Cardinals."),
    "2hop__136955_35370": ("valid", "well_specified", "correct", "supported", "usable", "Greenwich, London is a more precise form of the reference city."),
    "2hop__13741_25008": ("valid", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline. The pages do not say who was presented."),
    "2hop__144364_92427": ("questionable", "well_specified", "correct", "supported", "usable", "The question asks for a city. Melrose is the city named in the page; the reference is the territory."),
    "2hop__145334_208194": ("valid", "well_specified", "correct", "supported", "usable", "Lynn, Massachusetts names the reference city and adds the state given in the page."),
    "2hop__149786_107869": ("valid", "well_specified", "correct", "supported", "usable", "The parenthetical is the English name supplied by the same sentence."),
    "2hop__159116_159115": ("questionable", "ambiguous", None, None, None, "The question does not identify an immigration, and the pages do not mention Puerto Rico."),
    "2hop__159171_49385": ("ambiguous", "ambiguous", "uncertain", "supported", "usable", "Kolkata is stated for Tata Centre. The question does not say which centre, and Rome is not in the pages."),
    "2hop__175152_351162": ("questionable", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline. The page names the novelist, not a screenwriter."),
    "2hop__203888_37260": ("valid", "well_specified", "correct", "supported", "requires_normalization", "Both answers name Thessaloniki and add the region or country from the same sentence."),
    "2hop__20771_46042": ("valid", "ambiguous", "correct", "supported", "usable", "The page states the incident was in Puerto Rico. The question calls that place a country."),
    "2hop__21514_9509": ("valid", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline. No mountain range is shown."),
    "2hop__226198_159045": ("questionable", "ambiguous", "uncertain", "supported", "uncertain", "The answer repeats the painter's name. The pages do not state a main subject."),
    "2hop__247706_406192": ("ambiguous", "ambiguous", "correct", "supported", "usable", "Franklin County, Indiana matches one of the two retrieved townships and the reference."),
    "2hop__25985_864388": ("valid", "underspecified", "abstention", "not_applicable", "unusable", "Both outputs decline. The pages do not state this fact."),
    "2hop__269460_162108": ("valid", "ambiguous", "abstention", "not_applicable", "unusable", "Both outputs decline to name a performer. Metallica is not in the pages."),
    "2hop__287324_467995": ("valid", "well_specified", "correct", "supported", "requires_normalization", "The page says the song is by Nelly and Christina Aguilera. The reference names one of them."),
    "2hop__29345_29359": ("valid", "ambiguous", None, None, None, "The page discusses service disputes about both Bush and Kerry."),
    "2hop__342213_185893": ("ambiguous", "ambiguous", "correct", "supported", "usable", "Burkina Faso is stated for the town named Villa. Another Villa-named place is also retrieved."),
    "2hop__36132_63634": ("valid", "ambiguous", "correct", "supported", "usable", "The United Nations is one of several organizations named in the page."),
    "2hop__37715_36163": ("questionable", "ambiguous", "abstention", "not_applicable", "unusable", "Both outputs decline. The pages do not mention Tuvalu or a unique Reformed church."),
    "2hop__400586_639206": ("valid", "well_specified", "incorrect", "supported", "unusable", "The answers name the civil parish of Wrightington. The reference county, West Lancashire, is also stated."),
    "2hop__435882_332063": ("valid", "well_specified", "correct", "supported", "usable", "Clinton County, Pennsylvania is a more precise form of the reference county."),
    "2hop__443584_50788": ("valid", "well_specified", "correct", "supported", "usable", "Belgaum district of Karnataka contains the reference state."),
    "2hop__473037_582680": ("valid", "well_specified", "correct", "supported", "usable", "Newton, Massachusetts is a more precise form of the reference city."),
    "2hop__47308_25017": ("valid", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline. The saying is not in the shown pages."),
    "2hop__478311_434": ("valid", "well_specified", "correct", "supported", "usable", "Warsaw, Poland is a more precise form of the reference city."),
    "2hop__49412_71664": ("valid", "well_specified", "correct", "supported", "usable", "Alexander Hamilton is the full name of the reference person."),
    "2hop__51827_3004": ("valid", "well_specified", None, None, None, "The page says the song was performed by John Mayer and Katy Perry."),
    "2hop__56069_83216": ("questionable", "ambiguous", None, None, None, "The question names no season. The tables rank different players first in different seasons."),
    "2hop__568066_162253": ("questionable", "well_specified", "abstention", "not_applicable", "unusable", "The reader_v2 output abstains. The best-effort output is a multiline refusal and was not used as a bridge."),
    "2hop__571713_50751": ("valid", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline to list a language."),
    "2hop__63539_85481": ("valid", "well_specified", "correct", "supported", "requires_normalization", "Both answers say the members of the Lok Sabha elect the Speaker. The reference names the house."),
    "2hop__63572_84342": ("questionable", "ambiguous", "incorrect", "contradicted", "unusable", "The 2017-18 table lists Stephen Curry above LeBron James. The pages do not say James was the highest paid in 2017."),
    "2hop__659807_63963": ("questionable", "ambiguous", "correct", "supported", "unusable", "The answer lists several occupants named in the page, including the New York Giants."),
    "2hop__673203_724126": ("questionable", "well_specified", None, None, None, "Tiburon is given as a residence. The page does not state a place of death."),
    "2hop__686899_127916": ("valid", "ambiguous", "correct", "supported", "requires_normalization", "The page names both clubs, including the reference club."),
    "2hop__702595_247099": ("questionable", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline. The page names the stars, not the director."),
    "2hop__720891_79070": ("questionable", "well_specified", "abstention", "not_applicable", "unusable", "Reader_v2 abstains. Best-effort says Unknown, which is a refusal rather than a place."),
    "2hop__732591_86463": ("questionable", "underspecified", None, None, None, "The pages do not say what American studies is a facet of."),
    "2hop__74369_25008": ("questionable", "well_specified", "uncertain", "unsupported", "unusable", "The pages describe an unnamed sower. They do not say the sower is Jesus."),
    "2hop__775806_125776": ("valid", "well_specified", "correct", "supported", "usable", "Mozart is the surname of the reference composer."),
    "2hop__77824_299942": ("questionable", "underspecified", None, None, None, "The question fragment does not say which act made a national name. Harrison is not in the pages."),
    "2hop__798518_43804": ("questionable", "well_specified", "correct", "supported", "usable", "The page licenses KTHC to Sidney, Montana. North Dakota is named only as part of the coverage area."),
    "2hop__805514_124042": ("valid", "well_specified", "incorrect", "supported", "unusable", "West Yorkshire is stated, but it is the broader region. The reference entity is Wakefield."),
    "2hop__829942_77060": ("valid", "ambiguous", "correct", "supported", "requires_normalization", "The shown Lumberton page places it in Lamar and Pearl River counties, Mississippi."),
    "2hop__89175_81963": ("questionable", "well_specified", "abstention", "not_applicable", "unusable", "Both outputs decline to treat solar capacity as total renewable generation."),
}


DIFFERENT = {
    "2hop__129380_158277": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("incorrect", "supported", "unusable", "Iran is named in the page, but it is not the reference province."),
    },
    "2hop__159116_159115": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("uncertain", "supported", "usable", "The pages discuss immigration to the United States, not the reference destination."),
    },
    "2hop__29345_29359": {
        "reader_v2": ("correct", "supported", "usable", "The page describes the accusation that Bush used the National Guard to avoid conscription."),
        "reader_v2_best_effort": ("incorrect", "unsupported", "unusable", "The page questions Kerry's record and says most former crewmates call those allegations false. It does not say he failed to serve."),
    },
    "2hop__51827_3004": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains although the page names Katy Perry."),
        "reader_v2_best_effort": ("incorrect", "contradicted", "unusable", "The answer says nobody sings with John Mayer, while the same page says he and Katy Perry performed the song."),
    },
    "2hop__56069_83216": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("uncertain", "supported", "usable", "Stephen Curry is first in the recent tables. The question does not fix a season, and the reference names LeBron James."),
    },
    "2hop__673203_724126": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("incorrect", "unsupported", "unusable", "February 15, 2011 is a death date in the page, not a place of death."),
    },
    "2hop__732591_86463": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("incorrect", "unsupported", "unusable", "Cultural studies is not stated to be the facet that contains American studies."),
    },
    "2hop__77824_299942": {
        "reader_v2": ("abstention", "not_applicable", "unusable", "The conservative reader abstains."),
        "reader_v2_best_effort": ("incorrect", "unsupported", "unusable", "John Quincy Adams appears in a biography, but that page does not state the event in the question fragment."),
    },
}


def main() -> None:
    evidence = json.loads((OUT / "_stage_a_labels.json").read_text(encoding="utf-8"))
    sheet = json.loads((OUT / "_stage_b_sheet.json").read_text(encoding="utf-8"))
    rows = []
    for item in sheet:
        qid = item["question_id"]
        sufficiency, why = evidence[qid]
        if qid in SPECIAL:
            reference, question, semantic, grounding, bridge, note = SPECIAL[qid]
        elif item["em_v2"] == 1 and item["em_be"] == 1 and sufficiency == "sufficient":
            reference, question = "valid", "well_specified"
            semantic, grounding, bridge = "correct", "supported", "usable"
            note = "The shared answer matches the reference, and the shown page states that fact."
        else:
            raise SystemExit(f"Missing label for {qid}")
        for prompt, prediction in (("reader_v2", item["pred_v2"]), ("reader_v2_best_effort", item["pred_be"])):
            if qid in DIFFERENT:
                semantic, grounding, bridge, note = DIFFERENT[qid][prompt]
            rows.append(
                {
                    "dataset": "prompt_comparison",
                    "question_id": qid,
                    "prompt_version": prompt,
                    "subquestion": item["subquestion"],
                    "prediction": prediction,
                    "gold_answer": item["gold"],
                    "evidence_sufficiency": sufficiency,
                    "evidence_justification": why,
                    "semantic_correctness": semantic,
                    "grounding": grounding,
                    "bridge_suitability": bridge,
                    "reference_answer_quality": reference,
                    "question_quality": question,
                    "answer_justification": note,
                    "annotation_status": "provisional",
                    "annotator": "coding_agent",
                }
            )
    path = OUT / "phase3_prompt_annotations.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("rows", len(rows))


if __name__ == "__main__":
    main()
