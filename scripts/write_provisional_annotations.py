"""Write provisional first-hop annotations for the original 40-question pilot.

Labels were assigned from the question, the rendered sub-question, the annotated
answer, and the passages shown to the reader. Generation confidence and NLI
scores were not used. Every row is provisional until the researcher reviews it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "artifacts" / "tables" / "phase2b_hop1_review.json"

# question_id -> labels and a short note.
# Order: clarity, gold, evidence, semantic, grounding, bridge, chain, note
LABELS = {
    "2hop__135584_34638": ("clear", "valid", "sufficient", "abstained", "not_applicable", "unusable", "ok", "Julius Caesar is in the retrieved Julian-calendar paragraph. Abstention with distractors present."),
    "2hop__437542_123897": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Liegnitz (today Legnica, Poland) names the gold city Legnica."),
    "2hop__445223_89167": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Apple Computer is the same developer as Apple."),
    "2hop__791417_49333": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__621128_7606": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__123449_7606": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__100331_85374": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__152990_63766": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match. Born in Prague."),
    "2hop__167272_53519": ("ambiguous", "valid", "sufficient", "abstained", "not_applicable", "unusable", "invalid", "Rendered sub-question drops Eric Robinson. Several deputy-premier pages are plausible."),
    "2hop__161049_34874": ("clear", "valid", "sufficient", "abstained", "not_applicable", "unusable", "ok", "Gold paragraph states the Japanese decision, but it was not retrieved."),
    "2hop__697027_13728": ("clear", "questionable", "insufficient", "abstained", "not_applicable", "unusable", "invalid", "Annotated Dillinger-film paragraph never says Melvin Purvis worked for the FBI."),
    "2hop__697916_378383": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "country: Bahamas matches The Bahamas apart from the prefix and article."),
    "2hop__821094_471321": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__323052_511430": ("clear", "valid", "sufficient", "abstained", "not_applicable", "unusable", "ok", "Gold paragraph places Zouk Mikael in Lebanon, but it was not retrieved."),
    "2hop__666748_36741": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__815060_160300": ("ambiguous", "valid", "sufficient", "correct", "supported", "usable", "ok", "Sherman alone is ambiguous; the retrieved page and gold are Sherman, Mississippi."),
    "2hop__178918_421645": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__599994_62671": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Wilmington, Delaware is the city named in the passage. Gold drops the state."),
    "2hop__140528_256194": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "The WB network is The WB."),
    "2hop__226582_66282": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__488256_83984": ("clear", "questionable", "insufficient", "abstained", "not_applicable", "unusable", "invalid", "Passage says Michael Douglas stars in The Sentinel. It does not say he produced it."),
    "2hop__515667_13640": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Federal Bureau of Investigation is the expansion of FBI."),
    "2hop__396846_400874": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Nova Scotia, Canada adds the country to Nova Scotia."),
    "2hop__145342_89481": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Havana, Cuba adds the country to Havana."),
    "2hop__103791_54210": ("ambiguous", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Where from can mean city or country. Tampere, Finland contains the gold country."),
    "2hop__107402_79404": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__715365_131909": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__659883_10038": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__175586_30581": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__160546_26316": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__129770_45439": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__625178_89360": ("ambiguous", "valid", "sufficient", "correct", "supported", "usable", "ok", "Watertown alone could be a place. The album page and gold name Frank Sinatra."),
    "2hop__357909_3983": ("clear", "questionable", "sufficient", "correct", "supported", "usable", "ok", "Passage says Democratic Republic of Congo. Gold Congo does not distinguish it from the Republic of the Congo."),
    "2hop__714092_62766": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__272039_826724": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__106929_18368": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__366769_65151": ("clear", "valid", "sufficient", "incorrect", "contradicted", "unusable", "ok", "Passage says she is from Puerto Rico and was born in the United States. Citizenship asked by the relation is Puerto Rico."),
    "2hop__543102_77478": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Both New York Giants and San Francisco 49ers are stated. Gold names only the Giants."),
    "2hop__18025_18027": ("clear", "valid", "sufficient", "correct", "supported", "usable", "ok", "Exact match."),
    "2hop__15010_14937": ("clear", "valid", "sufficient", "correct", "supported", "requires_normalization", "ok", "Antarctica is colder than the Arctic is a sentence containing the gold entity."),
}


def main() -> None:
    review = {row["id"]: row for row in json.loads(REVIEW.read_text(encoding="utf-8"))}
    missing = set(review) - set(LABELS)
    extra = set(LABELS) - set(review)
    if missing or extra:
        raise SystemExit(f"Label mismatch missing={sorted(missing)} extra={sorted(extra)}")
    out = ROOT / "artifacts" / "tables" / "pilot_annotations.csv"
    fields = [
        "question_id",
        "rendered_subquestion",
        "prediction",
        "gold_answer",
        "exact_match",
        "question_clarity",
        "gold_answer_validity",
        "annotated_evidence_sufficiency",
        "semantic_correctness",
        "grounding",
        "bridge_suitability",
        "chain_consistency",
        "annotation_status",
        "note",
    ]
    rows = []
    for question_id, labels in LABELS.items():
        source = review[question_id]
        clarity, gold, evidence, semantic, grounding, bridge, chain, note = labels
        rows.append(
            {
                "question_id": question_id,
                "rendered_subquestion": source["q"],
                "prediction": source["pred"],
                "gold_answer": source["gold"],
                "exact_match": source["em"],
                "question_clarity": clarity,
                "gold_answer_validity": gold,
                "annotated_evidence_sufficiency": evidence,
                "semantic_correctness": semantic,
                "grounding": grounding,
                "bridge_suitability": bridge,
                "chain_consistency": chain,
                "annotation_status": "provisional",
                "note": note,
            }
        )
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out, len(rows))


if __name__ == "__main__":
    main()
