# Provisional first-hop annotation guidelines

These labels apply to the original `reader_v1` sequential hop-1 predictions. They are provisional until the researcher reviews `artifacts/tables/pilot_annotations.csv`. Generation confidence, NLI scores, and recovery outcomes were not used.

An answer is semantically correct only when it identifies the same entity, date, or value as a valid gold answer, or a more precise form of that value that the passage supports. Containing the gold string is not sufficient. A list of alternatives is correct only when every listed value is supported and the gold value is among them.

Bridge suitability:

- `usable`: the string can be substituted as an entity or short value.
- `requires_normalization`: the value is right but extra words would make a poor bridge.
- `unusable`: abstention, a wrong entity, or a sentence that is not a bridge.

Annotated evidence sufficiency is judged from the paragraph the dataset marks as support, including when that paragraph was not shown to the reader. Grounding is judged only from passages that were in the reader prompt. Abstentions are `not_applicable` for grounding.

`chain_consistency` is `invalid` when the rendered sub-question drops the entity that makes the gold answer unique, or when the annotated paragraph does not state the annotated relation.
