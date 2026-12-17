# Error analysis

The coding scheme below is fixed before the reader pilot is annotated. Counts from the automatic four-way table are operational proxies. Sentences about why a particular question failed are provisional until they have been checked against the passage and the trace.

## Automatic hop categories

For a generated hop, compare two bits: the annotated supporting paragraph is in the top 3 retrieved paragraphs, and the parsed answer is an exact match to the annotated answer after official normalization.

| Support retrieved | Answer exact | Category |
| --- | --- | --- |
| Yes | Yes | Grounded success candidate |
| No | Yes | Correct without annotated evidence |
| Yes | No | Potential extraction or inference failure |
| No | No | Potential retrieval failure |

These labels do not say which sentence the model used. "Correct without annotated evidence" includes parametric memory, an alias the annotation does not list, and a distractor that happens to state the same fact.

## Manual codes, applied only after a trace is read

Use these only when an example has been read. Do not assign them from the automatic table.

- Irrelevant passage ranked above the supporting paragraph.
- Supporting paragraph retrieved, answer not extracted.
- Similar entity confused with the bridge or the answer.
- Relation interpreted in the wrong direction, including a `>>` template that obscured the relation.
- Unsupported inference beyond the passage.
- Wrong string substituted for `#1`, or the placeholder left unsubstituted.
- Answer formatting or an annotation that exact match punishes unfairly.
- A distractor that states an alternative acceptable answer.

The reader pilot had not been generated when this file was written, so there are no coded examples yet. Representative dataset rows, with gold answers, are in `artifacts/tables/representative_examples.md`. Those rows are not error cases.

## Sampling rule for the later qualitative set

The Phase 8 sample is drawn from the held-out questions, not assembled from the most interesting failures. Until that draw exists, this file will not quote a handful of failures as a rate.
