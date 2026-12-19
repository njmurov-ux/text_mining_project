# Phase 4 human validation

The targeted review covers 20 evidence contexts and 22 final answers. The sample was chosen from recovery successes, one hop-2 regression, two reordered-label conflicts, and the questions whose provisional semantic labels differed between P0 and P5. Agreement on this sample is not an estimate of annotation reliability.

Human labels replace the provisional labels for the reviewed cases. Identical evidence contexts, including the same passages in the same order, receive the same corrected label. Identical final answers to the same question keep one semantic label. The S1 model, the hop-2 intercept, and the 0.5 threshold were not refit.

## Evidence review

The human and provisional evidence labels agree on 13 of 20 reviewed contexts. Cohen's kappa on this enriched sample is 0.42.

| Provisional \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 7 | 1 | 1 |
| Insufficient | 1 | 6 | 2 |
| Ambiguous | 2 | 0 | 0 |

The seven disagreements are:

- The ordinary Ghana speaker passages list two former speakers. The provisional label was insufficient. The human label is ambiguous.
- Both first-hop contexts for the minimum-mass planet question were judged ambiguous because the question appears malformed. The provisional labels were insufficient for the ordinary context and sufficient for the recovered context.
- The reordered Cincinnati filming passages were both judged sufficient. The provisional label for the recovered ordering was ambiguous.
- The recovered Albuquerque passages were judged insufficient because they name New Mexico and do not name the county. The provisional label was sufficient. The ordinary Albuquerque passages were also judged insufficient.
- Both orderings of the Jupiter hop-2 passages were judged sufficient. The provisional labels were ambiguous and insufficient.

One Jupiter justification does not describe those passages. Review `E062D5D` says that a passage mentions Mbarara in Uganda. The human label itself is sufficient, and the other ordering of the same passages was also labeled sufficient with a justification about the spacecraft passages. The sufficient label was kept, and the mismatched justification is recorded rather than rewritten.

The two reordered conflicts are resolved in the same direction. Passage order did not produce a lasting label difference after the human review.

## Semantic review

The human and provisional semantic labels agree on 20 of 22 reviewed answers. Cohen's kappa on this enriched sample is 0.87.

Two answers were relabeled:

- `Voyager 2` was provisionally partial or ambiguous. The human label is correct.
- The truncated Finland sentence was provisionally malformed. The human label is incorrect.

The other 20 reviewed answers keep their provisional categories, including abstentions, the correct answers Fame, Jane Aceng, Andrew Morton, 1809, 1920, Norway, and Voyager probes, and the incorrect answers 1848, Ruth Ellis, Ashanti Region, and 26 November 2001.

## Official answer aliases

Exact match and token F1 still use the official answer plus the official aliases. A human semantic label does not add an alias. Recomputing exact match for every stored policy answer reproduces the Phase 4 exact-match scores.

`Voyager 2` is not an official alias of `Voyager probes`. It remains an exact-match failure and a token-F1 partial match, even though the human semantic label is correct. `Norway` matches the primary reference; the aliases `NO`, `NOR`, and `no` are unused for that answer. The album alias `Iron Maiden` does not match either reviewed answer for that question.

## Outdated first-hop annotations

The earlier failure table still used the pre-review hop-1 labels for four development questions. Those baseline contexts had already been changed from ambiguous to sufficient in the Phase 3b human validation. The regenerated failure table uses the sufficient baseline label.

| Question | Previous baseline label | Validated baseline label | Validated transition |
| --- | --- | --- | --- |
| 2hop__251426_55948 | ambiguous | sufficient | ambiguous context |
| 2hop__752834_90536 | ambiguous | sufficient | ambiguous context |
| 2hop__180158_92444 | ambiguous | sufficient | ambiguous context |
| 2hop__64129_25092 | ambiguous | sufficient | retained |

## Recalculated recovery and semantic statistics

Hop-1 recovery, after the human labels and the four corrected baseline labels:

| | Before | After |
| --- | ---: | ---: |
| Recovered insufficient contexts | 3 | 2 |
| Ordinary retrieval failures | 8 | 7 |
| Retrieval failures recovered | 3 | 2 |
| Extraction-type failures recovered | 0 of 4 | 0 of 4 |

The minimum-mass planet question is no longer a hop-1 recovery. Both of its first-hop contexts are ambiguous. The Mbarara and Madonna recoveries remain.

Hop-2 paired recovery on the 87 baseline hop-2 questions:

| | Before | After |
| --- | ---: | ---: |
| Recovered insufficient contexts | 4 | 2 |
| Ordinary retrieval failures | 15 | 14 |
| Retrieval failures recovered | 4 | 2 |
| Extraction-type failures recovered | 0 of 14 | 0 of 14 |
| Regressions | 1 | 1 |

The Fame and Kumasi recoveries remain. The Albuquerque recovery does not: both the ordinary and recovered contexts are insufficient. The Ghana ordinary context is ambiguous, so that case is no longer counted as recovery of insufficient evidence, even though the recovered context is sufficient. The East India Company regression remains.

Exact match and token F1 are unchanged. Semantic accuracy changes only where a reviewed answer is used:

| Policy | Previous semantic accuracy | Validated semantic accuracy |
| --- | ---: | ---: |
| P0 | 0.34 | 0.35 |
| P1 | 0.37 | 0.37 |
| P3 | 0.37 | 0.37 |
| P4 | 0.35 | 0.36 |
| P5 | 0.39 | 0.39 |

P5 still has the highest development semantic accuracy. Its margin over P0 is 4 percentage points rather than 5, because the baseline `Voyager 2` answer is now counted as correct. P5 semantic gains fall from 6 to 5. The one semantic loss remains.

Under the validated evidence labels, P5 intervened on 29 insufficient contexts and recovered 5 of them, and it intervened on 14 contexts already labeled sufficient.

## Whether the conclusions changed

The frozen policy is unchanged. Exact-match results are unchanged. The qualitative conclusions remain: hop-2 recovery can repair some missing evidence, extraction-type failures are not repaired, and P5 remains above the baseline on this development sample.

The descriptive recovery counts are weaker after the human labels. Hop-1 recovery is 2 contexts rather than 3, and hop-2 recovery is 2 contexts rather than 4. The Phase 4 recommendation remains CONDITIONAL GO, with these corrected counts. The held-out questions were not executed, and Phase 5 was not started.
