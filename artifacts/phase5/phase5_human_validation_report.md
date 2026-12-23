# Phase 5 human validation

An independent review of 60 ordinary held-out evidence contexts agrees with the coding-agent labels on 43 of 60 sampled contexts. That unweighted sample agreement is 71.7%, and Cohen's kappa is 0.545. After the sampling weights are applied, estimated agreement on the 717 ordinary R00 contexts is 79.3%. The disagreements are one-sided: every provisional sufficient label was confirmed, and the coding agent never marked a context sufficient when the human reviewer did not. The main systematic difference is the multiple-answer rule. The coding agent treated several equally stated answers as ambiguous. The human reviewer usually treated those contexts as sufficient and listed the stated answers.

Using the human labels as the calibration target, the hop-1 S1 Brier score remains lower than the raw Brier score. At hop 2, the adjusted S1 Brier score remains lower than both the raw score and unadjusted S1. Unadjusted S1 does not lower the hop-2 Brier score on this small human-labeled sample. The sample is small, so these comparisons are directional checks rather than significance tests.

The S1 coefficients, the hop-2 intercept, the 0.5 threshold, and the Phase 5 exact-match results were left unchanged.

## Review sample and completeness

The sample contains 60 ordinary R00 contexts drawn with seed `20261217`. Hop-1 strata contributed 12 sufficient, 12 insufficient, and 6 ambiguous contexts. Hop-2 strata, restricted to contexts actually reached under R00, contributed the same sample sizes. The six population sizes are 255, 88, 57, 139, 131, and 47. Each sampling weight is the stratum population divided by the stratum sample.

All 60 `review_id` values in `phase5_human_evidence_review_completed.csv` join to the key. One spreadsheet export left the third passage of review `H77D46C8` unclosed, which shifted that row's human fields one column to the right. The recovered annotation is answer `Pyrrhus, Deidamia and Troias`, label `sufficient`, confidence `high`, and the justification that passage 1 names those three children. The submitted completed file was left unchanged. The other 59 rows parsed directly.

The human labels are 37 sufficient, 16 insufficient, and 7 ambiguous. Confidence is high on 49 contexts, medium on 9, and low on 2.

Sample agreement describes the 60 reviewed contexts. The sample over-represents insufficient and ambiguous contexts relative to the ordinary R00 population. Population-weighted figures use the sampling weights and estimate agreement on the 717 ordinary R00 contexts.

## Agreement

| Comparison | Agree | Sample agreement | Weighted agreement | Sample kappa |
| --- | ---: | ---: | ---: | ---: |
| All reviewed contexts | 43 / 60 | 71.7% | 79.3% | 0.545 |
| Hop 1 | 20 / 30 | 66.7% | 79.0% | 0.462 |
| Hop 2 | 23 / 30 | 76.7% | 79.8% | 0.628 |
| Both labels definite | 40 / 44 | 90.9% | 94.3% | 0.814 |

The weighted kappa on the full sample is 0.614. Weighted agreement is higher than sample agreement because provisional sufficient contexts, which agree completely, carry the largest population weights.

On the 44 contexts where both the provisional label and the human label are definite, agreement is 40 / 44. That binary comparison is the one closest to the calibration target. It still sits inside the stratified review sample.

Agreement is 38 / 49 when the reviewer marked high confidence, 3 / 9 at medium confidence, and 2 / 2 at low confidence. The medium-confidence disagreements are mostly the multiple-answer and inference cases.

## Agreement by provisional category

| Provisional category | Reviewed | Human agrees | Sample agreement | Weighted agreement | Human labels |
| --- | ---: | ---: | ---: | ---: | --- |
| Sufficient | 24 | 24 | 100% | 100% | 24 sufficient |
| Insufficient | 24 | 16 | 66.7% | 68.3% | 16 insufficient, 4 sufficient, 4 ambiguous |
| Ambiguous | 12 | 3 | 25.0% | 24.2% | 3 ambiguous, 9 sufficient |

Inside one provisional category the coding-agent label is constant, so kappa is reported only for the three-class sample.

By hop and provisional category, sample agreement is 12 / 12 on hop-1 sufficient, 7 / 12 on hop-1 insufficient, 1 / 6 on hop-1 ambiguous, 12 / 12 on hop-2 sufficient, 9 / 12 on hop-2 insufficient, and 2 / 6 on hop-2 ambiguous. Within a single stratum the sampling weight is constant, so the sample and weighted agreements coincide.

## Confusion matrix

Rows are the provisional coding-agent label. Columns are the human label.

| Provisional \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 24 | 0 | 0 |
| Insufficient | 4 | 16 | 4 |
| Ambiguous | 9 | 0 | 3 |

Hop 1:

| Provisional \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 12 | 0 | 0 |
| Insufficient | 3 | 7 | 2 |
| Ambiguous | 5 | 0 | 1 |

Hop 2:

| Provisional \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 12 | 0 | 0 |
| Insufficient | 1 | 9 | 2 |
| Ambiguous | 4 | 0 | 2 |

## Disagreement patterns

Seventeen contexts have a different human label. The transitions are 9 ambiguous to sufficient, 4 insufficient to sufficient, and 4 insufficient to ambiguous. No provisional sufficient context was relabeled, and no human label moved from sufficient or ambiguous to insufficient.

The coding agent underestimates sufficiency in this sample. Thirteen contexts that the human marked sufficient had been marked insufficient or ambiguous. The coding agent does not overestimate sufficiency here: all 24 provisional sufficient labels were confirmed.

The coding agent also disagrees with the human reviewer when several answers are possible. Nine of the 12 provisional ambiguous contexts were marked sufficient by the human reviewer. In seven of those nine, the passages state more than one employer, team, child, participant, cast member, or award, and the human answer lists those stated values. The other two treat a French expansion and its English translation, or a competitive Tony and a later special Tony, as one settled reading.

| Pattern | Count | What happened |
| --- | ---: | --- |
| Several stated answers | 7 | The passages name more than one equally supported value. The coding agent marked the context ambiguous. The human marked it sufficient and listed the stated answers. |
| Equivalent or secondary mention | 2 | FIFA's French name and English translation, and Hepburn's 1954 Tony for Ondine beside a 1968 Special Tony with no stated work. The coding agent marked both ambiguous. The human marked both sufficient. |
| Inference or near match | 4 | The human accepted Bill Gates for the 2007 IPTV remark, Luke Bryan from the title track, the Census Bureau as CCD creator, and the Naches River as the Little Naches mouth. The coding agent required a more explicit statement and marked the context insufficient. |
| Underspecified or malformed question | 4 | A garbled White Princess hop-2 question, "when did 1986 first exist", an NBA point-average question with no averaging period, and "who plays the girl" in Spider-Man: Homecoming. The coding agent marked these insufficient. The human marked them ambiguous. |

The seven multiple-answer cases are Said Ashour's employers, Ilsinho's teams, Philip Seymour Hoffman's Academy recognition, Stig Olin's children, the Kentish Knock participants, Aeacides' children, and the Carolina Moon cast. This is the same policy difference already seen in the Phase 3b human review: stating several answers was treated as ambiguous by the coding rule and as sufficient by the human reviewer when the stated values could be listed.

The four insufficient-to-ambiguous cases are a boundary difference on questions that do not identify a single target. They change the three-class agreement more than they change the binary sufficient / insufficient distinction.

## Calibration against the human labels

Binary calibration uses the human label. Human ambiguous contexts are excluded. Provisionally ambiguous contexts stay in the comparison when the human label is definite. Hop 1 therefore uses 27 contexts: 20 sufficient and 7 insufficient, after excluding 3 human ambiguous contexts and including 5 provisionally ambiguous contexts. Hop 2 uses 26 contexts: 17 sufficient and 9 insufficient, after excluding 4 human ambiguous contexts and including 4 provisionally ambiguous contexts. Both hops have enough observations in each binary class to report AUROC. Raw probability and S1 are monotonic transforms of the same logit, so they share AUROC. The hop-2 intercept is also monotonic, so adjusted S1 shares that AUROC as well.

Log loss clips probabilities to `[1e-6, 1 - 1e-6]`, the same convention used in the Phase 5 evaluation.

Unweighted scores describe the eligible review contexts. Weighted Brier scores use the original sampling weights on those same eligible contexts.

### Hop 1

| Score | n | AUROC | Brier | Weighted Brier | Log loss | Mean probability | Observed sufficient rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 27 | 0.864 | 0.182 | 0.165 | 1.666 | 0.706 | 0.741 |
| S1 | 27 | 0.864 | 0.142 | 0.106 | 0.454 | 0.747 | 0.741 |

The S1 minus raw Brier difference is -0.040 on the unweighted sample and -0.059 after weighting. The weighted human sufficient rate on the eligible hop-1 contexts is 0.863. The hop-1 calibration improvement therefore keeps the same direction under the human labels.

### Hop 2

| Score | n | AUROC | Brier | Weighted Brier | Log loss | Mean probability | Observed sufficient rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 26 | 0.889 | 0.115 | 0.117 | 1.594 | 0.769 | 0.654 |
| S1 | 26 | 0.889 | 0.119 | 0.121 | 0.413 | 0.773 | 0.654 |
| Adjusted S1 | 26 | 0.889 | 0.101 | 0.102 | 0.345 | 0.673 | 0.654 |

Adjusted S1 minus raw Brier is -0.015 unweighted and -0.015 weighted. Adjusted S1 minus unadjusted S1 is -0.018 unweighted and -0.018 weighted. Unadjusted S1 minus raw Brier is +0.003 unweighted and +0.003 weighted. Unadjusted S1 still lowers log loss relative to the raw score, from 1.594 to 0.413, because the raw probabilities remain extreme. On this human-labeled hop-2 sample, the Brier improvement that persists is the frozen hop-2 intercept, not the unadjusted S1 map alone. The weighted human sufficient rate is 0.648, and the adjusted mean probability is 0.669.

These eligible samples are small. The comparison asks whether the calibration direction remains visible under independent labels. It does for hop-1 S1 and for hop-2 adjusted S1.

## Implications for the scientific conclusions

The Phase 5 exact-match comparison does not use these evidence labels. P5 exact match 0.315, P0 exact match 0.268, and the P5 minus P2 contrast remain the primary held-out results.

The Phase 5 calibration result was computed on provisional labels. This review supports the hop-1 claim that S1 improves the Brier score, and it supports the hop-2 claim that the frozen intercept improves the Brier score. It does not support a hop-2 Brier improvement from unadjusted S1 on the human-labeled sample. Because the human review covers 60 contexts, the earlier full-population provisional figures remain the Phase 5 calibration estimates. The human sample is a robustness check on direction.

The provisional sufficient labels look stable in this sample. The provisional ambiguous labels do not. Nine of 12 reviewed ambiguous contexts were judged sufficient by the human reviewer, usually because several answers were stated. Phase 5 excluded provisional ambiguous contexts from binary calibration. If those contexts were instead labeled by the human rule, some of them would enter the definite set as sufficient. That would change the labeled prevalence. It would not, by itself, rewrite the exact-match comparison.

The coding-agent labels remain provisional outside this 60-context sample. The review does not justify refitting S1, changing the hop-2 intercept, or moving the 0.5 threshold.
