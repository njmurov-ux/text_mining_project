# Phase 3b human validation

The blinded review covers all 123 evidence contexts. Agreement with the Phase 3b labels is 80.5% on this deliberately oversampled sample, and Cohen's kappa is 0.69. The disagreements are concentrated in the ambiguous category and follow a readable policy difference. After the human labels replace the provisional labels for those 123 contexts, the development S1 result stays close to the Phase 3b finding: AUROC 0.958 and Brier score 0.056, against 0.964 and 0.057 before.

Percentage agreement and kappa below describe the review sample. That sample contains every original insufficient context, every original ambiguous context, and only 20 of the original sufficient contexts. These figures are not estimates of agreement on the full calibration and development sets.

## Review completeness

All 123 question ids in `phase3b_human_review_completed.csv` have a label in {sufficient, insufficient, ambiguous}. Each id joins to the original Phase 3 label and to the Phase 3b revised label. The review file was prepared from the blinded packet: the reviewer saw the subquestion and the three passages shown to the reader, and did not see the generated answer, the reference answer, or the automatic label.

The 123 contexts are 97 calibration and 26 development. The human labels are 40 sufficient, 62 insufficient, and 21 ambiguous. Confidence was recorded as high for 70, medium for 45, and low for 8.

The other 277 hop-1 contexts were not in the review. They keep the Phase 3b revised label. Hop-2 and recovery contexts were outside this review, so those later Phase 3b results are not re-estimated here.

## Agreement with the automatic labels

The primary comparison is against the Phase 3b revised labels, because those are the labels used in the Phase 3b classifier. Agreement with the original Phase 3 labels is reported beside it.

| Comparison | Agree | Percentage agreement | Cohen's kappa |
| --- | ---: | ---: | ---: |
| Human versus Phase 3b revised | 99 / 123 | 80.5% | 0.687 |
| Human versus original Phase 3 | 98 / 123 | 79.7% | 0.671 |

Three Phase 3b revisions are in this sample. The human kept the revised ambiguous label for G.O.R.A. and for Sultan Ahmed, and restored sufficient for Edward Smith, where the passage states the White Star Line.

Confusion matrix against the Phase 3b revised labels. Rows are the automatic label. Columns are the human label.

| Revised \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 19 | 0 | 0 |
| Insufficient | 6 | 60 | 1 |
| Ambiguous | 15 | 2 | 20 |

Confusion matrix against the original Phase 3 labels.

| Original \ human | Sufficient | Insufficient | Ambiguous |
| --- | ---: | ---: | ---: |
| Sufficient | 20 | 0 | 0 |
| Insufficient | 6 | 60 | 3 |
| Ambiguous | 14 | 2 | 18 |

On the 85 contexts where both the revised label and the human label are definite, agreement is 79 / 85 (92.9%) and kappa is 0.817. That binary comparison is the one closest to the classifier target. It still sits inside the oversampled review sample.

Agreement is higher when the reviewer marked high confidence: 64 / 70 high-confidence contexts match the revised label, against 29 / 45 medium-confidence contexts and 6 / 8 low-confidence contexts.

## Agreement by annotation category

The review strata are the original Phase 3 categories used to draw the sample.

| Original category | Reviewed | Human agrees with original | Human agrees with revised | Human labels |
| --- | ---: | ---: | ---: | --- |
| Insufficient | 69 | 60 / 69 (87.0%) | 62 / 69 (89.9%) | 60 insufficient, 6 sufficient, 3 ambiguous |
| Ambiguous | 34 | 18 / 34 (52.9%) | 18 / 34 (52.9%) | 18 ambiguous, 14 sufficient, 2 insufficient |
| Sufficient sample | 20 | 20 / 20 (100%) | 19 / 20 (95.0%) | 20 sufficient |

By the Phase 3b revised category, the same sample is 19 sufficient, 67 insufficient, and 37 ambiguous. Human agreement is 19 / 19 on the revised sufficient contexts, 60 / 67 on the revised insufficient contexts, and 20 / 37 on the revised ambiguous contexts.

Kappa is not reported inside a single original category. In those slices the automatic label is constant, so kappa does not measure the three-class agreement.

The sufficient result is a sample of 20, not a review of every sufficient context. The insufficient and ambiguous results cover every context that originally received that label.

## Disagreements

Twenty-four contexts have a human label different from the Phase 3b revised label. Twenty are calibration and four are development. The types below are a reading of the subquestion, the passages, and the two written notes. They describe this sample.

| Type | Count | What happened |
| --- | ---: | --- |
| Several stated answers | 10 | The passage names more than one team, employer, school, spouse, or place. The automatic label stayed ambiguous. The human treated a stated answer as sufficient, and often noted that more than one value was present. |
| Inference beyond a stated fact | 4 | The human accepted a continent, citizenship, nationality, or licence area that the passages support only by inference. The automatic label required the requested fact to be stated. |
| Stated answer, automatic label kept ambiguous | 2 | The earlier re-audit had already called the context sufficient. Phase 3b kept the original ambiguous label. The human agreed with the re-audit. |
| Underspecified question | 2 | The human answered from the most natural reading, FIFA World Cups or New Delhi railway station, while noting the missing specification. The automatic label treated the missing specification as unresolved. |
| Missing relation, human stricter | 2 | The human marked insufficient because the requested relation is absent. The automatic label had used ambiguous. |
| Answer granularity | 1 | WIAL is placed in Wisconsin, Altoona, and Eau Claire. The human called that sufficient and noted the unclear level. |
| Current value versus history | 1 | The human used the current team, Houston. The automatic label treated the draft team as a second supported answer. |
| Entity name mismatch | 1 | The human treated Jirapa Municipal as Jirapa District. The automatic label required the named entity. |
| Question target unclear | 1 | The human marked the lyrics question ambiguous because the passages give the songwriters and not the lyric text. The automatic label had used insufficient. |

The largest group is the multi-answer policy. Phase 3b treated several equally stated answers as ambiguous, on the rule that stating several answers is not the same as establishing one answer. The human reviewer often accepted the context as sufficient when at least one answer was stated, including cases the notes themselves describe as having multiple values. That is a definition difference. It is systematic, and it is interpretable.

The second group is the stated-fact rule. Four calibration contexts moved from insufficient to sufficient because the human accepted an inference the automatic annotator had refused. In all four, the saved sufficiency score is already near 1. The model and the human both treated the context as answerable. The automatic label did not.

Two contexts moved the other way. For Henry's favourite child, and for the creature on a U.S. island territory, the human marked insufficient because the relation is not stated. Those two scores are near 0.

No reviewed sufficient context was moved to insufficient. The 20 sampled sufficient contexts were all marked sufficient by the human. That sample is too small, and too selective, to stand for every sufficient context in the dataset.

## S1 after the human labels

S1 was refit with the same protocol as Phase 3b. The human label was used for each of the 123 reviewed contexts. The Phase 3b revised label was kept for the other 277 hop-1 contexts. Ambiguous contexts stay out of the binary fit. Groups were built before that filter. S0 uses the training-fold prevalence. Development predictions come from a fit on all eligible calibration contexts.

The validated hop-1 counts are 235 sufficient, 50 insufficient, and 15 ambiguous on calibration, and 82 sufficient, 12 insufficient, and 6 ambiguous on development. Phase 3b had 218, 55, and 27 on calibration, and 78, 12, and 10 on development. The development insufficient count is unchanged.

| Result | Phase 3b revised labels | Human labels where reviewed |
| --- | ---: | ---: |
| Calibration definite contexts | 273 | 285 |
| Calibration S1 pooled AUROC | 0.899 | 0.943 |
| Calibration S1 within-fold AUROC | 0.910 | 0.950 |
| Calibration S1 Brier score | 0.083 | 0.062 |
| Calibration S0 Brier score | 0.161 | 0.145 |
| Calibration S1 Brier difference versus S0, 95% interval | [−0.104, −0.052] | [−0.108, −0.057] |
| Development definite contexts | 90 | 94 |
| Development S1 AUROC | 0.964 | 0.958 |
| Development S1 Brier score | 0.057 | 0.056 |
| Development S0 Brier score | 0.121 | 0.114 |
| Development raw-score Brier score | 0.080 | 0.087 |

On the human-augmented labels, the calibration S1 AUROC interval from 5,000 grouped resamples is [0.894, 0.978], and the Brier interval is [0.045, 0.082]. The development S1 AUROC interval is [0.913, 0.990], and the Brier interval is [0.034, 0.081]. The development Brier difference of S1 versus S0 has interval [−0.097, −0.018]. No resample was dropped for containing only one class. These intervals resample fixed predictions. They do not refit the model and they do not redraw the labels.

A sensitivity fit that drops calibration questions sharing a constituent with the development set leaves the development S1 AUROC at 0.958 and the Brier score at 0.056. The split file was not edited.

The development lowest fifth contains 19 of the 94 definite contexts. It recovers 11 of the 12 insufficient contexts, the same recall as in Phase 3b.

## How the classifier comparison should be read

The development result is the closer check of robustness. The insufficient count stayed at 12, the AUROC moved from 0.964 to 0.958, and the Brier score moved from 0.057 to 0.056. S1 still ranks the development contexts and still improves on the prevalence baseline. Four development contexts that Phase 3b had excluded as ambiguous entered the fit as sufficient. One of them, Albert Ferrer, has a sufficiency score near 0, which is enough to account for the small AUROC decline.

The calibration AUROC rose from 0.899 to 0.943. That rise is not evidence that the model itself changed. The evaluation labels changed. Six calibration contexts moved from insufficient to sufficient, and each of those six already had a sufficiency score near 1. Most of the ambiguous contexts that the human marked sufficient also had scores near 1. The two contexts moved from ambiguous to insufficient had scores near 0. Relabeling in the same direction as the score raises AUROC. The calibration Brier score also moved, from 0.083 to 0.062, for the same reason: the label set is easier for a score that already separated these contexts.

S1 remains a monotone function of the sufficiency logit, so its AUROC equals the raw-score AUROC. On the human-augmented calibration labels that shared AUROC is 0.951 for the unfitted raw score and 0.943 for the out-of-fold S1 probabilities. The raw calibration Brier score is 0.075, and the S1 Brier score is 0.062. The calibration gain from S1 is still in the probability.

## Assessment against the review criteria

All 123 observations have a human label, and each label joins to the original and revised automatic annotations.

Agreement on this oversampled sample is 80.5%, with kappa 0.687. That kappa sits just under the 0.70 figure that would have been encouraging on its own. The shortfall is concentrated in the ambiguous category, where agreement is 20 / 37. The sufficient sample and the insufficient category agree more closely, and the definite binary labels agree at 92.9%. The pattern is a documented policy difference on multiple answers and inferred facts. It is not a scatter of reversed sufficient and insufficient labels.

The principal development result remains close to the Phase 3b finding after the human labels are introduced. The calibration figures move further, and that movement follows the label changes. Hop-2 transfer and the recovery experiment were not part of this review.

The Phase 3b recommendation is not rewritten here. Phase 4 and Phase 5 were not started.

## Files

- `phase3b_validated_annotations.csv`: all 400 hop-1 calibration and development contexts, with the original label, the Phase 3b revised label, the human label where one exists, and the label used for the refit.
- `phase3b_human_validation_metrics.json`: agreement statistics, the confusion matrices, the disagreement list, the refit metrics, and the bootstrap intervals.
