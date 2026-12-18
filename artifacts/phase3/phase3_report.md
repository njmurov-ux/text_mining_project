# Phase 3 report: uncertainty estimation

**Recommendation: NO-GO for adaptive recovery.**

The retrieval corpus, reader comparison, calibration predictions, and exploratory logistic models are complete. The fitted probabilities do not improve on the constant base rate by enough to justify a recovery threshold. All semantic labels are provisional coding-agent judgments. No held-out question was executed, and no recovery policy was run.

## Frozen configuration

- Corpus `20e30986060724f3`: 101,788 unique paragraphs. The Phase 2d training prefix `ad4166942627707b` is unchanged. The official validation file contributed 17,364 additional paragraphs after deduplication. Only paragraph titles and texts were retained. Question text, answers, decompositions, and support flags from that file were discarded.
- Reader: `reader_v2_best_effort`, Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Retriever: BGE-small revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, depth 3, hop-local context. BM25 was built on the same 101,788 documents.
- Splits: prompt comparison 100, calibration 300, development 100. The 400 held-out evaluation questions were not generated.
- Proposed estimator, conditional on review: compact U5 with minimum answer-token log-probability, maximum dense score, and the evidence-sufficiency score. L2 logistic regression, C = 0.1, no class weights. This is exploratory. It is not a recovery rule.

## 1. Which reader was selected, and why?

`reader_v2_best_effort` was selected by the rule that was written down before any reader output was inspected.

On the 100 paired diagnostic questions, with provisional semantic labels:

| Measure | reader_v2 | best-effort | Difference (best-effort minus reader_v2) | 95% CI |
| --- | ---: | ---: | ---: | --- |
| Parser coverage | 0.80 | 0.98 | +0.18 | — |
| Annotated coverage | 0.80 | 0.86 | +0.06 | — |
| Semantic success | 0.73 | 0.72 | −0.01 | [−0.03, 0.00] |
| Final exact match | 0.26 | 0.27 | +0.01 | [−0.03, 0.06] |
| Hop-1 exact match | 0.53 | 0.53 | 0.00 | [0.00, 0.00] |

Coverage is the share of hop-1 outputs that are neither abstentions nor malformed. Annotated coverage counts recognizable prose refusals as abstentions even when the parser accepted them. Semantic success counts only answers labeled correct. Abstentions are not successes. The denominator is all 100 questions.

The pre-registered rule selects best-effort when coverage rises and neither semantic success nor final exact match falls by more than five points. Both the parser definition and the annotated-abstention sensitivity meet that rule. Factual-error rate was not a selection criterion. It rose from 0.04 to 0.10.

The extra coverage did not add correct answers. Where reader_v2 abstained (20 questions), best-effort was correct on 0, incorrect on 5, uncertain on 2, and still a refusal on 13. Nineteen of those twenty were passed to hop 2. Supporting-paragraph recall on that extra set was 0.053. On the 79 questions where both prompts attempted hop 2, hop-2 support recall was identical, 0.684.

The first-hop passages were the same for every pair. Hop 2 used the answer that prompt actually generated. Abstentions and malformed outputs were not substituted as bridge entities. Thirteen best-effort refusals were single-line prose, so the parser treated them as valid bridges. That is a defect of the best-effort output, not a hidden gold substitution.

## 2. How prevalent are genuine factual errors?

Under the selected prompt, definite semantic errors are scarce.

| Split | Correct | Incorrect | Uncertain, excluded | Abstention, excluded |
| --- | ---: | ---: | ---: | ---: |
| Calibration | 223 | 16 | 9 | 52 |
| Development | 82 | 2 | 3 | 13 |

The 16 calibration errors are 5.3% of the 300 calibration questions and 6.7% of the 239 definite non-abstaining answers. Four of the prompt-comparison best-effort answers were incorrect despite sufficient evidence. Incorrect answers with insufficient evidence, and answers that match a reference the pages do not state, are counted separately in the annotations. They were not relabeled to enlarge the negative class.

## 3. Is the annotation quality sufficient?

It is sufficient to screen the estimator, and it is not yet a confirmed gold standard.

Stage A judged the rendered subquestion and the three shown passages before the answer or the reference was visible. Stage B then judged the answer. Exact match was not the label. A gold string in a passage was not treated as support for the relation. Recognizable refusals were labeled abstentions even when they were not the string “insufficient evidence.”

Across calibration and development, 297 contexts were sufficient, 69 insufficient, and 34 ambiguous. Labels from the coding agent are marked `provisional` / `coding_agent`. The review queue has 139 rows: every incorrect or uncertain answer, every questionable or ambiguous reference, every insufficient or ambiguous context, and 20 reproducibly sampled correct answers. Estimators fitted on these labels are exploratory.

## 4. Which uncertainty features have predictive value?

On the 239 definite calibration answers, the raw feature rankings are:

| Feature | AUROC vs semantic correctness | AUROC vs exact match |
| --- | ---: | ---: |
| Minimum answer log-probability | 0.820 | 0.800 |
| Mean answer log-probability | 0.802 | 0.765 |
| Evidence-sufficiency score | 0.717 | 0.729 |
| Retriever agreement | 0.621 | 0.581 |
| Question-token recall | 0.561 | 0.611 |
| Answer occurrence | 0.538 | 0.728 |
| Dense margin | 0.530 | 0.617 |
| Maximum dense score | 0.505 | 0.635 |

No calibration feature was missing. Mean and minimum log-probability correlate at 0.772, so the combined model keeps only the minimum. Answer occurrence and the dense scores track exact match more than semantic correctness. The sufficiency score tracks annotated evidence sufficiency separately, with AUROC 0.912 on 276 contexts labeled sufficient or insufficient. That is a different target. Correct evidence does not make the intermediate answer correct, and the primary target was not redefined.

The raw log-probability ranking does not survive grouped cross-validation. The one-feature logistic model has out-of-fold AUROC 0.594. Fold-wise refits with 16 negatives do not preserve the raw ordering.

## 5. Does combining feature groups improve discrimination?

No reliable improvement was found.

The calibration minority class is 16, which is inside the pre-registered 10–29 band. The seven-feature model was not fit. Each fitted model has at most three features, with predefined C = 0.1 and no class weighting or oversampling. U5 is the compact model: minimum log-probability, maximum dense score, and the sufficiency score.

Out-of-fold AUROC on 239 calibration answers: U0 0.500, U1 0.594, U2 0.495, U3 0.563, U4 0.515, U5 0.588. The paired bootstrap difference in AUROC for U5 minus U0 is 0.088 with 95% interval [−0.093, 0.263]. The interval includes zero and is wide. Development has two definite errors, so its AUROC values are not a confirmation. Seven hundred of 5,000 development bootstrap draws were one-class and were excluded from the AUROC interval.

## 6. Are the probabilities reasonably calibrated?

They mostly reproduce the base rate. They are not sharp enough to rank errors.

The calibration prevalence of semantic correctness, among definite non-abstaining answers, is 0.933. U0 Brier score is 0.0625. Compact U5 Brier score is 0.0641. The paired difference, U5 minus U0, has 95% interval [−0.002, 0.006]. Log loss moves in the same direction: 0.246 versus 0.251. The reliability diagram uses five equal-count bins. Predicted probabilities for the compact model sit in a narrow band; the terciles of the scored answers fall at 0.941 and 0.945.

The standardized compact coefficients are positive: minimum log-probability 0.207, maximum dense score 0.027, sufficiency score 0.304, intercept 2.71. The signs match the expectation that higher generation confidence and a higher sufficiency score go with correctness. The dense-score coefficient is nearly zero. These are regularized associations, not causes. The optimizer converged in 7 iterations.

## 7. Are the results robust to dependent questions and borderline labels?

The calibration result is not driven by the questions that share a constituent with development. Twenty-six definite calibration rows are linked to development. On the other 213, U5 out-of-fold AUROC is 0.588 and U0 remains 0.500. Brier remains slightly worse for U5 (0.066 versus 0.065). The original split file was not edited.

Nine calibration answers and three development answers are semantically uncertain. They were excluded from fitting and were not coded as errors. The negative class is small enough that changing a handful of borderline labels could move the minority count, but it would not create a stable seven-feature model unless many currently correct answers were overturned. That was not done.

## 8. How does intermediate uncertainty relate to downstream failures?

On the 400 calibration and development questions, final-answer exact match is associated with the provisional hop-1 label. This is not an oracle intervention.

| Hop-1 group | n | Final exact match | Final token F1 |
| --- | ---: | ---: | ---: |
| Semantically correct | 305 | 0.420 | 0.510 |
| Semantically incorrect | 18 | 0.167 | 0.211 |
| Grounded | 302 | 0.427 | 0.515 |
| Unsupported | 25 | 0.120 | 0.213 |
| Usable bridge | 229 | 0.441 | 0.535 |
| Needs normalization | 63 | 0.413 | 0.499 |
| Unusable bridge | 101 | 0.050 | 0.092 |

The compact-model confidence terciles move final exact match only from 0.370 to 0.439. The probability range inside those terciles is about half a percentage point. An unusable bridge, which includes abstentions and non-answers, is the grouping most strongly tied to final-answer failure.

## 9. Is there enough evidence to start adaptive recovery?

No. A recovery rule needs probabilities that rank incorrect intermediate answers above the base rate and that stay calibrated when low-confidence cases are held out. Compact U5 does not beat U0 on Brier score, and its AUROC advantage is compatible with noise. Development supplies two definite errors. The risk-coverage curve is diagnostic only. No threshold was chosen.

Measured speed, for a later design rather than a policy: on one Tesla T4 the selected pipeline took 1,692 seconds for 300 calibration questions (594 reader calls, 1.51 seconds per call) and 533 seconds for 100 development questions (198 reader calls, 1.41 seconds per call). One extra reader call on each of these 400 questions would be about 10 minutes of generation. The held-out 400 questions were not timed because they were not run.

## Proposed estimator, pending review

Keep corpus `20e30986060724f3` and the selected best-effort prompt as the generation record. Do not treat that prompt as settled if the prose refusals are judged unacceptable; replacing it would require regenerating calibration and development.

Keep compact U5 as the only combined probability model: minimum log-probability, maximum dense score, sufficiency score, standardized within folds, C = 0.1. Do not use it to trigger recovery. Abstentions can already be handled by the deterministic refusal check, with the caveat that best-effort refusals are often not the canonical string.

## Acceptance

AC1–AC11 are met. The negative classifier result was not repaired by changing labels, features, or the retrieval setup.
