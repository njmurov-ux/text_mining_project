# Pilot report, version 3

Phase 2c keeps the 40-question pilot, the pinned Qwen3-4B reader, `reader_v2`, BGE-small at depth 3, and hop-local context. It does not fit a classifier, choose a recovery threshold, or touch the held-out evaluation split. Annotations below are provisional coding-agent labels, not reviewed human labels. The model's evidence-sufficiency score was not used as a label.

## Executive summary

Moving from question-specific candidates to a shared pool of 7,019 paragraphs changes retrieval, but it does not turn the pilot into a retrieval-failure problem. Hop-1 support recall@3 falls from 0.950 to 0.900. Hop-2 support recall@3, on the 33 questions that attempt hop 2, falls from 0.970 to 0.848. Final exact match falls from 0.450 to 0.400 (3 regressions, 1 correction). Most remaining errors are still abstentions, exact-match rejections of acceptable answers, or a misread of evidence that is already on the page.

Query reformulation plus a second BGE retrieval does not change final exact match on any of the 40 questions. The paired difference is 0, and the exploratory bootstrap interval is [0.000, 0.000] only because every pair was unchanged. Hop-1 exact match rises by one question. The intervention is not a viable default recovery action.

The eight proposed features can be computed. Generation log-probability and the evidence-sufficiency score have the clearest rank signal, and the mean and minimum log-probabilities are nearly redundant (correlation 0.98 on condition A). Among non-abstaining answers, condition A has only two provisional semantic errors and condition B has four. That is not a large enough negative class to fit a calibrated logistic regression on this pilot.

**Recommendation: CONDITIONAL GO.** Generate the calibration set with `reader_v2`, question-specific dense retrieval, depth 3, and no reformulation recovery. Do not make the shared corpus the sole experimental setting on the basis of this pilot. Do not fit U0–U5 until a larger labeled sample exists. Do not run the held-out evaluation yet.

## Experimental configuration

Relative to Phase 2b:

- Condition A reuses the verified `reader_v2` generations (`cdbee75f17c01a7cc42f958dc650907174af0554`, 4-bit, hop-local, dense top 3). New work on A is the evidence-sufficiency call and the fresh gold-bridge diagnostic.
- Condition B retrieves from one shared corpus. Condition C adds hop-1 query reformulation and a supplementary BGE retrieval, then regenerates when a new passage fits.
- The corpus pools every candidate paragraph from the pilot (40), development (100), and calibration (300). Evaluation questions are not read. Dedup is first-copy in that split order, then manifest order, then paragraph index. Identity is `75fd07c25f1bbd86`.
- Paragraphs before dedup: 8,800. After dedup: 7,019. Construction took 2.2 seconds. The dense matrix is 7,019 by 384 and took 18.6 seconds to encode. In-memory index size is about 14.2 MB.
- All 80 annotated pilot supporting paragraphs are in the corpus. Retrieval does not see provenance, gold answers, or support flags. Gold-bridge queries are stored as a diagnostic after generation.
- Phase 2b files were not overwritten. Outputs are under `artifacts/phase2c/`.

## Retrieval comparison

|  | A, question-specific | B, shared corpus |
| --- | ---: | ---: |
| Hop-1 support recall@3 | 0.950 | 0.900 |
| Hop-2 support recall@3, if attempted | 0.970 (33) | 0.848 (33) |
| Gold-bridge hop-2 recall@3 | 1.000 | 0.925 |
| Hop-1 exact match | 0.625 | 0.600 |
| Hop-1 token F1 | 0.685 | 0.652 |
| Hop-1 abstention | 0.175 | 0.175 |
| Provisional hop-1 semantic correctness | 0.775 (31/40) | 0.725 (29/40) |
| Final exact match | 0.450 | 0.400 |
| Final token F1 | 0.549 | 0.457 |
| Final exact match given hop-1 exact match | 0.600 (15/25) | 0.500 (12/24) |
| Terminated trajectories | 7 | 7 |

Paired hop-1 exact match from A to B: 22 unchanged correct, 13 unchanged incorrect, 2 corrections, 3 regressions (net −1). Paired final exact match: 15 unchanged correct, 21 unchanged incorrect, 1 correction, 3 regressions (net −2).

The gold-bridge hop-2 drop, from 1.000 to 0.925, is the part that can be attributed to the larger corpus with a correct bridge string. The larger drop in generated-bridge hop-2 recall (0.970 to 0.848) mixes that corpus effect with a different intermediate answer. Those two diagnostics are not interchangeable.

## Recovery comparison

Condition C starts from B. It reformulates every hop-1 subquestion, retrieves three further passages, and regenerates only when at least one new passage fits in the 2,048-token context. Thirteen questions were no-ops. Twenty-seven were regenerated. Reformulation used 40 calls. Reader calls beyond the reused B generations totaled 122 across B and C, plus 80 sufficiency forwards.

| Final exact match, B to C | Count |
| --- | ---: |
| Incorrect to correct | 0 |
| Correct to incorrect | 0 |
| Unchanged | 40 |
| Net change | 0 |

Hop-1 exact match: 1 correction, 0 regressions (net +1). Provisional semantic correctness: the same single net gain. The exploratory 10,000-draw paired bootstrap for the final-EM difference, seed 20261217, is [0.000, 0.000]. That interval is narrow because the paired difference is identically zero, not because 40 questions have established a precise effect. Mean condition-C time was 2.2 seconds per question on top of retrieval, against 1.5 seconds for condition B.

The one hop-1 gain is Yours Fatefully: the reformulated query brought in the drama page's statement that it is a Singaporean series, and the regenerated answer is Singapore. Several other reformulations retrieved a relevant page and the reader still abstained or repeated the same alias. Reformulation is not selected.

## Failure-mode analysis

Counts are provisional. An abstention on a page that does not state the fact is counted as a missing paragraph or a missing fact, not as a generic abstention.

| Primary failure | A | B | C |
| --- | ---: | ---: | ---: |
| None (exact match) | 25 | 24 | 25 |
| Exact-match rejection of a semantic match | 6 | 5 | 5 |
| Abstention although the fact is stated | 3 | 3 | 4 |
| Supporting paragraph and fact absent | 2 | 3 | 2 |
| Page present, necessary fact absent | 2 | 2 | 2 |
| Fact present, answer misread | 2 | 3 | 2 |

Evidence labels, judged from the shown pages and not from the sufficiency score: condition A has 35 sufficient, 1 ambiguous, 4 insufficient. Condition B has 34, 1, and 5. Condition C has 35, 1, and 4.

Support-paragraph presence is not treated as sufficiency. The Sentinel page names Michael Douglas as a star and does not say he produced the film. The retrieved Purvis pages mention the FBI and do not say it was his employer. Both are insufficient even when a gold string happens to occur. Deputy Premier remains ambiguous because the rendered question drops the person. Sherman is sufficient only when the Mississippi page is actually shown; the bare name is still ambiguous. Kristina Lennox-Silva is the clear misread: the page says she is from Puerto Rico and was born in the United States, and the model answers United States.

Shared-corpus retrieval adds a few real misses (Korea and the Purvis page leave the top three; the Japanese war-tactics page stays missing and the model then answers Göring). It does not replace reader abstention and alias mismatch as the main error mass. Condition A already had only two hop-1 support misses.

## Uncertainty feature assessment

All eight features are present for conditions A and B. `answer_occurrence` is missing on the 7 abstentions in each condition because an abstention is not a fact string; that is the Phase 2b rule, not a failed extraction. Answer length and token count are stored as diagnostics and are not in the primary set. No NLI rerun was done.

Individual rank metrics on 40 questions, with the stated negative counts. Average precision is in `phase2c_metrics.json`. Values with fewer than five negatives are descriptive only.

| Feature | A, EM AUROC | A, semantic AUROC | A, semantic, non-abstaining | B, EM AUROC | B, semantic AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| generation_mean_logprob | 0.789 | 0.731 | 0.758 (2 negatives) | 0.805 | 0.790 |
| generation_min_logprob | 0.816 | 0.746 | 0.758 (2 negatives) | 0.839 | 0.818 |
| dense_max_score | 0.547 | 0.703 | 0.403 | 0.659 | 0.787 |
| dense_score_margin | 0.453 | 0.649 | 0.194 | 0.549 | 0.665 |
| retriever_agreement | 0.540 | 0.543 | 0.315 | 0.561 | 0.592 |
| answer_occurrence | 0.480 | 0.484 | 0.484 (2 negatives) | 0.556 | 0.625 |
| question_token_recall | 0.677 | 0.665 | 0.427 | 0.577 | 0.503 |
| evidence_sufficiency_score | 0.663 | 0.882 | 0.540 | 0.728 | 0.826 |

Mean and minimum log-probability correlate 0.979 on A and 0.934 on B. Keeping both in one logistic model would double-count the same signal. Neither correlates strongly with the sufficiency score (A: −0.10, B: 0.20).

The sufficiency score, against the manual sufficient/not-sufficient label, has AUROC 0.986 on A and 1.000 on B. Yes and No are single tokens (ids 9454 and 2753). The score is a two-way normalization of those continuation log-probabilities, not a calibrated probability. A 0.5 cutoff is the wrong operating point: on condition A the Hal Patterson context is manually sufficient and the reader answers University of Kansas, while the sufficiency score is about 0.00006. Most insufficient contexts score even lower, which is why the rank statistic stays high. The same model writes the answer and the sufficiency score, so the two errors can move together.

Dense margin and retriever agreement do not separate non-abstaining semantic errors on this sample. They should not be dropped forever on a 40-question AUROC, and they also should not be treated as established predictors.

## Statistical considerations

Hop-1 exact match is 25/40 on A and 24/40 on B. Provisional semantic correctness is 31/40 and 29/40. Abstentions are 7/40 in every condition. Non-abstaining semantic errors are 2 on A and 4 on B. A logistic regression that uses semantic correctness as the positive class would be asked to learn from a handful of negatives, several of which are formatting disagreements rather than factual mistakes. Exact match adds those formatting cases to the negative class and would train the model to treat acceptable bridges as failures.

The 300-question calibration split is large enough to generate predictions. It is not yet a labeled training set. Full manual labeling of 300 first hops is more annotation than this pilot justifies. A stratified labeled subsample, with abstentions kept as their own class, is the practical next label. Grouped resampling by constituent id is still needed when calibration and development are used together; those splits share constituent ids, and the evaluation split shares none.

The final-EM bootstrap interval is reported only as a description of this paired sample. It is not evidence that reformulation has a precisely zero effect in a larger population.

## Computational cost

The Kaggle run used the pinned 4-bit reader on CUDA, peak allocated memory 2.83 GB, wall time 329 seconds. That includes corpus construction, the 18.6-second embedding, conditions B and C, gold-bridge diagnostics, and 80 sufficiency forwards. Condition A generations were not recomputed.

A calibration run of 300 questions in the condition-A configuration is mostly two reader calls per question, on the order of 15–25 GPU minutes after the model is loaded, plus labeling time that is not GPU time. Adding the shared corpus does not require re-encoding if the corpus id stays `75fd07c25f1bbd86`. Adding sufficiency is one extra forward per hop-1 context. Reformulation is a similar extra cost and, on this pilot, does not buy final exact match. Held-out generation of 400 questions should wait until the calibration analysis is specified. None of these estimates include fitting a classifier.

## Comparison with Mo et al. (2026)

The design follows their question more than their pipeline: how often a multi-hop failure is a missing fact versus a reader that will not use a fact it was shown. Their public implementation was not executed, and this phase does not claim to reproduce their numbers.

Similarities: retrieval errors are separated from evidence that is present but not used; an explicit sufficiency judgment is kept apart from answer correctness; a closed pilot is used before any trained verifier.

Differences: the corpus is the pooled candidate paragraphs of 440 in-project questions, not an open collection and not their released index. The annotated two-hop decomposition is retained, so the system does not discover subquestions. The reader and the sufficiency probe are the same Qwen checkpoint, so their errors are dependent. No model is trained. Depth, prompt, and retriever are frozen from Phase 2b. Those choices make a small retrieval drop unsurprising: the support pages are still inside a 7,019-document in-domain pool, and BGE often ranks them in the top three. A fact-grounding gap, if it appears, still shows up here as abstention or a misread on pages that already contain the answer.

## Recommendation

**CONDITIONAL GO.**

Proceed to calibration generation under this configuration:

- Prompt `reader_v2`, Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`, 4-bit, FP16 compute.
- Retrieval: question-specific BGE-small, depth 3, hop-local context, abstention terminates the trajectory.
- No default reformulation recovery. No NLI feature.
- Shared-corpus retrieval stays a secondary contrast, not the only setting, unless a later labeled sample shows a real increase in missing-evidence errors.
- Do not fit the logistic regression, and do not run the held-out split, until the provisional labels have been reviewed and a calibration labeling plan is fixed.

The conditions for dropping the shared corpus or the sufficiency score entirely are not met either. Both produced interpretable measurements. They are not yet part of the default prediction pipeline.
