# Phase 4 report: adaptive evidence recovery

**Recommendation: CONDITIONAL GO.**

The adaptive policy can be frozen for the held-out evaluation. On the 100 development questions, selective recovery at both hops raised final exact match from 30% to 35% and provisional semantic accuracy from 34% to 39%, with 0.47 interventions per question. Unconditional recovery reached 33% exact match and used 1.89 interventions per question. The random policy matched to the same intervention budget had an expected exact match of 31.0%. These development differences are small, the grouped intervals include zero for exact match, and the new hop-2 and final-answer labels are provisional. Phase 5 was not started. The 400 held-out questions were not executed.

## Frozen configuration

- Dataset: MuSiQue-Ans. Calibration 300, development 100, held-out 400 unused. Seed `20261217`.
- Corpus `20e30986060724f3`: 101,788 unique paragraphs.
- Dense retriever: BGE-small revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, initial depth 3.
- Reader: Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, conservative `reader_v2`.
- Recovery: top 10 BGE passages union top 10 BM25 passages, deduplicated and reranked by `BAAI/bge-reranker-base` revision `2cfc18c9415c912f9d8155881c133215df768a70`. The reader sees the top 3 reranked passages. At most one recovery is allowed at each hop.
- Uncertainty model: human-augmented S1 logistic regression, L2, C = 0.1, no class weights, standardized on the calibration set only. Ambiguous calibration contexts were excluded from the binary fit.
- Intervention rule: intervene if the hop-specific calibrated probability is below 0.5. The cutoff was fixed in advance. It was not chosen by development accuracy.

The Kaggle hop-2 recovery run used a Tesla T4. The corpus was encoded again in 281 seconds because the new session had no embedding cache. The recovery run then took 1,279 seconds. Reranking accounted for 916 seconds. The reader made 92 new calls and reused 84 identical contexts. Peak GPU memory was 2.8 GB.

## 1. Uncertainty estimator

The S1 fit on `phase3b_validated_annotations.csv` reproduced the human-validation parameters to numerical precision. The absolute differences in the coefficient, intercept, scaler mean, scaler scale, development AUROC, and development Brier score were all 0.

| Parameter | Frozen value |
| --- | ---: |
| Coefficient | 1.4786597542999123 |
| Intercept | 2.162251704101427 |
| Scaler mean | 16.668859655782132 |
| Scaler scale | 13.239036548885128 |
| Development eligible contexts | 94 |
| Development AUROC | 0.958 |
| Development Brier score | 0.056 |

The predictor remains `z = log P(Yes) - log P(No)`. The hop-1 probability is the logistic map of the standardized logit.

### Second-hop intercept

The unadjusted S1 map still ranked hop-2 contexts, with AUROC 0.857, but its mean probability was too high. The intercept adjustment

`p2 = sigmoid(logit(p1) + delta2)`

was estimated by minimizing binary log loss on the 71 definite baseline hop-2 development annotations. The slope and the calibration standardization stayed fixed. The fitted adjustment is `delta2 = -0.9393`.

| Hop-2 quantity | Before | After |
| --- | ---: | ---: |
| Mean probability, definite contexts | 0.708 | 0.592 |
| Observed sufficient prevalence | 0.592 | 0.592 |
| Brier score | 0.181 | 0.168 |
| Log loss | 0.559 | 0.503 |
| AUROC | 0.857 | 0.857 |

The adjustment is monotonic, so AUROC is unchanged. The same development annotations were used to estimate `delta2` and to compute the after-adjustment scores. That improvement is not independent validation. Phase 5 is the independent check.

## 2. Policy implementation

At each hop the system retrieves the ordinary top 3 BGE passages, scores the calibrated probability, and recovers only when that probability is below 0.5. Hop 2 uses the adjusted probability of the ordinary context on the trajectory chosen at hop 1. A policy is scored from the cached trajectory that matches its own decisions. A first-hop recovery can change the bridge answer, the second-hop query, and the second-hop passages.

Reader metadata was corrected so a rendered `reader_v2` prompt is not stored as `reader_v1`. The rendered prompt is retained. Abstentions, empty outputs, and truncated outputs cannot become bridge entities. Names that contain commas remain usable. If the classifier predicts sufficient evidence and the reader then abstains, the trajectory stops. No second recovery is triggered by that abstention.

## 3. Can recovery repair insufficient evidence at hop 2?

Only in part.

The paired hop-2 experiment kept the baseline first-hop answer and the baseline second-hop query. It compared ordinary top-3 retrieval with the reranking intervention on the 87 development questions that reached hop 2.

| Hop-2 paired result | Ordinary retrieval | Reranking recovery |
| --- | ---: | ---: |
| Supporting-paragraph recall | 0.770 | 0.724 |
| Final exact match | 0.345 | 0.368 |
| Final token F1 | 0.410 | 0.450 |
| Abstentions | 30 | 23 |

Evidence transitions on provisional labels: 4 recovered, 24 still insufficient, 41 retained as sufficient, 1 regressed, and 17 involving an ambiguous label. Of 15 ordinary retrieval failures, 4 became sufficient. Of 14 extraction-type failures, none became sufficient. Final exact match improved on 8 questions and fell on 6.

Recovery succeeded when the wider pool contained a passage that stated the missing fact. For “what song did John Lennon write for david bowie”, the recovered Fame passage named Lennon as a writer, and the final answer changed from an abstention to Fame. For the Ghana speaker question, the recovered Parliament of Ghana passage named the current speaker, and the final answer became Aaron Mike Oquaye.

Recovery failed when the needed sentence was still absent, or when the first-hop answer had already changed the question. After the Kenya bridge was extracted, the recovered Mau Mau passages still did not name Kenya, so the hop-2 context remained insufficient even though the reader repeated the correct date. Extraction-type failures, such as a Collingwood passage that never says what the club was named after, stayed insufficient after reranking. One sufficient context regressed: the recovered East India Company passages say that “the Queen” granted the charter and no longer name Elizabeth I. The reader nevertheless answered Queen Elizabeth I, so the evidence label and the final answer moved in opposite directions.

These hop-2 labels follow the earlier sufficiency rule and remain provisional. Eleven recovered labels were corrected after a consistency review, including identical contexts that had received different labels and two cases that departed from the Phase 3b reading of the same question.

## 4. End-to-end policies

The four trajectories cover ordinary and recovered retrieval at each hop. R00 and R10 were reused from Phase 3b. R01 and R11 were generated on Kaggle. Identical queries and contexts reused the cached reader and sufficiency outputs.

| Policy | Final EM | Final F1 | Semantic accuracy | Interventions / question | Seconds / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0 baseline | 0.30 | 0.357 | 0.34 | 0.00 | 1.59 |
| P1 unconditional | 0.33 | 0.388 | 0.37 | 1.89 | 10.90 |
| P2 random | 0.310 | 0.370 | 0.350 | 0.47 | 3.98 |
| P3 adaptive hop 1 | 0.33 | 0.382 | 0.37 | 0.16 | 3.87 |
| P4 adaptive hop 2 | 0.31 | 0.368 | 0.35 | 0.29 | 6.04 |
| P5 adaptive both hops | 0.35 | 0.403 | 0.39 | 0.47 | 6.89 |

Semantic accuracy uses provisional labels. Seconds include reader generation and reranking. Adaptive policies also include sufficiency scoring, including hops where the policy does not intervene. Random and unconditional policies are not charged for sufficiency calls they would not make. Hop-1 rerank time uses the Phase 3b mean because that run did not store a time for each question. Missing sufficiency times use the Phase 4 mean of 1.52 seconds per call.

P5 made 16 hop-1 interventions and 31 hop-2 interventions. It produced 6 exact-match gains and 1 exact-match loss relative to P0, a net gain of 5 answers, or 0.13 gains per intervention. The same six answers became semantically correct, and one previously correct answer became an abstention. Of the 47 interventions, 30 were on contexts labeled insufficient and 6 of those contexts became sufficient. Fourteen interventions were on contexts already labeled sufficient.

Hop-1 recovery alone accounts for the P3 gain. Hop-2 recovery alone adds one exact-match answer. Using both hops gives the highest development exact match, but the hop-2 contribution is small.

### Random recovery

The random policy used hop-1 probability 0.16 and hop-2 probability 0.355. Those rates match the 16 hop-1 interventions and 31 hop-2 interventions of P5 after accounting for the expected 87.32 questions that reach hop 2. The random decisions did not use answers, gold paragraphs, or sufficiency labels. The reported P2 scores are the exact mixture of the four cached trajectories. Two thousand seeded draws had mean exact match 0.309, with a central 95% range from 0.27 to 0.34.

P5 exact match is 4.0 percentage points above the random expectation. The grouped bootstrap interval for that difference is -0.5 to 9.2 percentage points.

### Calibration diagnostic

| Score used at cutoff 0.5 | Interventions / question | Final EM | Final F1 |
| --- | ---: | ---: | ---: |
| Raw sufficiency score | 0.44 | 0.35 | 0.410 |
| S1 without hop-2 adjustment | 0.41 | 0.35 | 0.403 |
| S1 with hop-2 adjustment | 0.47 | 0.35 | 0.403 |

The three rules produced the same development exact match. The adjusted probability intervened more often because the hop-2 adjustment lowers probabilities. That extra intervention is not evidence that calibration improved accuracy. At a fixed intervention budget, a monotonic calibration cannot change the ranking. What the adjustment does provide is a probability on the hop-2 prevalence scale, so a cutoff of 0.5 can be stated before seeing held-out answers.

## 5. Semantic evaluation

Identical final answers to the same question received one label. The annotator saw the original question, the final answer, and the reference answer. The labels are provisional.

| Policy | Correct | Incorrect | Partial or ambiguous | Abstention | Malformed | EM misses that are semantically correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 34 | 15 | 6 | 43 | 2 | 4 |
| P5 | 39 | 17 | 5 | 38 | 1 | 4 |

Exact match understates usable answers. On both P0 and P5, 4 answers failed exact match and were still semantically correct, including Fame for the reference title written with quotation marks. P5 reduced abstentions and malformed outputs, and it also produced two additional factual errors. One of those errors replaced an abstention with Ruth Ellis for a question whose reference is Annie Walsh. A changed answer was reviewed against the original multi-hop question, not against the substituted second-hop query.

## 6. Paired comparisons

Intervals are grouped bootstrap intervals from 5,000 resamples, seed `20261217`. Differences are P5 minus the comparison policy, in percentage points.

| Comparison | Exact match | Token F1 | Semantic accuracy |
| --- | --- | --- | --- |
| P5 − P0 | +5.0 [0.0, 10.4] | +4.6 [0.2, 9.7] | +5.0 [0.0, 10.4] |
| P5 − P1 | +2.0 [-6.1, 10.4] | +1.5 [-6.0, 9.1] | +2.0 [-5.9, 10.0] |
| P5 − P2 | +4.0 [-0.5, 9.2] | +3.3 [-0.8, 8.0] | +4.0 [-0.5, 9.1] |

The development sample is too small for a strong claim that P5 beats random or unconditional recovery. The point estimates favor P5, and P5 uses far fewer interventions than P1.

## 7. Answers to the Phase 4 questions

1. Hop-2 recovery can repair some missing evidence. It recovered 4 of 15 ordinary retrieval failures and 0 of 14 extraction-type failures. Supporting-paragraph recall fell.
2. Selective recovery at both hops improved development exact match, token F1, and provisional semantic accuracy relative to no recovery. The exact-match interval includes zero.
3. Under a matched intervention budget, P5 had higher expected exact match than random recovery. The interval for that difference includes zero.
4. P5 was at least as accurate as unconditional recovery on this sample and used about one quarter as many interventions.
5. The hop-2 adjustment corrected the mean probability. It did not raise development exact match above the raw score or the unadjusted S1 score at the same 0.5 cutoff.

## 8. Frozen method for Phase 5

Phase 5 should apply the frozen files `phase4_model_spec.json` and `phase4_policy_spec.json` without refitting the slope, the scaler, the hop-2 intercept, or the 0.5 cutoff. The primary comparison is P5 against P0, P1, and the intervention-matched random policy. Hop-2 recalibration and the new evidence and semantic labels from this development analysis are not independent validation.

The remaining condition is narrow: the Phase 4 hop-2 evidence labels and final-answer semantic labels have not been independently reviewed. The policy itself can stay frozen while that review, and the held-out evaluation, remain separate from any further tuning.

## Acceptance

| ID | Status |
| --- | --- |
| AC1 | Human-augmented S1 reproduced and frozen |
| AC2 | Hop-2 intercept adjustment estimated and documented |
| AC3 | Reader and reranker configurations preserved |
| AC4 | Paired hop-2 recovery experiment completed |
| AC5 | Six policies scored from consistent trajectories |
| AC6 | Random recovery matched to the adaptive intervention budget |
| AC7 | Provisional semantic evaluation completed |
| AC8 | Paired intervals and computational cost reported |
| AC9 | Policy specification frozen for Phase 5 |
| AC10 | Required files written |
| AC11 | Held-out questions not executed |
