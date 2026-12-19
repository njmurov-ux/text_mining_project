# Phase 5 report: held-out evaluation

Phase 5 evaluates the frozen Phase 4 method on the 400 held-out two-hop questions. It does not refit the uncertainty model, change the threshold, or select questions after seeing outcomes. Exact match and token F1 are the primary end-to-end metrics. Evidence and semantic labels are provisional coding-agent annotations and are not independent human review.

## 1. Dataset

The source is MuSiQue-Ans, revision `22873a405dd809893b22ada0b499299fb612d2df`. `splits_v1.json`, seed `20261217`, assigns 300 calibration and 100 development questions from the training file and 400 evaluation questions from the validation file. The three id sets are disjoint. The held-out ids were checked against the validation file before inference: all 400 are present, and none are in the training file.

The retrieval corpus is the frozen training-plus-validation paragraph index, id `20e30986060724f3`, with 101,788 unique paragraphs. The held-out questions were not used to build or change that corpus. Gold supporting paragraphs are attached only after generation, for evaluation and failure analysis. They are not retrieval queries and they are not shown to the reader.

A fallback annotation sample of 200 held-out ids was frozen with seed `20261217` before any held-out outcome was inspected. Full ordinary R00 coverage was feasible, so calibration uses all 400 hop-1 contexts and all 317 ordinary hop-2 contexts that reached hop 2. The fallback sample was not used as the analysis population.

## 2. Methodology

The Phase 4 specifications were loaded and checked against the Phase 4 manifest before inference.

| Component | Frozen value |
| --- | --- |
| Dense retriever | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Reader | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Tokenizer | same revision |
| Quantization | 4-bit NF4, FP16 compute, greedy, 32 new tokens |
| Reader prompt | `reader_v2` |
| Initial retrieval | BGE top 3 |
| Recovery | BGE top 10 union BM25 top 10, deduplicated, `BAAI/bge-reranker-base` revision `2cfc18c9415c912f9d8155881c133215df768a70`, top 3 shown |
| Uncertainty | Human-augmented S1: coefficient 1.4786597542999123, intercept 2.162251704101427, scaler mean 16.668859655782132, scaler scale 13.239036548885128 |
| Hop-2 adjustment | `delta2 = -0.9392949771033211` |
| Threshold | Intervene if the hop probability is strictly below 0.5 |
| Seed | `20261217` |

The hop-1 probability is the logistic map of the standardized sufficiency logit `z = log P(Yes) - log P(No)`. The hop-2 probability adds the frozen intercept to that linear predictor. Both scores are computed on the ordinary pre-recovery context of the trajectory chosen at the previous hop.

Each question has four cached trajectories: R00 ordinary/ordinary, R10 recovery/ordinary, R01 ordinary/recovery, and R11 recovery/recovery. The hop-2 question is built from that trajectory's own generated bridge. An abstention, prose refusal, empty output, or truncated output stops the trajectory and is not substituted into the next query. Policies then select the cached trajectory that matches their decisions. P5 is the proposed method. P2 draws interventions with probabilities matched to the observed P5 counts and does not use answers, evidence labels, or correctness.

A development smoke run of two questions produced eight trajectories and confirmed the hop-2 substitution, `reader_v2`, and the pinned revisions. The first held-out launch looked for evaluation ids in the training file and stopped before any held-out question ran. The runner was pointed at the validation file, which is the source recorded in `splits_v1.json`. The model, threshold, corpus, and prompts were not changed.

## 3. Results

### Calibration

Binary calibration uses definite labels only. Hop 1 excludes 57 ambiguous contexts of 400. Hop 2 excludes 47 ambiguous contexts of the 317 ordinary trajectories that reached hop 2. Hop-2 results are conditional on reaching hop 2 under ordinary hop 1. The constant-prevalence reference uses the development sufficient rates, 0.872 at hop 1 and 0.592 at hop 2.

| Score | Hop | n | AUROC | AP, insufficient | Brier | Log loss | Mean probability | Observed sufficient rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 1 | 343 | 0.889 | 0.762 | 0.159 | 1.468 | 0.786 | 0.743 |
| S1 | 1 | 343 | 0.889 | 0.762 | 0.119 | 0.383 | 0.801 | 0.743 |
| Development prevalence | 1 | 343 | 0.500 | — | 0.207 | 0.630 | 0.872 | 0.743 |
| Raw | 2 | 270 | 0.913 | 0.919 | 0.168 | 1.827 | 0.624 | 0.515 |
| S1, no hop-2 intercept | 2 | 270 | 0.913 | 0.919 | 0.151 | 0.487 | 0.673 | 0.515 |
| S1 plus hop-2 intercept | 2 | 270 | 0.913 | 0.919 | 0.122 | 0.394 | 0.553 | 0.515 |
| Development prevalence | 2 | 270 | 0.500 | — | 0.256 | 0.705 | 0.592 | 0.515 |

The raw score and S1 are both monotonic functions of the same logit, so they have the same AUROC and the same average precision. Calibration changes probability values, not the ranking. The grouped bootstrap difference in Brier score, calibrated minus raw, is -0.040 at hop 1, with a 95% interval from -0.059 to -0.021. At hop 2 the adjusted S1 score is 0.046 lower in Brier than the raw score, interval -0.072 to -0.021, and 0.028 lower than unadjusted S1, interval -0.042 to -0.014.

The reliability diagram shows why the Brier score moves. Raw probabilities pile up near 0 and 1. At hop 1, 68 definite contexts have raw probability below 0.2, but 28% of them are sufficient. At hop 2, 100 contexts have raw probability below 0.2, and 8% are sufficient; 167 contexts have raw probability above 0.8, and 78% are sufficient. S1 spreads the hop-1 scores, and the hop-2 intercept brings the mean from 0.673 down to 0.553, close to the observed 0.515 rate. The top hop-2 bin then matches the observed rate: mean probability 0.874 and observed rate 0.874 on 119 contexts. Small middle bins remain noisy.

The same improvement in Brier score does not improve the downstream policy. At the fixed cutoff 0.5:

| P5 variant | Exact match | Token F1 | Semantic accuracy | Interventions / question | Estimated seconds / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw sufficiency probability | 0.320 | 0.404 | 0.405 | 0.485 | 6.53 |
| S1 without the hop-2 intercept | 0.318 | 0.405 | 0.405 | 0.430 | 6.22 |
| S1 with the hop-2 intercept | 0.315 | 0.400 | 0.398 | 0.483 | 6.56 |

The adjusted probability is the best calibrated of the three and the weakest of the three on exact match. The difference is small. It is enough to reject the claim that a lower Brier score automatically produces a more accurate recovery policy.

### Policies

| Policy | EM | F1 | Semantic accuracy | Abstention rate | Interventions / question | Estimated seconds / question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 0.268 | 0.353 | 0.348 | 0.478 | 0.00 | 1.99 |
| P1 | 0.298 | 0.385 | 0.390 | 0.433 | 1.81 | 11.34 |
| P2 | 0.282 | 0.366 | 0.365 | 0.458 | 0.483 | 4.47 |
| P3 | 0.275 | 0.364 | 0.360 | 0.460 | 0.168 | 3.99 |
| P4 | 0.305 | 0.386 | 0.380 | 0.430 | 0.303 | 5.56 |
| P5 | 0.315 | 0.400 | 0.398 | 0.413 | 0.483 | 6.56 |

Exact match and F1 use the official answer and its aliases on every policy, including abstentions and malformed outputs. Restricting the score to valid final answers raises P0 from 0.268 to 0.546 on 196 valid answers, and P5 from 0.315 to 0.575 on 219 valid answers. That restriction changes the denominator, so the Phase 4 convention of scoring every question is retained as the primary result.

P5 made 67 hop-1 interventions and 126 hop-2 interventions. Relative to P0 it gained exact match on 22 questions and lost it on 3. Relative to P1 it gained on 25 and lost on 18.

The random policy uses `q1 = 67 / 400 = 0.1675`. Ordinary hop 1 reaches hop 2 on 317 questions and recovered hop 1 reaches hop 2 on 325, so the expected number reaching hop 2 is 318.34. Then `q2 = 126 / 318.34 = 0.396`. The probability was not capped. The expected hop-2 intervention count is exactly 126. Two thousand draws with seed `20261217` had mean exact match 0.282, inside a draw interval of 0.265 to 0.300. The primary P2 score is the exact probability-weighted mixture, 0.282, not the draw mean. The random policy is intervention-budget matched. It is not computation matched: it is not charged for sufficiency calls, and its expected runtime is 4.47 seconds per question against 6.56 for P5.

### Paired comparisons

The main contrast is P5 minus P2 in exact match. Intervals are paired grouped bootstrap intervals from 5,000 resamples, seed `20261217`. The P2 intervals keep the random probabilities fixed, so they are conditional on the observed P5 intervention counts.

| Contrast | Difference | 95% interval |
| --- | ---: | --- |
| P5 − P2 exact match | +3.32 pp | +1.00 to +5.90 pp |
| P5 − P2 token F1 | +3.37 pp | +1.04 to +5.94 pp |
| P5 − P2 semantic accuracy | +3.27 pp | +0.72 to +6.07 pp |
| P5 − P0 exact match | +4.75 pp | +2.00 to +8.00 pp |
| P5 − P0 token F1 | +4.72 pp | +1.73 to +8.15 pp |
| P5 − P0 semantic accuracy | +5.00 pp | +1.93 to +8.46 pp |
| P5 − P1 exact match | +1.75 pp | −2.15 to +5.54 pp |
| P5 − P1 token F1 | +1.50 pp | −1.69 to +4.64 pp |
| P5 − P1 semantic accuracy | +0.75 pp | −3.10 to +4.45 pp |

### Computational cost

Estimated sequential time is the sum of cached operation times for the calls a policy would make. It is not the Kaggle wall-clock time. The held-out generation run took 8,185 seconds on a Tesla T4 after reusing the embedding cache, with peak allocated memory 6.0 GB. It made 1,402 new reader calls and reused 682, and the same counts for sufficiency scoring. Retrieval search ran 713 times and was reused 329 times. There were no interruptions and all 400 questions completed.

| Policy | Dense calls | BM25 calls | Rerank calls | Sufficiency calls | Reader calls | Seconds / question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 717 | 0 | 0 | 0 | 717 | 1.99 |
| P1 | 725 | 725 | 725 | 0 | 725 | 11.34 |
| P2 | expected mixture | expected mixture | expected mixture | 0 | expected mixture | 4.47 |
| P3 | 728 | 67 | 67 | 400 | 728 | 3.99 |
| P4 | 717 | 121 | 121 | 717 | 717 | 5.56 |
| P5 | 728 | 193 | 193 | 728 | 728 | 6.56 |

Adaptive policies are charged for sufficiency scoring on every hop they inspect, including hops where they do not recover. P0, P1, and P2 are not charged for verifier calls they would not make.

## 4. Failure analysis

The failure table covers the 193 P5 interventions: 67 at hop 1 and 126 at hop 2. A retrieval-type failure means the annotated supporting paragraph is absent from the ordinary context. An extraction-type failure means that paragraph is present and the context is still insufficient. These are operational proxies. A missing annotated paragraph does not prove that no other passage states the fact, and a present paragraph does not prove that the generated bridge is correct.

| Hop | Initially insufficient retrieval failures | Recovered to sufficient | Initially insufficient extraction-type failures | Recovered to sufficient |
| --- | ---: | ---: | ---: | ---: |
| 1 | 28 | 11 | 19 | 3 |
| 2 | 80 | 16 | 22 | 0 |

Among the 67 hop-1 interventions, 14 contexts moved from insufficient to sufficient, 32 stayed insufficient, 16 stayed sufficient, 1 moved from sufficient to insufficient, and 4 involved an ambiguous label. Four of the successful evidence recoveries also produced a correct final answer. Among the 126 hop-2 interventions, 16 moved from insufficient to sufficient, 81 stayed insufficient, 11 stayed sufficient, 3 moved from sufficient to insufficient, and 15 involved an ambiguous label. Eight successful hop-2 evidence recoveries also produced a correct final answer. Most interventions therefore do not repair the evidence, and only a minority of the repairs become exact-match gains.

### Examples

The University of Oklahoma question shows a hop-2 retrieval repair. Ordinary hop 1 names the archive's university. Ordinary hop 2 retrieves state and city pages and abstains. Recovery retrieves the Oklahoma City page that states the university employment figure, and the final answer becomes 11,900.

The Messi question shows a hop-1 retrieval repair that changes the bridge. Ordinary hop 1 abstains because the shown pages are about Messi and do not name the comparison. Recovery includes the Barcelona page, the reader answers Diego Maradona, and the resulting hop-2 query is answered June 1982.

The Motorcycle Diaries question shows an extraction-type failure that recovery does not repair. The film page is already in the ordinary context, and the recovered ordering still does not state where the travelers meet the couple. Both trajectories abstain.

The Nile question shows a truncated recovery output. Ordinary hop 2 answers August 15 from the flooding pages. Recovery keeps those pages but the reader emits a truncated sentence. Truncation blocks that string from becoming a later bridge. As a final answer it remains in the trace, is marked truncated, and is not treated as a valid answer in the restricted score.

The Warren Hastings question shows an intervention that removes a correct answer. Ordinary hop 1 has a very low sufficiency score but still answers Warren Hastings, and hop 2 answers Governor-General of India. Recovery replaces the context with pages that do not support a bridge, the reader abstains, and the trajectory stops.

The Bill Maher question shows a factual error introduced by hop-2 recovery. Both contexts are about the same program. Reordering the passages changes the parsed date from January 20, 2017, which matches the reference, to January 19, 2018.

## 5. Answers to the research questions

RQ1. The sufficiency logit can be calibrated, and the calibration transfers in a limited way. On held-out hop 1, S1 lowers the Brier score from 0.159 to 0.119 and the log loss from 1.468 to 0.383, with AUROC 0.889. On held-out hop 2, the frozen intercept lowers the mean probability from 0.673 to 0.553 against an observed sufficient rate of 0.515, and lowers the Brier score from 0.151 to 0.122. Discrimination is unchanged because the adjustment is monotonic. Development hop-1 AUROC was 0.958, so ranking is weaker on the held-out hop-1 contexts. Development hop-2 AUROC was 0.857, and the held-out hop-2 AUROC is 0.913 on the ordinary trajectories that reach hop 2.

RQ2. Uncertainty-guided recovery improves exact match relative to no recovery and relative to intervention-budget-matched random recovery. P5 exact match is 0.315, P0 is 0.268, and the expected P2 exact match is 0.282. The grouped intervals for both differences lie above zero. Unconditional recovery reaches 0.298 exact match with 1.81 interventions per question and 11.3 estimated seconds, against 0.48 interventions and 6.6 seconds for P5. The P5 minus P1 interval includes zero, so the accuracy advantage over unconditional recovery is not established. The calibrated probability is not what produces the gain: the raw cutoff reaches 0.320 exact match, slightly above the calibrated P5 rule.

RQ3. Recovery mainly repairs cases where the annotated supporting paragraph was missing, and it rarely repairs a paragraph that is already present but still insufficient. At hop 1, 11 of 28 retrieval-type failures became sufficient and 3 of 19 extraction-type failures did. At hop 2, 16 of 80 retrieval-type failures became sufficient and none of 22 extraction-type failures did. Successful evidence recovery led to a correct final answer in 4 hop-1 cases and 8 hop-2 cases. Recovery also abstained away two previously correct answers and replaced one correct date with a different date.

## 6. Development and held-out comparison

| Quantity | Development | Held-out |
| --- | ---: | ---: |
| P0 exact match | 0.300 | 0.268 |
| P5 exact match | 0.350 | 0.315 |
| P1 exact match | 0.330 | 0.298 |
| P2 expected exact match | 0.310 | 0.282 |
| P5 − P0 exact match | +5.0 pp | +4.8 pp |
| P5 − P2 exact match | +4.0 pp, interval includes zero | +3.3 pp, interval above zero |
| P3 exact match | 0.330 | 0.275 |
| P4 exact match | 0.310 | 0.305 |
| Hop-1 S1 AUROC | 0.958 | 0.889 |
| Hop-2 adjusted AUROC | 0.857 | 0.913 |

The direction of the P5 gain over P0 and over random recovery is the same on both splits. The hop split is not. On development, hop-1-only recovery carried most of the gain. On the held-out set, hop-2-only recovery is the larger single-hop policy, and hop-1-only recovery is close to the baseline. That difference should stay attached to the split on which it was observed. The calibration result that does generalize is the separation between probability accuracy and decision accuracy: a better Brier score did not by itself raise exact match on either split.

## 7. Limitations

The questions use the gold two-hop decomposition. The second-hop wording is filled with the generated bridge, but the decomposition itself is supplied. The reader is a 4-bit 4B model, the corpus is the MuSiQue training and validation paragraphs, and every question is two hops. Evidence and semantic labels are provisional. Full R00 contexts and the P5 intervention contexts were annotated, and identical contexts and answers were labeled once, but the labels have not had a separate human review. Semantic accuracy is therefore reported with its denominator and its provenance, and exact match remains the primary metric. The random-policy intervals are conditional on the fixed intervention probabilities. The failure categories use annotated paragraph presence as a proxy.

## 8. Reproducibility

- Corpus `20e30986060724f3`; splits fingerprint `4c9d8b7c3a673e2fa59e02e00577c33a8bc83825b42e4f2aa1ccdd9c78338c3f`.
- Model-spec fingerprint `9c4c34e9495008d69533f5d85a352be4e8a01c68689bfbd0a9a6f8781852f034`.
- Policy-spec fingerprint `1c25ee599f9305ba70d7dd0a292933b840df617d7ec0bdddd36d94bc85de1478`.
- Reader and tokenizer revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Dense revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- Reranker revision `2cfc18c9415c912f9d8155881c133215df768a70`.
- Kaggle packages: Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, sentence-transformers 5.7.0, bitsandbytes 0.51.0, numpy 2.1.3, scikit-learn 1.6.1, rank-bm25 0.2.2.
- GPU: Tesla T4. Embedding reuse on the held-out run. The smoke run encoded the corpus in 252 seconds.
- Inference script: `scripts/run_phase5.py`. Evaluation script: `scripts/complete_phase5.py`.
- Bootstrap and random-policy seed `20261217`; 5,000 bootstrap draws; 2,000 random-policy draws.
- No held-out question was added, removed, or used to change the threshold, the scaler, the coefficients, or the hop-2 intercept.
