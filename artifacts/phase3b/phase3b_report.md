# Phase 3b report: evidence-sufficiency calibration and recovery

**Recommendation: CONDITIONAL GO.**

A logistic model of the evidence-sufficiency logit is reliable enough, on provisional labels, to rank first-hop contexts that lack the required fact. Reranking a wider candidate pool recovered 3 of 8 ordinary retrieval misses and none of 4 extraction-type failures. Those 3 evidence recoveries, together with one reader change on an already sufficient context, produced 3 final-answer gains and 1 final-answer loss. The gains sat in the lowest fifth of sufficiency scores. The labels have not been reviewed by the researcher, the second-hop probabilities remain too high for that hop's base rate, and the recovery does not repair facts that are missing from a retrieved page. Those three limits should be checked before a Phase 4 policy is frozen. Phase 4 and Phase 5 were not run.

The Phase 3 semantic-correctness models remain the exploratory negative result. They are not replaced by this analysis.

## Frozen configuration

- Corpus `20e30986060724f3`: 101,788 unique paragraphs. The Phase 2d prefix `ad4166942627707b` is unchanged. The 400 held-out evaluation questions were not generated.
- Reader: conservative `reader_v2`, Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Canonical abstentions, recognizable prose refusals, empty outputs, and truncated outputs are not substituted into the next query. Names that contain commas remain usable.
- Retriever: BGE-small revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, depth 3. BM25 uses the same documents.
- Recovery reranker: `BAAI/bge-reranker-base` revision `2cfc18c9415c912f9d8155881c133215df768a70`, maximum length 512, CPU, not fine-tuned. The pool is the top 10 BGE passages union the top 10 BM25 passages. The reader still sees 3 passages.
- Splits: calibration 300 for fitting, development 100 for validation and the paired recovery run. Seed `20261217`.
- Preferred estimator: S1, the L2 logistic regression on the sufficiency logit alone, C = 0.1, features standardized on the training fold, no class weights.

The new session had no embedding cache, so the 101,788 passages were encoded again in 262 seconds on a Tesla T4. The paired run then took 1,114 seconds. Reranking accounted for 453 seconds. The reader made 295 new calls and reused 81 identical contexts. Peak GPU memory was 2.8 GB.

## 1. Do the sufficiency results survive annotation review?

Yes, with three changes, all provisional.

The blinded review covered all 69 insufficient contexts, all 34 ambiguous contexts, and a seed-`20261217` sample of 20 sufficient contexts. One hundred and two of the 123 labels matched Phase 3. Three were revised, each into ambiguous:

- G.O.R.A. is used in the same passage as both a film and a planet.
- A birthplace is stated for Ahmed III, and the passages do not identify that person as Sultan Ahmed.
- Edward Smith is given more than one employer.

Eighteen other disagreements, mostly cases with several stated teams or employers, kept the original ambiguous label. Stating several answers is not the same as establishing one answer. The 18 Phase 3 semantic errors stay flagged in the review file, including answers that are factually broader than the reference. They were not relabeled to manufacture a sufficiency result.

Ambiguous contexts are excluded from the binary fit and counted separately. After the three revisions the calibration set has 273 definite contexts, 218 sufficient and 55 insufficient. Thirty-four of the original 400 contexts were ambiguous; the revisions add three more to that excluded set.

On these labels, cross-validated discrimination matches the independent reproduction:

| Model | Calibration pooled AUROC | Within-fold AUROC | Development AUROC | Development Brier |
| --- | ---: | ---: | ---: | ---: |
| Raw score | 0.914 | — | 0.964 | 0.080 |
| S0 prevalence | 0.500 | — | 0.500 | 0.121 |
| S1 logit only | 0.899 | 0.910 | 0.964 | 0.057 |
| S2 retrieval features | 0.772 | 0.775 | 0.851 | 0.093 |
| S3 all five features | 0.880 | 0.892 | 0.971 | 0.053 |

The reference table, computed on the unrevided labels, had S1 at 0.899, 0.964, and 0.057. Moving three borderline contexts to ambiguous did not remove the result. The raw-score AUROC of 0.914 is unfitted. It uses the saved log-probability difference, not a probability that has been clipped back to one decimal. Development has 90 definite contexts, 78 sufficient and 12 insufficient.

Groups were formed from shared constituent identifiers before ambiguous rows were removed. S0 uses the training-fold prevalence, not the prevalence of the whole calibration set. The within-fold AUROC, weighted by the number of positive-negative pairs, is slightly higher than the pooled figure. The fold-wise logistic maps are no longer being treated as one ranking.

## 2. Does calibration improve the probabilities?

Yes, against both the raw score and the prevalence baseline.

On the 273 calibration contexts, S1 has Brier score 0.083, compared with 0.097 for the raw score and 0.161 for S0. The Brier skill of S1 relative to S0 is 0.48. The paired bootstrap of the Brier difference, 5,000 grouped resamples of the fixed predictions, has a 95% interval of [−0.104, −0.052]. No draw was excluded for containing only one class. The same comparison on the development set is a Brier score of 0.057 for S1, 0.080 for the raw score, and 0.121 for S0.

Because S1 is a monotone function of the sufficiency logit, it cannot change the AUROC relative to that logit. The gain is in the probability, which is what a later threshold would use. The reliability diagram is `phase3b_calibration_curve.png`. Resampling these fixed predictions measures evaluation uncertainty. It does not refit the logistic model and it does not redraw the labels.

A sensitivity fit that drops calibration questions sharing a constituent with the development set leaves the development S1 AUROC at 0.964 and the Brier score at 0.056. The split file was not edited.

## 3. Do the other retrieval features help?

Not enough to prefer them over S1.

S2, which uses the dense score, the dense margin, retriever agreement, and question-token recall, is weaker on every reported comparison. S3 adds those features to the logit. Its calibration AUROC is 0.880 against 0.899 for S1, and its calibration Brier score is 0.085 against 0.083. On development, S3 is slightly better: AUROC 0.971 against 0.964, and Brier score 0.051 against 0.057. That development edge is small, it reverses under cross-validation, and it was not used to retune C. S1 is the model carried forward.

## 4. Does first-hop calibration transfer to hop 2?

The ranking transfers. The probability level only partly transfers.

Under the conservative reader, 87 of 100 development questions reached hop 2. The other 13 stopped because the first answer was an abstention or could not be extracted. No gold bridge was substituted. Of the 87 second-hop contexts, 42 were sufficient, 29 insufficient, and 16 ambiguous. The definite-label prevalence of sufficient evidence falls from 0.87 at hop 1 to 0.59 at hop 2. Supporting-paragraph recall falls from 0.86 to 0.77.

|  | Hop 1 | Hop 2 |
| --- | ---: | ---: |
| Sufficient-evidence prevalence | 0.87 | 0.59 |
| Supporting-paragraph recall | 0.86 | 0.77 |
| Raw-score AUROC | 0.964 | 0.857 |
| S1 AUROC | 0.964 | 0.857 |
| S1 Brier score | 0.057 | 0.174 |
| S0 Brier score | 0.121 | 0.284 |

The raw score and S1 have the same hop-2 AUROC because S1 does not reorder the logit. S1 does improve the Brier score, from 0.225 for the raw score to 0.174, and both beat the hop-1 prevalence constant at 0.284. The mean S1 probability falls only from 0.81 to 0.71, while the hop-2 sufficient rate is 0.59, so the transferred probabilities are still high. Twenty-nine insufficient cases are enough to see this gap and not enough to justify a separate hop-2 model. The hop-2 sample exists only because hop 1 produced a usable bridge.

## 5. Are retrieval failures and extraction failures equally recoverable?

No. Reranking recovered some missing pages and none of the pages that were already present but did not state the fact.

On the baseline, 12 development contexts were insufficient. Eight were retrieval failures: the designated supporting paragraph was outside the top 3 and the shown passages were insufficient. Four were extraction-type failures: the supporting paragraph was shown, and the required relation was still absent. That second count is not evidence that the fact is missing from the whole corpus.

| Baseline failure | N | Became sufficient | Stayed insufficient |
| --- | ---: | ---: | ---: |
| Retrieval failure | 8 | 3 | 5 |
| Extraction-type failure | 4 | 0 | 4 |

Across all 100 questions the transitions were: 3 insufficient to sufficient, 9 stayed insufficient, 68 stayed sufficient, 0 sufficient to insufficient, and 20 involved an ambiguous label on at least one side. Supporting-paragraph recall rose from 0.86 to 0.93. Eight of 14 missing supports entered the top 3, and one support left it. The paired change is +0.07, with a 95% interval of [0.01, 0.13].

This is the same qualitative split reported by Mo, Mo, and Zhu (2026). In their experiments, extraction failures were about half of the per-hop deficiencies they measured, and the retrieval interventions they tried did not remove them. The denominators here are different. Their rate is about reader success given a designated paragraph. The rate above is about whether the three shown passages establish the subquestion, regardless of whether the reader then copies the answer. The corpus is the deduplicated 101,788-paragraph MuSiQue pool, not the IRCoT collection of 139,416 paragraphs. The subquestions are the annotated decomposition, the depth is 3, and only one bundled intervention was tested. The agreement is about the kind of failure reranking can move, not about a shared percentage.

## 6. Does selective recovery beat an equally frequent random recovery?

Yes on this pilot, by a small count that should not be turned into a tuned threshold.

Reranking every development question changed final exact match from 0.30 to 0.32: 3 gains and 1 loss. The paired interval is [−0.02, 0.06]. Hop-1 exact match moved from 0.59 to 0.62: 8 gains and 5 losses. Abstentions or unusable bridges fell from 13 to 11.

The fixed budget is the 20 questions with the lowest baseline S1 scores. That slice contains 11 of the 12 insufficient contexts, all 3 evidence recoveries, all 3 final-answer gains, and none of the losses. Its final-exact-match change is +0.15. A random draw of 20 questions has an average change of +0.02, and the central 95% of those draws runs from −0.05 to +0.10. The observed +0.15 is outside that band. The 20% rate was declared before looking at the gains. It was not searched over.

Two of the three final gains are evidence recoveries. For `2hop__159005_88700`, the baseline passages never state a minimum mass; the reranked passages include the sentence that the companion's minimum mass was slightly greater than Jupiter's, and both the bridge and the final answer become exact matches. For `2hop__20875_261307`, reranking brings in the sentence that Madonna grew up listening to David Bowie, and the final answer becomes correct. The third gain, `2hop__115618_120682`, was already labeled sufficient. Reranking changed the reader's string, not the sufficiency label, and the final exact match appeared. One evidence recovery did not reach the final answer: for `2hop__414653_90697` the baseline has no page that places Mbarara, the reranked Francis M. Ssekandi passage says he was born there in Uganda, and the bridge becomes Uganda, but the final exact match stays wrong.

## 7. How does this compare with Mo et al.?

The shared finding is that a better ranking repairs missing pages and does not repair a page that never states the relation. The Southern Sociological Society page is the extraction example. It was retrieved under both systems. It says the society was founded at a 1935 meeting in Knoxville. It does not say which administrative entity the society is located in. The reader answers "Knoxville, Tennessee" anyway. Reranking cannot add a sentence the page does not contain.

The reader-failure example is the opposite cell. The Any Road passage says the track is a song by George Harrison. The context was labeled sufficient for "lyrics by," and the conservative reader still returned "insufficient evidence" under both retrieval systems. Two development questions abstained despite sufficient evidence. Twenty-two others missed the exact bridge string despite sufficient evidence; some of those are paraphrases, so that count is not a factual-error rate. No development answer was rejected as malformed.

The regression example is `2hop__152290_5303`. The album page was already retrieved. The baseline reader returned "RCA Records," which matched the final answer. After reranking, the same page was still present and the reader returned "Chameleon Entertainment and RCA Records." The final exact match was lost. The evidence did not become insufficient. It became ambiguous because the page names two labels. This is one exact-match regression, not one lost fact.

## What remains provisional

The sufficiency labels, including the hop-2 and reranked contexts, are coding-agent judgments. The blinded 123-row review file is ready for the researcher. Until that review, the fitted probabilities stay exploratory. The second-hop probability level should not be used as a hop-1 threshold without a base-rate check. Extraction-type failures should not be sent to this reranker in the expectation that the fact will appear.

## Acceptance

The original splits and the frozen corpus were kept. The held-out 400 questions were not run. The annotation provenance records the original label, the revised label, and whether a blinded pass confirmed it. S0 through S3 were fit with training-fold standardization, training-fold prevalence, and within-fold AUROC. The conservative reader and the refusal tests are in place. Discrimination, Brier score, and grouped bootstrap intervals are reported. Hop 2 was scored with the hop-1 model. One paired reranking run was completed, with successes, the one final-answer regression, and the retrieval-versus-extraction split. No later phase was started.
