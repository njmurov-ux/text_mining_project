# Pilot report

This report covers Phases 0–2 only. Uncertainty estimators were not fit, no retry threshold was chosen, and the held-out evaluation split was not run. Negative or incomplete findings are part of the result.

Two runs are recorded. Retrieval was compared locally and again on Kaggle. The reader ran only on Kaggle. Numbers below come from `artifacts/metrics/20261217T154826Z_pilot_s20261217.json` and the prediction file `artifacts/predictions/pilot_reader_v1_for_subject_v1.jsonl`.

## What was executed

- Reader run id: `20261217T154826Z_pilot_s20261217`. Started 2026-12-17T15:48:26Z, finished 2026-12-17T15:56:23Z, wall clock 477 seconds.
- Earlier retrieval-only run, superseded for the reader: `20261217T151744Z_pilot_s20261217`.
- Seed: `20261217`. Frozen manifest id-list SHA-256 prefix `ee783e825285`. Dataset revision: `22873a405dd809893b22ada0b499299fb612d2df`.
- Retrieval depth: 3. Sequential evidence policy: `hop_local`. Prompt `reader_v1`. Decomposition rendering `for_subject_v1`. Decoding: greedy, at most 32 new tokens.
- Reader: `Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4, FP16 compute. The run record stores `model_revision` as null. The Hub commit that was actually loaded was not written down. That has to be recovered from the Kaggle cache and pinned before any calibration generation, so later calls use the same checkpoint.
- Hardware for the reader run: two Tesla T4 GPUs, 16 GB each. Peak allocated memory during the reader loop was 4347 MiB, so the model stayed on one GPU. Dense embeddings were computed on CPU. The second GPU was idle. Git commit was not available.

Gold-bridge retrieval measures whether the retriever can find the annotated paragraph when earlier annotated answers are already known. The normal sequential system substitutes the generated first answer instead.

## Retrieval comparison

| Split | Method | Hop-1 recall@k | Hop-2 recall@k | Mean hop recall@k | Single-step all-support recall@k |
| --- | --- | ---: | ---: | ---: | ---: |
| pilot | bm25 | 0.800 | 0.875 | 0.838 | 0.200 |
| pilot | dense | 0.950 | 1.000 | 0.975 | 0.425 |
| pilot | hybrid | 0.925 | 0.975 | 0.950 | 0.450 |
| development | bm25 | 0.860 | 0.840 | 0.850 | 0.210 |
| development | dense | 0.960 | 0.940 | 0.950 | 0.420 |
| development | hybrid | 0.920 | 0.900 | 0.910 | 0.300 |

The prespecified rule selects **dense** retrieval. On the development split, mean gold-bridge hop recall@3 is 0.950 for dense, 0.910 for reciprocal rank fusion, and 0.850 for BM25. The pilot split shows the same order and was not used to choose. The dense model is `BAAI/bge-small-en-v1.5` at snapshot `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Queries used the prefix `Represent this sentence for searching relevant passages: `.

The gap between retrievers is smaller than the gap between query types. With the composed question and depth 3, dense retrieval contains both supporting paragraphs for 0.420 of development questions (BM25 0.210). With one query per hop and the annotated bridge filled in, dense hop recall is 0.960 and 0.940. Single-step retrieval at this depth does not assemble the evidence chain.

BM25 remains available for a later recovery condition that retries with a different retriever. That comparison has not been run.

## Reader results

Exact match uses the official MuSiQue normalization. Intermediate answers have no alias list. Final-answer aliases are included when the dataset provides them. Oracle rows use gold labels and are diagnostics.

| System | n | Hop-1 EM | Hop-1 F1 | Final EM | Final F1 | Hop-2 support recall | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step | 40 | — | — | 0.100 | 0.142 | — | 25 |
| Sequential | 40 | 0.525 | 0.690 | 0.325 | 0.442 | 0.900 | 11 |
| Oracle evidence, per hop | 40 | 0.550 | 0.733 | 0.375 | 0.544 | 1.000 | 4 |
| Oracle evidence, both paragraphs | 40 | — | — | 0.300 | 0.379 | — | 12 |
| Oracle intermediate | 40 | 0.525 | 0.690 | 0.400 | 0.531 | 1.000 | 8 |

Sequential hop-1 exact match is 21/40. That is inside the range where both classes exist, so the pilot does not block a later calibration set on the grounds that the reader is almost always right or almost always wrong. Hop-1 token F1 is 0.690, so some exact-match failures still overlap the annotated answer.

Hop-1 categories for the sequential system, using the operational rule "was the annotated paragraph in the top 3" by "was the answer an exact match":

| Annotated support in top 3 | Answer exact | Count | Label |
| --- | --- | ---: | --- |
| Yes | Yes | 21 | Grounded success candidate |
| Yes | No | 17 | Potential extraction or inference failure |
| No | Yes | 0 | Correct without annotated evidence |
| No | No | 2 | Potential retrieval failure |

On hop 2 the same system has 13 grounded successes, 23 potential extraction or inference failures, and 4 potential retrieval failures. Hop-2 support recall with the generated bridge is 0.900 (36/40). Gold-bridge dense recall for these same 40 questions was 1.000, so a wrong or abstaining first answer removed the annotated second paragraph in 4 questions.

The oracle that receives only the annotated paragraph lifts hop-1 exact match from 0.525 to 0.550 (22/40). Eighteen hop-1 errors remain when that paragraph is the entire context. Retrieval of the annotated paragraph is therefore not the main hop-1 failure in this sample: it is missing in 2 of 40 sequential hop-1 attempts, while the answer is still wrong in 18 of the 40 oracle attempts. These labels are proxies. The trace below is one case the table calls an extraction failure even though the isolated paragraph was sufficient.

Replacing the generated bridge with the annotated bridge, and leaving retrieval and the reader unchanged, raises final exact match from 0.325 to 0.400. Final exact match is 0.381 when the generated hop-1 answer is correct (21 questions) and 0.263 when it is not (19 questions). The association is in the expected direction and is modest on 40 questions. Supplying both annotated paragraphs to the original question yields final exact match 0.300, below the sequential system, with 12 abstentions. The composed question plus the gold chain is not an extraction ceiling for this reader.

Six of 40 sequential hop-1 answers abstained. Eleven of 40 sequential final answers abstained. The single-step system abstained on 25 of 40 questions. No parse failures and no gold-leak flags were recorded on the normal systems.

### One inference trace

Pilot question `2hop__135584_34638`: "When did the person who the Julian calendar is named for die?" Annotated bridge: Julius Caesar. Annotated final answer: March 44 BC. The full passages are in `artifacts/tables/retrieval_trace_example.md`.

| System | Query | Passages in the prompt | Parsed answer |
| --- | --- | --- | --- |
| Sequential hop 1 | The Julian calendar was named for whom? | Julian calendar, History of calendars, Gregorian calendar | insufficient evidence |
| Sequential hop 2 | When did insufficient evidence die? | Stefan Štiljanović, Battle of Wittstock, Roman Republic | insufficient evidence |
| Oracle evidence hop 1 | The Julian calendar was named for whom? | Julian calendar only | Julius Caesar |
| Oracle evidence hop 2 | When did Julius Caesar die? | Roman Republic only | March 44 BC |
| Oracle intermediate hop 2 | When did Julius Caesar die? | Roman Republic, Julian calendar, Stefan Štiljanović | March 44 BC |

The annotated hop-1 paragraph was dense rank 1, and the reader still abstained once two other calendar paragraphs were in the prompt. The same question with that paragraph alone produced the annotated name. The abstention string was then substituted into the second sub-question. Dense retrieval still placed the Roman Republic paragraph in the top 3, and the reader abstained again. The annotated bridge in that same second query produced "March 44 BC". For this question, the first error is an abstention in the presence of distractors, and the second query is corrupted by the abstention text itself.

### Generation confidence on the pilot

Answer-token log-probabilities aligned for all 40 sequential hop-1 answers. Mean answer-token log-probability is −0.004 when the hop-1 answer is exact and −0.013 when it is not. Both classes are close to zero: the sampled tokens were assigned high probability whether or not the string matched the annotation.

The table below is an AUROC of each feature against hop-1 exact match on these 40 rows. It is not a fitted estimator, and it was not used to choose a threshold.

| Feature | AUROC | Non-missing |
| --- | ---: | ---: |
| Minimum answer-token log-probability | 0.744 | 40 |
| Answer occurs in a retrieved passage | 0.739 | 40 |
| Mean answer-token log-probability | 0.707 | 40 |
| Maximum question-token recall in retrieved text | 0.590 | 40 |
| BM25 margin | 0.534 | 40 |
| Maximum BM25 | 0.506 | 40 |
| Maximum answer–passage Jaccard | 0.510 | 40 |
| Mean BM25 of retrieved passages | 0.494 | 40 |
| Dense margin | 0.474 | 40 |
| Mean dense score of retrieved passages | 0.456 | 40 |
| Maximum dense score | 0.363 | 40 |
| Generated token count | 0.169 | 40 |
| Answer character length | 0.099 | 40 |

An AUROC below 0.5 means larger values of that feature are more common among incorrect hop-1 answers in this sample. Longer answers and higher maximum dense scores fall on that side here. With 40 questions, those orderings can move. NLI features were not computed.

## Acceptance checks

| Check | Status | Evidence |
| --- | --- | --- |
| Dataset manifest frozen and disjoint | pass | id list sha256 ee783e825285 and audit duplicate count 0 |
| Gold labels stay out of normal prompts | pass | 0 leak flags on single-step and sequential |
| Retrieval method chosen on development gold-bridge recall only | pass | dense, development mean hop recall@3 0.950 |
| Both correct and incorrect hop-1 answers | pass | sequential hop-1 EM 0.525 (21 correct, 19 incorrect) |
| Answer-token confidence aligned | pass | 40 of 40 sequential hop-1 answers |
| Reader checkpoint revision stored | fail | `model_revision` is null in the run record and in `artifacts/metrics/quant_smoke.json` |

## Computational estimate

The reader loop wall time was 278 seconds. The mean recorded generation time is 1.02 seconds across 320 hop records (40 questions times the single-step call, two sequential hops, two oracle-evidence hops, one full-evidence call, and two oracle-intermediate hops, with sequential calls reused from cache when the prompt matched). The whole script, including the CPU embedding pass over the pilot and development questions, took 477 seconds.

The script's extrapolation, using 1.02 seconds and two uncached reader calls per question, is about half an hour for the calibration, development, and evaluation splits together (800 questions) on this hardware at batch size 1. That figure excludes NLI, recovery retries, and a second copy of the oracle diagnostics. It is a measurement-based estimate, not a peak-FLOP calculation.

## Recommendation before uncertainty estimation

Keep dense retrieval as the reader default and keep BM25 for a later alternate-retriever retry. Do not fit U0–U5 on these 40 questions.

The sample does support collecting calibration data. Hop-1 exact match is 0.525, confidence alignment succeeded, and the normal prompts did not contain gold labels. The useful signal in this sample is concentrated in answer-token log-probability and in whether the answer string occurs in the retrieved text. Dense retrieval scores alone do not separate correct from incorrect hop-1 answers here.

Before that collection, record the Qwen commit that this session downloaded and write it into the config. Generations from a later download should not be pooled with this pilot until that revision is known. The relation template should be judged from traces such as the one above, where hop 1 was rendered as "The Julian calendar was named for whom?", and it should not be edited in response to the held-out split.

The pilot also changes what uncertainty estimation is being asked to detect. On these 40 questions the annotated hop-1 paragraph was usually retrieved, and isolating that paragraph fixed only one additional hop-1 answer in aggregate (22 versus 21). A large share of the remaining errors are wrong answers or abstentions while the paragraph is already in the prompt. One traced mechanism is specific: an abstention is inserted into the next sub-question as if it were an entity. A retriever-only uncertainty score would miss that pattern. Whether entailment and generation confidence identify it is the calibration question, and it is not answered by this pilot.
