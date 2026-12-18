# Phase 2d: does the small retrieval pool explain the high support recall?

## Recommendation

Use the training-wide corpus as the retrieval setting for Phase 3. Keep top-3, the pinned BGE-small retriever, and the annotated decomposition. Do not fit a classifier, run recovery, or open the held-out evaluation in this step.

Question-specific pools of about 20 paragraphs produce supporting-paragraph recall@3 of 0.953, averaged over both hops of 300 questions. The same queries against the 84,424-paragraph training corpus produce 0.810. The paired change is −0.143, with a question-level bootstrap 95% interval of [−0.172, −0.115]. None of the 86 hops that change from a hit to a miss is a missing document. Every required support paragraph is in the index. The change is ranking.

This is not a target failure rate. The wide corpus is the training file under the existing isolation rule, deduplicated with the Phase 2c hash, and compared on matched questions, queries, and the same embedding matrix.

## 1. How much does dataset-wide retrieval change support recall?

Primary metric is recall@3 of the annotated supporting paragraph. Queries are gold-bridge diagnostics: hop 1 is the rendered first subquestion, and hop 2 substitutes the annotated intermediate answer. They are not a sequential reader run.

| Sample | Hops | A, 20 paragraphs | B, 7,019 paragraphs | D, 84,424 paragraphs | A→D, mean change [95% CI] | Successes that become failures | Failures that become successes |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Pilot, 40 | both | 0.975 | 0.912 | 0.825 | −0.150 [−0.238, −0.075] | 12 | 0 |
| Development, 100 | both | 0.950 | 0.900 | 0.855 | −0.095 [−0.135, −0.055] | 19 | 0 |
| New diagnostic, 160 | both | 0.950 | not compared | 0.778 | −0.172 [−0.213, −0.131] | 55 | 0 |
| Pilot + development, 140 | both | 0.957 | 0.904 | 0.846 | −0.111 [−0.150, −0.075] | 31 | 0 |
| All three samples, 300 | both | 0.953 | not compared | 0.810 | −0.143 [−0.172, −0.115] | 86 | 0 |

Condition B is reported only for the 140 questions whose paragraphs were in the Phase 2c corpus. Using it for the new 160 would treat absent supports as retrieval failures.

On the 140, moving from the question pool to the 7,019-paragraph corpus costs 0.054 recall [−0.082, −0.029], and moving from that corpus to the full training corpus costs a further 0.057 [−0.086, −0.032]. Both steps matter. The 7,019-paragraph corpus is not a substitute for the training-wide one.

Both supports retrieved at their own hop, recall@3: pilot 0.950 → 0.725, development 0.900 → 0.730, diagnostic 0.906 → 0.613, combined 140 0.914 → 0.729.

Coverage is 600/600 supporting paragraphs for the 300 questions. Condition D has no coverage failures on this sample. Every reported miss is a ranking failure.

Recall@10 on condition D is 0.900 (pilot), 0.910 (development), and 0.853 (diagnostic), against recall@3 of 0.825, 0.855, and 0.778. Of the 86 hops that A hits and D misses, 37 are ranks 4–10 and 49 are outside the top 10. Raising the cutoff from 3 to 10 would recover the near misses and would leave most of the new failures in place. Top-3 stays the operating point.

Mean top-1 cosine rises slightly under D (about 0.74 to 0.75) while the gap between the top two scores falls from about 0.10 to 0.05. The new competitors are close to the query, not distant noise.

The fixed-generated-bridge check reuses the hop-2 query strings saved from Phase 2c condition B. It is not a new reader run. Seven of the 40 pilot trajectories had stopped before hop 2, so 33 queries were scored against corpus D. Recall@3 is 0.758, compared with 0.788 for the gold-bridge hop-2 query on those same 33 questions. One generated bridge misses a paragraph the gold bridge retrieves. None goes the other way.

## 2. Does the effect differ by hop?

Yes. On all 300 questions, hop 1 falls from 0.963 to 0.860 (−0.103 [−0.140, −0.070]; 31 losses, 0 gains). Hop 2 falls from 0.943 to 0.760 (−0.183 [−0.227, −0.140]; 55 losses, 0 gains).

The pilot alone does not show a clear hop-1 change: 0.950 to 0.900, interval [−0.125, 0.000]. Its hop-2 change is large: 1.000 to 0.750, interval [−0.400, −0.125]. On the pilot, condition B and condition D have the same hop-1 recall (0.900) and differ on hop 2 (0.925 to 0.750, [−0.300, −0.075]).

Hop 2 is where a correct bridge entity still leaves a broad question ("When did Julius Caesar die?", "What had the Japanese failed to capture?") to compete with many pages about that entity. Hop 1 relation templates ("employer", "military branch", "shares border with") fail when the name is ambiguous, but those misses are fewer.

## 3. Does the extra sample support the 40-question pilot?

It supports the direction and shows that the pilot understated hop 1. The new 160 questions were drawn before any retrieval score existed: eligible two-hop training questions, reserved pilot, calibration, development, and evaluation ids removed, zero constituent overlap with those reserved ids (8,568 such questions were available; all 160 come from that pool), stratified by the same answer-type rule as the splits, seed 20261217. Their condition A recall@3 is 0.950, in line with the pilot (0.975) and development set (0.950). Their condition D recall@3 is 0.778, lower than the pilot's 0.825 and the development set's 0.855. The hop-2 drop on the 160 is −0.225 [−0.294, −0.162]. The hop-1 drop is −0.119 [−0.169, −0.069], which the 40-question interval could not separate from zero.

The original pilot finding that question-specific recall is very high is replicated. The finding that a shared corpus lowers it is also replicated, and the training-wide corpus lowers it further, especially on the second hop.

## 4. Which questions are affected?

The losses concentrate on three query shapes, illustrated in `phase2d_failure_examples.md`.

- Ambiguous names and relation templates. "Melvin Purvis / employer" retrieves Purvis Young and Melvin Ember; the annotated film page falls to rank 3167. "Washington County / shares border with" retrieves other Washington Counties. "Arthur Bliss / military branch" retrieves other people named Bliss.
- Generic second-hop questions whose wording no longer points at a section. Several Pacific War sections outrank the annotated one. "Dominant scheme for internal processing" does not mention Unicode and retrieves emotion, programming languages, and databases.
- Annotated pages that lose to a more specific page on the same fact. Caesar's death, the founding of the Premier League, and the Giants' Super Bowl wins are all in the top of the wide ranking, on pages other than the labeled support. Support recall counts these as failures. They are evidence that the label and the best passage are not always the same page.

By the operational answer-type label, year questions drop more than dates. On the 160, year recall@3 goes from 0.853 to 0.647 (34 hops) and date from 0.971 to 0.853 (34 hops). Entity answers ("other") go from 0.962 to 0.792 (236 hops). These counts are too small for a formal interaction test. They match the qualitative pattern: "when was X" queries meet many dated pages.

## 5. How close is this setting to the reference research?

The corpus follows the IRCoT construction as far as the isolation rule allows. All candidate paragraphs in `musique_ans_v1.0_train.jsonl` are included, supporting and distractor paragraphs alike, from two-, three-, and four-hop questions. Deduplication is the Phase 2c procedure: SHA-1 of the normalized title, a newline, and the normalized text, first copy kept. Stable ids are `w000001` upward in file order.

| Item | Value |
| --- | --- |
| Dataset | `bdsaglam/musique`, revision `22873a405dd809893b22ada0b499299fb612d2df` |
| Source split | training file only |
| Questions scanned | 19,938 (14,376 two-hop, 4,387 three-hop, 1,175 four-hop) |
| Paragraphs before deduplication | 398,724 |
| Unique paragraphs | 84,424 |
| Corpus fingerprint | `ad4166942627707b` |
| Phase 2c hash check | 7,019 unique rows, matching the Phase 2c corpus |
| Embedding matrix | 84,424 × 384 float32, 129,675,264 bytes |
| Document encoding | 221.9 seconds, batches of 64, checkpoint every 2,048 rows |
| Corpus scan | 28.8 seconds |
| End-to-end run | 265.2 seconds |
| Hardware | one Tesla T4; peak allocation during query encoding and retrieval 2,457,246,208 bytes |
| Retriever | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Index | exact cosine, matrix–vector product; ties break toward the earlier row. FAISS was not required at this size |
| Diagnostic support coverage | 300/300 questions, both supports indexed |

IRCoT Appendix A reports 139,416 paragraphs. This corpus is smaller because the official validation file was not indexed. That file contains the held-out evaluation questions, and the project rule is that those questions are not read for analysis. Unlabeled paragraphs from it were therefore left out. The official test split is not in this release. The 139,416 figure is a reference point, not a target. A training-only corpus of 84,424 unique paragraphs, from 398,724 raw paragraphs, is the expected consequence of that exclusion rather than a different dedup rule. The Phase 2c 7,019-count matching exactly is the check that the hash itself did not change.

The retriever, the queries, and the metric also differ from Mo et al. (2026) and from IRCoT. This run uses BGE-small, gold annotated subquestions, depth 3, and support-paragraph recall. Those papers report end-to-end multi-hop accuracy under their own retrievers and their own generated reasoning. A gap between our support recall and their answer accuracy should not be attributed to corpus size alone.

## 6. Should the training-wide corpus be the Phase 3 configuration?

Yes. The 20-paragraph pools are why support recall sat near 0.95 in Phases 2b and 2c. They are a poor setting in which to calibrate uncertainty or to test error recovery, because the retriever is rarely the thing that fails. The training-wide corpus keeps the same questions, the same queries, and the same retriever, and it produces a real ranking problem: recall@3 of 0.81 overall and 0.76 on hop 2, with a confidence interval that excludes zero, replicated on a sample that was not used to design the pilot.

Two limits should travel with that decision. Validation-split paragraphs are absent, so the index is not the full IRCoT corpus. And support recall is not answer presence: some wide-corpus "misses" retrieve a more relevant page than the annotated one. Phase 3 can still use support recall as a retrieval diagnostic. It should not treat every support miss as proof that the reader had nothing to read.

Condition B remains useful only as a historical contrast with Phase 2c. It should not be the Phase 3 index.

## 7. Is dynamic question decomposition still warranted?

There is a specific reason to keep it as a hypothesis, and there is not a result that justifies making it part of Phase 3.

The failures that survive a correct bridge entity are often underspecified: relation templates that omit the answer type, and second-hop questions that name an entity but not the fact. A decomposition that asked a tighter question might move the annotated section back into the top three. This experiment does not test that. The queries were the existing annotated decomposition, rendered with the same template as Phases 2b and 2c.

The corpus result does not depend on dynamic decomposition. The retriever misses annotated supports even when the gold intermediate answer is filled in. The next measurement is how the reader behaves on this corpus at depth 3, not a new question generator. Dynamic decomposition can be reconsidered as a recovery method after that, aimed at the generic hop-2 queries and the ambiguous relation templates documented above.

## What was held fixed

Splits in `artifacts/manifests/splits_v1.json` were not edited. Held-out question text, answers, and support labels were not loaded. No Qwen weights were loaded. No recovery loop was run, and no logistic regression was fit. The new 160 ids are in `diagnostic_sample.json` under this phase only.

Embeddings and the paragraph list are cached on the Kaggle session as `phase2d_ad4166942627707b.npy`, with a progress file marking all 84,424 rows complete, plus the matching document jsonl and the Phase 2c row index. They are not in the review zip. Kaggle working storage does not survive a new session; the same runner will rebuild the matrix in about 222 seconds if the cache is gone.

## Acceptance

| ID | Result |
| --- | --- |
| AC1 | Training corpus rebuilt twice with the same fingerprint `ad4166942627707b`, 398,724 → 84,424, Phase 2c hash count 7,019. |
| AC2 | Coverage and ranking are separate fields. Coverage of the diagnostic supports is complete. Misses are ranking failures. |
| AC3 | The split manifest was read and not rewritten. |
| AC4 | A, B, and D share queries, the BGE revision, cosine similarity, and depth. B is omitted for the new 160. |
| AC5 | Both hops are gold-bridge. The 33 pilot hop-2 queries from Phase 2c are labeled fixed-generated-bridge. |
| AC6 | Paired intervals use 5,000 question-level draws, seed 20261217, both hops kept together. Qualitative cases are in the companion file. |
| AC7 | The embedding matrix is checkpointed and cached for reuse. |
| AC8 | The six review files are in `phase2d_artifacts.zip`. |
| AC9 | Section 6 is the Phase 3 recommendation. No classifier, recovery run, or held-out evaluation was started. |
