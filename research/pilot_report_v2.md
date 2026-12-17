# Pilot report, version 2

Phase 2b re-checked the 40-question pilot. It did not fit an uncertainty model, did not choose a retry threshold, and did not generate calibration or held-out predictions. Annotations in this report are provisional until the researcher reviews them.

## Executive summary

The pipeline defects that change evaluation or let an abstention corrupt the next question are fixed, and the original prediction file was not overwritten. Re-scoring those generations does not change final exact match. It does change what second-hop retrieval means: the four second-hop misses were queries built from the string `insufficient evidence`.

Benchmark label noise is substantial. Of 19 first-hop exact-match failures, 12 are semantically acceptable answers, 6 are abstentions, and 1 is a genuine wrong entity. Exact match on this sample is 0.525. Semantic correctness is 33/40.

The four GPU measurements that were blocked earlier are now complete on the same pinned Qwen revision. Stored answer-token log-probabilities match a teacher-forced forward pass on 13 stratified generations (mean of per-row max absolute differences 0.016). The near-zero values look like real overconfidence, not an extraction bug. The revised prompt `reader_v2` raises sequential first-hop exact match from 0.525 to 0.625 and final exact match from 0.325 to 0.450. The pinned DeBERTa NLI feature does not discriminate correctness (exact-match AUROC 0.491; semantic AUROC 0.273 on 34 substantive first hops). Neither recovery intervention improves net first-hop exact match (additional BM25: 0; reduced dense: −1).

Constituent single-hop identifiers do not overlap between the held-out evaluation split and the pilot, calibration, or development splits. No split change is warranted.

**Recommendation: GO, with prompt freeze and annotation review.** Prefer `reader_v2` for later generations. Do not add NLI or either recovery path as a default intervention. Keep exact match and token F1 as official metrics, and treat semantic correctness as the uncertainty target only after the provisional labels are reviewed. Phase 3 may start after that review and an explicit go-ahead; this report does not fit U0–U5 or produce calibration or held-out runs.

## Issue resolution

| ID | Issue | Status | What was checked | Remaining risk | Artifact |
| --- | --- | --- | --- | --- | --- |
| A1 | Pin model revisions | Partially resolved | Hub history has no Qwen commit after 2025-09-17. BGE head equals the recorded snapshot. The Phase 2b GPU reload used `cdbee75f17c01a7cc42f958dc650907174af0554`. | The original process stored a null revision. The pin is reconstructed, not read from that process. | `configs/base.yaml` |
| A2 | Cache identities | Partially resolved | Unit test: a different revision or prompt version is not treated as completed. New prediction and embedding filenames include the revision. | A live interrupt-and-resume on the GPU was not repeated. | `tests/test_phase02.py` |
| A3 | Abstention handling | Resolved | An abstention or malformed first answer stops the trajectory. Regression test covers it. Six original questions rescored as terminated. | Recovery may still try for a usable answer; the Phase 2b recovery cell did that separately and did not improve net exact match. | `src/pipeline.py`, `artifacts/metrics/phase2b_rescore.json` |
| A4 | Final-answer aliases | Resolved | Every system is scored against the canonical final answer and its aliases. A regression test gives the same final score to the same string from two systems. | On these 40 questions, no final exact-match bit changed under rescoring. | `artifacts/metrics/phase2b_rescore.json` |
| A5 | Answer occurrence | Resolved in code | Matches are per passage, titles included. Abstentions are not applicable. A span that exists only across a boundary does not count. | The published pilot feature AUROCs still use the old concatenated feature. | `tests/test_phase02.py` |
| B | Confidence validation | Resolved | 13 stored generations compared with teacher-forced log-probabilities on the pinned 4-bit reader. | One row (`country: Bahamas`) reaches max abs diff 0.189; twelve others are near machine epsilon or below 0.02. | `artifacts/metrics/confidence_validation.json` |
| C | Semantic labels | Partially resolved | All 40 first-hop predictions labeled. Marked provisional. | Researcher review can move borderline formatting cases. | `artifacts/tables/pilot_annotations.csv` |
| D | Revised prompt | Resolved | `reader_v2` run on all 40 questions against the original dense top-3 context. | Sample is small. Final EM rises with hop-1 EM, but seven trajectories still abstain and terminate. | `artifacts/metrics/phase2b_reader_v2_summary.json`, `artifacts/predictions/phase2b_reader_v2.jsonl` |
| E | NLI feasibility | Resolved | Pinned DeBERTa run on 34 substantive first hops. | Entailment scores do not rank correctness. Not a candidate uncertainty feature on this pilot. | `artifacts/metrics/phase2b_nli.json` |
| F | Recovery | Resolved | Additional BM25 passages and reduced dense (top-1) rereads on all 40 first hops. | Neither path is net-positive on exact match. Reduced context helps a few formatting cases and hurts others. | `artifacts/metrics/phase2b_recovery_summary.json`, `artifacts/predictions/phase2b_recovery.jsonl` |
| G | Split dependence | Resolved | Constituent source ids compared. Evaluation answers were not written out. | Calibration and development share 33 constituent ids with each other. | `artifacts/metrics/split_dependence_audit.json` |

## Corrected baseline

The table uses the original generations. The only scoring changes are alias handling and termination after an unusable first answer. No new reader call was made for this table.

| System | Final EM, original scoring | Final EM, corrected scoring | Final F1, corrected | Notes |
| --- | ---: | ---: | ---: | --- |
| Single-step | 0.100 | 0.100 | 0.142 | Unchanged |
| Sequential | 0.325 | 0.325 | 0.436 | Was 0.442 before termination |
| Oracle evidence, per hop | 0.375 | 0.375 | 0.544 | Unchanged |
| Oracle evidence, both paragraphs | 0.300 | 0.300 | 0.379 | Unchanged |
| Oracle intermediate | 0.400 | 0.400 | 0.531 | Unchanged |

Sequential first-hop exact match remains 0.525 (21/40). Six first hops abstained and are now terminated. Second-hop support recall on the 34 questions that still attempt the second hop is 1.000. The previously reported 0.900 mixed in queries such as "When did insufficient evidence die?"

## Annotation and exact match

Denominators are the 40 original first-hop predictions. Semantic labels are provisional.

| Group | Count |
| --- | ---: |
| Exact match and semantically correct | 21 |
| Exact-match failure, semantically correct | 12 |
| Exact-match failure, factually wrong | 1 |
| Abstention | 6 |
| Indeterminate semantic label | 0 |

Semantic accuracy is 33/40. Among the 34 non-abstentions it is 33/34. Exact match is 21/40. The 12 semantic successes that exact match rejects are longer or more precise forms of the gold value: `Legnica` versus `Liegnitz (today Legnica, Poland)`, `Apple` versus `Apple Computer`, `FBI` versus `Federal Bureau of Investigation`, `Wilmington` versus `Wilmington, Delaware`, `The Bahamas` versus `country: Bahamas`, `Nova Scotia` versus `Nova Scotia, Canada`, `Havana` versus `Havana, Cuba`, `Finland` versus `Tampere, Finland`, `Congo` versus `Democratic Republic of Congo`, `The WB` versus `The WB network`, `New York Giants` versus `New York Giants, San Francisco 49ers`, and `Antarctica` versus `Antarctica is colder than the Arctic.`

The one factual error is Kristina Lennox-Silva. The passage says she is a swimmer from Puerto Rico who was born in the United States. The relation asks for citizenship. The model answered United States. The gold answer is Puerto Rico.

Three gold answers are questionable or the annotated paragraph does not state them. The Dillinger-film paragraph marked as support for Melvin Purvis's employer does not say that Purvis worked for the FBI. The Sentinel paragraph says Michael Douglas stars in the film and does not say he produced it. The gold country `Congo` for AS Kabasha does not distinguish the Democratic Republic of the Congo, which is what the passage says. Two further sub-questions are ambiguous as rendered: `Deputy Premier` drops Eric Robinson, and `Sherman` does not say which Sherman until the retrieved page is read. The Japanese war-tactics paragraph and the Zouk Mikael paragraph do contain the gold answers, and neither was retrieved.

Bridge suitability: 24 usable, 9 in need of normalization, 7 unusable (the 6 abstentions and the citizenship error).

These counts matter for the hypothesis. An uncertainty model trained on exact match would be asked to treat twelve acceptable bridges as errors. That is a different target from factual correctness.

### Recommended statistical target

Keep official exact match and token F1 as the benchmark metrics. Do not replace them.

Do not use exact match as the only label for P(intermediate answer is correct). On this pilot it disagrees with semantic correctness on 12 of 40 questions, all in the direction of calling an acceptable answer wrong.

The manageable target for the next stage is semantic correctness, with abstentions kept as their own class and not called correct. Full manual labeling of the 300-question calibration set is a larger annotation project than Phase 2b allows. The practical proposal is: generate the calibration outputs, then label a stratified sample rather than every row, and keep answer-length and answer-format features separate from generation confidence so a later model can show whether it is predicting verbosity.

## Generation confidence and NLI

Teacher-forced validation used the pinned 4-bit reader on 13 stored first-hop generations chosen for coverage of exact matches, semantic formatting mismatches, abstentions, and the factual error. Across those rows, the mean of each row's maximum absolute log-probability difference is 0.016. Twelve rows are effectively exact (max abs diff ≤ 0.018, most near 0). The outlier is `country: Bahamas` (max abs diff 0.189). Token counts match except for one truncated comparison (`New York Giants, San Francisco 49ers`), where nine answer tokens still align closely.

The original pilot description therefore stands as a validated observation rather than a suspected logging error: answer-token log-probability aligned on 40/40 first hops, with means −0.004 when exact and −0.013 when not. That gap is still small. Generation confidence can enter a later feature set, but it should not be the sole signal, and length or format features should be kept separate so verbosity is not mistaken for certainty.

The NLI model ran at revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` on the 34 non-abstention first hops, using a proposition built from the sub-question and predicted answer against each retrieved passage. Max entailment AUROC is 0.491 against exact match and 0.273 against provisional semantic correctness. Several clearly supported answers score high, but so do wrong or weakly supported ones in ranking terms. **Do not use this NLI score as a Phase 3 uncertainty feature on the present evidence.**

## Revised prompt

`reader_v2` was run on the same 40 questions, same dense depth-3 contexts, and the same pinned reader. It is not yet the repository default; the comparison is paired against the stored `reader_v1` baseline.

| Prompt | Hop-1 EM | Hop-1 abstentions / terminations | Final EM |
| --- | ---: | ---: | ---: |
| `reader_v1` (original, corrected scoring) | 0.525 | 6 | 0.325 |
| `reader_v2` | 0.625 | 7 | 0.450 |

First-hop exact match rises by four questions. Final exact match rises by five. One additional abstention appears under `reader_v2`. On this pilot the prompt change is the only intervention that improves both hop-1 and final exact match. Prefer `reader_v2` for later generation runs after the annotation review, unless a larger sample reverses the gap.

## Recovery

Both interventions reread the first hop only, then continue with the existing sequential policy when the revised answer is usable.

| Intervention | Hop-1 EM | Final EM | Exact-match corrections | Exact-match regressions | Net hop-1 EM change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additional BM25 passages mixed into context | 0.525 | 0.300 | 2 | 2 | 0 |
| Reduced dense context (top-1 only) | 0.500 | 0.325 | 3 | 4 | −1 |

The annotation already predicted that extra BM25 passages would not fix verbose-but-correct names. The numbers agree. Reduced context remains the better mechanistic match to the Julian-calendar trace, but on these 40 questions it loses more exact matches than it gains. **Do not select either recovery path as a default Phase 3 mechanism.** Keep the traces for error analysis; do not spend calibration budget on a retry policy built from this pilot alone.

## Split integrity

Constituent ids are the single-hop source ids stored on each decomposition step and embedded in `2hop__id1_id2`. They are stable in this release.

| Comparison | Shared constituent ids |
| --- | ---: |
| Evaluation with calibration | 0 |
| Evaluation with development | 0 |
| Evaluation with pilot | 0 |
| Calibration with development | 33 |
| Pilot with calibration | 11 |
| Pilot with development | 3 |

No evaluation question shares a constituent id with the other three splits. Inside the evaluation split, 92 constituent ids recur, and connected groups are mostly of size 1 (184 groups) with a tail up to size 5 (2 groups). The manifest should stay as it is. When calibration and development are used together, grouped resampling by constituent id is the sensitivity check to add later. It was not implemented here.

## Compute

CPU work covered the corrected rescore, the overlap audit, and the provisional annotations. GPU work for confidence, `reader_v2`, recovery, and NLI ran later on Kaggle with the same T4-class setup and Internet enabled. Peak memory of the original reader run remains 4347 MiB on one T4. Artifacts left that session as `phase2b_artifacts.zip` and were copied into the local `artifacts/` tree.

## Frozen configuration proposed for a later phase

Proposed, not applied in code until Phase 3 is approved:

- Prompt: `reader_v2`
- Retrieval: dense BGE-small at depth 3, hop-local context
- Reader: Qwen `cdbee75f17c01a7cc42f958dc650907174af0554`, 4-bit, FP16 compute
- Termination: no substitution of an abstention into the next hop
- Recovery: none by default
- NLI: not used as an uncertainty feature
- Correctness target for uncertainty: provisional semantic labels after researcher review; exact match and token F1 remain the official benchmark

## Final recommendation

**GO, contingent on annotation review and an explicit Phase 3 start.**

The earlier blockers are cleared: the pinned reader reloads, stored log-probabilities match teacher forcing on the sampled generations, `reader_v2` improves exact match, NLI does not help, and neither recovery intervention is net-positive. Before fitting U0–U5 or generating calibration and held-out predictions, review `artifacts/tables/pilot_annotations.csv`, freeze `reader_v2` as the generation prompt if that review does not change the target definition, and keep recovery and NLI out of the default pipeline.
