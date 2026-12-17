# Phase 2b change log

Original predictions remain in `artifacts/predictions/pilot_reader_v1_for_subject_v1.jsonl`. Nothing in that file was overwritten. Corrected scores of those same generations are in `artifacts/metrics/phase2b_rescore.json`.

| Change | Effect on the original 40-question numbers |
| --- | --- |
| Final exact match now uses the canonical final answer and its aliases for every system. | No final exact-match decision changed. |
| A first-hop abstention or malformed answer terminates the trajectory. The string `insufficient evidence` is not substituted into the second question. | Six sequential questions terminate. Final exact match stays 0.325. Final token F1 moves from 0.442 to 0.436 because those six finals are abstentions rather than the old corrupted second-hop strings. |
| Second-hop support recall is reported only when the second hop ran. | On the 34 attempted second hops, support recall is 1.000. The old 0.900 figure counted four misses that came from queries built out of an abstention. |
| Answer occurrence is computed inside each passage, including its title. | Not yet recomputed as a published feature table. The original feature table in the first pilot report used a concatenated passage string. |
| Prediction and embedding cache keys include revision, quantization, prompt version, and encoding settings. New files use a revision suffix. | The original cache and prediction file are not reused. |
| Qwen is pinned to `cdbee75f17c01a7cc42f958dc650907174af0554`. | This is the Hub head that was current on the pilot date. The running process stored a null revision, so the pin is reconstructed from the commit history, which has no commit after 2025-09-17. BGE-small remains `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, which matches the recorded snapshot. |
| Teacher-forced confidence check on 13 stored generations. | Stored answer-token log-probabilities largely match; mean of per-row max abs diff is 0.016. One outlier reaches 0.189. | `artifacts/metrics/confidence_validation.json` |
| `reader_v2` paired run on all 40 questions. | Hop-1 EM 0.625 (was 0.525). Final EM 0.450 (was 0.325). Seven terminations. | `artifacts/metrics/phase2b_reader_v2_summary.json` |
| Additional BM25 and reduced dense recovery rereads. | Net hop-1 exact-match change 0 and −1 respectively. Neither selected. | `artifacts/metrics/phase2b_recovery_summary.json` |
| Pinned DeBERTa NLI on 34 substantive first hops. | Exact-match AUROC 0.491; semantic AUROC 0.273. Not selected as a feature. | `artifacts/metrics/phase2b_nli.json` |
