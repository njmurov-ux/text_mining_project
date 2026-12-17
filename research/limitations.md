# Limitations and threats to validity

Items here are restrictions that are already visible from the data, the design, or the local machine. They are not a list of things the pilot might find.

## Dataset

- The public test split is not in the release used here, so the held-out subset is a 400-question sample of the official validation split, restricted to eligible two-hop questions. It is not the full MuSiQue-Ans validation set, and it is not the official test set.
- MuSiQue-Full, including unanswerable contrasts, is not used. The reader can abstain, but abstention has no unanswerable gold class in this slice.
- Intermediate answers have no alias list. Final-answer aliases exist for 5,067 of 19,938 training rows and 680 of 2,417 validation rows. Exact match on a hop will count some acceptable paraphrases as errors. Token F1 is reported alongside exact match. An LLM judge is not used as a replacement label.
- About 97% of annotated intermediate answers are a normalized token span of their own supporting paragraph. Questions whose answers are only paraphrased are rare, so a later error analysis that is dominated by span copying may not describe paraphrase failures.
- Two training rows contain the placeholder `#9` in a two-step decomposition (`dependency:1:9|2:1`). They are excluded. No other annotation-issue code fired. That does not mean every supporting paragraph is the only place the answer could have come from.
- Eligible two-hop steps are mixed: 17,889 natural-language questions and 10,859 `>>` relation strings in training. The relation template is a project choice. Awkward relations such as `applies to jurisdiction` may create reader errors that belong to the template rather than to retrieval.
- The composed question overlaps its supporting paragraphs only partially (mean token recall 0.36 on train). Per-hop queries are a different retrieval problem from the composed question, which the BM25 numbers already show.
- One pair of questions in the calibration and development splits has token Jaccard 0.83, and the MuSiQue ids share a single-hop component. Fifty supporting-paragraph hashes occur in more than one of the four subsets. None of those hashes also occur in the held-out evaluation subset. Calibration and development are therefore not fully independent of each other. The held-out split does not share those paragraph hashes with the other three subsets.
- The official MuSiQue construction reuses single-hop questions from SQuAD, Natural Questions, T-REx, MLQA, and Zero-Shot RE. This project does not train on those datasets. A pretrained reader may still know the Wikipedia fact. Correct answers without the annotated paragraph have to be read with that in mind.
- Distractors are the candidates supplied with the question, not an open Wikipedia retrieval. A method that looks strong here can still fail when the corpus is the whole encyclopedia. That is a different task, and it is not the one this design studies.

## Design

- The sequential baseline uses the dataset's decomposition. It does not discover sub-questions. Gains over single-step retrieval are not evidence that a model can decompose a question by itself.
- Hop-local context is a choice. It makes a wrong bridge easier to interpret, and it removes a route by which the second hop could recover the bridge from the first paragraph. It is not the IRCoT context policy.
- Gold-bridge recall is the retrieval the system would see if the bridge string were the annotation. On the pilot, dense gold-bridge hop-2 recall was 1.000. After terminating on unusable first answers, generated-bridge hop-2 support recall on the 34 attempted second hops is 1.000; the earlier 0.900 figure mixed in abstention-corrupted queries.
- Oracle evidence and oracle intermediate use gold labels. They are not baselines.
- The answer-type labels used for stratification are a regex heuristic. Organizations, people, and places are all in `other`.
- The pilot has 40 questions: about 30 `other`, 4 dates, 4 years, and 2 numbers under the proportional draw. It cannot support a claim about a particular answer type.
- Depth is fixed at 3 before the reader results. It is not tuned on the pilot.

## Compute and models

- The local machine used for preparation has a 6 GB GeForce GTX 1660 and 16 GB of system RAM. The PyTorch build used for the dense comparison is `2.16.0+cpu`, so that process could not see the GPU. Available RAM during the environment check was about 2.2 GB. Reader numbers in the pilot report come from the Kaggle run `20261217T154826Z_pilot_s20261217`, not from this machine.
- That Kaggle run saw two Tesla T4 GPUs and used one. Peak reader memory was 4347 MiB. The reader Hub commit was later pinned to `cdbee75f17c01a7cc42f958dc650907174af0554` from Hub history; the original process had stored a null revision. Phase 2b GPU checks reused that pin.
- 4-bit kernels and GPU matmuls can differ across machines even with greedy decoding. Cached completions are the reproducibility mechanism within a machine.
- The original pilot substituted the abstention string into the next sub-question. The corrected sequential baseline terminates instead. Rescoring the saved generations changes the interpretation of second-hop retrieval and does not change final exact match. The saved JSONL still contains the old corrupted queries; the corrected view is `artifacts/metrics/phase2b_rescore.json`.
- Provisional semantic labels disagree with exact match on 12 of 40 first hops. Those labels are not a second benchmark until they are reviewed. Exact match remains the official score.
- Dense embeddings on CPU and GPU can differ slightly. The cache stores the vectors that were actually used.
- No uncertainty model has been fit, so there is no calibration claim.
- On this pilot, max NLI entailment does not rank first-hop correctness (exact-match AUROC 0.491; semantic AUROC 0.273). Additional BM25 and reduced-context recovery are not net-positive on exact match. Those negatives are sample-limited; they still block adopting those mechanisms by default.

## Evaluation habits to avoid later

- Do not interpret a logistic coefficient as a cause of correctness.
- Do not interpret P(final correct | hop 1 incorrect) as a causal effect of the bridge. The oracle-intermediate swap is the intervention that supports that discussion.
- Do not add the held-out split to a prompt or threshold search after seeing it. If that happens, the write-up has to separate the confirmatory run from the exploration.
