# Methodology implemented for the pilot

This file describes the procedure that the code actually runs. Phase 3 onward is specified only where the pilot had to freeze a choice that later phases will inherit. Estimators, thresholds, and the held-out evaluation have not been run.

## Data

Source files:

- `musique_ans_v1.0_train.jsonl`
- `musique_ans_v1.0_dev.jsonl`

Mirror: `bdsaglam/musique`, revision `22873a405dd809893b22ada0b499299fb612d2df`. Official dataset: MuSiQue-Ans v1.0 (Trivedi et al., 2022), CC BY 4.0. SHA-256 checksums are stored in `artifacts/manifests/splits_v1.json` when the preparation script is run.

A row is eligible for the primary pool when all of the following hold:

- `answerable` is true.
- The id shape is `2hop` and there are exactly two decomposition steps.
- The dependency pattern is `1:-|2:1`. Placeholders are 1-based positions in the decomposition. `#1` is the first step's answer, not the step's source id. The first step contains no placeholder. The second step's only placeholder is `#1`, and it does not point forward.
- Both steps have a non-empty annotated answer and a `paragraph_support_idx` that exists and is flagged `is_supporting`.
- The set of those indices equals the set of paragraphs flagged as supporting, and that set has size two.

Rows that fail are counted in the eligibility funnel and are not sampled. Independent two-question structures, if present, have a different dependency pattern and are excluded rather than studied as a side condition.

The reader and the retriever receive an inference view: question id, composed question, paragraph index, title, and text, and the raw sub-question strings. They do not receive `is_supporting`, `paragraph_support_idx`, annotated answers, or aliases. Tests check this view. A second check scans normal-system prompts for gold strings that are neither in the shown passages nor the generated bridge that was deliberately substituted.

### Rendering

Released decomposition steps have two surface forms, counted in `dataset_statistics.json`.

- Natural-language steps are kept verbatim. `When did #1 die?` becomes `When did Julius Caesar die?` after the generated or annotated bridge is substituted.
- Relation steps match `subject >> relation`. `Green >> performer` becomes `For "Green", identify the following: performer.` A bridge is substituted only after rendering, so an answer that itself contains `>>` is not parsed as a new relation. The template id is `for_subject_v1`. It does not guess between who, what, and when.

On the eligible two-hop training steps, 17,889 of 28,748 are natural-language passthrough and 10,859 are relation shorthand. Both forms are in `artifacts/tables/representative_examples.md`. The template should be reviewed before the calibration run. Changing it requires a new render version, and cached generations must not be reused across versions.

### Splits

Seed `20261217`. From the eligible training pool, stratified by a heuristic type of the final answer (yes/no, date, year, other number, other):

| Split | n | Role |
| --- | ---: | --- |
| Pilot | 40 | Pipeline and reader diagnostic. Not used to fit the uncertainty model. |
| Calibration | 300 | Reserved for fitting U0–U5. |
| Development | 100 | Retrieval-method selection now. Thresholds later. |
| Evaluation | 400 | Official validation pool. Not loaded by the pilot reader. |

Exact normalized-question collisions are removed with retention priority evaluation, pilot, development, calibration, and the damaged split is refilled from its own pool. Ids are stored in `artifacts/manifests/splits_v1.json`. The preparation script refuses to overwrite that file unless `--force` is passed. Shared supporting-paragraph hashes are reported and are not used as a reason to drop questions after seeing them.

The answer-type heuristic is only a balancing device. It is not an evaluation category.

## Retrieval

The corpus for every query is the candidate list of that question. Titles are included as `Title: {title}\n{text}` for BM25, dense retrieval, and the reader.

- BM25: Okapi BM25 from `rank_bm25`, tokens matching `[a-z0-9]+`.
- Dense: `BAAI/bge-small-en-v1.5`, exact cosine similarity. Queries use the model card prefix `Represent this sentence for searching relevant passages: `. Passages do not. Embeddings are cached by a hash of the encoded text.
- Hybrid: reciprocal rank fusion with \(k = 60\).

Depth is 3. The development comparison that selects the reader’s retriever uses **gold-bridge** sub-questions: hop 2 is resolved with the annotated first answer. That number is a retriever diagnostic. The normal sequential system resolves hop 2 with the generated answer, and its own recall is reported separately once the reader has run.

Selection rule, fixed before looking at reader accuracy: choose the candidate with the highest mean of hop-1 and hop-2 gold-bridge support recall@3 on the development split. Break ties by hop-1 recall, then prefer BM25. If dense retrieval did not run, the rule may only choose among methods that ran, and the choice is marked provisional.

That rule, applied on 17 December 2026 to `BAAI/bge-small-en-v1.5` snapshot `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, selected dense retrieval. Development mean hop recall@3 was 0.950 (dense), 0.910 (hybrid), and 0.850 (BM25). The reader has not yet been run with that choice. BM25 is retained for a later alternate-retriever retry.

## Reader

Intended model: `Qwen/Qwen3-4B-Instruct-2507`, 4-bit NF4, FP16 compute. BF16 is not requested. Greedy decoding, at most 32 new tokens, context budget 2048 tokens. The chat template is the tokenizer's template, with `enable_thinking=False` when the template accepts it. The model card describes this checkpoint as non-thinking.

Prompt version `reader_v1` asks for a short answer and for the exact abstention string `insufficient evidence` when the passages do not contain the answer. The system text is in `src/prompts.py`.

The parsed answer is the single non-empty line, with one layer of matching quotes removed. Multiline output is scored on its first line and counted as a parse failure. Abstention is the normalized form of `insufficient evidence`.

Answer confidence is the mean and minimum log-probability of generated tokens whose incremental decode overlaps the parsed answer. Formatting tokens outside that span are excluded. If the span cannot be aligned, `confidence_aligned` is false and the log-probability is not treated as usable.

The same reader settings are used for every system. Oracle diagnostics change the question or the passages, not the decoder.

## Systems

Evidence policy for the main comparison: `hop_local`. The second reader call sees the passages retrieved for the resolved second sub-question, not the first-hop passages.

| System | Gold used? | What it does |
| --- | --- | --- |
| `single_step` | No | Retrieve with the composed question. Read that question. |
| `sequential` | No | Retrieve and read hop 1. Substitute the generated answer into hop 2. Retrieve and read hop 2. |
| `oracle_evidence_hops` | Yes | Each hop is shown only its annotated paragraph. Hop 2's question uses the annotated bridge. |
| `oracle_evidence_full` | Yes | The composed question is shown the annotated supporting paragraphs in hop order. |
| `oracle_intermediate` | Yes, bridge only | Hop 1 is the generated hop. Hop 2 retrieves with the annotated bridge. |

Oracle systems are diagnostics. They are not baselines and they are not deployable policies.

Resumption: a prediction row is skipped only when the system, question id, retrieval method, prompt version, and model revision all match. The in-memory generation key also includes the tokenizer revision, quantization, evidence policy, retrieval depth, and the exact reader input. A new revision does not reuse an older prediction file. The original pilot JSONL is kept under its original name.

## Metrics in the pilot

Answer exact match and token F1 use the official normalization. Every system's final answer is scored against the canonical final string and its aliases. Intermediate hops are scored against that hop's single annotated string. A first-hop abstention or malformed answer terminates the sequential trajectory. The skipped second hop is not counted as a retrieval success. Terminated questions stay in the final-answer denominator as abstentions.

Retrieval: support recall@k and precision@k, plus whether every gold paragraph for that hop was retrieved. Single-step recall of the full two-paragraph chain is reported separately from per-hop recall.

Hop outcome categories, for generated hops:

| Support retrieved | Answer correct | Category |
| --- | --- | --- |
| Yes | Yes | Grounded success candidate |
| No | Yes | Correct without annotated evidence |
| Yes | No | Potential extraction or inference failure |
| No | No | Potential retrieval failure |

Propagation is reported as the final-answer exact match given that hop 1 was correct, and given that it was not. This is an association. The oracle-intermediate contrast is the intervention that actually replaces the bridge.

## What is deliberately not done

- No uncertainty model is fit. `src/uncertainty.py` refuses to fit one during the pilot.
- No retry policy is run. `src/recovery.py` refuses.
- The NLI loader checks the label map and the requested commit. It was not executed in Phase 2b. Softmax outputs are not treated as probabilities of answer correctness.
- The held-out 400 questions are not read by the pilot script.
- No LLM is used as a judge of correctness.

## Reproducibility

Each run record stores the run id, config path, dataset revision, model revision when a model loaded, seed, start and finish timestamps, hardware, git commit when the directory is a repository, and status (`completed`, `interrupted`, `failed`, or `superseded`). Dependency versions are written by `scripts/verify_environment.py`.

Seeds are set for Python, NumPy, and PyTorch when those libraries are present. Decoding is greedy. Residual nondeterminism remains possible from GPU reductions, attention kernels, and 4-bit kernels, and from CPU versus GPU embedding matmuls. Cached generations are reused so a resumed run does not redraw completed answers.

## Statistical comparisons reserved for later

Primary comparisons, to be frozen before the held-out run:

1. Combined estimator versus each single feature group and the constant baseline, on discrimination and calibration separately.
2. Calibrated retry versus sequential RAG without retry.
3. Calibrated retry versus an NLI-only retry.
4. Calibrated retry versus random retry at a comparable retry rate.

Paired bootstrap at the question level, at least 5,000 replications if it is practical, and McNemar's test for paired final-answer exact match, with Holm adjustment across the primary tests. The pilot does not compute these tests. Doing so on 40 questions would be a tuning exercise.
