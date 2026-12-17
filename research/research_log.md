# Research log

## 2026-12-17 — Setup and data inspection

The repository was empty. MuSiQue-Ans v1.0 was downloaded from the public mirror `bdsaglam/musique` at commit `22873a405dd809893b22ada0b499299fb612d2df`, which matches the filenames in the official Stony Brook release. Train SHA-256 `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a` (19,938 rows). Validation SHA-256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b` (2,417 rows). The dev checksum matches the Hugging Face file record for that jsonl.

The schema matches the official converter: paragraph `idx`, `title`, `paragraph_text`, `is_supporting`; decomposition `id`, `question`, `answer`, `paragraph_support_idx`; plus final `answer`, `answer_aliases`, and `answerable`. `#1` refers to the first decomposition step. The step's own `id` is a large source id and is not the placeholder number.

Two surface forms are both common. On eligible two-hop training steps, 17,889 are already natural-language questions and 10,859 use `subject >> relation`. The reader keeps the natural-language form and renders only the relation form, template `for_subject_v1`. That choice is reviewable from `artifacts/tables/representative_examples.md` before any calibration run.

Eligibility was frozen as answerable `2hop` with dependency `1:-|2:1` and support flags that match the decomposition. That keeps 14,374 training questions and 1,252 validation questions. The only annotation defect found was two training rows whose first step contains `#9`. Longer chains are real and are excluded rather than relabeled: `3hop1` is a chain (`1:-|2:1|3:2`), and `3hop2` contains independent branches (`1:-|2:-|3:1+2`). There is no eligible two-hop row whose steps are independent. The brief's request to exclude independent two-question structures is satisfied by the dependency filter; the data did not contain a separate pile of independent two-hop items.

About 97% of intermediate answers are a normalized span of their annotated paragraph. That makes an answer-in-passage feature available, and it also means the feature will be highly redundant with "the right paragraph was retrieved and the model copied a span." It is not, by itself, evidence that the reader understands the relation. Question-token recall against supporting paragraphs averages 0.36, so the composed question is a weak lexical query for the whole chain.

## 2026-12-17 — Split allocator bug, corrected before any reader call

The first manifest (`id_list_sha256` prefix `493028a2ae5864d0`) used a greedy round-robin. It phase-locked the 40-question pilot onto dates and `other` and assigned it no years and no numbers, while the union of the training subsets was artificially balanced. That draw was discarded before any retrieval or generation used it. The replacement uses largest-remainder quotas proportional to the eligible pool. The frozen manifest is `artifacts/manifests/splits_v1.json`, id list SHA-256 `ee783e8252853f853fd1060af7b3fbd19bc36505b67720d1e0fe08d68f75426c`. Pilot composition: 30 other, 4 date, 4 year, 2 number. No question id is in two splits. No exact normalized question is in two splits. One calibration/development pair has token Jaccard 0.83. Fifty supporting-paragraph hashes are shared across subsets, and none of those hashes are shared with the held-out evaluation subset.

## 2026-12-17 — Retrieval comparison, reader not run

Gold-bridge recall@3 on the development split (n=100), which is the prespecified selection set:

| Method | Hop 1 | Hop 2 | Mean | Both supports in the single composed-question top 3 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.860 | 0.840 | 0.850 | 0.210 |
| BGE-small | 0.960 | 0.940 | 0.950 | 0.420 |
| Reciprocal rank fusion | 0.920 | 0.900 | 0.910 | 0.300 |

The rule selects dense retrieval. The snapshot is `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, run on CPU. Metrics file: `artifacts/metrics/20261217T151744Z_pilot_s20261217.json`. The earlier BM25-only file remains as `20261217T151321Z_pilot_s20261217.json` and is superseded for model choice. Pilot recall agrees with the development order and was not used to choose.

The scientific point is not the 0.10 gap between BM25 and dense. A single query at depth 3 recovers both supporting paragraphs less than half the time even with the better encoder. Per-hop queries with the annotated bridge recover the hop's paragraph about 95% of the time. Whether a generated bridge preserves that recall is the reader pilot's question.

The reader was not executed in this local process. Local PyTorch is the CPU build. The GPU is a 6 GB GTX 1660 and system RAM is 16 GB. That is not a credible host for a 4-bit load of the 8 GB BF16 Qwen3-4B-Instruct-2507 checkpoint, and bitsandbytes is not installed. No accuracy or log-probability was imputed from this machine. The reader measurement is the following Kaggle run.

## 2026-12-17 — Reader pilot on two T4 GPUs

Run `20261217T154826Z_pilot_s20261217` completed on Kaggle. Two Tesla T4 GPUs were visible. Qwen3-4B-Instruct-2507 in 4-bit FP16 peaked at 4347 MiB on one GPU. Dense embeddings stayed on CPU. Wall clock 477 seconds, of which the reader loop was 278 seconds and the mean recorded generation was 1.02 seconds. The Hub commit of the reader was not stored (`model_revision` null). That is a gap to close before calibration generations are pooled with this pilot.

Sequential hop-1 exact match is 0.525 (21/40) and final exact match is 0.325. Single-step final exact match is 0.100, with 25 abstentions. The oracle that sees only the annotated paragraph reaches hop-1 exact match 0.550, so most hop-1 errors remain when retrieval of that paragraph is given. Hop-1 support was missing for 2 of 40 sequential questions. Substituting the annotated bridge raises final exact match to 0.400. Final exact match is 0.381 given a correct hop-1 answer and 0.263 given an incorrect one. Answer-token log-probabilities aligned on all 40 hop-1 answers. No gold-leak flags. Uncertainty models were not fit.

Question `2hop__135584_34638` shows a mechanism the category table flattens. Dense rank 1 was the Julian calendar paragraph, and the reader abstained while two other calendar paragraphs were in the prompt. The same question with that paragraph alone returned Julius Caesar. The second query became "When did insufficient evidence die?". The report is `research/pilot_report.md`. Metrics and traces are `artifacts/metrics/20261217T154826Z_pilot_s20261217.json` and `artifacts/predictions/pilot_reader_v1_for_subject_v1.jsonl`.

## 2026-12-17 — Phase 2b validation, GPU follow-ups not run

The original prediction file was left in place. Corrected scoring of those generations is `artifacts/metrics/phase2b_rescore.json`. Final exact match does not change for any system. Six sequential abstentions now terminate instead of building a second query. Second-hop support recall on the 34 attempted second hops is 1.000. The old 0.900 included four queries built from the abstention string.

Qwen is pinned to `cdbee75f17c01a7cc42f958dc650907174af0554` because that commit was the Hub head on the pilot date and no later commit exists. The running process had stored null. BGE-small's recorded snapshot matches the current Hub head. Cache keys now include revision and prompt identity. Tests cover termination, alias scoring, passage-boundary occurrence, and resume identity.

Provisional labels for all 40 first hops are in `artifacts/tables/pilot_annotations.csv`. Exact match and semantic correctness agree on 21 correct answers. Twelve exact-match failures are semantically acceptable. One is factually wrong. Six are abstentions. Three annotated supports do not actually state the gold relation (Purvis employer, Sentinel producer, and the bare label Congo).

Constituent-id overlap with the evaluation split is zero. Calibration and development share 33 constituent ids. The manifest was not changed. Audit: `artifacts/metrics/split_dependence_audit.json`.

The Kaggle session was no longer up, and local free RAM was 2.11 GiB. Teacher-forced confidence checks, the revised prompt, NLI, and both recovery interventions were not run. The decision in `research/pilot_report_v2.md` is conditional: do not start Phase 3 until those four measurements exist.
