# Dataset analysis

This note describes the MuSiQue-Ans files actually scanned for this project and the fixed experimental subsets. It is an input to the design, not a model result.

## Source

- Repository mirror: `bdsaglam/musique` at revision `22873a405dd809893b22ada0b499299fb612d2df`.
- Official dataset: MuSiQue-Ans v1.0 (Trivedi et al., 2022), answerable questions only. The test split is not used because public test labels are not part of this release.
- Train file SHA-256: `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`.
- Validation file SHA-256: `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`.

## What the files contain

Each row has an id, a composed question, a list of about twenty candidate paragraphs with titles and `is_supporting` labels, a question decomposition, a final answer, answer aliases, and an answerable flag. Decomposition steps store a source id, a shorthand question, an annotated answer, and `paragraph_support_idx`.

Decomposition steps use two surface forms. Some are already natural-language questions, such as `When did #1 die?`. Others are relation shorthand, such as `Green >> performer` or `flag of the #1 >> applies to jurisdiction`. `#1` means the first decomposition step, not the large source id stored on that step. Natural-language steps are left unchanged. Relation steps are rendered with template `for_subject_v1` (`For "{subject}", identify the following: {relation}.`) and only then receive placeholder substitution. Both forms are in the representative examples.

Across every decomposition step in the train file, 28667 steps are natural-language passthrough and 17946 are relation shorthand. Among eligible two-hop steps only, the counts are 17889 passthrough and 10859 relation.

## Eligibility

The primary pool is answerable two-hop questions whose dependency pattern is exactly `1:-|2:1`: the first sub-question cites no earlier answer, and the second cites `#1`. Annotated support indices must match the supporting-paragraph flags, and both intermediate answers must be non-empty. Independent two-question items, longer chains, and unanswerable items are counted and then excluded.

- Train rows read: 19938. Unique ids: 19938. Eligible: 14374.
- Validation rows read: 2417. Unique ids: 2417. Eligible: 1252.

### Train eligibility funnel

| Item | Count |
| --- | ---: |
| eligible | 14374 |
| not_2hop:3hop1 | 3737 |
| not_2hop:3hop2 | 650 |
| not_2hop:4hop1 | 648 |
| not_2hop:4hop3 | 400 |
| not_2hop:4hop2 | 127 |
| dependency:1:9|2:1 | 2 |

### Validation eligibility funnel

| Item | Count |
| --- | ---: |
| eligible | 1252 |
| not_2hop:3hop1 | 568 |
| not_2hop:4hop1 | 246 |
| not_2hop:3hop2 | 192 |
| not_2hop:4hop3 | 95 |
| not_2hop:4hop2 | 64 |

### Reasoning-structure prefixes

Train:

| Item | Count |
| --- | ---: |
| 2hop | 14376 |
| 3hop1 | 3737 |
| 3hop2 | 650 |
| 4hop1 | 648 |
| 4hop3 | 400 |
| 4hop2 | 127 |

Validation:

| Item | Count |
| --- | ---: |
| 2hop | 1252 |
| 3hop1 | 568 |
| 4hop1 | 246 |
| 3hop2 | 192 |
| 4hop3 | 95 |
| 4hop2 | 64 |

Dependency strings are recorded in `dataset_statistics.json` under `dependencies`. A pattern such as `1:-|2:-` would be two independent lookups. Those rows are not in the primary pool.

## Lengths and answer types

- Train question length in characters: mean 90.0, median 83.0.
- Train paragraph length in characters: mean 480.5, median 413.0.
- Paragraphs per question (train): mean 20.00, minimum 16.0, maximum 20.0.
- Supporting paragraphs per question (train): mean 2.34.
- Final-answer token count (train): mean 2.30, 90th percentile 4.0.
- Rows with a non-empty final-answer alias list: train 5067 of 19938; validation 680 of 2417.

Intermediate answers do not have their own alias lists in this schema. Exact match against a single string will therefore miss some semantically acceptable variants. That is a label-noise risk for the later correctness model, not something an LLM judge will be allowed to silently relabel.

Heuristic final-answer types in the eligible pools are in the manifest audit. The heuristic separates yes/no, month-bearing dates, four-digit years, other numbers, and everything else. It is used only to keep the subsets from accidentally isolating the rare types.

## Lexical relationship between answers, questions, and evidence

- Mean fraction of composed-question tokens found in a supporting paragraph (train): 0.360.
- Fraction of intermediate answers that occur as a normalized token span of their own supporting paragraph (train): 0.970 over 46613 checks.
- Fraction of final answers that occur as a token span of any supporting paragraph (train): 0.971.

Most intermediate answers are explicit spans of the annotated paragraph. A binary answer-in-evidence feature is informative, and many hop errors, if the reader fails, will not be explained by the answer string being absent.

Question tokens overlap supporting paragraphs only partially. That is expected for a bridge question, which names the first entity rather than quoting the second paragraph. BM25 can still succeed through a few distinctive names, and dense retrieval is not redundant until the development comparison says so.

The most common relation strings in the train shorthand are:

| Relation | Count |
| --- | ---: |
| country | 2575 |
| located in the administrative territorial entity | 2448 |
| place of birth | 1897 |
| performer | 1716 |
| place of death | 532 |
| shares border with | 516 |
| country of citizenship | 502 |
| part of | 362 |
| author | 352 |
| educated at | 328 |
| employer | 311 |
| headquarters location | 295 |
| spouse | 278 |
| member of sports team | 269 |
| record label | 234 |
| director | 223 |
| instance of | 212 |
| continent | 191 |
| composer | 186 |
| cast member | 184 |
| location | 176 |
| location of formation | 170 |
| founded by | 163 |
| capital | 160 |
| child | 158 |

These relation strings are why the reader is not given the raw `>>` line. A template still has to cope with noun relations (`spouse`) and verb-like relations (`distributed by`) without guessing who/what/when.

## Annotation problems

Train issue counts, including rows that are not eligible:

| Item | Count |
| --- | ---: |
| placeholder_out_of_range | 2 |

Validation issue counts:

| Item | Count |
| --- | ---: |

## Fixed subsets

Seed `20261217` draws the pilot, calibration, and development subsets from the eligible training pool, and the held-out evaluation subset from the eligible validation pool. Exact normalized-question collisions are removed in favor of evaluation, then pilot, then development, then calibration, and the affected split is refilled from its own pool.

| Item | Count |
| --- | ---: |
| evaluation | 400 |
| calibration | 300 |
| development | 100 |
| pilot | 40 |

- Duplicate ids across subsets: 0.
- Exact normalized-question overlaps across subsets: 0.
- Cross-subset question pairs with token Jaccard at least 0.8: 1.
- Supporting-paragraph hashes that appear in more than one subset: 50.
- Of those, hashes that also appear in the held-out evaluation subset: 0.

Shared supporting paragraphs between train and validation do not make the questions identical, but they can make a retriever or a memorizing reader look more transferable than it is. The held-out subset is still the official validation distribution restricted to the eligible two-hop pattern. It must not be used to choose prompts, retrieval depth, or thresholds.

Answer-type counts per subset:

| Split | date | number | other | year |
| --- | ---: | ---: | ---: | ---: |
| pilot | 4 | 2 | 30 | 4 |
| calibration | 32 | 15 | 221 | 32 |
| development | 11 | 5 | 73 | 11 |
| evaluation | 27 | 16 | 341 | 16 |

## Design consequences

- Retrieval stays inside the supplied candidates. A full Wikipedia index is not required to study these questions, and it would change the task.
- Depth three is large enough to contain both supporting paragraphs in principle, but a single query about the composed question can still miss one hop. That is a reason to compare single-step retrieval with per-hop retrieval before attributing errors to the reader.
- The second-hop query in normal inference substitutes the generated first answer. Retrieval metrics that substitute the annotated bridge are a retriever diagnostic and are labeled as such.
- Final-answer aliases are sparse. Intermediate correctness labels are single-string exact match plus token F1, with a manual review of failures deferred to the error analysis rather than replaced by an automatic judge.
- Representative rendered decompositions are in `artifacts/tables/representative_examples.md`. If the template is a poor fit to the relation list above, it should be changed before the calibration run, and the prompt version must be bumped.
