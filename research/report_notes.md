# Report notes

The course report is 3–6 pages excluding references and the appendix. These notes say which artifacts can support each grading category. They are not the report.

## Problem and scientific context

Research questions are in the project brief and are restated in `research/literature_review.md`. The open question is whether evidence features plus generation confidence estimate first-hop correctness better than any one signal, and whether that estimate reduces propagated error with one retry. IRCoT is an iterative-retrieval ancestor, not the system implemented here. Mo et al. (2026) motivate separating retrieval failure from extraction failure. Moskvoretskii et al. (2025) motivate keeping generation confidence as a real baseline.

## Experimental setup

- Data: MuSiQue-Ans v1.0, eligible two-hop pattern `1:-|2:1`, manifest `artifacts/manifests/splits_v1.json`.
- Retrievers: BM25, BGE-small, reciprocal rank fusion, depth 3, titles included, candidates restricted to the question.
- Reader: Qwen3-4B-Instruct-2507, 4-bit, FP16, greedy, prompt `reader_v1`, render `for_subject_v1`, hop-local evidence.
- Controls: single-step RAG, sequential RAG, oracle evidence, oracle intermediate, and later an always-retry, an NLI-only retry, and a matched random retry.
- Uncertainty models are not fit in the pilot. The planned estimators are U0–U5 in `src/uncertainty.py`.

## Evaluation and analysis

Pilot retrieval numbers are in `research/pilot_report.md` and `artifacts/metrics/`. The comparison that is already informative is per-hop gold-bridge BM25 recall against single-step recovery of both supporting paragraphs. Reader exact match, F1, the four hop categories, confidence alignment, and oracle contrasts are reported only after a generation run with a recorded model revision.

Later confirmatory tests, not to be computed on the pilot: paired bootstrap at question level, McNemar on final exact match, Holm across the four primary comparisons. Discrimination and calibration are separate.

## Figures worth a page

Prefer, in this order, once the corresponding run exists:

1. Per-hop retrieval versus single-step full-chain retrieval. The pilot BM25 contrast is already large enough to draw.
2. Hop outcome counts: retrieval failure versus extraction failure.
3. Reliability diagram for the combined estimator against the constant baseline.
4. Final-answer exact match for sequential, always-retry, NLI retry, calibrated retry, and matched random retry, with confidence intervals.
5. The 2×2 of first-hop correct/incorrect against revised correct/incorrect.

Architecture diagrams and extra ablations belong in the appendix if the page limit is tight.

## Traceability

Every number in the report should name the metrics JSON or the manifest that produced it. The first, discarded split allocation is not a result. Its failure mode is recorded in `research/research_log.md`.
