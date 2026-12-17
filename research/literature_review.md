# Literature review

The notes below record what this project takes from each paper, what it changes, and the question that is still open. They are based on the published abstracts and, for MuSiQue, on the official repository and the v1.0 files scanned in this project. This is not a claim to have reproduced any of those experiments.

## MuSiQue

Trivedi, Balasubramanian, Khot, and Sabharwal (2022) construct multi-hop questions by composing connected single-hop questions, rather than by writing a multi-hop question and hoping the reasoning is necessary. MuSiQue-Ans contains about 25,000 answerable 2–4 hop questions. The abstract reports that the dataset is harder than earlier multi-hop benchmarks, with a larger human–machine gap and a roughly 30-point F1 drop for a single-hop model that tries to cheat by disconnected reasoning. Unanswerable contrast questions form the separate MuSiQue-Full set.

The release used here is MuSiQue-Ans v1.0, obtained as `musique_ans_v1.0_train.jsonl` and `musique_ans_v1.0_dev.jsonl` from the public mirror `bdsaglam/musique` at commit `22873a405dd809893b22ada0b499299fb612d2df`. The official repository is [stonybrooknlp/musique](https://github.com/stonybrooknlp/musique), and the data are distributed under CC BY 4.0. Each row contains the composed question, about twenty candidate paragraphs with titles and supporting labels, a decomposition, a final answer, and aliases. Decomposition steps use `#1` for the first step's answer and, in this release, a shorthand `subject >> relation` rather than a full natural-language sub-question. That shorthand is documented in `research/dataset_analysis.md` after inspecting the files. It is not something this project invented.

Adopted:

- The answerable two-hop slice with a real dependency from the second step on the first.
- The supplied decomposition, including `#1`.
- The candidate paragraphs that come with each question, instead of a full Wikipedia index.
- Official SQuAD-style normalization, exact match, and token F1, including final-answer aliases (Rajpurkar et al., 2016, as reused by the MuSiQue evaluator).

Adapted:

- The core experiment keeps only answerable two-hop questions whose second step depends on the first. Longer chains and any independent two-question patterns are counted and then excluded.
- The shorthand relation is rendered with a fixed template before it is shown to the reader. The template version is `for_subject_v1`.
- Annotated intermediate answers are withheld from normal inference and are replaced by the generated answer when the second query is built.

Not reproduced:

- The paper's trained end-to-end and select-and-answer models.
- MuSiQue-Full sufficiency evaluation.
- The public test set, whose labels are not in the files used here.

The official README warns that single-hop questions in the MuSiQue development and test sets can also appear in the training portions of the seed datasets (SQuAD, Natural Questions, T-REx, MLQA, Zero-Shot RE). This project does not fine-tune on those datasets. A pretrained reader can still answer from parametric memory of Wikipedia. That is a validity threat, and it is one reason the pilot separates "correct without the annotated paragraph" from "correct with it".

## IRCoT

Trivedi et al. (2023) show that one-step retrieve-then-read is a poor fit to multi-step questions, because what should be retrieved depends on what has already been derived. IRCoT interleaves a sentence of chain-of-thought with a retrieval step. With GPT-3, the abstract reports retrieval gains of up to 21 points and QA gains of up to 15 points on HotpotQA, 2WikiMultihopQA, MuSiQue, and IIRC, including gains with Flan-T5-large and no additional training.

Adopted idea: later retrieval should depend on an earlier derived entity, and a single retrieval with the original question is the right simple baseline.

Adapted, and not a reproduction of IRCoT:

- The sub-questions are the dataset's decomposition, not sentences generated as chain-of-thought.
- The reader is instructed to return a short answer, not a reasoning trace.
- The main sequential system does not accumulate earlier passages into the next reader context. IRCoT does accumulate context. Keeping the hops separate makes the effect of a wrong bridge entity easier to interpret. The policy is named `hop_local` and is fixed for the comparison.
- Retrieval is restricted to the question's own candidates. IRCoT retrieves from a large corpus.
- No few-shot CoT exemplars are used.

The sequential system is therefore an iterative-retrieval baseline in the same spirit as IRCoT, not an implementation of IRCoT.

## The fact-grounding gap

Mo, Mo, and Zhu (2026) separate two per-hop failure modes that a single retrieval metric collapses: the needed passage was not retrieved, and the passage was retrieved but the fact was not extracted. Their abstract reports that extraction failures are about half of the per-hop deficiencies they measure, that retrieval metrics do not show them, and that the retrieval interventions they tried did not remove them. The size of the gap depends on the benchmark, but extraction failures occurred on every dataset they measured.

Adopted:

- Score each hop by whether its annotated paragraph was retrieved and whether its answer was correct.
- Treat the four combinations as operational categories, not as a final explanation of the model's behavior.
- Use an oracle-evidence diagnostic, in which the annotated paragraph is given to the reader, to estimate how much error remains when retrieval has succeeded.

Adapted:

- The categories are computed inside this project's own candidate set and decomposition, not inside their full experimental pipeline.
- A correct answer without the annotated paragraph is kept as its own cell, because parametric memory and alternative evidence are both possible. It is not relabeled as success or failure without inspection.

Not reproduced:

- Their three-benchmark protocol, their retrieval interventions, and their reported rates. Those numbers are about their systems. This pilot measures its own.

Their result is the reason a later recovery step cannot be "retrieve more and assume the hop is fixed." If the pilot's oracle-evidence accuracy is already low, additional retrieval is the wrong first intervention.

## Adaptive retrieval and uncertainty

Moskvoretskii et al. (2025) compare 35 adaptive-retrieval methods, including eight recent pipelines and 27 uncertainty estimators, on six datasets and ten metrics covering QA, self-knowledge, and efficiency. The abstract's main finding is that uncertainty estimators often match the QA accuracy of more elaborate pipelines while doing better on efficiency and on whether the model actually needed retrieval. The paper is about whether to retrieve at all for a question the model might already know. It is not about whether an intermediate multi-hop answer is correct.

Adopted caution: generation confidence is a serious baseline, not a straw man. A combined evidence model has to beat it, and a constant-probability baseline, on discrimination and on calibration separately.

Adapted target: the probability being estimated is "the generated first-hop answer is correct," because that answer is what the second retrieval query will contain. The features planned for that estimate add textual evidence — lexical overlap, semantic similarity, and an NLI judgment of a proposition against the retrieved paragraph — to retrieval scores and token log-probabilities. The 2025 paper's self-knowledge setting does not supply those evidence features, and it does not study error propagation along a decomposition.

Not adopted: their full catalogue of 27 uncertainty estimators, and any method that asks the model to verbalize whether it knows the answer. This project does not treat a verbal confidence statement as a probability.

## What is not settled

The open question is whether a small, regularized logistic model over those evidence and confidence features estimates intermediate-answer correctness well enough to decide which first-hop answers are worth a single, predeclared retry. IRCoT changes the retrieval query but does not estimate the probability that the bridge is wrong. The fact-grounding paper shows that seeing the right paragraph is not the same as extracting the fact, but it does not test a calibrated decision to retry. The adaptive-retrieval paper shows that simple uncertainty can govern retrieval, but not this multi-hop decision.

The working hypothesis is that the combined estimate is more reliable than any one of its feature groups, and that using it to trigger one retry reduces propagated error. The hypothesis is not assumed. A failure to discriminate, a well-discriminating but badly calibrated probability, or a retry that fixes some answers and breaks as many others, would all be informative. Those outcomes are why the design includes a constant baseline, single-group models, an always-retry system, an NLI-only rule, and a random retry at a matched rate. None of those comparisons are run in the pilot.

## Other methodological sources

BM25 is used in the sense of Robertson and Zaragoza (2009). Hybrid retrieval, when both rankings exist, uses reciprocal rank fusion (Cormack, Clarke, and Buettcher, 2009). Dense retrieval uses `BAAI/bge-small-en-v1.5` (Xiao et al., 2024; model card). The planned NLI model is `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, a DeBERTa-v3 model (He et al., 2021) trained on MNLI (Williams, Nangia, and Bowman, 2018) together with FEVER and ANLI. It is not loaded in Phases 0–2. Later calibration analysis is planned around the Brier score (Brier, 1950) and reliability diagrams / expected calibration error (Guo et al., 2017). Logistic coefficients will be treated as predictive, not causal.

The generative reader specified for the scientific comparison is `Qwen/Qwen3-4B-Instruct-2507` (Qwen Team, 2025, model card). It is an instruction model that the card describes as non-thinking, which matches the decision to forbid long reasoning traces. No claim is made here about its published benchmark numbers.
