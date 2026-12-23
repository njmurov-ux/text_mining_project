# Statistically Calibrated Uncertainty and Adaptive Error Recovery in Multi-Hop Retrieval-Augmented Generation

**[Author Name]**  
Linköping University  
[email]  
Code: https://github.com/njmurov-ux/text_mining_project

## Abstract

Multi-hop retrieval-augmented QA can fail when a retrieved context does not support the current step, and a wrong bridge then changes the next query. We test whether a frozen reader's sufficiency score can be calibrated, and whether selective recovery improves two-hop MuSiQue-Ans exact match. A one-feature logistic map is fit at hop 1, and a separate intercept adjusts it at hop 2. If the calibrated probability is below 0.5, hybrid retrieval and reranking replace the ordinary top-three context. On 400 held-out questions in 272 groups, exact match rises from 26.75% to 31.50%. Versus an intervention-matched random policy, the gain is 3.32 points, with a paired 95% interval from 1.00 to 5.90. Calibration lowers the hop-1 Brier score from 0.159 to 0.119 and the hop-2 Brier score from 0.168 to 0.122, but at the 0.5 cutoff it does not beat the raw score on exact match. Recovery repairs missing-support contexts more often than present-but-insufficient contexts. Evidence labels are provisional, with a small blinded review.

## 1 Introduction

Retrieval-augmented generation conditions a language model on passages retrieved from an external index, rather than answering from model parameters alone (Lewis et al., 2020). The pipeline used here draws on standard text-mining operations: dense and lexical retrieval rank candidate passages, embeddings and term matching supply complementary representations, a binary sufficiency judgment classifies the retrieved context, and the reader extracts a short fact, entity, or date.

Multi-hop questions make that pipeline sequential. A question such as "Where was the director of film *X* born?" first requires the director, then that person's birthplace. MuSiQue constructs such questions from single-hop compositions (Trivedi et al., 2022). An incorrect bridge changes the next query, so a local evidence failure can become a final-answer failure. Always retrieving more passages is costly, and irrelevant context can hurt the reader. Adaptive retrieval methods therefore decide when extra search is useful (Asai et al., 2024).

Mo et al. (2026) distinguish passage recall from actual support for the required relation. Their fact-grounding analysis finds both missing-passage failures and cases in which the gold passage is present but the needed fact is absent. The present project is a controlled, smaller-scale adaptation of that distinction. It does not replicate their Self-Ask pipeline. The additional questions are whether a frozen reader's sufficiency log-odds can be calibrated, whether that calibration transfers to the second hop, and whether uncertainty-guided recovery improves exact match relative to no recovery, always recovering, and a random policy with the same intervention budget. Calibration is probability accuracy, which is distinct from ranking (Guo et al., 2017).

The research questions are:

1. Can hop-1 evidence-sufficiency probabilities be calibrated, and can that map be adjusted for hop 2?
2. Does uncertainty-guided recovery improve held-out exact match relative to no recovery, budget-matched random recovery, and recovery at every reachable hop?
3. Are missing supporting passages more recoverable by reranking than contexts that already contain the annotated support but remain insufficient?

## 2 Data and System Architecture

### 2.1 Dataset and experimental design

The experiments use MuSiQue-Ans two-hop questions only (Trivedi et al., 2022). The benchmark supplies the subquestion decomposition, which removes decomposition-generation variability. The second-hop query is filled with the generated first-hop answer. Gold bridges are withheld during inference. The resulting loop is limited: retrieve, score sufficiency, optionally recover once, read, and either stop or continue.

A fixed split with seed 20261217 assigns 300 calibration and 100 development questions from the original training file, and 400 held-out questions from the official validation file. The retrieval index contains 101,788 unique training and validation paragraphs, using titles and text only. The corpus identifier is `20e30986060724f3`. Pinned dataset and model revisions are listed in the repository README and in `artifacts/phase5/phase5_manifest.json`. The index is a shared paragraph collection, not a per-question candidate list and not full Wikipedia. Validation passages are included because this is a retrieval setting. Test labels and answers are attached only after generation, for offline evaluation. Question identifiers are disjoint across splits. Shared source passages or constituent questions can still occur, so the split is not claimed to be fully group-independent. Configurations were frozen before the held-out run.

### 2.2 Retrieval, reading, and intervention

Ordinary retrieval uses the dense bi-encoder `BAAI/bge-small-en-v1.5` (Xiao et al., 2023). The hop question and each indexed paragraph are encoded separately, ranked by cosine similarity, and the top three passages form the ordinary context. BM25 supplies a lexical ranking based on term frequency, rarity, and document length (Robertson and Zaragoza, 2009). Recovery takes the union of the top 10 dense and top 10 BM25 candidates, removes duplicates, and reranks that pool with the cross-encoder `BAAI/bge-reranker-base` (Beijing Academy of Artificial Intelligence, 2023). The top three reranked passages replace the ordinary context. Recovery does not change the corpus, rewrite the query, or accumulate passages across hops.

The reader and sufficiency verifier are the frozen model `Qwen/Qwen3-4B-Instruct-2507` (Yang et al., 2025), run with 4-bit NF4 quantization, FP16 compute, greedy decoding, and at most 32 new tokens. The reader is instructed to answer from the hop-local passages or to abstain when the evidence is unsupported. At each hop the system retrieves the ordinary top three passages. Adaptive policies then score Yes/No sufficiency. If the calibrated probability is strictly below 0.5, recovery runs once. The reader then sees the selected context. There is no second recovery after generation or abstention. A valid hop-1 answer is inserted into the annotated hop-2 template. An abstention, prose refusal, empty output, or truncated output stops the trajectory. Figure 1 shows this hop loop.

> **[Figure 1 placeholder]**  
> One hop of the frozen pipeline. The verifier scores the ordinary context before generation. Recovery, when triggered, replaces that context once. A valid hop-1 answer fills the supplied hop-2 template. Gold answers are unused during inference.

## 3 Uncertainty Estimator and Recovery Policy

### 3.1 Classification target and calibration

The classification target is evidence sufficiency for the actual hop question. That target is distinct from answer correctness, supporting-paragraph recall, and the chance that recovery will succeed. During development, an answer-correctness classifier had too few definite errors for a stable calibration study, and the reader prompt accepted some prose refusals. The later system therefore uses a conservative reader and a pre-generation sufficiency target.

Labels use the hop question and the visible passages only. A context is sufficient when the answer is stated or reasonably inferable, insufficient when the required information is absent, and ambiguous when the question or the competing values leave the judgment unsettled. Ambiguous contexts are excluded from binary fitting and calibration metrics. The main held-out labels are provisional coding-agent judgments. An earlier blinded review of 123 hop-1 contexts revised the training labels; 277 unreviewed calibration and development contexts remained provisional.

The raw score comes from the Yes and No continuation probabilities, before any answer is generated:

$$
z=\log P(\mathrm{Yes})-\log P(\mathrm{No}),\qquad
p_{\mathrm{raw}}=\sigma(z).
$$

S1 is a single-feature L2-regularized logistic regression (Pedregosa et al., 2011):

$$
p_1=\sigma\left(\beta_0+\beta_1\frac{z-\mu}{s}\right).
$$

It is fit on 285 definite hop-1 calibration contexts, of which 235 are sufficient and 50 insufficient. Fifteen ambiguous contexts are excluded. Standardization is fit on the same eligible set. The regularization strength is \(C=0.1\), with no class weighting. The frozen rounded values are \(\beta_0=2.1623\), \(\beta_1=1.4787\), \(\mu=16.6689\), and \(s=13.2390\).

Feature selection compared three models on the earlier provisional hop-1 labels. S1 uses only the sufficiency log-odds. S2 uses four retrieval features: maximum dense similarity, the dense score margin, agreement between dense and BM25 retrieval, and question-token recall in the retrieved context. S3 uses all five features. Cross-validation AUROC was 0.899 for S1, 0.772 for S2, and 0.880 for S3. Development AUROC was 0.964, 0.851, and 0.971. S3 improved development ranking slightly and reduced cross-validation ranking slightly, so S1 was retained. The extra features test whether lexical and semantic retrieval signals add to the reader's contextual evidence assessment.

Hop-2 prevalence and reachability differ from hop 1. Only a scalar intercept is estimated, on 71 definite development hop-2 contexts from ordinary trajectories, by minimizing binary log loss:

$$
p_2=\sigma\left(\operatorname{logit}(p_1)+\delta_2\right),\qquad
\delta_2=-0.9393.
$$

The slope is not re-estimated. That development fit and the development assessment share data; the held-out set is the independent check. The maps are monotonic, so they preserve ranking. They can still change decisions at a fixed cutoff. Each hop intervenes when \(p_h<0.5\). This cutoff was frozen as a practical rule. It was not optimized on the held-out set, and a low sufficiency probability is not a probability of useful recovery.

### 3.2 Controlled policy comparisons

Each held-out question has four cached trajectories, R00, R10, R01, and R11, where the digits mark no recovery or recovery at hop 1 and hop 2. R01 shares the hop-1 context and bridge with R00, and R11 shares them with R10. If hop 1 stops, the corresponding hop-2 variants stop in the same way. The held-out run therefore stores 1,600 trajectory records for 400 questions. Caching avoids repeated inference. A post-recovery score never triggers a further intervention.

Six policies are compared: no recovery (P0), recovery at every reachable hop (P1), budget-matched random recovery (P2), adaptive recovery at hop 1 only (P3), adaptive recovery at hop 2 only (P4), and adaptive recovery at both hops (P5). P2 draws independent Bernoulli interventions whose expected counts match the observed P5 counts, 67 at hop 1 and 126 at hop 2. Ordinary hop 1 reaches hop 2 on 317 questions, and recovered hop 1 reaches hop 2 on 325 questions, so

$$
\begin{aligned}
q_1&=\frac{67}{400}=0.1675,\\
q_2&=\frac{126}{(1-q_1)317+q_1 325}=0.3958.
\end{aligned}
$$

The reported P2 scores are the exact expected outcomes under these fixed probabilities. The expected intervention count is 193. P2 is matched on intervention budget. It is not matched on computation, because it is not charged for sufficiency calls.

## 4 Evaluation

The primary downstream metric is normalized exact match against the benchmark reference and its aliases. Token-overlap F1 is secondary. Both metrics use all 400 questions, including abstentions and malformed outputs. The pre-specified main contrast is P5 minus P2 exact match. Intervals are paired percentile bootstrap intervals from 5,000 resamples of 272 question groups that share constituent identifiers. The P2 intervals keep the random probabilities fixed, so they are conditional on those rates.

Probability estimation quality is measured by Brier score and log loss on definite labels. Calibration is assessed with reliability diagrams. Discrimination is measured by AUROC. Hop-2 metrics are conditional on reaching hop 2 under ordinary hop 1. Log loss clips probabilities at \(10^{-6}\). The constant reference uses development prevalence, 0.872 at hop 1 and 0.592 at hop 2. Costs are logical interventions and estimated sequential operation times, including verifier calls for adaptive policies. The held-out generation run took 8,185 seconds on a Tesla T4 after embedding-cache reuse, with 6.0 GB peak allocated memory and no model fine-tuning.

Failure analysis among P5 interventions compares contexts whose annotated supporting paragraph is absent or present, and records whether recovery changes an insufficient context to sufficient. These labels are proxies. A missing annotated paragraph does not prove that the fact is absent from the whole corpus.

## 5 Results

### 5.1 End-to-end outcomes

Table 1 reports the held-out policy comparison. P5 exact match is 31.50%, against 26.75% for P0 and 28.18% for the expected P2 outcome. The primary contrast, P5 minus P2, is +3.32 percentage points, with a 95% interval from +1.00 to +5.90. The same contrast in F1 is +3.37 points, interval +1.04 to +5.94. P5 minus P0 is +4.75 points, interval +2.00 to +8.00, with 22 exact-match gains and 3 losses. P5 minus P1 is +1.75 points, interval −2.15 to +5.54. That interval includes zero, so superiority or equivalence to always recovering is not established. P5 uses 73.4% fewer interventions and 42.1% less estimated runtime than P1. P5 is slower than P2, 6.56 versus 4.47 seconds per question, because P5 pays for sufficiency scoring.

**Table 1.** Held-out results on 400 questions. P2 values are exact expectations. Exact match and F1 are percentages.

| Policy | EM | F1 | Int./q | s/q |
| --- | ---: | ---: | ---: | ---: |
| P0 No recovery | 26.75 | 35.26 | 0.000 | 1.99 |
| P1 Always recover | 29.75 | 38.48 | 1.813 | 11.34 |
| P2 Random matched | 28.18 | 36.61 | 0.483 | 4.47 |
| P3 Adaptive hop 1 | 27.50 | 36.44 | 0.168 | 3.99 |
| P4 Adaptive hop 2 | 30.50 | 38.57 | 0.303 | 5.56 |
| P5 Adaptive both | **31.50** | **39.98** | 0.483 | 6.56 |

On the development split, P5 exceeded P0 by 5.0 points and P2 by 4.0 points, and those intervals included zero. The held-out direction is the same, with narrower intervals. Hop-1-only recovery contributes less on the held-out set than on development, so the hop ablations are reported as descriptive comparisons.

### 5.2 Calibration and downstream decisions

Table 2 and Figure 2 summarize held-out calibration on definite labels. Raw scores concentrate near 0 and 1. S1 lowers the hop-1 Brier score from 0.159 to 0.119, difference −0.040 with interval −0.059 to −0.021. At hop 2, adjusted S1 lowers the Brier score from 0.168 to 0.122, difference −0.046 with interval −0.072 to −0.021, and is 0.028 below unadjusted S1, interval −0.042 to −0.014. AUROC is unchanged within each hop because the maps are monotonic. From development to held-out data, definite sufficient prevalence falls from 87.2% to 74.3% at hop 1 and from 59.2% to 51.5% at hop 2. After adjustment, the hop-2 mean probability is 0.553 against prevalence 0.515. Transfer is useful and incomplete. Hop 1 excludes 57 ambiguous contexts of 400; hop 2 excludes 47 of 317 reached contexts.

**Table 2.** Held-out calibration on definite provisional labels. Hop-2 rows use ordinary trajectories that reach hop 2.

| Hop | Score | \(n\) | AUROC | Brier | Log loss |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Raw | 343 | 0.889 | 0.159 | 1.468 |
| 1 | S1 | 343 | 0.889 | 0.119 | 0.383 |
| 2 | Raw | 270 | 0.913 | 0.168 | 1.827 |
| 2 | S1 | 270 | 0.913 | 0.151 | 0.487 |
| 2 | Adjusted S1 | 270 | 0.913 | 0.122 | 0.394 |

> **[Figure 2 placeholder]**  
> Held-out reliability on definite provisional labels. Point labels are bin counts. Bins with one or two observations are unstable, and the connecting lines can overstate a local trend. Hop 2 is conditional on reaching hop 2 under ordinary hop 1. Empty bins are omitted.

At the fixed cutoff 0.5, the raw sufficiency score reaches 32.00% exact match, unadjusted S1 reaches 31.75%, and adjusted S1 reaches 31.50%. The intervention rates are 0.485, 0.430, and 0.483 per question. The probability improvement therefore does not produce a better held-out decision rule. The frozen P5 method is retained as specified before the held-out run.

A blinded review of 60 ordinary contexts, stratified by hop and provisional label, agrees with the coding-agent labels on 43 of 60 contexts. Sample agreement is 71.7%, the population-weighted estimate is 79.3%, and sample kappa is 0.545. When both labels are definite, agreement is 40 of 44. All 24 reviewed sufficient labels were confirmed. Most disagreements reclassify ambiguous or insufficient contexts as sufficient, often because several answers are stated or because the reviewer accepted an inference. On the human definite labels, the weighted Brier score still falls from 0.165 to 0.106 at hop 1. At hop 2 it is 0.117 for the raw score, 0.121 for unadjusted S1, and 0.102 for adjusted S1. These weighted figures keep the hop-1 S1 direction and the hop-2 intercept direction. They are a small-sample robustness check, and the calibration map was not refit.

### 5.3 Failure mechanisms

Among ordinary definite insufficient contexts, the annotated supporting paragraph is absent in 35 of 88 hop-1 cases and 90 of 131 hop-2 cases. Overall, 125 of 219 such contexts lack the annotated support, and 94 already contain it. Ordinary retrieval finds the annotated hop-1 support for 333 of 400 questions and the annotated hop-2 support for 204 of 317 reached questions.

Table 3 restricts attention to P5 contexts that were insufficient before recovery. Recovery changes 27 of 108 missing-support contexts to sufficient, and 3 of 41 present-support contexts. Of 193 P5 interventions, 149 start insufficient and 30 become sufficient; 4 initially sufficient contexts become insufficient. Twelve successful evidence repairs also produce a correct final answer. Those event counts are not 12 unique causal end-to-end gains.

**Table 3.** P5 evidence repairs after recovery. Denominators are all initially insufficient intervention contexts. Numerators are contexts that became sufficient after recovery.

| Support before recovery | Hop 1 | Hop 2 | Combined |
| --- | ---: | ---: | ---: |
| Absent | 11/28 | 16/80 | 27/108 |
| Present | 3/19 | 0/22 | 3/41 |

One hop-2 repair is the question asking how many people work at the university that holds the Julian P. Kanter Political Commercial Archive. Ordinary hop 1 answers University of Oklahoma. Ordinary hop 2 retrieves Oklahoma and Oklahoma City pages and abstains. Recovery brings in the Oklahoma City passage that lists the University of Oklahoma as an employer of 11,900 people, and the final answer matches the reference. A contrasting hop-1 case asks where Fuser and Alberto meet an indigenous couple in *The Motorcycle Diaries*. The film page is already present, the passages do not establish the requested meeting under those names, and recovery still abstains.

Provisional semantic labels move from 139 to 159 correct answers and from 51 to 55 incorrect answers under P0 to P5. Semantic abstentions fall from 197 to 174, and the operational abstention rate falls from 47.75% to 41.25%. These counts do not support a claim that recovery reduces hallucination.

## 6 Discussion and Conclusion

Mo et al. (2026) study a broader setting: MuSiQue questions of two to four hops, HotpotQA, and 2WikiMultihopQA, with GPT-4.1-mini Self-Ask, accumulated passages, and a fine-tuned DeBERTa fact-presence classifier. Their MuSiQue corpus contains 139,416 training and development passages. This project uses 400 held-out dependent two-hop questions, a 101,788-paragraph index, a 4B reader, supplied decompositions, generated bridges, and hop-local contexts. The primary outcome is alias-aware exact match, compared with an intervention-matched random policy.

The evidence estimators differ in training and cost. Mo et al. fine-tune DeBERTa-v3-large and report F1 0.785; they do not systematically evaluate probability calibration. This project uses a frozen Qwen verifier and a lightweight logistic map, so an existing generative model supplies a sufficiency signal without a separately trained neural classifier, and calibration can be measured directly. The verifier adds an LLM inference call. The two estimators were not compared on the same hops, so this study does not establish that the LLM approach is more accurate or more efficient than DeBERTa.

The qualitative pattern is similar. Selective intervention uses far fewer recovery calls than always recovering, while the point accuracy is close to the always-recover result. In their MuSiQue BM25 reranking table, targeted intervention reaches 60.3% judged accuracy and always intervening reaches 60.9%, with 1.33 versus 2.65 calls per question. Here P5 reaches 31.50% exact match and P1 reaches 29.75%, with 0.483 versus 1.813 interventions per question. The metrics, models, and corpora differ, so these figures are not a performance ranking or a replication claim. Both studies also find that retrieval-type failures are more amenable to reranking than extraction-type failures. Their reranking analysis reports a 25.3% accuracy gain on retrieval failures and a 0.5% decline on extraction failures. The present recovery rates are 25.0% and 7.3% on the corresponding support proxies.

The relative prevalence of the two failure mechanisms is also similar. Among ordinary definite insufficient contexts, 94 of 219 already contain the annotated support, or 42.9%. Mo et al. report that extraction failures account for 47% of their per-hop deficiencies. Different experimental settings and annotation procedures limit a direct comparison, and the P5 intervention set is a selected subset rather than the overall failure distribution. Even so, extraction-type insufficiency is a large share of the deficiencies in both studies.

Two results are specific to this design. First, better Brier scores do not improve exact match at the frozen cutoff. The estimated quantity is \(P(\text{evidence sufficient}\mid x)\), whereas recovery should ideally follow the expected benefit of intervening given \(x\). A hop can be judged insufficient with high confidence and still be a poor recovery candidate, because reranking cannot supply a missing relationship. Improving probability accuracy therefore need not improve the recovery decision. Second, the matched-random contrast shows that the targeting rule improves held-out exact match at the same expected intervention count. Their random predictor is a correlation baseline, not the same end-to-end control. Extraction-type failure here means that the annotated passage is present and the current context is still judged insufficient. A wrong generated bridge, an underspecified question, or a verifier error can produce the same label. Unlike their corpus search, this study does not test whether the missing relation is absent from every indexed paragraph.

The conclusions are limited to one quantized 4B reader, a supplied two-hop decomposition, and a fixed corpus. The bootstrap intervals condition on the frozen models, prompts, corpus, and random-policy rates. Evidence and semantic labels remain provisional, and multi-answer ambiguity affects the binary prevalence. Hop-2 results condition on reached hops. Reranking cannot create a fact that the selected passages do not state.

On the held-out questions, calibration improves probability estimates, uncertainty-guided recovery improves exact match relative to no recovery and to budget-matched random recovery, and recovery mainly helps when the annotated support is missing. A later estimator could target the expected utility of a specific recovery action, or separate a wrong bridge from a missing fact.

## Declaration of AI Use

AI assistance was used for experimental planning, coding and debugging, data analysis, provisional evidence and answer labeling, and organization of report-writing notes. The held-out numerical results, the human review sample, and the claims in this report were checked against the saved experiment artifacts.

## References

Asai, Akari, Zeqi Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. 2024. Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. *International Conference on Learning Representations*. https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html

Beijing Academy of Artificial Intelligence. 2023. BAAI/bge-reranker-base Model Card. https://huggingface.co/BAAI/bge-reranker-base. Revision `2cfc18c9415c912f9d8155881c133215df768a70`.

Guo, Chuan, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html

Lewis, Patrick, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *Advances in Neural Information Processing Systems*, 33. https://arxiv.org/abs/2005.11401

Mo, Kevin, Nathan Mo, and Richard Zhu. 2026. Diagnosing the Fact-Grounding Gap in Multi-Hop Question Answering. *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, 19363–19376. https://aclanthology.org/2026.emnlp-main.834/

Pedregosa, Fabian, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, and Édouard Duchesnay. 2011. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12:2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

Robertson, Stephen, and Hugo Zaragoza. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4):333–389. https://doi.org/10.1561/1500000019

Trivedi, Harsh, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. MuSiQue: Multihop Questions via Single-hop Question Composition. *Transactions of the Association for Computational Linguistics*, 10:539–554. https://aclanthology.org/2022.tacl-1.31/

Xiao, Shitao, Zheng Liu, Peitian Zhang, Niklas Muennighoff, Defu Lian, and Jian-Yun Nie. 2023. C-Pack: Packed Resources for General Chinese Embeddings. *arXiv preprint arXiv:2309.07597*. https://arxiv.org/abs/2309.07597

Yang, An, et al. 2025. Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*. https://arxiv.org/abs/2505.09388
