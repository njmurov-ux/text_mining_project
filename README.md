# Statistically calibrated uncertainty and adaptive error recovery in multi-hop RAG

This repository contains an MSc text-mining project on two-hop MuSiQue-Ans question answering. The system retrieves passages, asks a frozen Qwen3-4B reader whether the current context is sufficient, and optionally recovers once with hybrid retrieval and reranking. A one-feature logistic model calibrates the hop-1 sufficiency log-odds, and a hop-2 intercept adjusts that map. If the calibrated probability is below 0.5, the ordinary top-three context is replaced before the reader answers.

The experiments compare no recovery, recovery at every reachable hop, budget-matched random recovery, and adaptive recovery on 400 held-out questions. Calibration improves the Brier score, and uncertainty-guided recovery improves exact match relative to no recovery and to the matched random policy. At the frozen 0.5 cutoff, the calibrated score does not beat the raw score on exact match. Recovery helps mainly when the annotated supporting passage is missing.

