# v2 protocol (written before any v2 run; not edited after)

Goal: test whether a trained SRAS selector adds value over untrained retrievers when
(a) distractors are same-category (retriever-neutral hard negatives) and
(b) the selector refines MiniLM scores (residual reranker) instead of replacing them.

Fixed choices (no tuning on held-out folds, one configuration only):
- Data: 750 internal questions, gold = source doc (doc_id). Doc ids are unique per question, so no doc leakage across folds.
- 5-fold CV over questions (run_retrieval_eval.make_folds, seed 42). Test fold never used for training, epoch choice or scaling.
- Pools: gold + 29 distractors (N=30). Types: uniform, same-category. 3 pool seeds (0,1,2), identical pools for every method.
- Strata: all questions; low lexical overlap tercile (fraction of question tokens that occur in the gold doc; no retriever involved).
- Untrained baselines: random, BM25, MiniLM, BGE-small, E5-small, RRF(BM25, MiniLM).
- Trained: SRAS-S (original selector, CE on in-pool ranking) and SRAS-R (score = learnable scale * cos(q,d) + selector(q,d)).
  Training pools: gold + 29 distractors resampled every epoch, half uniform and half same-category. 20 epochs, Adam,
  lr 1e-4 selector, 1e-2 scale, batch of 1 pool, seed 0. No early stopping.
- Metrics: MRR, R@1, R@3 with 95% bootstrap CI; paired bootstrap for SRAS-R minus MiniLM.
- All results are reported, including negative ones. A claim of improvement requires the paired CI to exclude 0.
