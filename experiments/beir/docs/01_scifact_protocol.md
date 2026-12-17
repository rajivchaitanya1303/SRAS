# v2 BEIR (SciFact) protocol, written before the data was embedded or evaluated

Why: the internal corpus is too easy (untrained MRR 0.99). SciFact has human-written claims and headroom.

- Data: BEIR SciFact via mteb/scifact on Hugging Face. 5,183 abstracts. Train qrels for training, official test qrels (300 queries) for evaluation only.
- Setting: retrieve then select. Candidates = MiniLM (all-MiniLM-L6-v2) top-30 for each query. SRAS-R reranks those 30.
- Model: SRAS-R, same as v2: score = learnable scale * cos(q,d) + selector(q,d). Frozen MiniLM embeddings. Multi-positive listwise loss (log-sum-exp over relevant docs in the candidate set). Queries with no relevant doc in top-30 are skipped in training.
- Training pools: MiniLM top-30 for the training queries plus gold docs forced in (training only). Test pools never contain forced gold docs.
- Validation: 15% of train queries (seed 0) used only to pick the epoch among 1..30. Test queries never used for any choice.
- Hyperparameters fixed in advance: Adam, lr 1e-4 selector, 1e-2 scale, wd 1e-4, grad clip 1.0, seed 0. One run, no restarts.
- Baselines (no training): BM25, MiniLM, BGE-small, E5-small, RRF(BM25, MiniLM), all as full-corpus retrievers.
- Metrics on the 300 test queries: nDCG@10, MRR@10, Recall@10 (BEIR definitions) with 95% bootstrap CIs; paired bootstrap for SRAS-R minus MiniLM.
- Success criterion: paired CI for SRAS-R minus MiniLM nDCG@10 excludes 0 on the positive side. Otherwise it is a negative result and is reported as such.
