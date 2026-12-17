# v2 SciFact results (protocol in PROTOCOL.md, single run, nothing tuned on test)

300 official test queries, nDCG@10 [95% CI], paired difference vs MiniLM.

| Method | nDCG@10 | vs MiniLM |
|---|---|---|
| BM25 | 0.650 | +0.001 [-0.038, +0.039] |
| MiniLM | 0.648 | 0 |
| E5-small | 0.677 | +0.029 [+0.002, +0.057] |
| RRF(BM25, MiniLM) | 0.691 | +0.042 [+0.015, +0.069] |
| SRAS-R (trained on SciFact train, reranks MiniLM top-30) | 0.696 | +0.048 [+0.021, +0.075] |
| BGE-small | 0.703 | +0.055 [+0.028, +0.082] |
| SRAS-S (selector only) | 0.535 | -0.113 [-0.169, -0.059] |

Epoch chosen on validation queries only (SRAS-R epoch 5, validation nDCG 0.730 vs MiniLM 0.663).
Caveats: one dataset, one seed; SRAS-R uses in-domain training labels while the baselines are zero-shot;
SRAS-R is not shown to beat BGE-small or RRF. SRAS-S alone is clearly worse than MiniLM.
