# v2 results (protocol in PROTOCOL.md, run once, nothing tuned)

N=30 pools, 750 questions, 5-fold CV, 3 pool seeds. MRR [95% CI]. Full numbers: results/summary.json.

| Method | uniform | same-category | same-category, low overlap |
|---|---|---|---|
| BM25 | 0.983 | 0.959 | 0.909 |
| MiniLM | 0.990 | 0.958 | 0.978 |
| BGE-small | 0.994 | 0.973 | 0.986 |
| E5-small | 0.997 | 0.981 | 0.985 |
| RRF(BM25, MiniLM) | 0.988 | 0.965 | 0.952 |
| SRAS-S (selector only, trained) | 0.399 | 0.198 | 0.205 |
| SRAS-R (MiniLM residual, trained) | 0.987 | 0.940 | 0.970 |

SRAS-R minus MiniLM (paired): uniform -0.003 [-0.006, +0.000]; same-category -0.018 [-0.026, -0.011];
low overlap + same-category -0.009 [-0.017, -0.002]. No condition shows SRAS beating MiniLM.
