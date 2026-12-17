# v2 SciFact seeds and NFCorpus (protocol in 02_seeds_nfcorpus_protocol.md)

## SciFact, SRAS-R over 5 seeds (300 test queries)
nDCG@10 per seed: 0.696, 0.721, 0.712, 0.719, 0.713 (mean 0.712, sample std 0.010). MiniLM 0.648, BGE-small 0.703.
Paired difference vs MiniLM per seed: +0.048, +0.073, +0.064, +0.071, +0.065; every 95% CI lower bound is above 0.
Criterion met on SciFact. SRAS-R's mean is above BGE-small's point estimate, but that gap was not tested.

## NFCorpus, SRAS-R seed 0 only (binarised relevance, test queries from mteb/nfcorpus)
| Method | nDCG@10 | vs MiniLM |
|---|---|---|
| BM25 | 0.304 | -0.016 [-0.037, +0.007] |
| MiniLM | 0.320 | 0 |
| E5-small | 0.326 | +0.007 [-0.008, +0.022] |
| RRF(BM25, MiniLM) | 0.332 | +0.012 [-0.003, +0.028] |
| BGE-small | 0.342 | +0.022 [+0.008, +0.037] |
| SRAS-R | 0.270 | -0.050 [-0.068, -0.031] |
Validation nDCG@10 never exceeded MiniLM's (best 0.270 at epoch 1 vs MiniLM 0.326). Criterion not met: negative on NFCorpus.

Deviation from 02_seeds_nfcorpus_protocol.md: NFCorpus seeds 1 to 4 were not run (about 15 minutes per seed on this CPU). Seed 0 is already far below MiniLM
and validation never beat MiniLM, so more seeds were judged unlikely to change the conclusion; this is a judgement, not a measurement.
