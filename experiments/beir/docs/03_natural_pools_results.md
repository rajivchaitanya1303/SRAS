# v2.1 results (EXPLORATORY: method choice made after seeing test results; see 03_natural_pools_protocol.md)

Change vs v2: train on natural MiniLM top-30 pools only (no forced gold documents). Chosen on validation among V0 to V3.
Variants V2 and V3 (gated selector) were worse on validation and were dropped.

| Dataset | MiniLM | SRAS-R v2.1, 5 seeds (mean, std) | per-seed paired diff vs MiniLM |
|---|---|---|---|
| SciFact | 0.648 | 0.728 (0.010) | +0.091, +0.075, +0.072, +0.069, +0.088; all CI lower bounds above 0 |
| NFCorpus | 0.320 | 0.326 (0.004) | 0.000, +0.007, +0.011, +0.010, +0.003; CI lower bounds -0.012 to -0.001, no seed significant |

Other SciFact numbers: BGE-small 0.703, RRF(BM25, MiniLM) 0.691, E5-small 0.677.
Fine-tuned MiniLM on the same training queries (1 epoch, lr 2e-5, not tuned): 0.660, +0.011 [-0.004, +0.027] vs MiniLM.
NFCorpus v2 (forced pools) was -0.050; v2.1 removes the harm but shows no gain.
Caveats: exploratory selection after test was seen; binarised NFCorpus relevance; fine-tuning baseline untuned; SRAS-R vs fine-tuned MiniLM not tested pairwise.
