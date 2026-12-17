# v2.1 exploratory protocol (written after NFCorpus and SciFact test results were seen)

Status: EXPLORATORY. The method changes below are motivated by the NFCorpus failure. They are chosen on validation queries only
(15% of train, seed 0), then applied unchanged to both SciFact and NFCorpus and reported with all variants tried, including failures.
Test queries are not touched during variant selection.
Variants: V0 current; V1 natural top-30 pools only; V2 = V1 + gated selector (alpha init 0); V3 = V2 + lr 3e-5.
Selection rule: the variant with the highest mean validation nDCG@10 across the two datasets, and it must beat MiniLM on validation in both.
Also required before any claim: a fine-tuned MiniLM baseline trained on the same training queries.

Selected variant: V1 (validation: SciFact 0.735 vs MiniLM 0.663; NFCorpus 0.338 vs 0.326). Test, 5 seeds, results/v21_*.json.
Fine-tuned MiniLM baseline (fixed in advance, no selection): SciFact, same fit queries (seed 0 split), MultipleNegativesRanking loss with in-batch negatives,
1 epoch, batch 16, lr 2e-5, max_seq_length 128 in training and 256 at encoding, then evaluated on the 300 test queries.

## Stronger fine-tuned MiniLM baseline (fixed before running)
Grid: lr in {2e-5, 5e-5}, epochs 1 to 3 (6 configs), batch 16, MNRL with in-batch negatives, train max_seq_length 128, encode 256, same fit queries (seed 0 split).
Config chosen by validation nDCG@10 (full-corpus retrieval over the 121 validation queries). Test is evaluated only for the chosen config.
Then paired comparison per query against SRAS-R v2.1 (mean over its 5 seeds' per-query scores) with a bootstrap CI.
