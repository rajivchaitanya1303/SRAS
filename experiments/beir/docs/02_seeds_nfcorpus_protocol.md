# v2 SciFact seeds + NFCorpus protocol (written before these runs)

Same method, hyperparameters, candidate setting (MiniLM top-30), loss and success criterion as PROTOCOL.md. Changes:
- Seeds: SRAS-R is trained with seeds 0..4 (seed controls the validation split, initialisation and shuffling). SciFact seed 0 is the earlier run.
- Second dataset: BEIR NFCorpus (mteb/nfcorpus), train qrels for training, official test queries for evaluation. Relevance is binarised (score > 0), so numbers are not comparable with published graded nDCG.
- Baselines as before: BM25, MiniLM, BGE-small, E5-small, RRF(BM25, MiniLM), zero-shot, full-corpus.
- Report: per-seed nDCG@10, mean and sample std over seeds, and the paired difference vs MiniLM per seed. SRAS-R "improves on MiniLM" on a dataset only if the mean paired difference is positive and every seed's paired CI lower bound is above 0, otherwise it is reported as mixed or negative.
- SRAS-S is not rerun (already clearly worse on SciFact).
