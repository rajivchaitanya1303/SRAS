# v2.2 results: BM25 feature + wider candidates (E2), and what it actually learns (EXPLORATORY; 04_bm25_feature_protocol.md)

Validation (best epoch): MiniLM 0.663 / 0.326; E0 0.735 / 0.338; E1 0.758 / 0.357; E2 0.796 / 0.365 (SciFact / NFCorpus). E3 not run. Selected E2.
Test nDCG@10, 5 seeds each: SciFact 0.803, 0.803, 0.790, 0.803, 0.807 (mean 0.801); NFCorpus 0.360, 0.358, 0.357, 0.355, 0.356 (mean 0.357).
Fair zero-shot hybrids (BM25 + dense, z-fusion): SciFact best 0.711 (BGE); NFCorpus best 0.344 (BGE). Tuned fine-tuned MiniLM + BM25: 0.708 (SciFact).
SRAS-R E2 minus BGE+BM25 hybrid: SciFact +0.091 [+0.061, +0.122]; NFCorpus +0.013 [+0.001, +0.025].

## Caveat found by the leakage check
Test-relevant documents that are also relevant for training queries: SciFact 181 of 283; NFCorpus 3115 of 3128.
SciFact split by whether a test query's relevant documents were seen in training:
| System | seen-doc queries | unseen-doc queries (n=104) |
|---|---|---|
| MiniLM | 0.635 | 0.673 |
| BGE + BM25 | 0.709 | 0.715 |
| Fine-tuned MiniLM | 0.695 | 0.684 |
| SRAS-R E2 | 0.860 | 0.690 |
On unseen-doc queries SRAS-R minus hybrid is -0.025 [-0.064, +0.013]: no advantage. NFCorpus has no unseen-doc queries.
A no-network popularity prior (log count of training queries citing a document, added to the hybrid, weight chosen on validation) reaches 0.743 on SciFact.
SRAS-R E2 is still +0.059 [+0.032, +0.087] above it, so it learns more than popularity, but the gain is tied to documents seen in training.
Interpretation: SRAS-R is a corpus-specific adapter, valuable when a query log over a fixed corpus exists, not evidence of better matching on new documents.
