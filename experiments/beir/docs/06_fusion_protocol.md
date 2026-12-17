# v2.4 protocol (written before running): generalisation-oriented SRAS on SciFact, document-disjoint

Same disjoint rule as 05_document_disjoint_protocol.md (test-relevant docs T removed from training). New: validation is also document-disjoint from fit:
validation queries = 15% of kept queries (seed); fit queries sharing a positive with any validation query are dropped, and validation positives are removed from fit candidates and positives.
Candidates: union of top-20 from each of MiniLM, BM25, BGE-small, E5-small (cap 60). Test candidates use the same rule without removing T.
Variants (20 epochs, Adam, 5 seeds, epoch chosen on the disjoint validation):
  F1: learned fusion only. score = sum_k w_k * z(feature_k), features = cos MiniLM, cos BGE, cos E5, BM25; w init 1 (equals the zero-shot z-fusion). 4 parameters.
  F2: F1 + selector residual: score = F1 + alpha * selector(q, d), alpha init 0.3, selector as before (297K parameters, MiniLM embeddings).
Baselines: BGE+BM25 z-fusion (0.711), MiniLM, and 4-feature equal-weight z-fusion (computed here as the zero-shot reference).
Success criterion: paired CI (mean of 5 seeds' per-query scores) of the variant minus the best zero-shot fusion has a lower bound above 0. Otherwise reported as no gain.
