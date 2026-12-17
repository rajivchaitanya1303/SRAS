# v2.3 document-disjoint test (05_document_disjoint_protocol.md)

Rule: documents relevant to any test query are removed from all training candidate lists and positives; queries left with no positive are dropped.

## SciFact (550 of 809 training queries kept; 5 seeds; all 300 test queries)
| System | nDCG@10 | vs MiniLM (paired) | vs BGE+BM25 hybrid (0.711) |
|---|---|---|---|
| SRAS-R E2 (BM25 feature, wider candidates) | 0.696 | +0.048 [+0.019, +0.077] | -0.015 [-0.038, +0.008] |
| SRAS-R V1 (MiniLM top-30 only) | 0.611 | -0.038 [-0.061, -0.015] | -0.100 [-0.138, -0.063] |
Without any chance to learn about the test-relevant documents, SRAS-R E2 matches zero-shot hybrids at best (no significant difference) and V1 is worse than untrained MiniLM.
The earlier 0.801 (E2) and 0.728 (V1) therefore came largely from training on documents that the test queries also target.

## NFCorpus: infeasible under this rule
Test-relevant documents are 3128 of 3633 documents (86% of the corpus). After removal, training candidate lists contain only a handful of documents.
Two runs (E2, seeds 0 and 1) produced NaN warnings and stopped at epoch 1 (test nDCG@10 0.096); they are invalid, not evidence about the method.
Files results/dj_nfcorpus_E2_s0.json and _s1.json should be ignored. Protocol F's 150-query threshold did not catch this; the real problem was empty candidate lists.
