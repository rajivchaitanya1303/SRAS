# v2.4 results (06_fusion_protocol.md): generalisation-oriented variants, SciFact, document-disjoint, doc-disjoint validation

Zero-shot equal-weight z-fusion of MiniLM, BGE, E5 cosines and BM25 over a 4-way candidate union: nDCG@10 0.729 (earlier "best zero-shot hybrid" of 0.711 used only two signals).
F1 (4 learned fusion weights, 5 seeds): 0.735; minus equal-weight fusion +0.005 [-0.001, +0.012].
F2 (F1 + 297K-parameter selector residual, 5 seeds): 0.736; minus equal-weight fusion +0.007 [-0.004, +0.018]; minus F1 +0.001 [-0.008, +0.010].
Success criterion (paired lower bound above 0 against the best zero-shot fusion): NOT met by F1 or F2.
Conclusion: once the zero-shot baseline uses all four signals, neither learning the weights nor the selector adds a significant gain on documents unseen in training.
