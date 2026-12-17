# v2.2 improvement protocol (exploratory, written before running these variants)

Ideas, each cheap enough for an edge device: (E1) add a BM25 score as a second learned feature (z-scored within the candidate list);
(E2) E1 plus a wider candidate list: union of MiniLM top-30 and BM25 top-30 (cap 50); (E3) E2 with a 3-seed score ensemble.
Selection: validation nDCG@10 (15% of train queries, seed 0), averaged over SciFact and NFCorpus. A variant must beat E0 (= V1) on validation in both.
Test is evaluated once, 5 seeds, for the selected variant only, on SciFact and NFCorpus, and compared against the same tuned fine-tuned MiniLM and zero-shot baselines.
All variants tried are reported, including failures.

Validation results (best epoch, 20 epochs): MiniLM val SciFact 0.663 / NFCorpus 0.326; E0(V1) 0.735 / 0.338; E1 0.758 / 0.357; E2 0.796 / 0.365. E3 not run.
Selected: E2. Test run uses 20 epochs (was 30; validation peaks at epochs 17 to 18 and 30 epochs exceeds the per-call compute limit on NFCorpus).
Fairness additions required before any claim: fine-tuned MiniLM combined with BM25 (RRF) on SciFact test, since E2 uses BM25.
