# v2.5 results (07_distillation_protocol.md): label-free distillation into SRAS on SciFact

Shared 40-candidate pool (top-12 of MiniLM, BGE, E5, BM25), test nDCG@10: MiniLM 0.648; BGE 0.703; E5 0.678; BM25 0.650; cross-encoder alone 0.665;
2-signal fusion MiniLM+BM25 0.718; 4-signal fusion F4 0.729; teacher (CE + F4) 0.721.
Students (5 seeds, no relevance labels in training or selection): S1 (2 weights) 0.717 (about -0.001 vs 2-signal fusion, all intervals include 0); S2 (+ selector) 0.714 (-0.002 to -0.009, all intervals include 0).
Success criterion not met. Reason: on this pool the 2-signal fusion already sits within 0.003 to 0.011 of the teacher and F4, so there is almost nothing to distil.
Observation: the candidate pool matters. Building it from several retrievers recovers most of the ensemble gain, and a cheap fusion then ranks it well (0.718 vs 0.705 on a MiniLM+BM25-only pool).
