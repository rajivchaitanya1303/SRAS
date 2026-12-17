# v2.5 protocol (written before running): label-free distillation into SRAS (SciFact)

Idea (after GPL, Wang et al. 2022; UDAPDR, Saad-Falcon et al. 2023): train the edge selector to reproduce a zero-shot teacher, with no relevance labels in training or model selection.
Pool: per query, top-12 from each of MiniLM, BGE-small, E5-small and BM25, union, capped at 40 candidates.
Teacher t = z(cross-encoder/ms-marco-MiniLM-L-6-v2 score) + z(F4), F4 = equal-weight sum of z(cos MiniLM), z(cos BGE), z(cos E5), z(BM25); z within the pool. Frozen, never trained.
Training queries: 400 unlabeled SciFact training queries (seed 0 sample; their qrels are never read). Held-out 15% of them select the epoch by listwise KL to the teacher (no labels).
Student inference inputs: MiniLM embeddings and BM25 only. S1: s = w1 z(cos MiniLM) + w2 z(BM25) (2 weights). S2: S1 + alpha * selector(q, d) (297K parameters). Loss: KL(softmax(t) || softmax(s)).
20 epochs, Adam (selector lr 1e-4, weights 1e-2), 5 seeds. Labels are used only to evaluate nDCG@10 on the 300 official test queries.
Reference systems on the same pool: MiniLM, MiniLM+BM25 z-fusion (2-signal, the student's input budget), F4 (the distillation target), cross-encoder alone, the teacher.
Success criterion: S1 or S2 minus the 2-signal fusion, paired bootstrap lower bound above 0 (mean over seeds). Reported against the teacher as the fraction of the teacher/2-signal gap recovered.
Not allowed after seeing test numbers: changing pool, teacher, loss or epochs.
