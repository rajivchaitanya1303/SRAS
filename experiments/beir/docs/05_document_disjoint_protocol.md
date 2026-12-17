# v2.3 document-disjoint protocol (written before running)

Question: does SRAS-R help on test queries whose relevant documents it could never have learned about?
Rule: let T = all documents relevant to any official test query. For training, remove T from every candidate list and from every positive set;
drop training/validation queries that keep no positive. Test queries, test candidate lists (MiniLM top-30 plus BM25 top-30) and metrics are unchanged.
Systems: SRAS-R E2 (BM25 feature, wider candidates; same hyperparameters, 20 epochs, 5 seeds, epoch by validation) and SRAS-R V1 (MiniLM top-30 only).
Baselines (zero-shot): MiniLM, BGE+BM25 z-fusion, and popularity-prior hybrid is not applicable (no training documents overlap by construction).
Report the number of training queries left. If fewer than 150 remain, report the dataset as infeasible and do not train.
