import os, sys, json, time, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, ROOT)
from sras.baselines.bm25_selector import _tokenize
from rank_bm25 import BM25Okapi
DS = sys.argv[1]; DATA = "data" if DS == "scifact" else "data_" + DS
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]
bm = BM25Okapi([_tokenize(d.get("title", "") + " " + d["text"]) for d in corpus])
out = f"{H}/{DATA}/bm25_scores.npy"; part = f"{H}/{DATA}/bm25_part.npy"
S = np.load(part) if os.path.exists(part) else np.zeros((len(queries), len(corpus)), dtype=np.float32)
done = int(np.load(f"{H}/{DATA}/bm25_n.npy")) if os.path.exists(f"{H}/{DATA}/bm25_n.npy") else 0
t0 = time.time()
for i in range(done, len(queries)):
    S[i] = bm.get_scores(_tokenize(queries[i]["text"]))
    if time.time() - t0 > 140:
        np.save(part, S); np.save(f"{H}/{DATA}/bm25_n.npy", np.array(i + 1)); print("PAUSED", i + 1, "of", len(queries)); sys.exit(3)
np.save(out, S); print("DONE", DS)
