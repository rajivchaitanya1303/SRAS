import os, sys, json, random, glob, time, pickle, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(2); T0 = time.time()
DATA = "data"
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def ids(f): return [l.split("\t")[0] for l in list(open(f))[1:]]
trq = list(dict.fromkeys(ids(f"{H}/{DATA}/qrels/train.tsv"))); teq = list(dict.fromkeys(ids(f"{H}/{DATA}/qrels/test.tsv")))
random.Random(0).shuffle(trq); trq = trq[:400]
def ld(k): return np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_{k}/d*.npy"))]), np.load(f"{H}/{DATA}/emb_{k}/queries.npy")
E = {k: ld(k) for k in ["minilm", "bge", "e5"]}; BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
def pool(q):
    i = qpos[q]; out = []
    for sc in [E[k][0] @ E[k][1][i] for k in ["minilm", "bge", "e5"]] + [BM[i]]:
        for x in np.argsort(-sc)[:12]:
            if int(x) not in out: out.append(int(x))
    return out[:40]
CP = f"{H}/ce_scores.pkl"; S = pickle.load(open(CP, "rb")) if os.path.exists(CP) else {}
from sentence_transformers import CrossEncoder
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu", max_length=192)
txt = lambda i: (corpus[i].get("title", "") + ". " + corpus[i]["text"]).strip()
todo = [q for q in teq + trq if q not in S]; print("remaining", len(todo), flush=True)
for q in todo:
    p = pool(q); S[q] = (p, ce.predict([(queries[qpos[q]]["text"], txt(i)) for i in p], batch_size=40, show_progress_bar=False))
    if time.time() - T0 > 140: pickle.dump(S, open(CP, "wb")); print("PAUSED, done", len(S), "remaining", len(todo) - sum(1 for x in todo if x in S)); sys.exit(3)
pickle.dump(S, open(CP, "wb")); print("ALL_DONE", len(S))
