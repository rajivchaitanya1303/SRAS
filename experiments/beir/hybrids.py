import os, json, glob, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); res = {}
def run(ds, extra):
    DATA = "data" if ds == "scifact" else "data_" + ds
    corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
    queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
    te = {}
    for l in list(open(f"{H}/{DATA}/qrels/test.tsv"))[1:]:
        q, d, s = l.strip().split("\t")
        if int(s) > 0: te.setdefault(q, set()).add(cpos[d])
    BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
    def load(ed): return np.concatenate([np.load(p) for p in sorted(glob.glob(f"{ed}/d*.npy"))]), np.load(f"{ed}/queries.npy")
    embs = {k: load(f"{H}/{DATA}/emb_{k}") for k in ["minilm", "bge", "e5"]}; embs.update({k: load(v) for k, v in extra.items()})
    def ndcg(rank, rel):
        g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    for k, (D, Q) in embs.items():
        for mode in ["rrf", "zfuse"]:
            o = []
            for q in te:
                i = qpos[q]; s = D @ Q[i]; b = BM[i]
                if mode == "rrf": sc = 1 / (60 + np.argsort(np.argsort(-s))) + 1 / (60 + np.argsort(np.argsort(-b)))
                else: sc = z(s) + z(b)
                o.append(ndcg(list(np.argsort(-sc)[:10]), te[q]))
            res[f"{ds}|{k}+bm25|{mode}"] = float(np.mean(o))
run("scifact", {"ft_minilm": f"{H}/ft2/emb_2e-05_e3"}); run("nfcorpus", {})
json.dump(res, open(f"{H}/results/hybrids.json", "w"), indent=1)
for k, v in res.items(): print(f"{k:34s} {v:.3f}")
