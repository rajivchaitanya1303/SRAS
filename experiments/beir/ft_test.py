import os, json, glob, pickle, random, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
corpus = [json.loads(l) for l in open(f"{H}/data/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/data/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
te = {}
for l in list(open(f"{H}/data/qrels/test.tsv"))[1:]:
    q, d, s = l.strip().split("\t")
    if int(s) > 0: te.setdefault(q, set()).add(cpos[d])
ed = f"{H}/ft2/emb_2e-05_e3"; D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{ed}/d*.npy"))]); Q = np.load(f"{ed}/queries.npy")
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
ft = np.array([ndcg(list(np.argsort(-(D @ Q[qpos[q]]))[:10]), te[q]) for q in te])
mini = pickle.load(open(f"{H}/cache_scifact.pkl", "rb"))["minilm"][:, 0]
sras = np.stack([np.load(f"{H}/perq_scifact_s{s}.npy") for s in range(5)])
rng = np.random.default_rng(0); n = len(ft); idx = rng.integers(0, n, (5000, n))
ci = lambda x: [round(float(np.percentile(x[idx].mean(1), p)), 4) for p in (2.5, 97.5)]
out = {"ft_ndcg10": float(ft.mean()), "ft_ci": ci(ft), "ft_vs_minilm": [float((ft - mini).mean()), ci(ft - mini)]}
for s in range(5): out[f"sras_s{s}_minus_ft"] = [float((sras[s] - ft).mean()), ci(sras[s] - ft)]
out["sras_mean5_minus_ft"] = [float((sras.mean(0) - ft).mean()), ci(sras.mean(0) - ft)]
json.dump(out, open(f"{H}/results/ft_strong_scifact.json", "w"), indent=1)
print(json.dumps(out, indent=1))
