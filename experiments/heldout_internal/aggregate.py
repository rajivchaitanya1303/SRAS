import json, os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from sras.baselines.bm25_selector import _tokenize
qa = json.load(open("data/generated_qa_pairs.json")); corp = {d["id"]: d["text"] for d in json.load(open("data/flat_corpus.json"))}
ov = np.array([len(set(_tokenize(x["question"])) & set(_tokenize(corp[x["doc_id"]]))) / max(1, len(set(_tokenize(x["question"])))) for x in qa])
low = set(np.where(ov <= np.percentile(ov, 33.3))[0].tolist())
R = {}
for k in range(5):
    for m, d in json.load(open(f"experiments/heldout_internal/results/ranks_fold{k}.json")).items():
        for cond, qs in d.items():
            R.setdefault(m, {}).setdefault(cond, {}).update({int(i): r for i, r in qs.items()})
rng = np.random.default_rng(0)
def arr(m, pt, qset):
    ids = sorted(qset); return np.array([[R[m][f"{pt}|{s}"][i] for i in ids] for s in range(3)])  # seeds x q
def ci(x):
    n = x.shape[1]; idx = rng.integers(0, n, (2000, n)); b = x.mean(0)[idx].mean(1); return np.percentile(b, [2.5, 97.5])
out = {}
meths = ["random", "bm25", "dense_minilm", "bge_small", "e5_small", "rrf_bm25_minilm", "sras_s", "sras_r"]
for stratum, qset in [("all", set(range(750))), ("low_overlap", low)]:
    for pt in ["uniform", "category"]:
        print(f"\n== {stratum} | {pt} pools, N=30 (n={len(qset)}) ==")
        base = 1 / arr("dense_minilm", pt, qset)
        for m in meths:
            r = arr(m, pt, qset); mrr = 1 / r; lo, hi = ci(mrr)
            d = mrr - base; dl, dh = ci(d)
            out[f"{stratum}|{pt}|{m}"] = dict(mrr=float(mrr.mean()), ci=[float(lo), float(hi)], r1=float((r <= 1).mean()), r3=float((r <= 3).mean()), d_vs_minilm=float(d.mean()), d_ci=[float(dl), float(dh)])
            print(f"{m:16s} MRR {mrr.mean():.3f} [{lo:.3f},{hi:.3f}]  R@1 {(r<=1).mean():.3f}  R@3 {(r<=3).mean():.3f}  vs MiniLM {d.mean():+.3f} [{dl:+.3f},{dh:+.3f}]")
json.dump(out, open("experiments/heldout_internal/results/summary.json", "w"), indent=1)
