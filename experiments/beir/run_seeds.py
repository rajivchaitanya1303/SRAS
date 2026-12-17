import os, sys, json, random, glob, numpy as np, torch
DS=sys.argv[1]; SEED=int(sys.argv[2])
DATA = "data" if sys.argv[1]=="scifact" else "data_"+sys.argv[1]
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, ROOT)
from sras.baselines.bm25_selector import _tokenize
from sras.models.selector import CrossAttentionSelector
torch.set_num_threads(2)
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cid = [d["_id"] for d in corpus]; cpos = {d: i for i, d in enumerate(cid)}
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def qrels(f):
    r = {}
    for l in list(open(f))[1:]:
        q, d, s = l.split("\t"); 
        if int(s) > 0: r.setdefault(q, set()).add(cpos[d])
    return r
tr_rel, te_rel = qrels(f"{H}/{DATA}/qrels/train.tsv"), qrels(f"{H}/{DATA}/qrels/test.tsv")
def load(k):
    D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_{k}/d*.npy"))]); Q = np.load(f"{H}/{DATA}/emb_{k}/queries.npy"); return D, Q
E = {k: load(k) for k in ["minilm", "bge", "e5"]}
def metrics(ranked, rel):
    g = [1.0 if d in rel else 0.0 for d in ranked[:10]]
    dcg = sum(x / np.log2(i + 2) for i, x in enumerate(g)); idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
    rr = next((1 / (i + 1) for i, x in enumerate(g) if x), 0.0)
    return dcg / idcg, rr, sum(g) / len(rel)
def ev(rank_fn, qids, rels):
    return np.array([metrics(rank_fn(q), rels[q]) for q in qids])
dm, qm = E["minilm"]
def dense(k):
    D, Q = E[k]; return lambda q: list(np.argsort(-(D @ Q[qpos[q]]))[:10])
from rank_bm25 import BM25Okapi
bm = BM25Okapi([_tokenize(d.get("title", "") + " " + d["text"]) for d in corpus])
bm_s = lambda q: bm.get_scores(_tokenize(queries[qpos[q]]["text"]))
test_q = [q for q in te_rel]; print("test queries", len(test_q))
def top(q, n=30): return list(np.argsort(-(dm @ qm[qpos[q]]))[:n])
def rrf(q):
    a = np.argsort(np.argsort(-bm_s(q))); b = np.argsort(np.argsort(-(dm @ qm[qpos[q]]))); return list(np.argsort(-(1 / (60 + a) + 1 / (60 + b)))[:10])
import pickle
CP = f"{H}/cache_{DS}.pkl"
res = pickle.load(open(CP, "rb")) if os.path.exists(CP) else {}
if "bm25" not in res:
  res["bm25"] = ev(lambda q: list(np.argsort(-bm_s(q))[:10]), test_q, te_rel)
  res["minilm"] = ev(dense("minilm"), test_q, te_rel); res["bge_small"] = ev(dense("bge"), test_q, te_rel); res["e5_small"] = ev(dense("e5"), test_q, te_rel)
  res["rrf_bm25_minilm"] = ev(rrf, test_q, te_rel)
  pickle.dump(res, open(CP, "wb"))
print("baselines done", flush=True)

class M(torch.nn.Module):
    def __init__(self, resid):
        super().__init__(); self.sel = CrossAttentionSelector(384, 256, 0.1, True, True); self.resid = resid; self.scale = torch.nn.Parameter(torch.tensor(20.0))
    def forward(self, q, d):
        s = self.sel(q, d)
        return s + self.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1) if self.resid else s
DM, QM = torch.tensor(dm).float(), torch.tensor(qm).float()
tq = list(tr_rel); rnd = random.Random(SEED); rnd.shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
print("fit", len(fit_q), "val", len(val_q))
def pool_nat(q): return top(q)
def pool_train(q):
    p = top(q); p += [d for d in tr_rel[q] if d not in p]; return p
def rerank_eval(m, qids, rels):
    out = []
    for q in qids:
        p = pool_nat(q)
        with torch.no_grad(): s = m(QM[qpos[q]], DM[p]).numpy()
        out.append(metrics([p[i] for i in np.argsort(-s)], rels[q]))
    return np.array(out)
def train(resid, name):
    torch.manual_seed(SEED); m = M(resid)
    opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.scale], "lr": 1e-2}])
    best, bst, bep, start = -1, None, 0, 1
    CK = f"{H}/ckpt_{DS}_{name}_s{SEED}.pt"
    if os.path.exists(CK):
        st = torch.load(CK, weights_only=False); m.load_state_dict(st["m"]); opt.load_state_dict(st["o"]); best, bst, bep, start = st["best"], st["bst"], st["bep"], st["ep"] + 1
        print(f"[{name}] resumed at epoch {start}", flush=True)
    import time; t_end = time.time() + float(os.environ.get("BUDGET", "1e9"))
    for ep in range(start, 31):
        torch.manual_seed(1000 * (SEED + 1) + ep); m.train(); r = random.Random(ep + 100 * SEED); o = fit_q[:]; r.shuffle(o); tot = 0
        for q in o:
            p = pool_train(q); lg = m(QM[qpos[q]], DM[p]); pos = [i for i, d in enumerate(p) if d in tr_rel[q]]
            loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item()
        m.eval(); v = rerank_eval(m, val_q, tr_rel)[:, 0].mean()
        if v > best: best, bep, bst = v, ep, {k: x.clone() for k, x in m.state_dict().items()}
        torch.save(dict(m=m.state_dict(), o=opt.state_dict(), best=best, bst=bst, bep=bep, ep=ep), CK)
        if time.time() > t_end and ep < 30: print("PAUSED", ep, flush=True); sys.exit(3)
        if ep % 5 == 0 or ep == 1: print(f"[{name}] ep{ep} train_loss {tot/len(o):.3f} val_ndcg {v:.4f} scale {m.scale.item():.1f}", flush=True)
    m.load_state_dict(bst); m.eval(); print(f"[{name}] best epoch {bep} val {best:.4f}")
    return m, bep, best
mm = ev(lambda q: top(q, 10), val_q, tr_rel)[:, 0].mean(); print("val ndcg MiniLM", round(mm, 4))
meta = {"val_minilm_ndcg": float(mm)}
for resid, name in [(True, f"sras_r_s{SEED}")]:
    if name in res: meta[name] = res.get("meta_" + name); continue
    m, bep, bv = train(resid, name); res[name] = rerank_eval(m, test_q, te_rel); res["meta_" + name] = meta[name] = {"best_epoch": bep, "val_ndcg": float(bv)}
    pickle.dump(res, open(CP, "wb"))
    if os.environ.get("ONE_STAGE"): sys.exit(0)
rng = np.random.default_rng(0); n = len(test_q); idx = rng.integers(0, n, (5000, n))
def ci(x): b = x[idx].mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
summ = {}
print(f"\nSciFact test ({n} queries)")
for k, a in [(k, a) for k, a in res.items() if not k.startswith("meta_")]:
    d = a[:, 0] - res["minilm"][:, 0]
    summ[k] = dict(ndcg10=float(a[:, 0].mean()), ndcg10_ci=ci(a[:, 0]), mrr10=float(a[:, 1].mean()), recall10=float(a[:, 2].mean()), d_ndcg_vs_minilm=float(d.mean()), d_ci=ci(d))
    print(f"{k:16s} nDCG@10 {a[:,0].mean():.3f} {ci(a[:,0])}  MRR@10 {a[:,1].mean():.3f}  R@10 {a[:,2].mean():.3f}  vs MiniLM {d.mean():+.3f} [{ci(d)[0]:+.3f},{ci(d)[1]:+.3f}]")
json.dump(dict(summary=summ, meta=meta), open(f"{H}/results/{DS}_s{SEED}.json", "w"), indent=1)
