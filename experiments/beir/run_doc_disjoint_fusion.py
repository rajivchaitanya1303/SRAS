import os, sys, json, random, glob, pickle, numpy as np, torch
VAR = sys.argv[1]; SEEDS = [int(x) for x in sys.argv[2:]]; EP = 20
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, ROOT)
from sras.models.selector import CrossAttentionSelector
torch.set_num_threads(2); DATA = "data"
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def qrels(f):
    r = {}
    for l in list(open(f))[1:]:
        q, d, s = l.strip().split("\t")
        if int(s) > 0: r.setdefault(q, set()).add(cpos[d])
    return r
tr0, te = qrels(f"{H}/{DATA}/qrels/train.tsv"), qrels(f"{H}/{DATA}/qrels/test.tsv"); T = set().union(*te.values())
tr = {q: p - T for q, p in tr0.items() if p - T}
def ld(k): return np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_{k}/d*.npy"))]), np.load(f"{H}/{DATA}/emb_{k}/queries.npy")
E = {k: ld(k) for k in ["minilm", "bge", "e5"]}; BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
DM, QM = torch.tensor(E["minilm"][0]).float(), torch.tensor(E["minilm"][1]).float()
def cands(q):
    i = qpos[q]; out = []
    for k in ["minilm", "bge", "e5"]:
        for x in np.argsort(-(E[k][0] @ E[k][1][i]))[:20]:
            if x not in out: out.append(x)
    for x in np.argsort(-BM[i])[:20]:
        if x not in out: out.append(x)
    return out[:60]
def feats(q, p):
    i = qpos[q]; f = [E[k][0][p] @ E[k][1][i] for k in ["minilm", "bge", "e5"]] + [BM[i][p]]
    f = np.stack([(x - x.mean()) / (x.std() + 1e-6) for x in f]); return torch.tensor(f).float()
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.w = torch.nn.Parameter(torch.ones(4)); s.alpha = torch.nn.Parameter(torch.tensor(0.3)); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True)
    def forward(s, q, p, F):
        out = (s.w[:, None] * F).sum(0)
        return out + s.alpha * s.sel(QM[qpos[q]], DM[p]) if VAR == "F2" else out
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
allq = list(tr) + list(te); POOL = {q: cands(q) for q in allq}; FT = {q: feats(q, POOL[q]) for q in allq}
test_q = list(te); mini_t = pickle.load(open(f"{H}/cache_scifact.pkl", "rb"))["minilm"][:, 0]
def evalq(m, qs, rels, drop=frozenset()):
    m.eval(); o = []
    for q in qs:
        p = POOL[q]
        with torch.no_grad(): s = m(q, p, FT[q]).numpy()
        o.append(ndcg([p[i] for i in np.argsort(-s)], rels[q]))
    return np.array(o)
# zero-shot reference: equal weights
class Eq(M): pass
ref = evalq(M(), test_q, te) if VAR == "F1" else None
if ref is not None: np.save(f"{H}/perq_dj2_equal4.npy", ref); print("equal-weight 4-feature z-fusion test nDCG@10", round(float(ref.mean()), 4), flush=True)
rng = np.random.default_rng(0); n = len(test_q); idx = rng.integers(0, n, (5000, n))
ci = lambda x: [float(np.percentile(x[idx].mean(1), p)) for p in (2.5, 97.5)]
for seed in SEEDS:
    out = f"{H}/results/dj2_{VAR}_s{seed}.json"
    if os.path.exists(out): continue
    qs = list(tr); random.Random(seed).shuffle(qs); nv = int(0.15 * len(qs)); val_q = qs[:nv]; V = set().union(*[tr[q] for q in val_q])
    fit_q = [q for q in qs[nv:] if not (tr[q] & V)]
    trp = {q: {d for d in tr[q] if d not in V} for q in fit_q}
    torch.manual_seed(seed); m = M()
    params = [{"params": [m.w], "lr": 1e-2}]
    if VAR == "F2": params += [{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.alpha], "lr": 1e-3}]
    opt = torch.optim.Adam(params); best, bst, bep = -1, None, 0
    def fitpool(q): p = POOL[q]; keep = [i for i, d in enumerate(p) if d not in V]; return p, keep
    for ep in range(1, EP + 1):
        torch.manual_seed(1000 * (seed + 1) + ep); m.train(); r = random.Random(ep + 100 * seed); o = fit_q[:]; r.shuffle(o)
        for q in o:
            p, keep = fitpool(q); pos = [j for j, i in enumerate(keep) if p[i] in trp[q]]
            if not pos or len(keep) < 5: continue
            lg = m(q, p, FT[q])[keep]; loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = evalq(m, val_q, tr).mean()
        if v > best: best, bep, bst = v, ep, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); t = evalq(m, test_q, te); np.save(f"{H}/perq_dj2_{VAR}_s{seed}.npy", t); d = t - mini_t
    res = dict(seed=seed, fit=len(fit_q), val=len(val_q), best_epoch=bep, val_ndcg=float(best), ndcg10=float(t.mean()), d=float(d.mean()), d_ci=ci(d), w=[round(float(x), 2) for x in m.w], alpha=float(m.alpha))
    json.dump(res, open(out, "w")); print(VAR, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "d_ci"}, flush=True)
