import os, sys, json, random, glob, time, pickle, numpy as np, torch
DS = sys.argv[1]; SEEDS = [int(x) for x in sys.argv[2:]]
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, ROOT)
from sras.models.selector import CrossAttentionSelector
torch.set_num_threads(2)
DATA = "data" if DS == "scifact" else "data_" + DS
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def qrels(f):
    r = {}
    for l in list(open(f))[1:]:
        q, d, s = l.strip().split("\t")
        if int(s) > 0: r.setdefault(q, set()).add(cpos[d])
    return r
tr, te = qrels(f"{H}/{DATA}/qrels/train.tsv"), qrels(f"{H}/{DATA}/qrels/test.tsv")
D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_minilm/d*.npy"))]); Q = np.load(f"{H}/{DATA}/emb_minilm/queries.npy")
DM, QM = torch.tensor(D).float(), torch.tensor(Q).float()
top = {q: list(np.argsort(-(D @ Q[qpos[q]]))[:30]) for q in list(tr) + list(te)}
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
cache = pickle.load(open(f"{H}/cache_{DS}.pkl", "rb")); test_q = list(te)
mini_t = cache["minilm"][:, 0]; assert len(mini_t) == len(test_q)
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True); s.scale = torch.nn.Parameter(torch.tensor(20.0))
    def forward(s, q, d): return s.sel(q, d) + s.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1)
def evalq(m, qs, rels):
    m.eval(); o = []
    for q in qs:
        p = top[q]
        with torch.no_grad(): s = m(QM[qpos[q]], DM[p]).numpy()
        o.append(ndcg([p[i] for i in np.argsort(-s)], rels[q]))
    return np.array(o)
rng = np.random.default_rng(0); n = len(test_q); idx = rng.integers(0, n, (5000, n))
def ci(x): b = x[idx].mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for seed in SEEDS:
    out = f"{H}/results/v21q_{DS}_s{seed}.json"
    if os.path.exists(out): continue
    tq = list(tr); random.Random(seed).shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
    torch.manual_seed(seed); m = M()
    opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.scale], "lr": 1e-2}])
    best, bst, bep = -1, None, 0
    for ep in range(1, 31):
        torch.manual_seed(1000 * (seed + 1) + ep); m.train(); r = random.Random(ep + 100 * seed); o = fit_q[:]; r.shuffle(o)
        for q in o:
            p = top[q]; pos = [i for i, d in enumerate(p) if d in tr[q]]
            if not pos: continue
            lg = m(QM[qpos[q]], DM[p]); loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = evalq(m, val_q, tr).mean()
        if v > best: best, bep, bst = v, ep, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); t = evalq(m, test_q, te); np.save(f"{H}/perq_{DS}_s{seed}.npy", t); d = t - mini_t
    res = dict(seed=seed, best_epoch=bep, val=float(best), ndcg10=float(t.mean()), ndcg_ci=ci(t), minilm=float(mini_t.mean()), d=float(d.mean()), d_ci=ci(d))
    json.dump(res, open(out, "w")); print(DS, res, flush=True)
