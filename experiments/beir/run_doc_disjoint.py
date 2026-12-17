import os, sys, json, random, glob, time, numpy as np, torch
DS = sys.argv[1]; VAR = sys.argv[2]; SEEDS = [int(x) for x in sys.argv[3:]]; EP = 20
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
tr = qrels(f"{H}/{DATA}/qrels/train.tsv"); te = qrels(f"{H}/{DATA}/qrels/test.tsv")
T = set().union(*te.values()); tr = {q: p - T for q, p in tr.items() if p - T}; print("train queries kept", len(tr), flush=True)
D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_minilm/d*.npy"))]); Q = np.load(f"{H}/{DATA}/emb_minilm/queries.npy"); BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
DM, QM = torch.tensor(D).float(), torch.tensor(Q).float()
def cands(q):
    i = qpos[q]; a = list(np.argsort(-(D @ Q[i]))[:30])
    if VAR == "E2":
        b = [x for x in np.argsort(-BM[i])[:30] if x not in set(a)]; a = a + b[:20]
    return a
pool = {q: ([x for x in cands(q) if x not in T] if q in tr else cands(q)) for q in set(tr) | set(te)}
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
import pickle
cache = pickle.load(open(f'{H}/cache_{DS}.pkl','rb')); mini_t = cache['minilm'][:,0]; test_q = list(te)
use_bm = VAR in ("E1", "E2")
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True); s.scale = torch.nn.Parameter(torch.tensor(20.0)); s.beta = torch.nn.Parameter(torch.tensor(0.0))
    def forward(s, q, d, b):
        z = (b - b.mean()) / (b.std() + 1e-6)
        return s.sel(q, d) + s.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1) + (s.beta * z if use_bm else 0)

class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True); s.scale = torch.nn.Parameter(torch.tensor(20.0)); s.beta = torch.nn.Parameter(torch.tensor(0.0))
    def forward(s, q, d, b):
        z = (b - b.mean()) / (b.std() + 1e-6)
        return s.sel(q, d) + s.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1) + (s.beta * z if VAR == 'E2' else 0)
def feats(q): p = pool[q]; return QM[qpos[q]], DM[p], torch.tensor(BM[qpos[q]][p]).float()
def evalq(m, qs, rels):
    m.eval(); o = []
    for q in qs:
        p = pool[q]
        with torch.no_grad(): s = m(*feats(q)).numpy()
        o.append(ndcg([p[i] for i in np.argsort(-s)], rels[q]))
    return np.array(o)
rng = np.random.default_rng(0); n = len(test_q); idx = rng.integers(0, n, (5000, n))
def ci(x): b = x[idx].mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for seed in SEEDS:
    out = f"{H}/results/dj_{DS}_{VAR}_s{seed}.json"
    if os.path.exists(out): continue
    tq = list(tr); random.Random(seed).shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
    torch.manual_seed(seed); m = M()
    opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.scale], "lr": 1e-2}, {"params": [m.beta], "lr": 1e-2 if VAR == "E2" else 0.0}])
    best, bst, bep = -1, None, 0
    for ep in range(1, EP + 1):
        torch.manual_seed(1000 * (seed + 1) + ep); m.train(); r = random.Random(ep + 100 * seed); o = fit_q[:]; r.shuffle(o)
        for q in o:
            p = pool[q]; pos = [i for i, d in enumerate(p) if d in tr[q]]
            if not pos: continue
            lg = m(*feats(q)); loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = evalq(m, val_q, tr).mean()
        if v > best: best, bep, bst = v, ep, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); t = evalq(m, test_q, te); np.save(f"{H}/perq_dj_{DS}_{VAR}_s{seed}.npy", t); d = t - mini_t
    res = dict(seed=seed, best_epoch=bep, val=float(best), ndcg10=float(t.mean()), ndcg_ci=ci(t), minilm=float(mini_t.mean()), d=float(d.mean()), d_ci=ci(d))
    json.dump(res, open(out, "w")); print(DS, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("ndcg_ci", "d_ci")}, [round(x, 3) for x in res["d_ci"]], flush=True)
