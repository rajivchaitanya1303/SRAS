import os, sys, json, random, glob, time, numpy as np, torch
DS, VAR, EP = sys.argv[1], sys.argv[2], int(sys.argv[3])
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
tr = qrels(f"{H}/{DATA}/qrels/train.tsv")
D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_minilm/d*.npy"))]); Q = np.load(f"{H}/{DATA}/emb_minilm/queries.npy"); BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
DM, QM = torch.tensor(D).float(), torch.tensor(Q).float()
def cands(q):
    i = qpos[q]; a = list(np.argsort(-(D @ Q[i]))[:30])
    if VAR == "E2":
        b = [x for x in np.argsort(-BM[i])[:30] if x not in set(a)]; a = a + b[:20]
    return a
pool = {q: cands(q) for q in tr}
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
tq = list(tr); random.Random(0).shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
base = np.mean([ndcg(list(np.argsort(-(D @ Q[qpos[q]]))[:10]), tr[q]) for q in val_q])
use_bm = VAR in ("E1", "E2")
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True); s.scale = torch.nn.Parameter(torch.tensor(20.0)); s.beta = torch.nn.Parameter(torch.tensor(0.0))
    def forward(s, q, d, b):
        z = (b - b.mean()) / (b.std() + 1e-6)
        return s.sel(q, d) + s.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1) + (s.beta * z if use_bm else 0)
torch.manual_seed(0); m = M()
opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.scale], "lr": 1e-2}, {"params": [m.beta], "lr": 1e-2 if use_bm else 0.0}])
def feats(q): p = pool[q]; return QM[qpos[q]], DM[p], torch.tensor(BM[qpos[q]][p]).float()
def val():
    m.eval(); o = []
    for q in val_q:
        p = pool[q]
        with torch.no_grad(): s = m(*feats(q)).numpy()
        o.append(ndcg([p[i] for i in np.argsort(-s)], tr[q]))
    return float(np.mean(o))
best = 0; hist = []
for ep in range(1, EP + 1):
    m.train(); r = random.Random(ep); o = fit_q[:]; r.shuffle(o)
    for q in o:
        p = pool[q]; pos = [i for i, d in enumerate(p) if d in tr[q]]
        if not pos: continue
        lg = m(*feats(q)); loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    v = val(); hist.append(v); best = max(best, v)
print(f"{DS} {VAR}: MiniLM val {base:.4f} | best val {best:.4f} (ep {int(np.argmax(hist))+1}) | final {hist[-1]:.4f} | beta {m.beta.item():.2f} scale {m.scale.item():.1f}")
