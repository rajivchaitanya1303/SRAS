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
D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_minilm/d*.npy"))]); Q = np.load(f"{H}/{DATA}/emb_minilm/queries.npy")
DM, QM = torch.tensor(D).float(), torch.tensor(Q).float()
top = {q: list(np.argsort(-(D @ Q[qpos[q]]))[:30]) for q in tr}
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
tq = list(tr); random.Random(0).shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
base = np.mean([ndcg(top[q], tr[q]) for q in val_q])
gated = VAR in ("V2", "V3"); natural = VAR != "V0"; lr = 3e-5 if VAR == "V3" else 1e-4
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True); s.scale = torch.nn.Parameter(torch.tensor(20.0)); s.alpha = torch.nn.Parameter(torch.tensor(0.0 if gated else 1.0))
    def forward(s, q, d): return s.alpha * s.sel(q, d) + s.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1)
torch.manual_seed(0); m = M()
opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": lr, "weight_decay": 1e-4}, {"params": [m.scale], "lr": 1e-2}, {"params": [m.alpha], "lr": 1e-2 if gated else 0.0}])
def val():
    m.eval(); o = []
    for q in val_q:
        p = top[q]
        with torch.no_grad(): s = m(QM[qpos[q]], DM[p]).numpy()
        o.append(ndcg([p[i] for i in np.argsort(-s)], tr[q]))
    return float(np.mean(o))
print(f"{DS} {VAR} MiniLM val {base:.4f} (fit {len(fit_q)}, val {len(val_q)})", flush=True)
t0 = time.time()
for ep in range(1, EP + 1):
    m.train(); r = random.Random(ep); o = fit_q[:]; r.shuffle(o); n = 0
    for q in o:
        p = top[q] if natural else top[q] + [d for d in tr[q] if d not in top[q]]
        pos = [i for i, d in enumerate(p) if d in tr[q]]
        if not pos: continue
        lg = m(QM[qpos[q]], DM[p]); loss = -(torch.logsumexp(lg[pos], 0) - torch.logsumexp(lg, 0))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); n += 1
    print(f"  ep{ep} val {val():.4f} scale {m.scale.item():.1f} alpha {m.alpha.item():.2f} t={time.time()-t0:.0f}s", flush=True)
    if time.time() - t0 > 140: print("  stopped on time budget"); break
