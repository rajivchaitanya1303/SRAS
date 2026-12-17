import os, sys, json, random, glob, pickle, numpy as np, torch
VAR = sys.argv[1]; SEEDS = [int(x) for x in sys.argv[2:]]; EP = 20
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H)); sys.path.insert(0, ROOT)
from sras.models.selector import CrossAttentionSelector
torch.set_num_threads(2); DATA = "data"
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
te = {}
for l in list(open(f"{H}/{DATA}/qrels/test.tsv"))[1:]:
    q, d, s = l.strip().split("\t")
    if int(s) > 0: te.setdefault(q, set()).add(cpos[d])
S = pickle.load(open(f"{H}/ce_scores.pkl", "rb")); test_q = list(te); train_q = [q for q in S if q not in te]
def ld(k): return np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/{DATA}/emb_{k}/d*.npy"))]), np.load(f"{H}/{DATA}/emb_{k}/queries.npy")
E = {k: ld(k) for k in ["minilm", "bge", "e5"]}; BM = np.load(f"{H}/{DATA}/bm25_scores.npy")
DM, QM = torch.tensor(E["minilm"][0]).float(), torch.tensor(E["minilm"][1]).float()
z = lambda x: (x - x.mean()) / (x.std() + 1e-6)
F = {}
for q in S:
    p, ce = S[q]; i = qpos[q]
    f = {"minilm": z(E["minilm"][0][p] @ E["minilm"][1][i]), "bge": z(E["bge"][0][p] @ E["bge"][1][i]), "e5": z(E["e5"][0][p] @ E["e5"][1][i]), "bm25": z(BM[i][p]), "ce": z(np.asarray(ce))}
    f["f4"] = z(f["minilm"] + f["bge"] + f["e5"] + f["bm25"]); f["two"] = f["minilm"] + f["bm25"]; f["teacher"] = f["ce"] + f["f4"]; F[q] = f
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
def score_ref(name): return np.array([ndcg([S[q][0][j] for j in np.argsort(-F[q][name])], te[q]) for q in test_q])
refs = {k: score_ref(k) for k in ["minilm", "bge", "e5", "bm25", "ce", "two", "f4", "teacher"]}
np.savez(f"{H}/distill_refs.npz", **refs); print("test nDCG@10 on the shared pool:", {k: round(float(v.mean()), 4) for k, v in refs.items()}, flush=True)
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.w = torch.nn.Parameter(torch.ones(2)); s.alpha = torch.nn.Parameter(torch.tensor(0.3)); s.sel = CrossAttentionSelector(384, 256, 0.1, True, True)
    def forward(s, q):
        p = S[q][0]; out = s.w[0] * torch.tensor(F[q]["minilm"]).float() + s.w[1] * torch.tensor(F[q]["bm25"]).float()
        return out + s.alpha * s.sel(QM[qpos[q]], DM[p]) if VAR == "S2" else out
def kl(m, q):
    t = torch.tensor(F[q]["teacher"]).float(); return torch.nn.functional.kl_div(torch.log_softmax(m(q), 0), torch.softmax(t, 0), reduction="sum")
rng = np.random.default_rng(0); n = len(test_q); idx = rng.integers(0, n, (5000, n)); ci = lambda x: [round(float(np.percentile(x[idx].mean(1), p)), 4) for p in (2.5, 97.5)]
for seed in SEEDS:
    out = f"{H}/results/distill_{VAR}_s{seed}.json"
    if os.path.exists(out): continue
    qs = train_q[:]; random.Random(seed).shuffle(qs); nv = int(0.15 * len(qs)); val_q, fit_q = qs[:nv], qs[nv:]
    torch.manual_seed(seed); m = M()
    params = [{"params": [m.w], "lr": 1e-2}]
    if VAR == "S2": params += [{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4}, {"params": [m.alpha], "lr": 1e-3}]
    opt = torch.optim.Adam(params); best, bst, bep = 1e9, None, 0
    for ep in range(1, EP + 1):
        torch.manual_seed(1000 * (seed + 1) + ep); m.train(); r = random.Random(ep + 100 * seed); o = fit_q[:]; r.shuffle(o)
        for q in o:
            loss = kl(m, q); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad(): v = float(np.mean([kl(m, q).item() for q in val_q]))
        if v < best: best, bep, bst = v, ep, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst); m.eval()
    with torch.no_grad(): t = np.array([ndcg([S[q][0][j] for j in np.argsort(-m(q).numpy())], te[q]) for q in test_q])
    np.save(f"{H}/perq_distill_{VAR}_s{seed}.npy", t); d = t - refs["two"]
    res = dict(seed=seed, best_epoch=bep, val_kl=best, ndcg10=float(t.mean()), minus_two=float(d.mean()), ci=ci(d), w=[round(float(x), 2) for x in m.w]); json.dump(res, open(out, "w")); print(VAR, res, flush=True)
