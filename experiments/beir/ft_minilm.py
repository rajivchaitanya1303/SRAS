import os, sys, json, random, time, glob, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H))
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2)
corpus = [json.loads(l) for l in open(f"{H}/data/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/data/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def qrels(f):
    r = {}
    for l in list(open(f))[1:]:
        q, d, s = l.strip().split("\t")
        if int(s) > 0: r.setdefault(q, set()).add(cpos[d])
    return r
tr, te = qrels(f"{H}/data/qrels/train.tsv"), qrels(f"{H}/data/qrels/test.tsv")
tq = list(tr); random.Random(0).shuffle(tq); nv = int(0.15 * len(tq)); fit_q = tq[nv:]
pairs = [(q, d) for q in fit_q for d in sorted(tr[q])]; random.Random(0).shuffle(pairs)
txt = lambda i: (corpus[i].get("title", "") + ". " + corpus[i]["text"]).strip()
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", cache_folder=os.path.join(ROOT, "data/hf_cache")); m.max_seq_length = 128
CK = f"{H}/ft_state.pt"; step0 = 0
opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
if os.path.exists(CK):
    st = torch.load(CK, weights_only=False); m.load_state_dict(st["m"]); opt.load_state_dict(st["o"]); step0 = st["step"]
B = 16; nsteps = len(pairs) // B; t0 = time.time(); print("steps", nsteps, "resume", step0, flush=True)
def enc(texts):
    f = m.tokenize(texts); out = m(f)["sentence_embedding"]; return torch.nn.functional.normalize(out, dim=-1)
m.train()
for s in range(step0, nsteps):
    m.train()
    b = pairs[s * B:(s + 1) * B]
    q = enc([queries[qpos[x]]["text"] for x, _ in b]); d = enc([txt(y) for _, y in b])
    sim = q @ d.T * 20; loss = torch.nn.functional.cross_entropy(sim, torch.arange(len(b)))
    opt.zero_grad(); loss.backward(); opt.step()
    if (s + 1) % 5 == 0: torch.save({"m": m.state_dict(), "o": opt.state_dict(), "step": s + 1}, CK)
    if time.time() - t0 > 140 and s + 1 < nsteps: torch.save({"m": m.state_dict(), "o": opt.state_dict(), "step": s + 1}, CK); print("PAUSED", s + 1, flush=True); sys.exit(3)
torch.save({"m": m.state_dict(), "o": opt.state_dict(), "step": nsteps}, CK) if step0 < nsteps else None
print("TRAINED", nsteps, flush=True)
m.eval(); m.max_seq_length = 256; os.makedirs(f"{H}/data/emb_ft", exist_ok=True)
for s0 in range(0, len(corpus), 256):
    p = f"{H}/data/emb_ft/d{s0:05d}.npy"
    if os.path.exists(p): continue
    if time.time() - t0 > 150: print("ENC_PAUSED", s0, flush=True); sys.exit(3)
    np.save(p, m.encode([txt(i) for i in range(s0, min(s0 + 256, len(corpus)))], batch_size=32, normalize_embeddings=True, show_progress_bar=False))
Q = m.encode([x["text"] for x in queries], batch_size=64, normalize_embeddings=True); D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{H}/data/emb_ft/d*.npy"))])
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
t = np.array([ndcg(list(np.argsort(-(D @ Q[qpos[q]]))[:10]), te[q]) for q in te])
import pickle; mini = pickle.load(open(f"{H}/cache_scifact.pkl", "rb"))["minilm"][:, 0]; d = t - mini
rng = np.random.default_rng(0); idx = rng.integers(0, len(t), (5000, len(t))); ci = [float(np.percentile(d[idx].mean(1), p)) for p in (2.5, 97.5)]
json.dump(dict(ndcg10=float(t.mean()), d_vs_minilm=float(d.mean()), d_ci=ci), open(f"{H}/results/ft_minilm_scifact.json", "w")); print("FT-MiniLM nDCG@10", t.mean(), "vs MiniLM", d.mean(), ci)
