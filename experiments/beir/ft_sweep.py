import os, sys, json, random, time, glob, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H))
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2); T0 = time.time(); BUD = 140
corpus = [json.loads(l) for l in open(f"{H}/data/corpus.jsonl")]; cpos = {d["_id"]: i for i, d in enumerate(corpus)}
queries = [json.loads(l) for l in open(f"{H}/data/queries.jsonl")]; qpos = {q["_id"]: i for i, q in enumerate(queries)}
def qrels(f):
    r = {}
    for l in list(open(f))[1:]:
        q, d, s = l.strip().split("\t")
        if int(s) > 0: r.setdefault(q, set()).add(cpos[d])
    return r
tr = qrels(f"{H}/data/qrels/train.tsv")
tq = list(tr); random.Random(0).shuffle(tq); nv = int(0.15 * len(tq)); val_q, fit_q = tq[:nv], tq[nv:]
pairs = [(q, d) for q in fit_q for d in sorted(tr[q])]
txt = lambda i: (corpus[i].get("title", "") + ". " + corpus[i]["text"]).strip()
B = 16; NS = len(pairs) // B; W = f"{H}/ft2"; os.makedirs(W, exist_ok=True)
def newm():
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", cache_folder=os.path.join(ROOT, "data/hf_cache")); return m
def enc_t(m, texts): return torch.nn.functional.normalize(m(m.tokenize(texts))["sentence_embedding"], dim=-1)
def ndcg(rank, rel):
    g = [1.0 if d in rel else 0.0 for d in rank[:10]]; return sum(x / np.log2(i + 2) for i, x in enumerate(g)) / sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
def over(): return time.time() - T0 > BUD
for lr in [2e-5, 5e-5]:
    for ep in [1, 2, 3]:
        tag = f"{lr:g}_e{ep}"
        if os.path.exists(f"{W}/val_{tag}.json"): continue
        endp = f"{W}/end_{tag}.pt"
        if not os.path.exists(endp):  # train this epoch
            m = newm(); m.max_seq_length = 128; opt = torch.optim.AdamW(m.parameters(), lr=lr)
            prev = f"{W}/end_{lr:g}_e{ep-1}.pt"; part = f"{W}/part_{lr:g}_e{ep}.pt"; step0 = 0
            if os.path.exists(part): st = torch.load(part, weights_only=False); m.load_state_dict(st["m"]); opt.load_state_dict(st["o"]); step0 = st["step"]
            elif ep > 1: st = torch.load(prev, weights_only=False); m.load_state_dict(st["m"]); opt.load_state_dict(st["o"])
            ps = pairs[:]; random.Random(ep).shuffle(ps); m.train()
            for s in range(step0, NS):
                b = ps[s * B:(s + 1) * B]
                q = enc_t(m, [queries[qpos[x]]["text"] for x, _ in b]); d = enc_t(m, [txt(y) for _, y in b])
                loss = torch.nn.functional.cross_entropy(q @ d.T * 20, torch.arange(len(b))); opt.zero_grad(); loss.backward(); opt.step()
                if over() and s + 1 < NS: torch.save({"m": m.state_dict(), "o": opt.state_dict(), "step": s + 1}, part); print("TRAIN_PAUSED", tag, s + 1, flush=True); sys.exit(3)
            torch.save({"m": m.state_dict(), "o": opt.state_dict()}, endp); print("EPOCH_DONE", tag, flush=True)
            if over(): sys.exit(3)
        m = newm(); st = torch.load(endp, weights_only=False); m.load_state_dict(st["m"]); m.eval(); m.max_seq_length = 256
        ed = f"{W}/emb_{tag}"; os.makedirs(ed, exist_ok=True)
        for s0 in range(0, len(corpus), 256):
            p = f"{ed}/d{s0:05d}.npy"
            if os.path.exists(p): continue
            if over(): print("ENC_PAUSED", tag, s0, flush=True); sys.exit(3)
            np.save(p, m.encode([txt(i) for i in range(s0, min(s0 + 256, len(corpus)))], batch_size=32, normalize_embeddings=True, show_progress_bar=False))
        np.save(f"{ed}/queries.npy", m.encode([x["text"] for x in queries], batch_size=64, normalize_embeddings=True))
        D = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{ed}/d*.npy"))]); Q = np.load(f"{ed}/queries.npy")
        v = float(np.mean([ndcg(list(np.argsort(-(D @ Q[qpos[q]]))[:10]), tr[q]) for q in val_q]))
        json.dump({"val_ndcg10": v}, open(f"{W}/val_{tag}.json", "w")); print("VAL", tag, round(v, 4), flush=True)
        if over(): sys.exit(3)
print("ALL_DONE")
