"""Held-out evaluation of the selector on the internal corpus. Usage: python experiments/heldout_internal/run_heldout.py --fold K [--epochs 20]"""
import argparse, json, os, random, sys, time
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import run_retrieval_eval as R
from sras.baselines.bm25_selector import _tokenize
from sras.models.selector import CrossAttentionSelector

class Resid(torch.nn.Module):
    def __init__(self, residual=True):
        super().__init__()
        self.sel = CrossAttentionSelector(384, 256, 0.1, True, True)
        self.residual = residual
        self.scale = torch.nn.Parameter(torch.tensor(20.0))
    def forward(self, q, d):
        s = self.sel(q, d)
        if self.residual:
            s = s + self.scale * torch.nn.functional.cosine_similarity(q.unsqueeze(0), d, dim=-1)
        return s

def category_pool(rng, gold, cats, by_cat, n):
    same = [d for d in by_cat[cats[gold]] if d != gold]
    pool = rng.sample(same, min(n - 1, len(same)))
    if len(pool) < n - 1:
        rest = [d for d in cats if d != gold and d not in pool]
        pool += rng.sample(rest, n - 1 - len(pool))
    pool.append(gold); rng.shuffle(pool); return pool

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    class A: pass
    sc = R.Scorers(ROOT, A())
    c = sc.minilm()
    ids = sc.int_ids
    cats = {d["id"]: d["category"] for d in sc.corpus}
    by_cat = {}
    for d, k in cats.items(): by_cat.setdefault(k, []).append(d)
    gold = [x["doc_id"] for x in sc.qa]
    folds = R.make_folds(len(gold), 5)
    tr = [i for i in range(len(gold)) if folds[i] != a.fold]
    te = [i for i in range(len(gold)) if folds[i] == a.fold]
    torch.set_num_threads(2)

    models = {}
    for name, resid in [("sras_s", False), ("sras_r", True)]:
        torch.manual_seed(0); m = Resid(resid)
        opt = torch.optim.Adam([{"params": m.sel.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
                                {"params": [m.scale], "lr": 1e-2}])
        t0 = time.time()
        for ep in range(a.epochs):
            rnd = random.Random(ep); order = tr[:]; rnd.shuffle(order); tot = 0
            m.train()
            for i in order:
                pool = (R.build_pool(rnd, gold[i], ids, a.n) if rnd.random() < 0.5
                        else category_pool(rnd, gold[i], cats, by_cat, a.n))
                lg = m(c["q"]["int"][i], c["docs"][[sc.gidx[x] for x in pool]]).unsqueeze(0)
                loss = torch.nn.functional.cross_entropy(lg, torch.tensor([pool.index(gold[i])]))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item()
            print(f"[{name}] fold{a.fold} ep{ep+1} loss {tot/len(order):.4f} t={time.time()-t0:.0f}s scale={m.scale.item():.1f}", flush=True)
        models[name] = m.eval()

    bm = sc.bm25_scores(); mini = sc.make("dense_minilm")
    base = {k: sc.make(k) for k in ["random", "bm25", "dense_minilm", "bge_small", "e5_small"]}
    def rrf(split, i, pool):
        s1 = base["bm25"](split, i, pool); s2 = base["dense_minilm"](split, i, pool)
        r1 = (-s1).argsort().argsort(); r2 = (-s2).argsort().argsort()
        return 1 / (60 + r1) + 1 / (60 + r2)
    def tr_score(m):
        def f(split, i, pool):
            with torch.no_grad(): return m(c["q"][split][i], c["docs"][[sc.gidx[x] for x in pool]]).numpy()
        return f
    meths = dict(base); meths["rrf_bm25_minilm"] = rrf
    meths["sras_s"] = tr_score(models["sras_s"]); meths["sras_r"] = tr_score(models["sras_r"])

    out = {m: {} for m in meths}
    for ptype in ["uniform", "category"]:
        for seed in [0, 1, 2]:
            for i in te:
                rng = random.Random(10_000 * seed + i + (7 if ptype == "category" else 0))
                pool = (R.build_pool(rng, gold[i], ids, a.n) if ptype == "uniform"
                        else category_pool(rng, gold[i], cats, by_cat, a.n))
                gp = pool.index(gold[i])
                for m, f in meths.items():
                    rr = R.rank_of_gold(f("int", i, pool), gp, random.Random(i * 7 + seed))
                    out[m].setdefault(f"{ptype}|{seed}", {})[str(i)] = rr
    json.dump(out, open(f"experiments/heldout_internal/results/ranks_fold{a.fold}.json", "w"))
    print("done fold", a.fold)
main()
