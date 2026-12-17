"""Unified, generator-free retrieval evaluation for SRAS.

Why this script exists
----------------------
The earlier Table I compared methods on different pools:
the neural selectors and the "oracle" were scored on the 8-document
reward-matrix pools (which contain the gold document), while the baselines were
scored on random 30-document pools that almost never contain it. On SQuAD the
BM25/dense baselines silently dropped the SQuAD passage because their index only
covers the internal corpus. This script fixes both problems:

  * ONE pool builder for every method (same pool for the same question/seed).
  * The gold document is ALWAYS in the pool.
  * Gold = the document each question was generated from (generated_qa_pairs.json,
    field ``doc_id``), which does not depend on the reward matrix.
  * Every method is scored through a single ``score(question_idx, pool)`` interface.
  * MRR is defined over the full pool ranking; R@1, R@3 and MRR@3 are reported too.
  * 95% bootstrap CIs over questions.
  * Supervised selector can be trained/evaluated with K-fold cross-validation so
    that every question is scored by a model that never trained on it.

No generator is run, so this finishes in minutes on CPU. Downstream F1 is handled
by evaluate.py and run_downstream_eval.py.

Usage
-----
  python run_retrieval_eval.py --out results/retrieval_eval.json
  python run_retrieval_eval.py --cv-supervised --pool-sizes 8 10 30 50 --pool-seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sras.baselines.bm25_selector import _tokenize  # noqa: E402
from sras.models.selector import CrossAttentionSelector, load_selector  # noqa: E402

DEVICE = torch.device("cpu")


# ───────────────────────────── data ─────────────────────────────────────────
def load_data(root: str):
    corpus = json.load(open(os.path.join(root, "data/flat_corpus.json"), encoding="utf-8"))
    squad_ctx = json.load(open(os.path.join(root, "data/squad_contexts.json"), encoding="utf-8"))
    qa = json.load(open(os.path.join(root, "data/generated_qa_pairs.json"), encoding="utf-8"))
    squad = json.load(open(os.path.join(root, "data/squad_eval_pairs.json"), encoding="utf-8"))
    reward = json.load(open(os.path.join(root, "data/reward_matrix.json"), encoding="utf-8"))
    return corpus, squad_ctx, qa, squad, reward


def load_emb(path: str) -> torch.Tensor:
    e = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(e, dict) and "embeddings" in e:
        e = e["embeddings"]
    return e.float()


# ───────────────────────────── metrics ──────────────────────────────────────
def rank_of_gold(scores: np.ndarray, gold_pos: int, rng: random.Random) -> int:
    """1-based rank of the gold document; ties broken uniformly at random."""
    s = scores + np.random.default_rng(rng.getrandbits(32)).random(len(scores)) * 1e-9
    return int((s > s[gold_pos]).sum()) + 1


def summarise(ranks: Sequence[int], k: int = 3, n_boot: int = 2000, seed: int = 0) -> Dict:
    r = np.asarray(ranks, dtype=float)
    mrr = 1.0 / r
    r1 = (r <= 1).astype(float)
    rk = (r <= k).astype(float)
    mrrk = np.where(r <= k, 1.0 / r, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n_boot, len(r)))

    def ci(x):
        b = x[idx].mean(axis=1)
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    return {
        "n": int(len(r)),
        "mrr": float(mrr.mean()), "mrr_ci": ci(mrr),
        "r_at_1": float(r1.mean()), "r_at_1_ci": ci(r1),
        f"r_at_{k}": float(rk.mean()), f"r_at_{k}_ci": ci(rk),
        f"mrr_at_{k}": float(mrrk.mean()),
    }


# ───────────────────────────── pools ────────────────────────────────────────
def build_pool(rng: random.Random, gold_id: str, universe: List[str], n: int) -> List[str]:
    """Gold document + (n-1) uniformly sampled distractors, shuffled."""
    others = [d for d in universe if d != gold_id]
    pool = rng.sample(others, n - 1) + [gold_id]
    rng.shuffle(pool)
    return pool


# ───────────────────────────── scorers ──────────────────────────────────────
class Scorers:
    """Each scorer returns a score vector aligned with the pool it is given."""

    def __init__(self, root: str, args):
        self.root = root
        self.args = args
        self.corpus, self.squad_ctx, self.qa, self.squad, self.reward = load_data(root)
        self.int_ids = [d["id"] for d in self.corpus]
        self.sq_ids = [d["id"] for d in self.squad_ctx]
        self.texts = {d["id"]: d["text"] for d in self.corpus}
        self.texts.update({d["id"]: d["text"] for d in self.squad_ctx})
        self.all_ids = self.int_ids + self.sq_ids
        self.gidx = {d: i for i, d in enumerate(self.all_ids)}
        self.q_int = [x["question"] for x in self.qa]
        self.q_sq = [x["question"] for x in self.squad]
        self._cache: Dict[str, Dict] = {}

    # --- embeddings -----------------------------------------------------
    def _st(self, name):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name, device="cpu", cache_folder=os.path.join(self.root, "data/hf_cache"))

    def minilm(self):
        if "minilm" not in self._cache:
            m = self._st("sentence-transformers/all-MiniLM-L6-v2")
            docs = torch.cat([load_emb(os.path.join(self.root, "data/doc_embeddings.pt")),
                              load_emb(os.path.join(self.root, "data/squad_doc_embeddings.pt"))])
            qi = m.encode(self.q_int, convert_to_tensor=True, normalize_embeddings=False).cpu().float()
            qs = m.encode(self.q_sq, convert_to_tensor=True, normalize_embeddings=False).cpu().float()
            self._cache["minilm"] = dict(docs=docs, q={"int": qi, "sq": qs})
        return self._cache["minilm"]

    def prefixed(self, key, name, qpre, dpre):
        cache_file = os.path.join(self.root, "data", f"retrieval_eval_cache_{key}.pt")
        if key not in self._cache and os.path.exists(cache_file):
            self._cache[key] = torch.load(cache_file, map_location="cpu", weights_only=False)
        if key not in self._cache:
            m = self._st(name)
            texts = [self.texts[d] for d in self.all_ids]
            docs = m.encode([dpre + t for t in texts], batch_size=32, convert_to_tensor=True,
                            normalize_embeddings=True, show_progress_bar=False).cpu().float()
            qi = m.encode([qpre + q for q in self.q_int], batch_size=64, convert_to_tensor=True,
                          normalize_embeddings=True).cpu().float()
            qs = m.encode([qpre + q for q in self.q_sq], batch_size=64, convert_to_tensor=True,
                          normalize_embeddings=True).cpu().float()
            self._cache[key] = dict(docs=docs, q={"int": qi, "sq": qs})
            torch.save(self._cache[key], cache_file)
        return self._cache[key]

    def bm25_scores(self):
        if "bm25" not in self._cache:
            from rank_bm25 import BM25Okapi
            idx = BM25Okapi([_tokenize(self.texts[d]) for d in self.all_ids])
            self._cache["bm25"] = {
                "int": [idx.get_scores(_tokenize(q)) for q in self.q_int],
                "sq": [idx.get_scores(_tokenize(q)) for q in self.q_sq],
            }
        return self._cache["bm25"]

    # --- interface ------------------------------------------------------
    def make(self, name: str) -> Callable[[str, int, List[str]], np.ndarray]:
        if name == "random":
            return lambda split, i, pool: np.random.default_rng(1000 * i + len(pool)).random(len(pool))
        if name == "bm25":
            bm = self.bm25_scores()
            return lambda split, i, pool: np.array([bm[split][i][self.gidx[d]] for d in pool])
        if name == "dense_minilm":
            c = self.minilm()
            def f(split, i, pool):
                d = c["docs"][[self.gidx[x] for x in pool]]
                return (d @ c["q"][split][i]).numpy()
            return f
        if name in ("bge_small", "e5_small"):
            cfg = {"bge_small": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
                   "e5_small": ("intfloat/e5-small-v2", "query: ", "passage: ")}[name]
            c = self.prefixed(name, *cfg)
            def f(split, i, pool):
                d = c["docs"][[self.gidx[x] for x in pool]]
                return (d @ c["q"][split][i]).numpy()
            return f
        raise KeyError(name)

    def selector(self, ckpt: str):
        model = load_selector(ckpt, DEVICE).eval()
        c = self.minilm()
        def f(split, i, pool):
            d = c["docs"][[self.gidx[x] for x in pool]]
            with torch.no_grad():
                return model(c["q"][split][i], d).numpy()
        return f


# ───────────────────────── supervised, K-fold CV ────────────────────────────
def make_folds(n: int, k: int, seed: int = 42) -> List[int]:
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    fold = [0] * n
    for pos, i in enumerate(idx):
        fold[i] = pos % k
    return fold


def train_supervised_fold(sc: Scorers, train_idx: List[int], epochs: int, seed: int, log=None,
                          partial: str = "", budget_s: float = 0.0):
    """Same objective/hparams as SupervisedTrainer (CE on argmax reward in the
    8-document reward-matrix pool; Adam 5e-5, wd 1e-4, clip 1.0), but with
    cached query embeddings and only the training fold's questions."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    c = sc.minilm()
    model = CrossAttentionSelector(384, 256, 0.1, True, True)
    opt = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()
    items = []
    for i in train_idx:
        cands = sc.reward[sc.q_int[i]]
        ids = [e["candidate_doc_id"] for e in cands]
        r = [e["reward"] for e in cands]
        items.append((i, [sc.gidx[d] for d in ids], int(np.argmax(r))))
    start = 0
    if partial and os.path.exists(partial):  # resumable: sandbox calls are time-limited
        st = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
        if log:
            log(f"    resuming at epoch {start}")
    t_end = time.time() + budget_s if budget_s else None
    for ep in range(start, epochs):
        rnd = random.Random(seed * 1000 + ep)  # per-epoch seed => resume is deterministic
        order = list(items)
        rnd.shuffle(order)
        model.train()
        tot = 0.0
        for i, gi, t in order:
            logits = model(c["q"]["int"][i], c["docs"][gi]).unsqueeze(0)
            loss = lossf(logits, torch.tensor([t]))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        if log and (ep + 1) % 25 == 0:
            log(f"    epoch {ep+1}/{epochs} loss {tot/len(items):.4f}")
        if partial and (ep + 1) % 5 == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, partial)
        if t_end and time.time() > t_end and ep + 1 < epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, partial)
            return None  # out of time budget; call again to continue
    if partial and os.path.exists(partial):
        os.replace(partial, partial + ".done")  # deletion may be blocked in synced folders
    return model.eval()


# ───────────────────────────── main ─────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default="results/retrieval_eval.json")
    ap.add_argument("--pool-sizes", type=int, nargs="+", default=[8, 10, 30, 50])
    ap.add_argument("--pool-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--headline-pool", type=int, default=30)
    ap.add_argument("--methods", nargs="+",
                    default=["random", "bm25", "dense_minilm", "bge_small", "e5_small"])
    ap.add_argument("--checkpoints", nargs="*", default=[
        "supervised=models/sras_selector_supervised.pt",
        "sras_ppo_base=models/sras_selector_sras_ppo_base.pt",
        "sras_ppo_dar=models/sras_selector_sras_ppo_dar.pt",
        "sras_ppo_journal=models/sras_selector_sras_ppo_journal.pt",
        "sras_ppo_adb=models/sras_selector_sras_ppo_adb.pt",
        "sras_ppo_qcc=models/sras_selector_sras_ppo_qcc.pt",
    ])
    ap.add_argument("--cv-supervised", action="store_true")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--cv-epochs", type=int, default=150)
    ap.add_argument("--cv-dir", default="models/cv")
    ap.add_argument("--cv-only-fold", type=int, nargs="*", default=None,
                    help="train only these folds then exit (for parallel/resumable runs)")
    ap.add_argument("--cv-budget-s", type=float, default=0.0,
                    help="stop training after this many seconds, save partial state, exit 3")
    ap.add_argument("--no-squad", action="store_true")
    ap.add_argument("--only", choices=["internal", "squad"], default=None)
    args = ap.parse_args()
    root = args.root
    os.chdir(root)

    def log(m):
        print(m, flush=True)

    sc = Scorers(root, args)
    scorers: Dict[str, Callable] = {}
    in_sample: Dict[str, bool] = {}
    for m in args.methods:
        scorers[m] = sc.make(m); in_sample[m] = False
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            scorers[name] = sc.selector(path)
            in_sample[name] = True  # trained on all 747 reward-matrix questions
        else:
            log(f"[skip] {name}: {path} not found")

    fold_models = None
    if args.cv_supervised:
        os.makedirs(args.cv_dir, exist_ok=True)
        fold_of = make_folds(len(sc.q_int), args.cv_folds)
        # questions with no reward-matrix entry cannot be trained on; they are still evaluated
        train_ok = [i for i in range(len(sc.q_int)) if sc.q_int[i] in sc.reward]
        fold_models = []
        todo = args.cv_only_fold if args.cv_only_fold is not None else list(range(args.cv_folds))
        train_only = args.cv_only_fold is not None
        for f in (todo if train_only else range(args.cv_folds)):
            p = os.path.join(args.cv_dir, f"supervised_fold{f}.pt")
            if os.path.exists(p):
                m = load_selector(p, DEVICE).eval()
            elif f in todo:
                tr = [i for i in train_ok if fold_of[i] != f]
                log(f"  training supervised fold {f}: {len(tr)} train questions")
                m = train_supervised_fold(sc, tr, args.cv_epochs, seed=42 + f, log=log,
                                          partial=p + ".partial", budget_s=args.cv_budget_s)
                if m is None:
                    log(f"  fold {f} not finished within budget; rerun to continue")
                    sys.exit(3)
                torch.save({"model_state_dict": m.state_dict(), "model_kwargs": m.get_init_kwargs()}, p)
            else:
                log(f"  fold {f} not trained yet (use --cv-only-fold)")
                sys.exit(4)
            fold_models.append(m)
        if train_only:
            log("  requested folds finished; exiting (rerun without --cv-only-fold to evaluate)")
            sys.exit(0)
        c = sc.minilm()
        def cv_scorer(split, i, pool):
            if split != "int":
                # SQuAD questions are never in any training fold: use the average of fold models
                s = 0
                for m in fold_models:
                    with torch.no_grad():
                        s = s + m(c["q"][split][i], c["docs"][[sc.gidx[x] for x in pool]]).numpy()
                return s / len(fold_models)
            m = fold_models[fold_of[i]]
            with torch.no_grad():
                return m(c["q"][split][i], c["docs"][[sc.gidx[x] for x in pool]]).numpy()
        scorers["supervised_cv"] = cv_scorer
        in_sample["supervised_cv"] = False

    results: Dict = {"protocol": {
        "gold": "source document of each generated question (data/generated_qa_pairs.json: doc_id); SQuAD passage for squad_eval",
        "pool": "gold + (N-1) uniform random distractors from the internal corpus, shuffled; identical for every method",
        "mrr": "mean reciprocal rank of gold over the FULL pool ranking",
        "pool_seeds": args.pool_seeds, "k": 3,
        "in_sample": in_sample,
    }, "internal": {}, "squad_eval": {}}

    for split, universe, questions, gold_ids in [
        ("int", sc.int_ids, sc.q_int, [x["doc_id"] for x in sc.qa]),
        ("sq", sc.sq_ids, sc.q_sq, [x["context_doc_id"] for x in sc.squad]),
    ]:
        if split == "sq" and args.no_squad:
            continue
        if args.only == "internal" and split == "sq" or args.only == "squad" and split == "int":
            continue
        key = "internal" if split == "int" else "squad_eval"
        # SQuAD pools: SQuAD gold passage + distractors from the INTERNAL corpus (as in the paper),
        # plus a harder variant with distractors drawn from other SQuAD passages.
        variants = [("default", universe if split == "int" else sc.int_ids)]
        if split == "sq":
            variants.append(("same_domain_distractors", sc.sq_ids))
        for vname, dist_universe in variants:
            for N in args.pool_sizes:
                cell = {}
                for name, fn in scorers.items():
                    all_ranks = []
                    for ps in args.pool_seeds:
                        for i, g in enumerate(gold_ids):
                            rng = random.Random(hash((ps, N, i)) & 0xFFFFFFFF)
                            u = dist_universe if split == "int" or vname == "default" else dist_universe
                            pool = build_pool(rng, g, u, N)
                            s = fn(split, i, pool)
                            all_ranks.append(rank_of_gold(np.asarray(s, dtype=float), pool.index(g), rng))
                    cell[name] = summarise(all_ranks)
                results[key].setdefault(vname, {})[str(N)] = cell
                hd = cell
                log(f"[{key}/{vname}] N={N}: " + "  ".join(
                    f"{n}: MRR {v['mrr']:.3f} R@3 {v['r_at_3']:.3f}" for n, v in hd.items()))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    log(f"saved {args.out}")


if __name__ == "__main__":
    main()
