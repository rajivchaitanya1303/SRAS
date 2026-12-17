"""Evaluate every method on the ORIGINAL 8-document reward-matrix pools.

These pools are the MiniLM top-8 neighbours of each question (see setup_data.py),
and are what the selectors were trained on. Including them shows where the
original Table I numbers came from. Questions whose source document is not in
the pool (15 of 747) are excluded for every method.

Usage: python run_reward_pool_eval.py --out results/reward_pool_eval.json
"""
import argparse, json, os, random, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_retrieval_eval as R  # noqa: E402
from sras.models.selector import load_selector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/reward_pool_eval.json")
    ap.add_argument("--cv-dir", default="models/cv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    class A: pass
    sc = R.Scorers(".", A())
    c = sc.minilm()
    fold_of = R.make_folds(len(sc.q_int), args.folds)
    cv = [load_selector(os.path.join(args.cv_dir, f"supervised_fold{f}.pt"), torch.device("cpu")).eval()
          for f in range(args.folds)]
    ckpts = {
        "supervised": "models/sras_selector_supervised.pt",
        "sras_ppo_base": "models/sras_selector_sras_ppo_base.pt",
        "sras_ppo_dar": "models/sras_selector_sras_ppo_dar.pt",
        "sras_ppo_journal": "models/sras_selector_sras_ppo_journal.pt",
        "sras_ppo_adb": "models/sras_selector_sras_ppo_adb.pt",
        "sras_ppo_qcc": "models/sras_selector_sras_ppo_qcc.pt",
    }
    sel = {k: load_selector(v, torch.device("cpu")).eval() for k, v in ckpts.items() if os.path.exists(v)}
    fns = {"random": sc.make("random"), "bm25": sc.make("bm25"), "dense_minilm": sc.make("dense_minilm")}
    ranks = {k: [] for k in list(fns) + list(sel) + ["supervised_cv"]}
    rng = random.Random(0)
    n = 0
    for i, x in enumerate(sc.qa):
        if x["question"] not in sc.reward:
            continue
        pool = [e["candidate_doc_id"] for e in sc.reward[x["question"]]]
        if x["doc_id"] not in pool:
            continue
        n += 1
        g = pool.index(x["doc_id"])
        d = c["docs"][[sc.gidx[p] for p in pool]]
        for k, fn in fns.items():
            ranks[k].append(R.rank_of_gold(np.asarray(fn("int", i, pool), float), g, rng))
        for k, m in sel.items():
            with torch.no_grad():
                s = m(c["q"]["int"][i], d).numpy()
            ranks[k].append(R.rank_of_gold(s, g, rng))
        with torch.no_grad():
            s = cv[fold_of[i]](c["q"]["int"][i], d).numpy()
        ranks["supervised_cv"].append(R.rank_of_gold(s, g, rng))
    out = {"n": n, "pool": "original 8-doc reward-matrix pool (MiniLM top-8), gold = source doc",
           "results": {k: R.summarise(v) for k, v in ranks.items()}}
    json.dump(out, open(args.out, "w"), indent=2)
    for k, v in out["results"].items():
        print(f"{k:22s} MRR {v['mrr']:.3f}  R@1 {v['r_at_1']:.3f}  R@3 {v['r_at_3']:.3f}")


if __name__ == "__main__":
    main()
