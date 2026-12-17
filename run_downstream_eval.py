"""Downstream answer quality (relaxed F1 / EM) on the SAME pools as run_retrieval_eval.py.

Every method gets the identical pool (gold passage + N-1 distractors), selects its
top-k, and the same frozen Flan-T5-base generator answers. Resumable: predictions
are appended to a JSONL file, so it can be run repeatedly under a time budget.

  python run_downstream_eval.py --split squad --methods bm25 dense_minilm e5_small supervised sras_ppo_journal random \
         --budget-s 150
  python run_downstream_eval.py --summarise
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_retrieval_eval as R  # noqa: E402
from sras.generator.interface import GeneratorInterface  # noqa: E402
from sras.rl.rewards import relaxed_f1, exact_match  # noqa: E402

CKPT = {
    "supervised": "models/sras_selector_supervised.pt",
    "sras_ppo_base": "models/sras_selector_sras_ppo_base.pt",
    "sras_ppo_dar": "models/sras_selector_sras_ppo_dar.pt",
    "sras_ppo_journal": "models/sras_selector_sras_ppo_journal.pt",
}


def short_gold(text, max_tokens=20):
    import re
    m = re.search(r"[.?!]", text)
    s = text[: m.start() + 1].strip() if m else text.strip()
    t = s.split()
    return " ".join(t[:max_tokens]) if len(t) > max_tokens else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["squad", "internal"], default="squad")
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense_minilm"])
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--pool-seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="limit to first n questions (0 = all)")
    ap.add_argument("--budget-s", type=float, default=150)
    ap.add_argument("--out", default="results/downstream_eval.jsonl")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.summarise:
        rows = [json.loads(l) for l in open(args.out)]
        by = {}
        for r in rows:
            by.setdefault((r["split"], r["method"]), []).append(r)
        rng = np.random.default_rng(0)
        out = {}
        for (sp, m), rs in sorted(by.items()):
            f1 = np.array([x["f1"] for x in rs]); em = np.array([x["em"] for x in rs])
            idx = rng.integers(0, len(f1), (2000, len(f1))); b = f1[idx].mean(1)
            out[f"{sp}/{m}"] = dict(n=len(f1), f1=float(f1.mean()), f1_ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                                    em=float(em.mean()), hit=float(np.mean([x["hit"] for x in rs])))
            print(sp, m, out[f"{sp}/{m}"])
        json.dump(out, open("results/downstream_eval_summary.json", "w"), indent=2)
        return

    class A: pass
    sc = R.Scorers(".", A())
    gen = GeneratorInterface("google/flan-t5-base", torch.device("cpu"), 512, 128)
    if args.split == "squad":
        qs, gold_ids, golds, universe, split = sc.q_sq, [x["context_doc_id"] for x in sc.squad], [x["answer"] for x in sc.squad], sc.int_ids, "sq"
    else:
        qs, gold_ids, universe, split = sc.q_int, [x["doc_id"] for x in sc.qa], sc.int_ids, "int"
        golds = [short_gold(x["answer"]) for x in sc.qa]
    n = args.n or len(qs)
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l); done.add((r["split"], r["method"], r["i"]))
    fns = {}
    for m in args.methods:
        fns[m] = sc.selector(CKPT[m]) if m in CKPT else sc.make(m)
    t_end = time.time() + args.budget_s
    remaining = 0
    with open(args.out, "a") as fh:
        for m in args.methods:
            for i in range(n):
                if (args.split, m, i) in done:
                    continue
                if time.time() > t_end:
                    remaining += 1
                    continue
                rng = random.Random(hash((args.pool_seed, args.pool, i)) & 0xFFFFFFFF)
                pool = R.build_pool(rng, gold_ids[i], universe if args.split == "internal" else sc.int_ids, args.pool)
                s = np.asarray(fns[m](split, i, pool), float)
                top = [pool[j] for j in np.argsort(-s)[:3]]
                pred = gen.generate(qs[i], [sc.texts[d] for d in top])
                fh.write(json.dumps(dict(split=args.split, method=m, i=i, pred=pred, gold=golds[i],
                                         f1=relaxed_f1(pred, golds[i]), em=exact_match(pred, golds[i]),
                                         hit=int(gold_ids[i] in top))) + "\n")
                fh.flush()
    print(f"remaining generations: {remaining}")


if __name__ == "__main__":
    main()
