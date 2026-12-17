"""Resumable embedding. usage: embed.py MODEL_KEY [budget_s]"""
import os, sys, json, time, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(H))
DATA = os.environ.get("DATA","data"); key = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150
cfg = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
       "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
       "e5": ("intfloat/e5-small-v2", "query: ", "passage: ")}[key]
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2)
m = SentenceTransformer(cfg[0], device="cpu", cache_folder=os.path.join(ROOT, "data/hf_cache")); m.max_seq_length = 256
corpus = [json.loads(l) for l in open(f"{H}/{DATA}/corpus.jsonl")]
queries = [json.loads(l) for l in open(f"{H}/{DATA}/queries.jsonl")]
norm = key != "minilm"
t0 = time.time(); C = 256; os.makedirs(f"{H}/{DATA}/emb_{key}", exist_ok=True)
for s in range(0, len(corpus), C):
    p = f"{H}/{DATA}/emb_{key}/d{s:05d}.npy"
    if os.path.exists(p): continue
    if time.time() - t0 > budget: print("PARTIAL", s); sys.exit(3)
    t = [cfg[2] + (d.get("title", "") + ". " + d["text"]).strip() for d in corpus[s:s + C]]
    np.save(p, m.encode(t, batch_size=32, normalize_embeddings=norm, show_progress_bar=False))
q = m.encode([cfg[1] + x["text"] for x in queries], batch_size=64, normalize_embeddings=norm, show_progress_bar=False)
np.save(f"{H}/{DATA}/emb_{key}/queries.npy", q); print("DONE", key, time.time() - t0)
