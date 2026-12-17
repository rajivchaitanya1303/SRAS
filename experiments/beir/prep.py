import os, json, sys
from huggingface_hub import hf_hub_download
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
for f in ["corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv"]:
    p = hf_hub_download("mteb/scifact", f, repo_type="dataset", local_dir=D); print(p)
