"""Embeds one text per object with BGE-M3 and writes vectors.fbin (row i = object i).

usage: embed_bge_m3.py <texts.txt.gz> <vectors.fbin> [--model BAAI/bge-m3] [--max_length 8192]
                       [--max_tokens 65536] [--batch 128] [--chunk 50000] [--work DIR]

<texts.txt.gz>: line i is the text of object i (the per-dataset scripts write it; texts hold no newlines).
Settings used for the paper: model BAAI/bge-m3, revision 5617a9f61b028005a4858fdac845db406aefb181;
dense output = CLS token of the last hidden state, L2-normalized, 1024 dimensions; fp16 inference;
texts longer than --max_length tokens are truncated (the count is reported). Requires a CUDA GPU,
torch and transformers.

Texts are embedded in chunks; within a chunk they are sorted by length and batched under a token
budget. Finished chunks are kept in --work (default: <vectors.fbin>.work/), so an interrupted run
resumes. Vectors recomputed on another GPU or software version differ from the released ones in the
last bits; neighbour orders are essentially unchanged.
"""
import argparse
import gzip
import json
import os
import time

import numpy as np

import common

ap = argparse.ArgumentParser()
ap.add_argument("texts"); ap.add_argument("out")
ap.add_argument("--model", default="BAAI/bge-m3")
ap.add_argument("--revision", default="5617a9f61b028005a4858fdac845db406aefb181")
ap.add_argument("--max_length", type=int, default=8192)
ap.add_argument("--max_tokens", type=int, default=65536)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--chunk", type=int, default=50000)
ap.add_argument("--work")
a = ap.parse_args()
work = common.makedirs(a.work or a.out + ".work")

with gzip.open(a.texts, "rt", encoding="utf-8") as f:
    texts = [line.rstrip("\n") for line in f]
n = len(texts)
print(f"{n} texts", flush=True)

import torch
from transformers import AutoModel, AutoTokenizer

local = os.path.isdir(a.model)
kw = {} if local else {"revision": a.revision}
tok = AutoTokenizer.from_pretrained(a.model, **kw)
model = AutoModel.from_pretrained(a.model, torch_dtype=torch.float16, **kw).cuda().eval()

stats_path = os.path.join(work, "stats.json")
stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {"truncated": 0, "embedded": 0}
t0 = time.time()
nchunks = (n + a.chunk - 1) // a.chunk
for c in range(nchunks):
    path = os.path.join(work, f"chunk_{c:05d}.npy")
    if os.path.exists(path):
        continue
    ctx = texts[c * a.chunk:(c + 1) * a.chunk]
    ntok = [len(x) for x in tok(ctx, truncation=False)["input_ids"]]
    stats["truncated"] += sum(t > a.max_length for t in ntok)
    perm = sorted(range(len(ctx)), key=lambda i: ntok[i])
    emb = np.zeros((len(ctx), model.config.hidden_size), np.float32)
    b = 0
    while b < len(perm):
        longest = min(ntok[perm[min(b + a.batch, len(perm)) - 1]], a.max_length)
        bs = max(1, min(a.batch, a.max_tokens // max(longest, 1)))
        idx = perm[b:b + bs]; b += bs
        enc = tok([ctx[i] for i in idx], padding=True, truncation=True, max_length=a.max_length, return_tensors="pt")
        with torch.no_grad():
            h = model(**{k: v.cuda() for k, v in enc.items()}).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1)
        emb[idx] = h.cpu().numpy()
    np.save(path + ".tmp.npy", emb); os.replace(path + ".tmp.npy", path)
    stats["embedded"] += len(ctx)
    json.dump(stats, open(stats_path, "w"))
    print(f"chunk {c + 1}/{nchunks}: {stats['embedded']} embedded, {stats['truncated']} truncated, "
          f"{time.time() - t0:.0f} s", flush=True)

dim = np.load(os.path.join(work, "chunk_00000.npy"), mmap_mode="r").shape[1]
with open(a.out, "wb") as f:
    np.array([n, dim], np.uint32).tofile(f)
    for c in range(nchunks):
        np.load(os.path.join(work, f"chunk_{c:05d}.npy")).astype(np.float32).tofile(f)
print(f"wrote {a.out}: {n} x {dim}; {stats['truncated']} texts truncated to {a.max_length} tokens", flush=True)
