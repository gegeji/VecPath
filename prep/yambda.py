"""Builds the Yambda dataset (track-transition network + official audio embeddings) in the released text format.

Source: Yambda-5B, Hugging Face dataset yandex/yambda, https://huggingface.co/datasets/yandex/yambda
Raw files used (paths inside the dataset repository):
  sequential/5b/listens.parquet   one row per user: uid, timestamp[], item_id[], is_organic[], ... (sorted by time;
                                  timestamps are in 5-second units)
  embeddings.parquet              item_id, embed, normalized_embed (128-d audio embedding, unit length)
License: Apache License 2.0 (dataset card and LICENSE file, Copyright 2025 YANDEX LLC). The dataset card adds:
"The Yambda dataset is published exclusively for scientific and research purposes."

Construction
1. Transitions. For every user, each pair of consecutive listens (a, b) counts as one transition a -> b when the two
   listens are at most 30 minutes apart (timestamp difference <= 360 units of 5 s) and a != b. Pairs never span two
   users. All listens are used (organic and recommended).
2. Transition probability. n(a, b) is the number of transitions a -> b, out(a) the total number of transitions out of a
   (over all pairs, before any filtering). A directed arc a -> b is kept when n(a, b) >= 2 (--min_count); its length is
   -ln(n(a, b) / out(a)). Probabilities are not renormalised after the filter.
3. Undirected network. Vertices are the tracks that appear in at least one kept arc, numbered 0..N-1 in ascending
   item_id order. An edge {a, b} gets the smaller of its two directed lengths. An edge of length 0 (probability 1) is
   given length 0.001 so that all lengths are positive; this is applied after taking the minimum. The network keeps all
   vertices, not only its largest connected component.
4. Objects. The objects are the vertices of the largest connected component that have an official audio embedding,
   in ascending vertex order (equivalently ascending item_id). Every object sits on its own vertex.
5. Vectors. Row i of vectors.fbin is the official normalized_embed of object i, cast from float64 to float32.

Outputs in <out_dir>:
  edges.tsv.gz    "# vertices: N", then "u<TAB>v<TAB>w" with u < v
  objects.tsv.gz  "vertex<TAB>item_id", one line per object
  vectors.fbin    u32 n, u32 128, float32 rows
Queries and scale.txt are published with the data and are not produced here.

usage: python yambda.py <listens.parquet> <embeddings.parquet> <out_dir> [--min_count 2] [--gap_seconds 1800]
Dependencies: numpy, scipy, pyarrow. Needs about 70 GB of memory (4 billion transitions are sorted in memory).
"""
import argparse
import os
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import common

T0 = time.time()


def log(*msg):
    print(f"[{time.time() - T0:7.1f}s]", *msg, flush=True)


def count_transitions(listens_path, gap_seconds):
    """Returns the distinct directed transitions (src, dst) with their counts, sorted by (src, dst)."""
    gap_units = gap_seconds // 5  # timestamps are in 5-second units
    keys = []
    for batch in pq.ParquetFile(listens_path).iter_batches(batch_size=20000, columns=["timestamp", "item_id"]):
        items = batch.column("item_id")
        lengths = pc.list_value_length(items).to_numpy(zero_copy_only=False).astype(np.int64)
        item = items.flatten().to_numpy().astype(np.uint64)
        ts = batch.column("timestamp").flatten().to_numpy().astype(np.int64)
        if len(item) < 2:
            continue
        ok = np.ones(len(item) - 1, bool)  # ok[i] refers to the pair (listen i, listen i + 1)
        user_start = np.cumsum(lengths)[:-1]
        user_start = user_start[(user_start > 0) & (user_start < len(item))]
        ok[user_start - 1] = False  # no pair across two users
        ok &= (ts[1:] - ts[:-1] <= gap_units) & (item[1:] != item[:-1])
        keys.append((item[:-1][ok] << np.uint64(32)) | item[1:][ok])
    keys = np.concatenate(keys)
    log("transitions", len(keys))
    keys.sort()
    first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    cnt = np.diff(np.r_[first, len(keys)])
    keys = keys[first]
    src = (keys >> np.uint64(32)).astype(np.int64)
    dst = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    log("distinct directed transitions", len(src))
    return src, dst, cnt


def build_network(src, dst, cnt, min_count):
    """Directed transition counts -> (item ids of the vertices, undirected edges u < v with lengths)."""
    out_total = np.bincount(src, weights=cnt)  # out(a) over all transitions, before the count filter
    keep = cnt >= min_count
    src, dst, cnt = src[keep], dst[keep], cnt[keep]
    length = -np.log(cnt / out_total[src])
    ids = np.unique(np.concatenate([src, dst]))  # vertex i = track ids[i]
    u, v, w = common.undirected_min(len(ids), np.searchsorted(ids, src), np.searchsorted(ids, dst), length)
    zero = w <= 0
    w[zero] = 1e-3  # probability 1 gives length 0; all lengths must be positive
    log("vertices", len(ids), "edges", len(u), "zero-length edges set to 0.001:", int(zero.sum()))
    return ids, u, v, w


def largest_component(n, u, v):
    g = coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    big = np.bincount(label).argmax()
    return label == big


def read_embeddings(embeddings_path, item_ids):
    """Rows of normalized_embed for the given ascending item ids, as float32; every id must be present once."""
    X = None
    seen = np.zeros(len(item_ids), np.int64)
    for batch in pq.ParquetFile(embeddings_path).iter_batches(batch_size=1 << 17, columns=["item_id", "normalized_embed"]):
        it = batch.column("item_id").to_numpy().astype(np.int64)
        pos = np.minimum(np.searchsorted(item_ids, it), len(item_ids) - 1)
        hit = item_ids[pos] == it
        if not hit.any():
            continue
        emb = batch.column("normalized_embed")
        dim = len(emb[0])
        rows = emb.flatten().to_numpy().reshape(len(it), dim)
        if X is None:
            X = np.zeros((len(item_ids), dim), np.float32)
        X[pos[hit]] = rows[hit].astype(np.float32)
        np.add.at(seen, pos[hit], 1)
    assert np.all(seen == 1), f"{int((seen == 0).sum())} objects without embedding, {int((seen > 1).sum())} duplicated"
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listens", help="sequential/5b/listens.parquet")
    ap.add_argument("embeddings", help="embeddings.parquet")
    ap.add_argument("out_dir")
    ap.add_argument("--min_count", type=int, default=2, help="keep a directed transition seen at least this often")
    ap.add_argument("--gap_seconds", type=int, default=1800, help="maximum time between two listens of a transition")
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    src, dst, cnt = count_transitions(a.listens, a.gap_seconds)
    ids, u, v, w = build_network(src, dst, cnt, a.min_count)
    del src, dst, cnt
    n = len(ids)

    in_lcc = largest_component(n, u, v)
    emb_ids = np.concatenate([b.column(0).to_numpy() for b in
                              pq.ParquetFile(a.embeddings).iter_batches(batch_size=1 << 20, columns=["item_id"])])
    has_emb = np.isin(ids, emb_ids)
    objv = np.flatnonzero(in_lcc & has_emb)
    log("largest component", int(in_lcc.sum()), "objects", len(objv))

    X = read_embeddings(a.embeddings, ids[objv])
    common.write_fbin(os.path.join(a.out_dir, "vectors.fbin"), X)
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), objv, ids[objv].tolist())
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v, w)
    log("done")


if __name__ == "__main__":
    main()
