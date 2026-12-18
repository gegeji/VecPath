"""Shared helpers for the dataset preparation scripts: writing the released text format and fbin files.

Released format (README, "Datasets"):
  edges.tsv.gz    "# vertices: N", then one undirected edge per line "u<TAB>v<TAB>w" (u < v, 0-based)
  objects.tsv.gz  line i = object i: "vertex" or "vertex<TAB>source_id"
  vectors.fbin    u32 n, u32 dim, then n*dim float32; row i = object i
  queries.tsv     "source_object<TAB>query_object"
  scale.txt       "delta0 d0"
Weights are written with repr(), the shortest text that reads back as the same float64.
"""
import gzip
import os

import numpy as np


def undirected_min(n, src, dst, w):
    """Edge arrays (any direction, duplicates allowed) -> (u, v, w) with u < v, each edge once.

    Self-loops are dropped; an edge given more than once (in either direction) keeps its smallest weight.
    Rows are sorted by (u, v)."""
    src = np.asarray(src, np.int64); dst = np.asarray(dst, np.int64); w = np.asarray(w, np.float64)
    keep = src != dst
    u = np.minimum(src, dst)[keep]; v = np.maximum(src, dst)[keep]; w = w[keep]
    order = np.lexsort((w, v, u))  # by u, then v, then weight ascending
    u, v, w = u[order], v[order], w[order]
    first = np.ones(len(u), bool); first[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
    return u[first], v[first], w[first]


def write_edges(path, n, u, v, w=None, comment=None, chunk=1 << 20):
    """Writes edges.tsv.gz. w=None writes "u v" lines (unweighted, weight 1)."""
    with gzip.open(path, "wt", compresslevel=6) as f:
        if comment:
            for line in comment.splitlines():
                f.write(f"# {line}\n")
        f.write(f"# vertices: {int(n)}\n")
        for s in range(0, len(u), chunk):
            uu = u[s:s + chunk].tolist(); vv = v[s:s + chunk].tolist()
            if w is None:
                f.write("".join(f"{a}\t{b}\n" for a, b in zip(uu, vv)))
            else:
                f.write("".join(f"{a}\t{b}\t{c!r}\n" for a, b, c in zip(uu, vv, w[s:s + chunk].tolist())))


def write_objects(path, vertex, source_id=None):
    with gzip.open(path, "wt", compresslevel=6) as f:
        vertex = np.asarray(vertex).tolist()
        if source_id is None:
            f.write("".join(f"{x}\n" for x in vertex))
        else:
            f.write("".join(f"{x}\t{s}\n" for x, s in zip(vertex, source_id)))


def write_queries(path, src_obj, query_obj):
    with open(path, "w") as f:
        f.write("".join(f"{a}\t{b}\n" for a, b in zip(np.asarray(src_obj).tolist(), np.asarray(query_obj).tolist())))


def write_scale(path, delta0, d0):
    with open(path, "w") as f:
        f.write(f"{float(delta0)!r} {float(d0)!r}\n")


def read_fbin(path, mmap=True):
    n, dim = np.fromfile(path, np.uint32, 2)
    if mmap:
        return np.memmap(path, np.float32, "r", offset=8, shape=(int(n), int(dim)))
    return np.fromfile(path, np.float32, offset=8).reshape(int(n), int(dim))


def write_fbin(path, X, chunk=1 << 16):
    X = np.asarray(X) if not isinstance(X, np.memmap) else X
    n, dim = X.shape
    with open(path, "wb") as f:
        np.array([n, dim], np.uint32).tofile(f)
        for s in range(0, n, chunk):
            np.ascontiguousarray(X[s:s + chunk], np.float32).tofile(f)


def makedirs(path):
    os.makedirs(path, exist_ok=True)
    return path
