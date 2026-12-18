"""Writes a dataset in the released text format from a binary graph directory (the output of
prepare_graph, or the files our experiments read).

usage: export_release.py <graph_dir> <out_dir> [--scale FILE] [--vectors FILE] [--source_ids FILE] [--unweighted]

<graph_dir> holds graph.off (u64), graph.adj (u32), graph.w (f64), objv.u32 and queries.u32.
--scale       text file "delta0 d0" (copied to scale.txt)
--vectors     fbin file (copied to vectors.fbin after checking that it has one row per object)
--source_ids  text file, one line per object: the object's id in the source data (second column of objects.tsv.gz)
--unweighted  write "u v" lines; requires every weight to be 1
Running prepare_graph on the output gives back graph files identical to <graph_dir> (both keep each
vertex's neighbours in ascending order).
"""
import argparse
import os
import shutil

import numpy as np

import common

ap = argparse.ArgumentParser()
ap.add_argument("graph_dir"); ap.add_argument("out_dir")
ap.add_argument("--scale"); ap.add_argument("--vectors"); ap.add_argument("--source_ids")
ap.add_argument("--unweighted", action="store_true")
a = ap.parse_args()
g = lambda name: os.path.join(a.graph_dir, name)
common.makedirs(a.out_dir)

off = np.fromfile(g("graph.off"), np.uint64).astype(np.int64)
adj = np.fromfile(g("graph.adj"), np.uint32).astype(np.int64)
w = np.fromfile(g("graph.w"), np.float64)
nv = len(off) - 1
assert off[-1] == len(adj) == len(w), "graph.off / graph.adj / graph.w sizes disagree"
src = np.repeat(np.arange(nv, dtype=np.int64), np.diff(off))
k = src < adj
u, v, ww = src[k], adj[k], w[k]
# each edge must appear in both directions with the same weight
assert 2 * len(u) == len(adj), "graph has self-loops or one-directional arcs"
if a.unweighted:
    assert np.all(w == 1.0), "--unweighted but some weight is not 1"
common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), nv, u, v, None if a.unweighted else ww)

objv = np.fromfile(g("objv.u32"), np.uint32)
ids = None
if a.source_ids:
    with open(a.source_ids) as f:
        ids = [line.rstrip("\n") for line in f]
    assert len(ids) == len(objv), (len(ids), len(objv))
common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), objv, ids)

q = np.fromfile(g("queries.u32"), np.uint32).reshape(-1, 2)
common.write_queries(os.path.join(a.out_dir, "queries.tsv"), q[:, 0], q[:, 1])

if a.scale:
    d0, m = open(a.scale).read().split()[:2]
    common.write_scale(os.path.join(a.out_dir, "scale.txt"), float(d0), float(m))
if a.vectors:
    n, dim = np.fromfile(a.vectors, np.uint32, 2)
    assert n == len(objv), f"vectors have {n} rows, graph has {len(objv)} objects"
    assert os.path.getsize(a.vectors) == 8 + 4 * int(n) * int(dim), "fbin size mismatch"
    shutil.copyfile(a.vectors, os.path.join(a.out_dir, "vectors.fbin"))
print(f"{a.out_dir}: {nv} vertices, {len(u)} edges, {len(objv)} objects, {len(q)} queries")
