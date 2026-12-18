"""Wikidata5M: builds the network and the object texts from the Wikidata5M files.

Source: Wikidata5M (Wang et al., "KEPLER: A Unified Model for Knowledge Embedding and Pre-trained
Language Representation", TACL 2021), https://deepgraphlearning.github.io/project/wikidata5m
Raw files (download links on that page):
  wikidata5m_all_triplet.txt.gz   "head<TAB>relation<TAB>tail" per line (entity QIDs, relation PIDs)
  wikidata5m_text.txt.gz          "QID<TAB>description" per line (from Wikipedia)
(wikidata5m_alias.tar.gz is not needed.)
License: the project page states none. The triplets come from Wikidata structured data (CC0,
https://dumps.wikimedia.org/legal.html); the descriptions come from Wikipedia (CC BY-SA 4.0).

Construction:
  1. Candidate entities are the lines of wikidata5m_text.txt.gz, in file order. Triplets with an
     endpoint that has no description, and triplets whose head equals the tail, are dropped.
  2. The degree of an entity is the number of remaining triplets that touch it (parallel triplets
     with different relations between the same two entities count separately). Entities with
     degree > CAP (default 10,000; 174 entities such as countries, occupations, languages and
     Q5 "human") act as attribute values rather than neighbours: all their triplets are removed.
  3. The remaining triplets become undirected edges of weight 1 (hop count); relation labels are
     ignored and each pair of entities is kept once.
  4. Only the largest connected component is kept (3,983,897 entities, 11,229,674 edges). Its
     entities are numbered 0..N-1 in the order of wikidata5m_text.txt.gz.
  5. Every vertex is an object: object i = vertex i, with source id = its QID.
  6. The text of an entity is its description with whitespace runs collapsed to one space.

Outputs in <out_dir>:
  edges.tsv.gz     "# vertices: N", then "u<TAB>v" (u < v)
  objects.tsv.gz   "vertex<TAB>QID", line i = object i
  texts.txt.gz     line i = text of object i (input to embed_bge_m3.py; not released)

Entity order (relied on by wiki_click.py, which reuses these vectors): the released vectors.fbin,
objects.tsv.gz and texts.txt.gz all list the same entities in the same order. Row i of
vectors.fbin is the vector of line i of objects.tsv.gz, whose second column is the entity's QID,
and line i of texts.txt.gz is the text it was computed from. So the full ordered entity list
(QIDs in vector-row order) is column 2 of objects.tsv.gz; build() returns the same list in memory.

usage: python wikidata5m.py <wikidata5m_all_triplet.txt.gz> <wikidata5m_text.txt.gz> <out_dir> [--cap 10000]
Dependencies: numpy, scipy.
"""
import argparse
import gzip
import os
import re

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import common

WHITESPACE = re.compile(r"\s+")


def read_descriptions(path):
    """QIDs and descriptions in file order."""
    qids, texts = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            qid, _, text = line.rstrip("\n").partition("\t")
            qids.append(qid); texts.append(text)
    assert len(set(qids)) == len(qids), "an entity has two descriptions"
    return qids, texts


def read_triplets(path, index):
    """(head, tail) row indices of the triplets whose two endpoints have a description, self-loops dropped."""
    heads, tails = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            h, _, t = line.split()
            a, b = index.get(h), index.get(t)
            if a is not None and b is not None and a != b:
                heads.append(a); tails.append(b)
    return np.asarray(heads, np.int64), np.asarray(tails, np.int64)


def build(triplet_path, text_path, cap=10000):
    """Returns (qids, texts, u, v): the entities of the network in vertex order (vertex i = object i =
    vector row i) with their QIDs and cleaned descriptions, and the edges (u < v, sorted)."""
    all_qids, all_texts = read_descriptions(text_path)
    n_all = len(all_qids)
    heads, tails = read_triplets(triplet_path, {q: i for i, q in enumerate(all_qids)})
    degree = np.bincount(np.r_[heads, tails], minlength=n_all)
    hub = degree > cap
    keep = ~hub[heads] & ~hub[tails]
    heads, tails = heads[keep], tails[keep]
    print(f"{n_all} entities with a description, {len(keep)} triplets between them, "
          f"{int(hub.sum())} entities of degree > {cap} removed with {int((~keep).sum())} triplets", flush=True)

    adjacency = sp.coo_matrix((np.ones(len(heads), np.int8), (heads, tails)), shape=(n_all, n_all)).tocsr()
    _, label = connected_components(adjacency, directed=False)
    members = np.flatnonzero(label == np.bincount(label).argmax())  # ascending = file order
    vertex_of = np.full(n_all, -1, np.int64)
    vertex_of[members] = np.arange(len(members))
    inside = vertex_of[heads] >= 0  # an edge lies entirely inside or entirely outside the component
    u, v, _ = common.undirected_min(len(members), vertex_of[heads[inside]], vertex_of[tails[inside]],
                                    np.ones(int(inside.sum())))
    qids = [all_qids[i] for i in members]
    texts = [WHITESPACE.sub(" ", all_texts[i]).strip() for i in members]
    print(f"largest component: {len(members)} entities, {len(u)} edges", flush=True)
    return qids, texts, u, v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("triplets"); ap.add_argument("texts"); ap.add_argument("out_dir")
    ap.add_argument("--cap", type=int, default=10000, help="remove the edges of entities with degree > cap")
    a = ap.parse_args()
    common.makedirs(a.out_dir)
    qids, texts, u, v = build(a.triplets, a.texts, a.cap)
    n = len(qids)
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v)
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), np.arange(n), qids)
    with gzip.open(os.path.join(a.out_dir, "texts.txt.gz"), "wt", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in texts))
    print(f"wrote {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
