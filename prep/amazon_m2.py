"""Builds the Amazon-M2 dataset (product-transition network of shopping sessions) in the released text format.

Source: Amazon-M2, the multilingual shopping-session dataset of the Amazon KDD Cup 2023
(Jin et al., "Amazon-M2: A Multilingual Multi-locale Shopping Session Dataset for Recommendation and Text
Generation", NeurIPS 2023 Datasets and Benchmarks, https://arxiv.org/abs/2307.09688).
Download (requires an AIcrowd account and accepting the challenge rules):
https://www.aicrowd.com/challenges/amazon-kdd-cup-23-multilingual-recommendation-challenge/problems/task-1-next-product-recommendation/dataset_files
Raw files used:
  sessions_train.csv        prev_items, next_item, locale   (prev_items is a list like "['B09W9FND7K' 'B09JSPLN1M']")
  sessions_test_task1.csv   prev_items, locale
  sessions_test_task2.csv   prev_items, locale
  sessions_test_task3.csv   prev_items, locale
  products_train.csv        id, locale, title, price, brand, color, size, model, material, author, desc
License: the dataset paper (appendix B.3) states the data can be "used under the license of Apache 2.0". The raw files
are not redistributed; the released files hold only the derived network and the embedding vectors, and objects.tsv.gz
does not list product ids.

Construction
1. Transitions. Sessions are read in file order: sessions_train.csv, then the three test files. In every session,
   each pair of consecutive products (a, b) with a != b counts as one transition a -> b. For a training session the
   sequence is prev_items followed by next_item; a test session has prev_items only. A product id is one node for all
   locales (counts of the same id in different locales are pooled).
2. Transition probability. n(a, b) is the number of transitions a -> b, out(a) the number of all transitions out of a.
   Every observed arc a -> b is kept (no count threshold) with length -ln(n(a, b) / out(a)).
3. Undirected network. Vertices are the products that take part in at least one transition, numbered 0..N-1 in order
   of their first appearance in the session files (reading each session's products in sequence). An edge {a, b} gets
   the smaller of its two directed lengths. An edge of length 0 (probability 1) is given length 0.001 so that all
   lengths are positive; this is applied after taking the minimum. The network keeps all vertices, not only its
   largest connected component.
4. Objects. The objects are the vertices of the largest connected component that have a catalogue row in
   products_train.csv with at least one non-empty text field (step 5), in ascending vertex order. Every object sits on
   its own vertex.
5. Texts. The text of an object is "; ".join("<field>: <value>") over the non-empty fields title, brand, color, size,
   model, material, author, desc, in this order (price, locale and the id are not used). Each value is cleaned: HTML
   tags replaced by a space, HTML entities unescaped, soft hyphens removed, runs of whitespace collapsed to one space,
   ends stripped. A product listed in several locales has one catalogue row per locale; the row used is that of the
   locale in which the product takes part in the most transitions (as either end, counted per session locale); ties go
   to the row that comes first in products_train.csv.
   The vectors are BGE-M3 embeddings of these texts: run prep/embed_bge_m3.py on texts.txt.gz.

Reproducibility: the published lengths were computed with numpy on macOS (arm64), where np.log is the system log.
Running this script there reproduces the published edge list bit for bit. np.log of other platforms can differ in the
last bit for a few inputs (on an x86 machine with AVX-512, 27 of the 7,507,102 lengths differ by one unit in the last
place, relative difference 2e-16); the network and objects are otherwise identical.

Outputs in <out_dir>:
  edges.tsv.gz    "# vertices: N", then "u<TAB>v<TAB>w" with u < v
  objects.tsv.gz  "vertex", one line per object (no product ids, by the release terms above)
  texts.txt.gz    line i = text of object i (input of embed_bge_m3.py; not released)
Queries and scale.txt are published with the data and are not produced here.

usage: python amazon_m2.py <raw_dir> <out_dir>
  <raw_dir> holds the five CSV files listed above.
Dependencies: numpy, scipy. Needs about 8 GB of memory.
"""
import argparse
import csv
import gzip
import html
import os
import re
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import common

SESSION_FILES = ["sessions_train.csv", "sessions_test_task1.csv", "sessions_test_task2.csv", "sessions_test_task3.csv"]
TEXT_FIELDS = ["title", "brand", "color", "size", "model", "material", "author", "desc"]
ITEM = re.compile(r"'([^']*)'")
TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")
T0 = time.time()


def log(*msg):
    print(f"[{time.time() - T0:7.1f}s]", *msg, flush=True)


def read_sessions(raw_dir):
    """Returns (product id -> key in order of first appearance, transition arrays src, dst (keys) and locale names)."""
    key = {}
    src, dst, loc = [], [], []
    for name in SESSION_FILES:
        n_sessions = 0
        with open(os.path.join(raw_dir, name), newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            i_prev, i_loc = header.index("prev_items"), header.index("locale")
            i_next = header.index("next_item") if "next_item" in header else None
            for row in reader:
                items = ITEM.findall(row[i_prev])
                assert items and len(items) == row[i_prev].count("'") // 2, row
                if i_next is not None:
                    items.append(row[i_next])
                k = [key.setdefault(x, len(key)) for x in items]
                for a, b in zip(k[:-1], k[1:]):
                    if a != b:
                        src.append(a); dst.append(b); loc.append(row[i_loc])
                n_sessions += 1
        log(name, n_sessions, "sessions")
    log("products in sessions", len(key), "transitions", len(src))
    return key, np.asarray(src, np.int64), np.asarray(dst, np.int64), loc


def build_network(nkey, src, dst):
    """Transitions (with repeats) -> (keys of the vertices, undirected edges u < v with lengths)."""
    pair, cnt = np.unique(src * nkey + dst, return_counts=True)
    s, d = pair // nkey, pair % nkey
    out_total = np.bincount(s, weights=cnt, minlength=nkey)
    length = -np.log(cnt / out_total[s])  # last bit depends on the platform's log (see the module docstring)
    ids = np.unique(np.concatenate([s, d]))  # vertex i = product key ids[i] (keys follow first appearance)
    u, v, w = common.undirected_min(len(ids), np.searchsorted(ids, s), np.searchsorted(ids, d), length)
    zero = w <= 0
    w[zero] = 1e-3  # probability 1 gives length 0; all lengths must be positive
    log("directed pairs", len(s), "vertices", len(ids), "edges", len(u), "zero-length edges set to 0.001:", int(zero.sum()))
    return ids, u, v, w


def largest_component(n, u, v):
    g = coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(n, n))
    _, label = connected_components(g, directed=False)
    return label == np.bincount(label).argmax()


def clean(value):
    value = html.unescape(TAG.sub(" ", value)).replace("­", "")
    return SPACE.sub(" ", value).strip()


def read_catalogue(raw_dir):
    """Yields (row number, id, locale, {field: raw value}) for every row of products_train.csv."""
    csv.field_size_limit(1 << 30)
    with open(os.path.join(raw_dir, "products_train.csv"), newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {c: header.index(c) for c in ["id", "locale"] + TEXT_FIELDS}
        for r, row in enumerate(reader):
            yield r, row[col["id"]], row[col["locale"]], {c: row[col[c]] for c in TEXT_FIELDS}


def product_text(fields):
    parts = []
    for c in TEXT_FIELDS:
        value = clean(fields[c]) if fields[c] else ""
        if value:
            parts.append(f"{c}: {value}")
    return "; ".join(parts).replace("\t", " ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", help="directory with sessions_*.csv and products_train.csv")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    key, src, dst, loc = read_sessions(a.raw_dir)
    ids, u, v, w = build_network(len(key), src, dst)
    n = len(ids)
    vertex_of_key = np.full(len(key), -1, np.int64)
    vertex_of_key[ids] = np.arange(n)

    # transitions per (vertex, locale), as either end: chooses the catalogue row of a product listed in several locales
    uses = {}
    for a_, b_, l_ in zip(vertex_of_key[src].tolist(), vertex_of_key[dst].tolist(), loc):
        uses[a_, l_] = uses.get((a_, l_), 0) + 1
        uses[b_, l_] = uses.get((b_, l_), 0) + 1
    del src, dst, loc

    has_text = np.zeros(n, bool)
    for _, pid, _, fields in read_catalogue(a.raw_dir):
        k = key.get(pid)
        if k is not None and vertex_of_key[k] >= 0 and any(x.strip() for x in fields.values()):
            has_text[vertex_of_key[k]] = True
    in_lcc = largest_component(n, u, v)
    objv = np.flatnonzero(in_lcc & has_text)
    log("largest component", int(in_lcc.sum()), "objects", len(objv))

    obj_of_vertex = np.full(n, -1, np.int64)
    obj_of_vertex[objv] = np.arange(len(objv))
    best = np.full(len(objv), -1, np.int64)
    text = [None] * len(objv)
    for _, pid, locale, fields in read_catalogue(a.raw_dir):
        k = key.get(pid)
        if k is None or vertex_of_key[k] < 0 or obj_of_vertex[vertex_of_key[k]] < 0:
            continue
        o = obj_of_vertex[vertex_of_key[k]]
        count = uses.get((int(vertex_of_key[k]), locale), 0)
        if count > best[o]:  # strictly more: ties keep the earlier row
            best[o] = count
            text[o] = product_text(fields)
    assert all(text), "an object has an empty text"

    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v, w)
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), objv)
    with gzip.open(os.path.join(a.out_dir, "texts.txt.gz"), "wt", encoding="utf-8", compresslevel=6) as f:
        f.write("".join(t + "\n" for t in text))
    log("done")


if __name__ == "__main__":
    main()
