"""Builds the Wiki-Click dataset (English Wikipedia clickstream network, objects = Wikidata5M entities) in the released
text format.

Sources
  Wikipedia clickstream, https://dumps.wikimedia.org/other/clickstream/ : clickstream-enwiki-2026-10.tsv.gz
    (rows "prev<TAB>curr<TAB>type<TAB>n": n requests from prev to the article curr in October 2026; type is link,
    external or other; pairs with n < 10 are not published by Wikimedia)
  English Wikipedia dumps, https://dumps.wikimedia.org/enwiki/latest/ : enwiki-latest-page.sql.gz (page id, namespace,
    title, redirect flag) and enwiki-latest-page_props.sql.gz (page id -> wikibase_item, the Wikidata QID)
  Wikidata5M (https://deepgraphlearning.github.io/project/wikidata5m): the objects of this dataset are Wikidata5M
    entities, and their vectors are the Wikidata5M vectors (BGE-M3 embeddings of the entity descriptions). The
    script reads the object list of the Wikidata5M dataset as produced by prep/wikidata5m.py (its objects.tsv.gz,
    whose last column is the QID of each object) and optionally its vectors.fbin.
License: the clickstream is released under CC0 ("All Analytics datasets are available under the Creative Commons CC0
dedication", https://dumps.wikimedia.org/other/clickstream/readme.html). The vectors are computed from Wikipedia text
(Wikidata5M entity descriptions), CC BY-SA 4.0; the dataset is therefore released under CC BY-SA 4.0 with attribution.

Construction
1. Vertices. Every article that appears in a row of type "link" (as prev or curr) is a vertex. Vertices are numbered
   0..N-1 in order of first appearance in the clickstream file (prev before curr within a row).
2. Click probability. views(a) is the sum of n over all rows whose curr is a (all types: link, external, other).
   For each link row a -> b with views(a) > 0, P = n / views(a), clipped to [1e-9, 0.999], and the arc length is
   -ln P (> 0). Link rows whose prev article never appears as curr (views = 0) give no arc; the article stays a vertex.
3. Undirected network. An edge {a, b} gets the smaller of its two directed lengths; self-loops are dropped. The network
   keeps all vertices (it is not reduced to a connected component). When both directions exist, the smaller length lo
   is evaluated as hi - (hi - lo) in float64 (hi = the larger length), as in the computation of the published files.
   This differs from lo by at most a few units in the last place (relative difference below 1e-12) on about 0.75% of
   the edges, and reproduces the published edge list bit for bit.
4. Objects. A vertex is mapped to a Wikidata QID through its title: title -> page id (namespace 0, not a redirect, in
   page.sql) -> wikibase_item (in page_props.sql). Vertices whose QID is a Wikidata5M object become objects, in
   ascending vertex order. If two vertices map to the same QID, only the first (smaller vertex id) is kept, so every
   Wikidata5M entity is at most one object. Every object sits on its own vertex.
   The source id of an object is its QID: it is stable across article renames and is the key of the Wikidata5M vector.
5. Vectors (with --wd5m_vectors). Row i of vectors.fbin is the Wikidata5M vector of object i's QID, copied unchanged.

Reproducibility: the published lengths were computed with numpy on an x86-64 machine with AVX-512, whose vectorised
np.log can differ in the last bit from the log of other platforms. Running this script on such a machine reproduces the
published edge list bit for bit; with the C library's log, 2,879 of the 17,876,394 lengths differ by one or a few units
in the last place (relative difference below 1e-15). The network and objects are otherwise identical.

Outputs in <out_dir>:
  edges.tsv.gz    "# vertices: N", then "u<TAB>v<TAB>w" with u < v
  objects.tsv.gz  "vertex<TAB>QID", one line per object
  vectors.fbin    (only with --wd5m_vectors) u32 n, u32 1024, float32 rows
Queries and scale.txt are published with the data and are not produced here.

usage: python wiki_click.py <clickstream.tsv.gz> <page.sql.gz> <page_props.sql.gz> <wd5m_objects> <out_dir>
                            [--wd5m_vectors <Wikidata5M vectors.fbin>]
  <wd5m_objects>: text file (optionally .gz), line j = Wikidata5M object j, the QID being the last tab-separated field
  (the objects.tsv.gz of the Wikidata5M dataset); row j of --wd5m_vectors is the vector of object j.
Dependencies: numpy. Needs about 30 GB of memory.
"""
import argparse
import gzip
import os
import re
import time

import numpy as np

import common

PAGE = re.compile(rb"\((\d+),(-?\d+),'((?:[^'\\]|\\.)*)',([01]),")  # (page_id, namespace, 'title', is_redirect, ...
PROP = re.compile(rb"\((\d+),'wikibase_item','(Q\d+)',")         # (page_id, 'wikibase_item', 'Q...', ...
UNESCAPE = re.compile(rb"\\(.)")
T0 = time.time()


def log(*msg):
    print(f"[{time.time() - T0:7.1f}s]", *msg, flush=True)


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def read_titles(page_sql):
    """Article title (namespace 0, not a redirect) -> page id, from the INSERT statements of page.sql.gz."""
    title_to_page = {}
    with gzip.open(page_sql, "rb") as f:
        for line in f:
            if not line.startswith((b"(", b"INSERT INTO")):  # one row per line, or many rows per INSERT line
                continue
            for page_id, ns, title, redirect in PAGE.findall(line):
                if ns == b"0" and redirect == b"0":
                    title_to_page[UNESCAPE.sub(rb"\1", title).decode("utf-8", "replace")] = int(page_id)
    return title_to_page


def read_qids(props_sql):
    """Page id -> Wikidata QID (wikibase_item), from the INSERT statements of page_props.sql.gz."""
    page_to_qid = {}
    with gzip.open(props_sql, "rb") as f:
        for line in f:
            if not line.startswith((b"(", b"INSERT INTO")):  # one row per line, or many rows per INSERT line
                continue
            for page_id, qid in PROP.findall(line):
                page_to_qid[int(page_id)] = qid.decode()
    return page_to_qid


def read_clickstream(path):
    """Returns (vertex titles, link arcs src, dst with counts n, views per vertex)."""
    vertex, views = {}, {}
    src, dst, cnt = [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            prev, curr, kind, n = line.rstrip("\n").split("\t")
            n = int(n)
            views[curr] = views.get(curr, 0) + n
            if kind == "link":
                src.append(vertex.setdefault(prev, len(vertex)))
                dst.append(vertex.setdefault(curr, len(vertex)))
                cnt.append(n)
    titles = [None] * len(vertex)
    for t, i in vertex.items():
        titles[i] = t
    view = np.asarray([views.get(t, 0) for t in titles], np.float64)
    return titles, np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(cnt, np.float64), view


def undirected_edges(src, dst, length):
    """Arcs (no repeated arc) -> (u, v, w) with u < v, sorted, each edge once, w = the smaller of the two directions,
    evaluated as hi - (hi - lo) when both directions exist (see step 3)."""
    keep = src != dst
    u = np.minimum(src, dst)[keep]; v = np.maximum(src, dst)[keep]; length = length[keep]
    order = np.lexsort((length, v, u))
    u, v, length = u[order], v[order], length[order]
    start = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])])
    size = np.diff(np.r_[start, len(u)])
    assert size.max() <= 2, "an arc is listed twice"
    lo = length[start]
    hi = length[start + size - 1]
    w = np.where(size == 2, hi - (hi - lo), lo)
    return u[start], v[start], w


def read_wd5m_objects(path):
    """QID -> Wikidata5M object index (line number)."""
    with open_text(path) as f:
        return {line.rstrip("\n").split("\t")[-1]: j for j, line in enumerate(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clickstream", help="clickstream-enwiki-YYYY-MM.tsv.gz")
    ap.add_argument("page_sql", help="enwiki-latest-page.sql.gz")
    ap.add_argument("props_sql", help="enwiki-latest-page_props.sql.gz")
    ap.add_argument("wd5m_objects", help="Wikidata5M objects.tsv.gz (last column: QID)")
    ap.add_argument("out_dir")
    ap.add_argument("--wd5m_vectors", help="Wikidata5M vectors.fbin (row j = object j); writes vectors.fbin")
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    titles, src, dst, cnt, view = read_clickstream(a.clickstream)
    n = len(titles)
    log("vertices", n, "link rows", len(src))
    keep = view[src] > 0
    src, dst, cnt = src[keep], dst[keep], cnt[keep]
    length = -np.log(np.clip(cnt / view[src], 1e-9, 0.999))
    u, v, w = undirected_edges(src, dst, length)
    log("arcs", len(src), "undirected edges", len(u))
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v, w)
    del src, dst, cnt, u, v, w

    title_to_page = read_titles(a.page_sql)
    page_to_qid = read_qids(a.props_sql)
    log("articles", len(title_to_page), "pages with a QID", len(page_to_qid))
    wd5m = read_wd5m_objects(a.wd5m_objects)
    objv, qids, rows, seen = [], [], [], set()
    for vtx, t in enumerate(titles):
        qid = page_to_qid.get(title_to_page.get(t, -1))
        j = wd5m.get(qid) if qid is not None else None
        if j is None or j in seen:
            continue
        seen.add(j)
        objv.append(vtx); qids.append(qid); rows.append(j)
    log("objects", len(objv), "of", len(wd5m), "Wikidata5M entities")
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), objv, qids)

    if a.wd5m_vectors:
        X = common.read_fbin(a.wd5m_vectors)
        assert X.shape[0] == len(wd5m), f"{a.wd5m_vectors} has {X.shape[0]} rows, {a.wd5m_objects} {len(wd5m)} lines"
        rows = np.asarray(rows, np.int64)
        Y = np.empty((len(rows), X.shape[1]), np.float32)
        for s in range(0, len(rows), 1 << 16):
            Y[s:s + (1 << 16)] = X[rows[s:s + (1 << 16)]]
        common.write_fbin(os.path.join(a.out_dir, "vectors.fbin"), Y)
    log("done")


if __name__ == "__main__":
    main()
