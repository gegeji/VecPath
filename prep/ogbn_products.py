"""ogbn-products: builds the network and the object texts from the OGB files.

Sources:
  Graph: Open Graph Benchmark, ogbn-products (https://ogb.stanford.edu/docs/nodeprop/#ogbn-products),
    file products.zip from https://snap.stanford.edu/ogb/data/nodeproppred/products.zip; this script
    reads its members products/raw/edge.csv.gz (co-purchase pairs of 0-based node ids) and
    products/raw/num-node-list.csv.gz (number of nodes).
  Texts: node-text.csv.gz (columns "ID,text", one row per OGB node id, text "Title: ... . Content: ..."),
    a THIRD-PARTY file: it is the Google Drive file (id 1I-S176-W4Bm1iPDjQv3hYwQBtxE0v8mt) provided by
    the GLEM/TAPE authors and downloaded by PyTorch Geometric's TAGDataset
    (torch_geometric/datasets/tag_dataset.py). OGB itself does not distribute the product texts.
License: OGB lists ogbn-products under the "Amazon license"
  (https://s3.amazonaws.com/amazon-reviews-pds/license.txt). We release the network and the vectors,
  not the texts and not the third-party text file.

Construction:
  1. Vertices are the OGB nodes 0..N-1 (N = 2,449,029); vertex i = OGB node id i.
  2. Every co-purchase pair is an undirected edge of weight 1 (hop count): pairs listed in both
     directions or more than once are kept once, self-loops are dropped. The graph is not
     restricted to its largest component (the paper's queries take their source object from it).
  3. Every node is an object: object i = vertex i, with source id = OGB node id i.
  4. The text of node i is row i of node-text.csv.gz: a trailing " Content: nan" (title-only
     products) is removed, HTML tags are replaced by spaces, HTML entities unescaped, soft hyphens
     removed and whitespace runs collapsed to one space.

Outputs in <out_dir>:
  edges.tsv.gz     "# vertices: N", then "u<TAB>v" (u < v)
  objects.tsv.gz   "vertex<TAB>ogb_node_id", line i = object i
  texts.txt.gz     line i = text of object i (input to embed_bge_m3.py; not released)

usage: python ogbn_products.py <products.zip> <node-text.csv.gz> <out_dir>
Dependencies: numpy, pandas.
"""
import argparse
import csv
import gzip
import html
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd

import common

HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")


def clean(value):
    """HTML tags -> space, entities unescaped, soft hyphens removed, whitespace collapsed."""
    value = html.unescape(HTML_TAG.sub(" ", value)).replace("­", "")
    return WHITESPACE.sub(" ", value).strip()


def read_zip_csv(z, member):
    return pd.read_csv(io.BytesIO(z.read(member)), compression="gzip", header=None, dtype=np.int64).to_numpy()


def write_texts(src, dst, n):
    csv.field_size_limit(1 << 30)
    with gzip.open(src, "rt", encoding="utf-8") as f, gzip.open(dst, "wt", encoding="utf-8") as g:
        rows = csv.reader(f)
        assert next(rows) == ["ID", "text"]
        count = 0
        for i, (node, text) in enumerate(rows):
            assert int(node) == i, f"row {i} has node id {node}"
            if text.endswith(". Content: nan"):
                text = text[:-len(" Content: nan")]
            g.write(clean(text) + "\n")
            count += 1
    assert count == n, f"{count} text rows for {n} nodes"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("products_zip"); ap.add_argument("node_text"); ap.add_argument("out_dir")
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    with zipfile.ZipFile(a.products_zip) as z:
        n = int(read_zip_csv(z, "products/raw/num-node-list.csv.gz")[0, 0])
        pairs = read_zip_csv(z, "products/raw/edge.csv.gz")
    assert pairs.min() >= 0 and pairs.max() < n
    u, v, _ = common.undirected_min(n, pairs[:, 0], pairs[:, 1], np.ones(len(pairs)))
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v)
    print(f"{n} nodes, {len(pairs)} edge rows -> {len(u)} undirected edges", flush=True)

    vertex = np.arange(n)
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), vertex, vertex.tolist())
    write_texts(a.node_text, os.path.join(a.out_dir, "texts.txt.gz"), n)
    print(f"wrote {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
