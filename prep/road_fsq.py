"""Builds the road-network datasets CAL+FSQ and East+FSQ: a DIMACS road graph whose objects are
Foursquare places, each attached to its nearest road intersection.

usage: road_fsq.py <CAL|E> <USA-road-d.R.gr.gz> <USA-road-d.R.co.gz> <places_dir> <out_dir> [--max_snap 1000] [--workers 32]

Sources
  Road graphs: 9th DIMACS Implementation Challenge (shortest paths), distance graphs USA-road-d.
    CAL (California and Nevada): USA-road-d.CAL.gr.gz, USA-road-d.CAL.co.gz
    E (Eastern USA):             USA-road-d.E.gr.gz,   USA-road-d.E.co.gz
    The official page http://www.diag.uniroma1.it/challenge9/download.shtml is offline; the Internet Archive
    keeps byte-identical copies, e.g.
    https://web.archive.org/web/20240122id_/http://www.diag.uniroma1.it/challenge9/data/USA-road-d/USA-road-d.CAL.gr.gz
    (replace CAL by E, and .gr by .co, for the other files). The page states that its files are in the public domain.
  Places: Foursquare Open Source Places, release dt=2026-11-17, https://huggingface.co/datasets/foursquare/fsq-os-places
    (gated; Apache 2.0). <places_dir> holds the 100 files release/dt=2026-11-17/places/parquet/places_*.parquet.

Construction
  1. Road graph. Vertices are the DIMACS nodes (id - 1, so 0-based); coordinates come from the .co file
     (millionths of a degree). Every arc "a u v w" of the .gr file gives an edge u-v. DIMACS lengths are in
     units of 0.1 m, so the length in meters is w / 10. The .gr files list every road segment in both directions,
     and some segments are listed more than once with the same length (CAL: 27,058 repeated arcs, E: 69,340).
     Each segment becomes one undirected edge; when a pair of nodes is listed several times, the edge keeps the
     smallest length.
  2. Places. From all places keep those with country 'US', not closed (date_closed is null), with both
     coordinates, and inside the region:
       CAL: region = 'CA'.
       E:   latitude and longitude inside the bounding box of the E road-node coordinates (both ends included).
     Object order (the paper's): CAL keeps the order of the parquet files (sorted by file name, rows in file order);
     E sorts the places by fsq_place_id.
  3. Attach each place to the road node at the smallest great-circle distance (sphere of radius 6,371,008.8 m;
     nearest neighbour of unit vectors). Places farther than --max_snap meters (default 1000) from every node are
     dropped. Several places may share a node.
  4. Text of a place: "name: <name>; category: <label 1> | <label 2> | ...", or "name: <name>" if it has no
     category. Labels are Foursquare's full category paths (fsq_category_labels). Whitespace runs are collapsed to
     one space. Address, locality, postcode and coordinates are not included. Places without a name are dropped
     (none in this release).

Outputs in <out_dir>
  edges.tsv.gz    "# vertices: N", then "u<TAB>v<TAB>meters" with u < v
  objects.tsv.gz  line i = object i: "vertex<TAB>fsq_place_id"
  texts.txt.gz    line i = text of object i (input of embed_bge_m3.py)
Requires numpy, scipy, pyarrow.
"""
import argparse
import glob
import gzip
import os
import re

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

import common

EARTH_RADIUS_M = 6371008.8
PLACE_COLUMNS = ["fsq_place_id", "name", "latitude", "longitude", "fsq_category_labels",
                 "country", "region", "date_closed"]
WHITESPACE = re.compile(r"\s+")


def read_dimacs(path):
    """Rows of a DIMACS file whose first field is 'a' (arcs) or 'v' (coordinates), as an int64 array."""
    with gzip.open(path, "rt") as f:
        return np.loadtxt(f, dtype=np.int64, comments=("c", "p"), usecols=(1, 2, 3), ndmin=2)


def read_road(gr_path, co_path):
    """Returns lat, lon (degrees) and the arc list src, dst, meters (0-based, as listed in the .gr file)."""
    co = read_dimacs(co_path)
    n = len(co)
    assert np.array_equal(np.sort(co[:, 0]), np.arange(1, n + 1)), "node ids are not 1..n"
    lon = np.empty(n); lat = np.empty(n)
    lon[co[:, 0] - 1] = co[:, 1] / 1e6
    lat[co[:, 0] - 1] = co[:, 2] / 1e6
    gr = read_dimacs(gr_path)
    return lat, lon, gr[:, 0] - 1, gr[:, 1] - 1, gr[:, 2] / 10.0


def read_places(places_dir, region, lat, lon):
    """Open US places of the region, in the paper's object order: (ids, names, lat, lon, labels)."""
    files = sorted(glob.glob(os.path.join(places_dir, "*.parquet")))
    assert files, f"no parquet files in {places_dir}"
    parts = []
    for path in files:
        t = pq.read_table(path, columns=PLACE_COLUMNS)
        keep = pc.and_(pc.equal(t["country"], "US"), pc.is_null(t["date_closed"]))
        keep = pc.and_(keep, pc.and_(pc.is_valid(t["latitude"]), pc.is_valid(t["longitude"])))
        if region == "CAL":
            keep = pc.and_(keep, pc.equal(t["region"], "CA"))
        else:
            in_lat = pc.and_(pc.greater_equal(t["latitude"], lat.min()), pc.less_equal(t["latitude"], lat.max()))
            in_lon = pc.and_(pc.greater_equal(t["longitude"], lon.min()), pc.less_equal(t["longitude"], lon.max()))
            keep = pc.and_(keep, pc.and_(in_lat, in_lon))
        parts.append(t.filter(pc.fill_null(keep, False)))
    ids = [x for p in parts for x in p["fsq_place_id"].to_pylist()]
    names = [x for p in parts for x in p["name"].to_pylist()]
    labels = [x for p in parts for x in p["fsq_category_labels"].to_pylist()]
    plat = np.concatenate([p["latitude"].to_numpy() for p in parts])
    plon = np.concatenate([p["longitude"].to_numpy() for p in parts])
    order = np.arange(len(ids))
    if region == "E":
        order = np.array(sorted(order, key=ids.__getitem__))
    pick = lambda xs: [xs[i] for i in order]
    return pick(ids), pick(names), plat[order], plon[order], pick(labels)


def clean(s):
    return WHITESPACE.sub(" ", s).strip()


def place_text(name, labels):
    text = f"name: {clean(name)}"
    labels = [clean(c) for c in (labels or []) if c]
    if labels:
        text += "; category: " + " | ".join(labels)
    return text


def unit_vectors(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def snap(lat, lon, plat, plon, workers):
    """Nearest road node of every place and its great-circle distance in meters."""
    chord, node = cKDTree(unit_vectors(lat, lon)).query(unit_vectors(plat, plon), workers=workers)
    return node, 2 * EARTH_RADIUS_M * np.arcsin(np.minimum(chord / 2, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region", choices=["CAL", "E"])
    ap.add_argument("gr"); ap.add_argument("co"); ap.add_argument("places_dir"); ap.add_argument("out_dir")
    ap.add_argument("--max_snap", type=float, default=1000.0)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    lat, lon, src, dst, meters = read_road(a.gr, a.co)
    u, v, w = common.undirected_min(len(lat), src, dst, meters)  # repeated listings: smallest length
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), len(lat), u, v, w)
    print(f"road graph: {len(lat)} vertices, {len(u)} edges", flush=True)

    ids, names, plat, plon, labels = read_places(a.places_dir, a.region, lat, lon)
    named = np.array([bool(x and clean(x)) for x in names])
    node, dist = snap(lat, lon, plat, plon, a.workers)
    keep = np.flatnonzero(named & (dist <= a.max_snap))
    print(f"places: {len(ids)} selected, {int((~named).sum())} without name, "
          f"{int((named & (dist > a.max_snap)).sum())} farther than {a.max_snap:g} m, {len(keep)} kept", flush=True)

    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), node[keep], [ids[i] for i in keep])
    with gzip.open(os.path.join(a.out_dir, "texts.txt.gz"), "wt", encoding="utf-8", compresslevel=6) as f:
        for i in keep:
            f.write(place_text(names[i], labels[i]) + "\n")


if __name__ == "__main__":
    main()
