#!/usr/bin/env python3
"""Recall and QPS per (method, eps, alpha) from raw result CSVs, and the fastest qualifying point.

    scripts/evaluate.py --truth truth.csv [--k 10] [--min_recall 0.95] run1.csv [run2.csv ...]

truth.csv is written by truth_k (columns query,alpha,k,denominator,kth_score,eligible_ids). A raw
CSV is the --out_raw file of a search driver (method,eps,alpha,query,ms,ids); if
<name>.counts.csv exists next to <name>.csv (the --out_counts file), a cell with any query at the
pop cap or the candidate cap is marked capped.

Recall@k of a query = min(|returned ∩ eligible|, denominator) / denominator (ties at the k-th
score count as hits); a cell's recall is the mean over its queries. QPS = 1000 / mean ms.
Fastest qualifying point per (method, alpha): recall >= --min_recall, not capped, highest QPS.
Prints one line per cell, then the fastest qualifying points. Standard library only.
"""
import argparse
import csv
import os
from collections import defaultdict


def key(x):
    return f"{float(x):g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min_recall", type=float, default=0.95)
    ap.add_argument("raw", nargs="+")
    a = ap.parse_args()

    truth = {}
    for r in csv.DictReader(open(a.truth)):
        if int(r["k"]) == a.k:
            ids = set(map(int, r["eligible_ids"].split())) if r["eligible_ids"] else set()
            truth[(int(r["query"]), key(r["alpha"]))] = (int(r["denominator"]), ids)
    if not truth:
        raise SystemExit(f"no truth rows with k = {a.k} in {a.truth}")

    cells = defaultdict(lambda: {"ms": [], "rec": []})
    capped = defaultdict(int)
    for path in a.raw:
        for r in csv.DictReader(open(path)):
            q, al = int(r["query"]), key(r["alpha"])
            den, el = truth[(q, al)]
            got = set(map(int, r["ids"].split())) if r["ids"] else set()
            c = cells[(r["method"], key(r["eps"]), al)]
            c["ms"].append(float(r["ms"]))
            c["rec"].append(min(len(got & el), den) / den if den else 1.0)
        counts = path[:-4] + ".counts.csv" if path.endswith(".csv") else None
        if counts and os.path.exists(counts):
            for r in csv.DictReader(open(counts)):
                if int(r["query"]) >= 0 and (r["pop_cap"] == "1" or r["yield_cap"] == "1"):
                    capped[(r["method"], key(r["eps"]), key(r["alpha"]))] += 1

    best = {}
    print("method,eps,alpha,queries,recall,qps,capped_queries")
    for (m, e, al), c in sorted(cells.items(), key=lambda kv: (kv[0][0], float(kv[0][2]), float(kv[0][1]))):
        n = len(c["ms"])
        rec = sum(c["rec"]) / n
        qps = 1000.0 / (sum(c["ms"]) / n)
        cap = capped[(m, e, al)]
        print(f"{m},{e},{al},{n},{rec:.4f},{qps:.1f},{cap}")
        if rec >= a.min_recall and cap == 0 and qps > best.get((m, al), (0, None, None))[0]:
            best[(m, al)] = (qps, e, rec)
    print(f"\nfastest qualifying point (Recall@{a.k} >= {a.min_recall}, no capped query)")
    print("method,alpha,qps,eps,recall")
    for (m, al), (qps, e, rec) in sorted(best.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
        print(f"{m},{al},{qps:.1f},{e},{rec:.4f}")


if __name__ == "__main__":
    main()
