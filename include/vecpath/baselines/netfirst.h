// LITERATURE BASELINE: Network-First (exact) and Network-First(eps).
//
// Sources:
//   - SFA, the social-first algorithm of Mouratidis, Li, Tang, Mamoulis, "Joint Search by Social
//     and Spatial Proximity", IEEE TKDE 27(3), 2015, Sec. 4.1;
//   - INE, incremental network expansion, Papadias, Zhang, Mamoulis, Tao, "Query processing in
//     spatial network databases", VLDB 2003, Sec. 4.2;
//   - the basic algorithm of Rocha-Junior et al., "Top-k spatial keyword queries on road
//     networks", EDBT 2012, Alg. 1.
// Dijkstra from s scores every object of each processed vertex and stops when the network term
// alone (d) reaches the current k-th score. Minimal adaptation: the spatial / textual term is the
// vector term scale * delta. Addition that favours the baseline (exact): edges of a vertex are
// relaxed only while d + w < k-th score (adjacency sorted by weight). No candidate stream, no pop
// cap.
// Network-First(eps): the stop test and the edge threshold compare (1 + eps) * d with the k-th score
// (the rule of our source side), so the returned k-th score is within (1 + eps) of the true one;
// eps = 0 is exactly the literature algorithm.
// None of our components (no cost-balanced scheduling, delayed start, candidate-side search).
#pragma once

#include <queue>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/topk.h"

namespace vecpath {

struct NetFirstWorkspace {
    std::vector<double> dist;
    std::vector<u32> stamp, processed;
    u32 cur = 0;
    explicit NetFirstWorkspace(u64 nv) : dist(nv), stamp(nv, 0), processed(nv, 0) {}
};

struct NetFirstStats {
    u64 fwd_pops = 0;
};

template <class DeltaFn>
void netfirst_search(const Graph& G,
                     double scale,
                     double eps,
                     u32 so,
                     u32 qo,
                     DeltaFn&& delta_of,
                     NetFirstWorkspace& N,
                     TopK& ex,
                     NetFirstStats& S) {
    using FP = std::pair<double, u32>;
    S = NetFirstStats();
    const double em = 1.0 + eps;  // 1.0 * d == d: eps = 0 is the exact algorithm bit for bit
    const u32 sv = G.objv[so];
    ex.clear();
    const u32 cur = ++N.cur;
    std::priority_queue<FP, std::vector<FP>, std::greater<FP>> fpq;
    N.stamp[sv] = cur;
    N.dist[sv] = 0.0;
    fpq.emplace(0.0, sv);
    while (!fpq.empty()) {
        auto [d, u] = fpq.top();
        fpq.pop();
        if (N.processed[u] == cur || d > N.dist[u]) continue;
        if (em * d >= ex.worst()) break;  // the network term alone reaches the k-th score
        N.processed[u] = cur;
        ++S.fwd_pops;
        for (u64 j = G.voff[u]; j < G.voff[u + 1]; ++j) {
            const u32 o = G.vobj[j];
            if (o == so || o == qo) continue;
            ex.push(scale * (double)delta_of(o) + d, o);
        }
        const double fk = ex.worst();
        for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
            const double nd = d + G.w[e];
            if (em * nd >= fk) break;  // adjacency sorted by weight
            const u32 v = G.adj[e];
            if (N.stamp[v] != cur || nd < N.dist[v]) {
                N.stamp[v] = cur;
                N.dist[v] = nd;
                fpq.emplace(nd, v);
            }
        }
    }
}

}  // namespace vecpath
