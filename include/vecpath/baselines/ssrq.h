// LITERATURE BASELINE: SSRQ / SSRQ+ALT. Mouratidis, Li, Tang, Mamoulis, "Joint Search by Social
// and Spatial Proximity", IEEE TKDE 27(3), 2015, moved from 2-D coordinates
// to high-dimensional vectors. Composition: the TSA outer loop (Sec. 4.2, Alg. 1) with the AIS
// GraphDist subroutine (Sec. 5.2, Alg. 3) per candidate; the paper never combines the two, the
// AIS grid has no high-dimensional counterpart. Without landmarks: SSRQ; with --landmarks
// ("TSA with Landmarks", the paper tunes M = 8 on social graphs): SSRQ+ALT.
//
// Kept from the paper:
//   TSA (Sec. 4.2, Alg. 1): one social (graph) search and one incremental nearest-neighbour search
//     advance in round-robin; every vertex popped by the social search is scored directly; the
//     query stops when theta = (bound from the last NN) + (bound from the social radius) >= f_k.
//   AIS GraphDist (Sec. 5.2, Alg. 3): each NN candidate gets its own point-to-point search. The
//     source side is one Dijkstra from the query vertex whose heap is kept across calls (source-side
//     heap caching); the candidate side is a fresh A* from the candidate towards the query vertex
//     with landmark lower bounds; distances of source-side-processed vertices and of vertices on earlier
//     shortest paths are reused (distance caching).
//   Landmark elimination ("TSA with Landmarks"): a candidate whose lower bound on f is already
//     >= f_k is not evaluated.
// Replaced: incremental NN on a grid / R-tree -> the shared candidate stream (same ef as VecPath).
// Dropped (not applicable in high dimension): the multi-level grid of AIS and its per-cell bounds;
//   without cells the AIS heap degenerates to the order of the NN stream (the TSA spatial list).
// Additions that favour the baseline: a GraphDist call is abandoned once the candidate provably
//   cannot beat f_k; without landmarks the candidate-side search is plain Dijkstra with the bound
//   (candidate-side head) + (source radius); the source-side search does not relax edges beyond f_k.
// Deliberately absent (the difference under test): one shared candidate-side queue for all candidates
//   and the per-vertex cap of k origins.
// The paper is exact; eps relaxes every "lower bound >= f_k" test to (1 + eps) * bound >= f_k.
// None of our components: no work-balanced alternation (wf <= wb), no delayed stream start (the
// stream starts at once), no source-side eps threshold (the source-side search stops relaxing at
// d + w >= f_k, without eps), no merged candidate-side search. Pop cap: max_pops (driver --max_pops).
#pragma once

#include <algorithm>
#include <queue>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

namespace vecpath {

struct SsrqWorkspace {
    std::vector<double> fdist, rg, tdist, lbv, hcache;
    std::vector<u32> fstamp, fprocessed, rstamp, rdone, rpar, tstamp, lbstamp, hstamp;
    u32 q = 0, r = 0;
    explicit SsrqWorkspace(u64 nv)
        : fdist(nv), rg(nv), tdist(nv), lbv(nv), hcache(nv), fstamp(nv, 0), fprocessed(nv, 0),
          rstamp(nv, 0), rdone(nv, 0), rpar(nv, 0), tstamp(nv, 0), lbstamp(nv, 0), hstamp(nv, 0) {}
};

struct SsrqStats {
    u64 fwd_pops = 0, rev_pops = 0;
    u64 nn = 0;             // candidates taken from the stream
    u64 calls = 0;          // GraphDist calls
    u64 exact = 0;          // calls that returned the exact distance
    u64 abandoned = 0;      // calls stopped by the f_k bound
    u64 reused = 0;         // candidates answered from the distance cache
    u64 eliminated = 0;     // landmark / radius elimination
    u64 fprocessed_skip = 0;  // candidate vertex already processed by the social search
    bool capped = false;    // pop cap reached
};

template <class Stream, class DeltaFn>
void ssrq_search(const Graph& G,
                 const Landmarks* lm,
                 double scale,
                 double eps,
                 u32 so,
                 u32 qo,
                 const float* query,
                 DeltaFn&& delta_of,
                 Stream& H,
                 SsrqWorkspace& W,
                 TopK& ex,
                 SsrqStats& S,
                 u64 max_pops = kDefaultMaxPops) {
    const double mul = 1.0 + eps;
    const bool use_h = lm != nullptr;
    S = SsrqStats();
    ex.clear();
    const u32 q = ++W.q;
    const u32 sv = G.objv[so];

    using FP = std::pair<double, u32>;
    std::priority_queue<FP, std::vector<FP>, std::greater<FP>> fpq;
    std::vector<FP> rpq;  // candidate-side heap, emptied at the start of every GraphDist call
    auto rpush = [&](double key, u32 u) {
        rpq.emplace_back(key, u);
        std::push_heap(rpq.begin(), rpq.end(), std::greater<FP>());
    };
    W.fstamp[sv] = q;
    W.fdist[sv] = 0.0;
    fpq.emplace(0.0, sv);
    double tf = 0.0;  // social radius t_p; +inf once the source-side heap is exhausted
    H.start(query);

    auto h_of = [&](u32 u) -> double {
        if (!use_h) return 0.0;
        if (W.hstamp[u] != q) {
            W.hstamp[u] = q;
            W.hcache[u] = lm->lower_bound(sv, u);
        }
        return W.hcache[u];
    };

    u32 rc = 0;  // id of the active GraphDist call, 0 outside a call
    double min_dist = kInf;
    u32 meet = ~0u;

    // One step of the social search (Alg. 1 lines 4-6): process a vertex and score its objects.
    auto fwd_step = [&]() -> bool {
        while (!fpq.empty()) {
            auto [d, u] = fpq.top();
            fpq.pop();
            if (W.fprocessed[u] == q || d > W.fdist[u]) continue;
            W.fprocessed[u] = q;
            tf = d;
            ++S.fwd_pops;
            for (u64 i = G.voff[u]; i < G.voff[u + 1]; ++i) {
                u32 o = G.vobj[i];
                if (o != so && o != qo) ex.push(scale * (double)delta_of(o) + d, o);
            }
            const double fk = ex.worst();
            for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                double nd = d + G.w[e];
                if (nd >= fk) break;  // adjacency is sorted by weight
                u32 v = G.adj[e];
                if (W.fstamp[v] != q || nd < W.fdist[v]) {
                    W.fstamp[v] = q;
                    W.fdist[v] = nd;
                    fpq.emplace(nd, v);
                }
            }
            if (rc && W.rstamp[u] == rc && d + W.rg[u] < min_dist) {  // Alg. 3 lines 9-12
                min_dist = d + W.rg[u];
                meet = u;
            }
            return true;
        }
        tf = kInf;
        return false;
    };

    // Alg. 3. Returns d_G(sv, v), or +inf when the candidate with vector cost c cannot beat f_k.
    auto graph_dist = [&](u32 v, double c) -> double {
        ++S.calls;
        rc = ++W.r;
        min_dist = kInf;
        meet = ~0u;
        rpq.clear();
        W.rstamp[v] = rc;
        W.rg[v] = 0.0;
        W.rpar[v] = v;
        rpush(h_of(v), v);
        double result = kInf;
        while (true) {
            double lb = rpq.empty() ? kInf : (use_h ? rpq.front().first : rpq.front().first + tf);
            double known = std::min(min_dist, lb);
            if (mul * (c + known) >= ex.worst()) {  // cannot enter the result
                W.lbstamp[v] = q;
                W.lbv[v] = known;
                ++S.abandoned;
                break;
            }
            if (min_dist <= lb) {  // Alg. 3 line 7
                result = min_dist;
                ++S.exact;
                break;
            }
            if (S.fwd_pops + S.rev_pops >= max_pops) {
                S.capped = true;
                break;
            }
            bool advanced = fwd_step();  // line 8
            if (W.fprocessed[v] == q) {    // line 1: the source-side search reached the target itself
                result = W.fdist[v];
                meet = ~0u;
                ++S.exact;
                break;
            }
            if (!advanced) {  // every vertex within f_k is processed and v is not among them
                W.lbstamp[v] = q;
                W.lbv[v] = kInf;
                ++S.abandoned;
                break;
            }
            while (!rpq.empty()) {  // line 13
                auto [key, u] = rpq.front();
                std::pop_heap(rpq.begin(), rpq.end(), std::greater<FP>());
                rpq.pop_back();
                if (W.rdone[u] == rc) continue;
                const double g = W.rg[u];
                if (key > g + h_of(u)) continue;  // stale entry
                W.rdone[u] = rc;
                ++S.rev_pops;
                if (W.fprocessed[u] == q) {  // lines 14-18: record the meeting, do not expand
                    if (g + W.fdist[u] < min_dist) {
                        min_dist = g + W.fdist[u];
                        meet = u;
                    }
                    break;
                }
                const double limit = std::min(min_dist, ex.worst() / mul - c);
                for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                    double ng = g + G.w[e];
                    if (ng >= limit) break;  // adjacency is sorted by weight
                    u32 x = G.adj[e];
                    if (W.fprocessed[x] == q) {  // meeting: source distance of x is exact
                        if (ng + W.fdist[x] < min_dist) {
                            min_dist = ng + W.fdist[x];
                            meet = x;
                            W.rstamp[x] = rc;
                            W.rg[x] = ng;
                            W.rpar[x] = u;
                        }
                        continue;
                    }
                    if (W.rdone[x] == rc) continue;
                    if (W.rstamp[x] == rc && ng >= W.rg[x]) continue;
                    double f = ng + h_of(x);
                    // x is not processed by the source-side search, so d_G(sv, x) >= max(h(x), tf).
                    if (f >= limit || ng + tf >= limit) continue;
                    W.rstamp[x] = rc;
                    W.rg[x] = ng;
                    W.rpar[x] = u;
                    rpush(f, x);
                }
                break;
            }
        }
        if (result < kInf) {  // lines 19-20: store the path so later targets on it are answered
            W.tstamp[v] = q;
            W.tdist[v] = result;
            if (meet != ~0u) {
                u32 x = meet;
                for (u32 guard = 0; x != v && guard < 1000000; ++guard) {
                    W.tstamp[x] = q;
                    W.tdist[x] = result - W.rg[x];
                    x = W.rpar[x];
                }
            }
        }
        rc = 0;
        return result;
    };

    while (true) {
        if (S.fwd_pops + S.rev_pops >= max_pops) {
            S.capped = true;
            break;
        }
        fwd_step();  // Alg. 1 lines 4-6
        u32 o = 0;
        float dl = 0;
        bool got = false;
        while (H.next(o, dl)) {  // line 9
            if (o == so || o == qo) continue;
            got = true;
            break;
        }
        if (!got) {  // the NN list ended: finish as the social-first search does
            while (mul * tf < ex.worst() && S.fwd_pops + S.rev_pops < max_pops && fwd_step()) {
            }
            break;
        }
        ++S.nn;
        const double c = scale * (double)dl;
        if (mul * (c + tf) >= ex.worst()) break;  // lines 12-14: theta >= f_k
        const u32 v = G.objv[o];
        if (W.fprocessed[v] == q) {  // line 10: already scored by the social search
            ++S.fprocessed_skip;
            continue;
        }
        if (W.tstamp[v] == q) {  // Alg. 3 line 3
            ++S.reused;
            ex.push(c + W.tdist[v], o);
            continue;
        }
        double lb = std::max(tf, h_of(v));
        if (W.lbstamp[v] == q) lb = std::max(lb, W.lbv[v]);
        if (mul * (c + lb) >= ex.worst()) {  // landmark elimination
            ++S.eliminated;
            continue;
        }
        double d = graph_dist(v, c);
        if (d < kInf) ex.push(c + d, o);
        if (S.capped) break;
    }
}

}  // namespace vecpath
