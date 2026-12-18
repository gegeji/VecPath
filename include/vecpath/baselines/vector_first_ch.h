// LITERATURE BASELINE: Vector-First + CH (SPA-CH / IER-CH).
//
// Sources:
//   - Mouratidis, Li, Tang, Mamoulis, "Joint Search by Social and Spatial Proximity", IEEE TKDE
//     27(3), 2015: SPA, the spatial-first algorithm (Sec. 4.1): take users in ascending spatial
//     distance, compute each one's social (graph) distance directly, stop when the spatial term
//     alone reaches f_k. Sec. 6 (Fig. 8) evaluates SPA-CH, i.e. SPA with the graph distance
//     computed by a contraction hierarchy.
//   - Papadias, Zhang, Mamoulis, Tao, "Query processing in spatial network databases", VLDB 2003:
//     IER, incremental Euclidean restriction (Sec. 4.1).
//   - Abeywickrama, Cheema, Taniar, "k-Nearest Neighbors on Road Networks: A Journey in
//     Experimentation and In-Memory Implementation", PVLDB 9(6), 2016: IER with a fast
//     point-to-point oracle (IER-CH, IER-PHL), Sec. 5 "IER Revisited".
//   - CH: Geisberger, Sanders, Schultes, Delling, WEA 2008. The engine is a template parameter:
//     RoutingKit's hierarchy (routingkit_ch.h, used in the paper) or the built-in one (ch.h).
//
// Algorithm (one query (q, s), score f(o) = c_o + d_G(s, v_o), c_o = scale * delta(q, x_o)):
//   prepare the CH upward search of s once; take candidates o from the shared HNSW candidate
//   stream in ascending delta; skip the source and query objects; stop as soon as
//   (1 + eps) * c_o >= f_k (the next candidate and every later one has f >= c >= f_k / (1 + eps));
//   otherwise d = CH distance d_G(s, v_o), pruned at f_k - c_o (a longer distance cannot enter the
//   result; the pruning never changes the result), and push (c_o + d, o).
//
// Minimal adaptation to vectors (the only changes):
//   - incremental NN over a grid / R-tree -> the shared HNSW layer-0 candidate stream (same index,
//     ef and dedup map as all other methods);
//   - stop rule: IER stops on the Euclidean lower bound of the network distance; here delta is not
//     a bound on d_G, so the stop uses the score lower bound c_o (d_G >= 0), as SPA does;
//   - eps: the paper algorithms are exact; eps relaxes the single stop test to
//     (1 + eps) * c_next >= f_k (eps = 0 is the original algorithm). The CH pruning limit is not
//     relaxed.
//   - optional candidate cap max_cands (0 = no cap); reaching it is reported (yield_capped).
//
// With landmarks (lm != nullptr) this is the matched internal control VF + CH + ALT of the CH
// extension experiment, not a literature baseline: a candidate with c_o + LB(s, v_o) >= f_k is
// skipped without a CH query (LB = ALT lower bound, the same filter as VecPath-Sched + CH + ALT).
//
// Deliberately ABSENT (components of our method, see vecpath_search.h, and of the ablations in
// include/vecpath/ablations/): no source-side Dijkstra from s, no cost-balanced scheduling, no delayed
// stream start, no source-side eps threshold, no shared candidate-side search.
#pragma once

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

namespace vecpath {

struct VectorFirstChStats {
    u64 taken = 0;     // candidates taken from the stream (source / query objects excluded)
    u64 ch_calls = 0;  // CH point-to-point queries
    u64 ch_found = 0;  // CH queries that returned a distance below the pruning limit
    u64 lb_drop = 0;   // candidates skipped by the ALT filter (with landmarks only)
    bool stream_exhausted = false;  // the stream ended (or hit its cap) before the stop rule
};

// ch: any CH engine with prepare_source(s) and query_from_prepared(t, limit) (ch.h,
// routingkit_ch.h). lm: ALT landmarks for VF + CH + ALT, nullptr for the literature baseline.
template <class ChEngine, class Stream, class DeltaFn>
void vector_first_ch_search(const Graph& G,
                            ChEngine& ch,
                            const Landmarks* lm,
                            double scale,
                            double eps,
                            u32 so,
                            u32 qo,
                            const float* query,
                            DeltaFn&& /*delta_of: the stream already returns delta*/,
                            Stream& H,
                            TopK& ex,
                            VectorFirstChStats& S) {
    S = VectorFirstChStats();
    ex.clear();
    const double mul = 1.0 + eps;
    const u32 sv = G.objv[so];
    ch.prepare_source(sv);
    H.start(query);
    u32 o;
    float dl;
    while (true) {
        if (!H.next(o, dl)) {
            S.stream_exhausted = true;
            break;
        }
        if (o == so || o == qo) continue;
        ++S.taken;
        const double c = scale * (double)dl;
        const double fk = ex.worst();
        if (mul * c >= fk) break;
        if (lm && c + lm->lower_bound(sv, G.objv[o]) >= fk) {
            ++S.lb_drop;
            continue;
        }
        const double d = ch.query_from_prepared(G.objv[o], fk - c);
        ++S.ch_calls;
        if (d < kInf) {
            ++S.ch_found;
            ex.push(c + d, o);
        }
    }
}

}  // namespace vecpath
