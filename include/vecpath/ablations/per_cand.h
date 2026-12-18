// STRUCTURAL CONTROL, not a literature baseline: w/o Shared (per-candidate A*; binary per_cand_search).
//
// VecPath scheduling (calibrated cost-balanced scheduling wf <= wb, delayed stream start after
// start_work, source-side eps threshold) plus the landmark filter (with landmarks), but every candidate
// gets its own point-to-point search instead of VecPath's shared candidate-side search. It
// evaluates VecPath without the shared candidate-side search; it also differs from VecPath in no
// pausing / hub table / per-vertex cap, and the A* does not advance the source-side
// search. Its approximate stop is (1 + eps)(c + t), which matches VecPath's exact stop at eps = 0
// and is looser than VecPath's min-term stop for eps > 0.
//
// A source-side Dijkstra from s and the candidate stream alternate by work. A candidate whose vertex
// the source-side search has processed was already scored; otherwise it is dropped if
// c + max(t, LB(s, v)) >= k-th score (LB = 0 without landmarks); otherwise its graph distance is computed by one
// point-to-point A* from the candidate towards s that uses the source-side search as the s side.
//
// A* heuristic: h(x) = fdist(x) if x is processed by the source-side search, else max(t, LB(s, x)), with
// t the key at the head of the source-side heap. Both parts are consistent (unprocessed vertices have
// d(s, x) >= t, processed ones carry the exact distance; the max of consistent heuristics is
// consistent), so the first processed vertex the A* pops gives key = d(s, v). The A* is abandoned
// once c + (head key) >= k-th score. The source-side search does not advance during one A*.
// Costs: the measured ns weights of VecPath's profile (work_profile.h), event by event: source-side
// process / stale pop, source-side edge and source-side vector distance as in VecPath; stream start distances
// start_eval, later stream distances stream_eval; one landmark bound lm_ub (a landmark lower
// bound reads the same R table entries as the upper bound the profile times; no cost without
// landmarks); A* pop bwd_label
// (store and expand one label), A* edge bwd_scan. start_work is the profile's t_switch.
#pragma once

#include <algorithm>
#include <queue>
#include <utility>
#include <vector>

#include "vecpath/vecpath_search.h"
#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

namespace vecpath {

struct PerCandWorkspace {
    std::vector<double> pf, rg, hc;
    std::vector<u32> pfst, pfset, rst, rdone, hst;
    u32 pcur = 0, rcur = 0;
    std::vector<std::pair<double, u32>> rpq;
    explicit PerCandWorkspace(u64 nv)
        : pf(nv), rg(nv), hc(nv), pfst(nv, 0), pfset(nv, 0), rst(nv, 0), rdone(nv, 0), hst(nv, 0) {
        rpq.reserve(1 << 16);
    }
};

struct PerCandStats {
    u64 taken = 0;         // candidates taken from the stream
    u64 processed_skip = 0;  // candidate vertex already processed by the source-side search
    u64 lb_drop = 0;       // dropped by c + max(t, LB) >= k-th score
    u64 exact_calls = 0, exact_done = 0, abandoned = 0;
    u64 rev_pops = 0, fwd_pops = 0, rev_edges = 0;
    u64 fwd_work = 0, bwd_work = 0;
    bool pop_cap = false;
    bool stream_started = false;
};

template <class Stream, class DeltaFn>
void per_cand_search(const Graph& G,
                         const Landmarks* lm,  // nullptr: no landmarks (LB = 0)
                         const WorkWeights& w,
                         double start_work,
                         double scale,
                         double eps,
                         u32 so,
                         u32 qo,
                         const float* query,
                         DeltaFn&& delta_of,
                         Stream& H,
                         PerCandWorkspace& P,
                         TopK& ex,
                         PerCandStats& R,
                         u64 max_pops = kDefaultMaxPops) {
    using FP = std::pair<double, u32>;
    const u32 sv = G.objv[so];
    R = PerCandStats();
    ex.clear();
    const u32 cur = ++P.pcur;
    std::priority_queue<FP, std::vector<FP>, std::greater<FP>> fpq;
    P.pfst[sv] = cur;
    P.pf[sv] = 0.0;
    fpq.emplace(0.0, sv);
    double tf = 0.0;
    double wf = 0, wb = 0;
    bool bwd_init = false, has_p = false;
    u32 po = 0;
    float pdl = 0;
    auto hv = [&](u32 u) -> double {
        if (!lm) return 0.0;
        if (P.hst[u] == cur) return P.hc[u];
        const double h = lm->lower_bound(sv, u);
        P.hst[u] = cur;
        P.hc[u] = h;
        wb += w.lm_ub;
        return h;
    };
    auto init_bwd = [&]() {
        if (!bwd_init) {
            bwd_init = true;
            H.start(query);
            wb += (double)H.dist_evals() * w.start_eval;
        }
    };
    auto adv = [&]() {
        init_bwd();
        const u64 b = H.dist_evals();
        has_p = false;
        u32 o;
        float dl;
        while (H.next(o, dl)) {
            if (o == so || o == qo) continue;
            has_p = true;
            po = o;
            pdl = dl;
            ++R.taken;
            break;
        }
        wb += (double)(H.dist_evals() - b) * w.stream_eval;
    };
    // A* from candidate vertex v towards s; d(s, v), or +inf if c + lower bound reaches f_k.
    auto astar = [&](u32 v, double ci) -> double {
        const u32 rc = ++P.rcur;
        auto& rpq = P.rpq;
        rpq.clear();
        P.rst[v] = rc;
        P.rg[v] = 0.0;
        rpq.emplace_back(std::max(tf, hv(v)), v);
        double res = kInf;
        while (!rpq.empty()) {
            auto [key, u] = rpq.front();
            std::pop_heap(rpq.begin(), rpq.end(), std::greater<FP>());
            rpq.pop_back();
            if (P.rdone[u] == rc) continue;
            if (ci + key >= ex.worst()) break;  // cannot enter the top k
            P.rdone[u] = rc;
            ++R.rev_pops;
            wb += w.bwd_label;
            if (P.pfset[u] == cur) {  // key = g + d(s, u) = d(s, v)
                res = key;
                break;
            }
            if (R.fwd_pops + R.rev_pops >= max_pops) {
                R.pop_cap = true;
                break;
            }
            const double g = P.rg[u], limit = ex.worst() - ci;
            for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                const double ng = g + G.w[e];
                if (ng >= limit) break;  // adjacency sorted by weight
                const u32 x = G.adj[e];
                wb += w.bwd_scan;
                ++R.rev_edges;
                if (P.rdone[x] == rc) continue;
                if (P.rst[x] == rc && ng >= P.rg[x]) continue;
                double f;
                if (P.pfset[x] == cur) {
                    f = ng + P.pf[x];
                } else {
                    if (ng + tf >= limit) continue;
                    f = ng + std::max(tf, hv(x));
                }
                if (f >= limit) continue;
                P.rst[x] = rc;
                P.rg[x] = ng;
                rpq.emplace_back(f, x);
                std::push_heap(rpq.begin(), rpq.end(), std::greater<FP>());
            }
        }
        return res;
    };
    while (true) {
        if (R.fwd_pops + R.rev_pops >= max_pops) {
            R.pop_cap = true;
            break;
        }
        double fk = ex.worst();
        const double cur_tf = fpq.empty() ? kInf : fpq.top().first;
        if (cur_tf < kInf) tf = cur_tf;
        if ((1.0 + eps) * cur_tf >= fk) break;
        if (bwd_init) {
            const double pc = has_p ? (scale * (double)pdl + tf) : kInf;
            if ((1.0 + eps) * pc >= fk) break;
        }
        if ((wf <= wb || (!bwd_init && wf < start_work)) && !fpq.empty()) {
            auto [d, u] = fpq.top();
            fpq.pop();
            if (P.pfset[u] == cur || d > P.pf[u]) {
                wf += w.fwd_stale;
                continue;
            }
            P.pfset[u] = cur;
            tf = d;
            wf += w.fwd_process;
            ++R.fwd_pops;
            for (u64 i = G.voff[u]; i < G.voff[u + 1]; ++i) {
                const u32 o = G.vobj[i];
                if (o == so || o == qo) continue;
                const float dl = delta_of(o);
                wf += w.fwd_vec;
                ex.push(scale * (double)dl + d, o);
            }
            fk = ex.worst();
            for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                const double nd = d + G.w[e];
                if ((1.0 + eps) * nd >= fk) break;  // adjacency sorted by weight
                const u32 v = G.adj[e];
                wf += w.fwd_edge;
                if (P.pfst[v] != cur || nd < P.pf[v]) {
                    P.pfst[v] = cur;
                    P.pf[v] = nd;
                    fpq.emplace(nd, v);
                }
            }
        } else {
            if (!bwd_init) {
                adv();
                continue;
            }
            if (!has_p) break;
            const double ci = scale * (double)pdl;
            const u32 o = po, v = G.objv[o];
            if (P.pfset[v] == cur) {  // already scored by the source-side search
                ++R.processed_skip;
                adv();
                continue;
            }
            const double lb = std::max(tf, hv(v));
            if (ci + lb >= ex.worst()) {
                ++R.lb_drop;
                adv();
                continue;
            }
            ++R.exact_calls;
            const double d = astar(v, ci);
            if (d < kInf) {
                ++R.exact_done;
                ex.push(ci + d, o);
            } else {
                ++R.abandoned;
            }
            adv();
        }
    }
    R.fwd_work = (u64)wf;
    R.bwd_work = (u64)wb;
    R.stream_started = bwd_init;
}

}  // namespace vecpath
