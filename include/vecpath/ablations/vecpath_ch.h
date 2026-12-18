// INTERNAL CONTROL, not a literature baseline: VecPath-Sched + CH  /  VecPath-Sched + CH + ALT.
//
// Our scheduling (calibrated cost-balanced scheduling wf <= wb between the source-side Dijkstra
// from s and the candidate stream, delayed stream start after the measured start cost, source-side
// eps threshold (1 + eps) * (d + w) >= k-th score) with exact CH point-to-point distances in place
// of our shared candidate-side search and pausing. It measures how the scheduler
// behaves on another distance engine (CH extension experiment). The literature baseline
// Vector-First + CH (no source-side search, none of our scheduling) is
// baselines/vector_first_ch.h. The CH engine is a template parameter: RoutingKit's hierarchy
// (routingkit_ch.h, used in the paper) or the built-in one (ch.h).
//
// Each candidate o gets its exact graph distance from one CH query with the upward search of s
// prepared once per query, pruned at (k-th score - c_o).
// + ALT adds the landmark lower-bound filter: drop o if c_o + LB(s, v_o) >= k-th score.
// Stop: (1 + eps) * (source-side head) >= k-th score, or (once the stream has started)
// (1 + eps) * (c_next + source-side head) >= k-th score.
// Costs (ns, no constant written by hand): source-side process / stale pop, source-side edge, source-side
// vector distance, stream distances (start_eval at the start, stream_eval after it) and one
// landmark bound (lm_ub; the lower bound reads the same R table entries as the upper bound the
// profile times) are the weights of our method's profile (work_profile.h). The CH costs are
// measured by measure_vecpath_ch_profile() below: t_prepare (prepare_source), t_ch (one
// query_from_prepared) and the start threshold t_switch (prepare + stream start + k hand-outs + k
// CH queries, the analogue of our t_switch). The stream start costs its distances plus t_prepare.
#pragma once

#include <chrono>
#include <cstdio>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vecpath/vecpath_search.h"
#include "vecpath/ch.h"
#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"
#include "vecpath/work_profile.h"

namespace vecpath {

struct VecPathChWorkspace {
    std::vector<double> fdist;
    std::vector<u32> fstamp;
    u32 cur = 0;
    explicit VecPathChWorkspace(u64 nv) : fdist(nv), fstamp(nv) {}
};

struct VecPathChStats {
    u64 taken = 0, fwd_pops = 0, ch_calls = 0, ch_found = 0, lb_drop = 0;
    u64 fwd_work = 0, bwd_work = 0;
    bool stream_started = false;
};

// Measured CH costs (ns). One line "ch t_prepare=.. t_ch=.. t_switch=.. samples=.." in the profile
// file, after the WorkProfile line.
struct VecPathChProfile {
    double t_prepare = 0, t_ch = 0, t_switch = 0;
    u64 samples = 0, ch_queries = 0;

    std::string line() const {
        char b[512];
        std::snprintf(b, sizeof b,
                      "ch t_prepare=%.17g t_ch=%.17g t_switch=%.17g samples=%llu ch_queries=%llu",
                      t_prepare, t_ch, t_switch, (unsigned long long)samples,
                      (unsigned long long)ch_queries);
        return b;
    }
    static VecPathChProfile parse(const std::string& s) {
        VecPathChProfile p;
        std::istringstream in(s);
        std::string tok;
        int seen = 0;
        while (in >> tok) {
            const auto eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq);
            const double v = std::stod(tok.substr(eq + 1));
            if (k == "t_prepare") p.t_prepare = v, ++seen;
            else if (k == "t_ch") p.t_ch = v, ++seen;
            else if (k == "t_switch") p.t_switch = v, ++seen;
            else if (k == "samples") p.samples = (u64)v;
            else if (k == "ch_queries") p.ch_queries = (u64)v;
        }
        if (seen != 3) throw std::runtime_error("ch profile: missing fields in '" + s + "'");
        return p;
    }
};

// Same sampling as the start samples of work_profile.h (seed kProfileSeed, kProfileStartWarmup
// untimed + kProfileStartSamples timed samples). A sample takes a random source object s and the
// vector of a random object as query, then times prepare_source(s), the stream start, k hand-outs
// and one CH query (no pruning limit, so at least the time of a pruned query) to each handed-out
// candidate. t_prepare and t_switch are 10% trimmed means over the samples, t_ch the 10% trimmed
// mean over all timed CH queries.
template <class ChEngine, class Stream, class Data>
VecPathChProfile measure_vecpath_ch_profile(const Graph& G, ChEngine& ch, Stream& H,
                                        const Data& D, size_t k) {
    using clk = std::chrono::steady_clock;
    std::mt19937 rng((std::mt19937::result_type)kProfileSeed);
    std::uniform_int_distribution<u32> pick_obj(0, (u32)G.n - 1);
    std::vector<double> preps, switches, queries;
    volatile double sink = 0;
    for (int i = 0; i < kProfileStartWarmup + kProfileStartSamples; ++i) {
        const u32 qo = pick_obj(rng), so = pick_obj(rng);
        const auto t0 = clk::now();
        ch.prepare_source(G.objv[so]);
        const double tp = detail::ns_since(t0);
        H.start(D.vec(qo));
        std::vector<double> tq;
        u32 o;
        float dl;
        for (size_t j = 0; j < k && H.next(o, dl); ++j) {
            const auto t1 = clk::now();
            sink = sink + ch.query_from_prepared(G.objv[o], kInf);
            tq.push_back(detail::ns_since(t1));
        }
        const double tw = detail::ns_since(t0);
        if (i < kProfileStartWarmup) continue;
        preps.push_back(tp);
        switches.push_back(tw);
        queries.insert(queries.end(), tq.begin(), tq.end());
    }
    (void)sink;
    VecPathChProfile P;
    P.samples = preps.size();
    P.ch_queries = queries.size();
    P.t_prepare = detail::trimmed_mean10(preps);
    P.t_switch = detail::trimmed_mean10(switches);
    P.t_ch = detail::trimmed_mean10(queries);
    return P;
}

// lm == nullptr: VecPath-Sched + CH; lm != nullptr: VecPath-Sched + CH + ALT.
template <class ChEngine, class Stream, class DeltaFn>
void vecpath_ch_search(const Graph& G,
                          ChEngine& ch,
                          const Landmarks* lm,
                          const WorkWeights& w,
                          const VecPathChProfile& cp,
                          double scale,
                          double eps,
                          u32 so,
                          u32 qo,
                          const float* query,
                          DeltaFn&& delta_of,
                          Stream& H,
                          VecPathChWorkspace& F,
                          TopK& ex,
                          VecPathChStats& R) {
    const u32 sv = G.objv[so];
    R = VecPathChStats();
    ex.clear();
    ++F.cur;
    using FP = std::pair<double, u32>;
    std::priority_queue<FP, std::vector<FP>, std::greater<FP>> fpq;
    F.fstamp[sv] = F.cur;
    F.fdist[sv] = 0.0;
    fpq.emplace(0.0, sv);
    double tf = 0.0;
    double wf = 0, wb = 0;
    bool bwd_init = false;
    bool has_p = false;
    u32 po = 0;
    float pdl = 0;
    auto init_bwd = [&]() {
        if (!bwd_init) {
            bwd_init = true;
            ch.prepare_source(sv);
            H.start(query);
            wb += (double)H.dist_evals() * w.start_eval + cp.t_prepare;
        }
    };
    auto adv = [&]() {
        init_bwd();
        u64 b = H.dist_evals();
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
    while (true) {
        double fk = ex.worst();
        double cur_tf = fpq.empty() ? kInf : fpq.top().first;
        if (cur_tf < kInf) tf = cur_tf;
        if ((1.0 + eps) * cur_tf >= fk) break;
        if (bwd_init) {
            double pc = has_p ? (scale * (double)pdl + tf) : kInf;
            if ((1.0 + eps) * pc >= fk) break;
        }
        if ((wf <= wb || (!bwd_init && wf < cp.t_switch)) && !fpq.empty()) {
            auto [d, u] = fpq.top();
            fpq.pop();
            if (d > F.fdist[u]) {
                wf += w.fwd_stale;
                continue;
            }
            tf = d;
            wf += w.fwd_process;
            ++R.fwd_pops;
            for (u64 i = G.voff[u]; i < G.voff[u + 1]; ++i) {
                u32 o = G.vobj[i];
                if (o == so || o == qo) continue;
                float dl = delta_of(o);
                wf += w.fwd_vec;
                ex.push(scale * (double)dl + d, o);
            }
            fk = ex.worst();
            for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                double nd = d + G.w[e];
                if ((1.0 + eps) * nd >= fk) continue;
                u32 v = G.adj[e];
                wf += w.fwd_edge;
                if (F.fstamp[v] != F.cur || nd < F.fdist[v]) {
                    F.fstamp[v] = F.cur;
                    F.fdist[v] = nd;
                    fpq.emplace(nd, v);
                }
            }
        } else {
            if (!bwd_init) {
                adv();
                continue;
            }
            if (!has_p) break;
            double ci = scale * (double)pdl;
            u32 o = po;
            if (lm) {
                double lb = lm->lower_bound(sv, G.objv[o]);
                wb += w.lm_ub;
                bool drop = ci + lb >= ex.worst();
                if (drop) {
                    ++R.lb_drop;
                    adv();
                    continue;
                }
            }
            double d = ch.query_from_prepared(G.objv[o], ex.worst() - ci);
            ++R.ch_calls;
            wb += cp.t_ch;
            if (d < kInf) {
                ++R.ch_found;
                ex.push(ci + d, o);
            }
            adv();
        }
    }
    R.fwd_work = (u64)wf;
    R.bwd_work = (u64)wb;
    R.stream_started = bwd_init;
}

}  // namespace vecpath
