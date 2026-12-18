// Nanosecond cost profile of vecpath_search, measured once per process on fixed sampled
// inputs. No cost weight is written by hand and nothing is fitted: every weight is a measured
// time divided by the number of events it covers.
//
//   T_start, c_h, T_switch   start samples (20 untimed warm-up samples, then 1,000 timed):
//              T_start  = H.start(q) + first hand-out, 10% trimmed mean (sorted [100, 900));
//              T_switch = start + k hand-outs + k injections + one expansion of each initial
//                         label, 10% trimmed mean (start threshold); median and mean reported;
//              c_h      = sum of start times / sum of their distances over the samples whose
//                         start time lies in [p10, p90].
//   Event weights: 48 calibration queries, alpha in {0.25, 0.5, 0.75, 0.9} x time cap
//              {0.5, 1, 2, 4, 8, 16} ms x 2, random source object, random object vector as query,
//              eps = 0, stream started at once; the side with less measured time so far takes the
//              next step (the time balance an ns-scheduled query runs at). Inside the queries the
//              code is split into blocks by consecutive clock reads (detail::BlockTimer): each
//              read charges the time since the previous one (minus one measured read) to exactly
//              one block, so the blocks add up to the whole run, loop control included:
//                source side   : pop (stale pops, process, meet, loops that did nothing) | vector
//                          distances of the processed vertex's objects | edge relaxations
//                candidate side: label expansion (store, meet, loops that did nothing) | injection |
//                          discarded pop | edge scans | stream hand-out | landmark / hub bound
//              weight = block time / events of that kind over the 48 runs:
//                t_fp = pop / heap pops, t_vecq = vector / source distances, t_fe = edges /
//                source-side edges, t_bp = expansion / label pops, t_binj = injection / injections,
//                t_bdisc = discard / discarded pops, t_be = scans / candidate-side scans,
//                c_hq = stream / stream distances after the start, t_lm / t_hub = bound block /
//                bounds (the isolated means below if fewer than 50 bounds were evaluated).
//   t_vec, t_lm, t_hub, t_row   isolated means over random pairs / vertices: t_vec is reported
//              only (fallback if no source distance occurred), t_row is the hub_row weight.
//
// Sample counts, caps, alphas and the seed are measurement parameters, not cost weights. The
// profile is one text line and replays with no clock reads: a query only adds the stored weights.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecpath/vecpath_search.h"
#include "vecpath/common.h"
#include "vecpath/hub_table.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

namespace vecpath {

struct WorkProfile {
    WorkWeights w{};  // ns per event
    // measured weights (w is built from these)
    double t_fp = 0, t_fe = 0, t_vecq = 0, t_bp = 0, t_binj = 0, t_bdisc = 0, t_be = 0;
    double c_h = 0, c_hq = 0, t_lm_w = 0, t_hub_w = 0, t_row = 0;
    double t_start = 0, t_switch = 0;  // ns, trimmed means; t_switch is the start threshold
    // reported only
    double t_vec = 0, t_lm = 0, t_hub = 0;  // isolated means
    double t_switch_p50 = 0, t_switch_mean = 0, t_start_mean = 0;
    double fwd_r2 = 0, bwd_r2 = 0;  // per-run side time predicted by the weights, 48 runs
    double calib_ms = 0, clock_ns = 0, timed_ms = 0;
    u64 runs = 0, start_samples = 0, n_lm = 0, n_hub = 0;

    std::string line() const {
        char b[2048];
        std::snprintf(b, sizeof b,
                      "t_fp=%.17g t_fe=%.17g t_vecq=%.17g t_bp=%.17g t_binj=%.17g t_bdisc=%.17g "
                      "t_be=%.17g c_h=%.17g c_hq=%.17g t_lm_w=%.17g t_hub_w=%.17g t_row=%.17g "
                      "t_start=%.17g t_switch=%.17g t_vec=%.17g t_lm=%.17g t_hub=%.17g "
                      "t_switch_p50=%.17g t_switch_mean=%.17g t_start_mean=%.17g fwd_r2=%.17g "
                      "bwd_r2=%.17g calib_ms=%.17g clock_ns=%.17g timed_ms=%.17g runs=%llu "
                      "start_samples=%llu n_lm=%llu n_hub=%llu",
                      t_fp, t_fe, t_vecq, t_bp, t_binj, t_bdisc, t_be, c_h, c_hq, t_lm_w, t_hub_w,
                      t_row, t_start, t_switch, t_vec, t_lm, t_hub, t_switch_p50, t_switch_mean,
                      t_start_mean, fwd_r2, bwd_r2, calib_ms, clock_ns, timed_ms,
                      (unsigned long long)runs, (unsigned long long)start_samples,
                      (unsigned long long)n_lm, (unsigned long long)n_hub);
        return b;
    }

    void set_weights() {
        w = WorkWeights();
        w.fwd_process = w.fwd_stale = t_fp;
        w.fwd_edge = t_fe;
        w.fwd_vec = t_vecq;
        w.bwd_label = t_bp;
        w.bwd_inject = t_binj;
        w.bwd_discard = t_bdisc;
        w.bwd_edge = 0;
        w.bwd_scan = t_be;
        w.start_eval = c_h;
        w.stream_eval = c_hq;
        w.lm_ub = t_lm_w;
        w.hub_ub = t_hub_w;
        w.hub_row = t_row;
    }

    static WorkProfile parse(const std::string& s) {
        WorkProfile p;
        std::istringstream in(s);
        std::string tok;
        int seen = 0;
        while (in >> tok) {
            const auto eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq);
            const double v = std::stod(tok.substr(eq + 1));
            double* req[] = {&p.t_fp, &p.t_fe, &p.t_vecq, &p.t_bp, &p.t_binj, &p.t_bdisc, &p.t_be,
                             &p.c_h, &p.c_hq, &p.t_lm_w, &p.t_hub_w, &p.t_row, &p.t_start, &p.t_switch};
            const char* rn[] = {"t_fp", "t_fe", "t_vecq", "t_bp", "t_binj", "t_bdisc", "t_be",
                                "c_h", "c_hq", "t_lm_w", "t_hub_w", "t_row", "t_start", "t_switch"};
            bool done = false;
            for (int i = 0; i < 14 && !done; ++i)
                if (k == rn[i]) *req[i] = v, ++seen, done = true;
            if (done) continue;
            if (k == "t_vec") p.t_vec = v;
            else if (k == "t_lm") p.t_lm = v;
            else if (k == "t_hub") p.t_hub = v;
            else if (k == "t_switch_p50") p.t_switch_p50 = v;
            else if (k == "t_switch_mean") p.t_switch_mean = v;
            else if (k == "t_start_mean") p.t_start_mean = v;
            else if (k == "fwd_r2") p.fwd_r2 = v;
            else if (k == "bwd_r2") p.bwd_r2 = v;
            else if (k == "calib_ms") p.calib_ms = v;
            else if (k == "clock_ns") p.clock_ns = v;
            else if (k == "timed_ms") p.timed_ms = v;
            else if (k == "runs") p.runs = (u64)v;
            else if (k == "start_samples") p.start_samples = (u64)v;
            else if (k == "n_lm") p.n_lm = (u64)v;
            else if (k == "n_hub") p.n_hub = (u64)v;
        }
        if (seen != 14) throw std::runtime_error("work profile: missing fields in '" + s + "'");
        p.set_weights();
        return p;
    }
};

namespace detail {

inline double ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
}

// 10% trimmed mean of v (sorted in place): mean of [n / 10, n - n / 10).
inline double trimmed_mean10(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size(), lo = n / 10, hi = n - n / 10;
    double s = 0;
    for (size_t i = lo; i < hi; ++i) s += v[i];
    return hi > lo ? s / (double)(hi - lo) : 0.0;
}

inline double median_sorted(const std::vector<double>& v) {
    const size_t n = v.size();
    if (n == 0) return 0;
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Centred R^2 of predictions p for y.
inline double r2(const std::vector<double>& y, const std::vector<double>& p) {
    if (y.empty()) return 0;
    double my = 0;
    for (double v : y) my += v;
    my /= (double)y.size();
    double ss = 0, sr = 0;
    for (size_t i = 0; i < y.size(); ++i) ss += (y[i] - my) * (y[i] - my), sr += (y[i] - p[i]) * (y[i] - p[i]);
    return ss > 0 ? 1.0 - sr / ss : 0.0;
}

// Cost of one lap of BlockTimer (clock read, subtraction, accumulation), measured the same way.
inline double measure_lap_ns() {
    using clk = std::chrono::steady_clock;
    volatile double sink = 0;
    double acc = 0;
    auto t_prev = clk::now();
    for (int i = 0; i < 1000; ++i) {
        const auto now = clk::now();
        acc += std::chrono::duration<double, std::nano>(now - t_prev).count();
        t_prev = now;
    }
    sink = sink + acc;
    acc = 0;
    const int n = 100000;
    t_prev = clk::now();
    for (int i = 0; i < n; ++i) {
        const auto now = clk::now();
        acc += std::chrono::duration<double, std::nano>(now - t_prev).count();
        t_prev = now;
    }
    (void)sink;
    return acc / n;
}

}  // namespace detail

inline constexpr double kProfileAlphas[4] = {0.25, 0.5, 0.75, 0.9};
inline constexpr int kProfileCaps = 6;           // time caps 0.5 ms * 2^0 .. 2^5
inline constexpr double kProfileCap0Ns = 500e3;
inline constexpr int kProfileReps = 2;           // 4 alphas x 6 caps x 2 = 48 runs
inline constexpr u64 kProfileMinBounds = 50;     // in-query bound weight needs this many samples
inline constexpr int kProfileStartWarmup = 20;
inline constexpr int kProfileStartSamples = 1000;
inline constexpr int kProfileVecSamples = 10000;
inline constexpr u64 kProfileSeed = 20261202;

// Measures the profile. Data must provide vec(o) (stored vector of object o) and delta(q, o)
// (squared L2). The stream H is the HNSW stream of the queries (same ef, same dedup); W a
// workspace of the search; k results per query; scale_of(alpha) the vector weight of the score.
template <class Stream, class Data, class ScaleOf>
WorkProfile measure_work_profile(const Graph& G, const Landmarks* lm, const HubTable* hubs,
                                 Stream& H, const Data& D, VecPathWorkspace& W, size_t k,
                                 ScaleOf&& scale_of) {
    using clk = std::chrono::steady_clock;
    const auto t_all = clk::now();
    WorkProfile P;
    std::mt19937 rng((std::mt19937::result_type)kProfileSeed);
    std::uniform_int_distribution<u32> pick_obj(0, (u32)G.n - 1);
    std::uniform_int_distribution<u32> pick_v(0, (u32)G.nv - 1);
    volatile double sink = 0;

    // isolated means
    {
        std::vector<std::pair<u32, u32>> s(kProfileVecSamples);
        for (auto& p : s) p = {pick_obj(rng), pick_obj(rng)};
        const auto t0 = clk::now();
        double acc = 0;
        for (const auto& p : s) acc += D.delta(D.vec(p.first), p.second);
        P.t_vec = detail::ns_since(t0) / (double)s.size();
        sink = sink + acc;
    }
    if (lm) {
        std::vector<std::pair<u32, u32>> s(kProfileVecSamples);
        for (auto& p : s) p = {pick_v(rng), pick_v(rng)};
        const auto t0 = clk::now();
        double acc = 0;
        for (const auto& p : s) acc += lm->upper_bound(p.first, p.second);
        P.t_lm = detail::ns_since(t0) / (double)s.size();
        sink = sink + acc;
    }
    if (hubs) {
        std::vector<u32> s(kProfileVecSamples);
        for (auto& v : s) v = pick_v(rng);
        std::vector<double> row;
        auto t0 = clk::now();
        for (u32 v : s) hubs->source_row(v, row);
        P.t_row = detail::ns_since(t0) / (double)s.size();
        hubs->source_row(s[0], row);
        for (auto& v : s) v = pick_v(rng);
        t0 = clk::now();
        double acc = 0;
        for (u32 v : s) acc += hubs->upper_bound(row.data(), v);
        P.t_hub = detail::ns_since(t0) / (double)s.size();
        sink = sink + acc;
    }

    // start samples
    TopK ex(k);
    // The calibration runs schedule by the clock and start the stream at once: no weights are
    // charged (all zero) and no start threshold applies.
    const WorkWeights no_weights{};
    VecPathOptions opt;
    opt.weights = &no_weights;
    opt.eps = 0;
    opt.start_work = 0;
    {
        std::vector<double> starts, switches, evals;
        for (int i = 0; i < kProfileStartWarmup + kProfileStartSamples; ++i) {
            const u32 qo = pick_obj(rng), so = pick_obj(rng);
            const float* q = D.vec(qo);
            auto delta_of = [&](u32 o) { return D.delta(q, o); };
            VecPathStats S;
            detail::VecPathQuery<Stream, decltype(delta_of)> Q(G, lm, hubs, opt, 1.0, so, qo, q,
                                                             delta_of, H, W, ex, S);
            Q.calib_source_row();  // not part of the start: t_row is its own weight
            const auto t0 = clk::now();
            Q.calib_start();
            const double ts = detail::ns_since(t0);
            const u64 ev = Q.calib_stats().stream_evals;
            for (size_t j = 0; j < k; ++j)
                if (!Q.calib_inject()) break;
            Q.calib_expand_queued();
            const double tw = detail::ns_since(t0);
            if (i < kProfileStartWarmup) continue;
            starts.push_back(ts);
            switches.push_back(tw);
            evals.push_back((double)ev);
        }
        const size_t n = starts.size();
        P.start_samples = n;
        double sw = 0, st = 0;
        for (size_t i = 0; i < n; ++i) sw += switches[i], st += starts[i];
        P.t_switch_mean = sw / (double)n;
        P.t_start_mean = st / (double)n;
        std::vector<double> ss = starts;
        std::sort(ss.begin(), ss.end());
        const double p10 = ss[n / 10], p90 = ss[n - 1 - n / 10];
        double cs = 0, ce = 0;
        for (size_t i = 0; i < n; ++i)
            if (starts[i] >= p10 && starts[i] <= p90) cs += starts[i], ce += evals[i];
        P.c_h = ce > 0 ? cs / ce : 0;
        P.t_start = detail::trimmed_mean10(starts);
        P.t_switch = detail::trimmed_mean10(switches);
        P.t_switch_p50 = detail::median_sorted(switches);
    }

    // timed calibration queries
    detail::BlockTimer T;
    P.clock_ns = T.clock_ns = detail::measure_lap_ns();
    struct Run {
        VecPathStats S, s0;
        double tf, tb;
    };
    std::vector<Run> runs;
    for (int rep = 0; rep < kProfileReps; ++rep)
        for (int ci = 0; ci < kProfileCaps; ++ci)
            for (double alpha : kProfileAlphas) {
                const u32 qo = pick_obj(rng), so = pick_obj(rng);
                const float* q = D.vec(qo);
                auto delta_of = [&](u32 o) { return D.delta(q, o); };
                Run r;
                detail::VecPathQuery<Stream, decltype(delta_of)> Q(
                    G, lm, hubs, opt, scale_of(alpha), so, qo, q, delta_of, H, W, ex, r.S);
                Q.calib_run_timed(T, kProfileCap0Ns * (double)(1u << ci), r.s0);
                r.tf = T.run_fwd;
                r.tb = T.run_bwd;
                P.timed_ms += (r.tf + r.tb) / 1e6;
                runs.push_back(r);
            }
    P.runs = runs.size();
    double n_fpop = 0, n_fedge = 0, n_fvec = 0, n_bpop = 0, n_binj = 0, n_bdisc = 0, n_bedge = 0,
           n_bstream = 0;
    for (const Run& r : runs) {
        n_fpop += (double)r.S.fwd_heap_pops;
        n_fedge += (double)r.S.fwd_edges;
        n_fvec += (double)r.S.inball_scored;
        n_bpop += (double)r.S.bwd_pops;
        n_binj += (double)(r.S.injected - r.s0.injected);
        n_bdisc += (double)(r.S.bwd_heap_pops - r.S.bwd_pops);
        n_bedge += (double)r.S.bwd_scans;
        n_bstream += (double)(r.S.stream_evals - r.s0.stream_evals);
    }
    using detail::kBDisc; using detail::kBEdge; using detail::kBHub; using detail::kBInj;
    using detail::kBLm; using detail::kBPop; using detail::kBStream; using detail::kFEdge;
    using detail::kFPop; using detail::kFVec;
    auto ratio = [](double t, double n, double fallback) { return n > 0 ? std::max(0.0, t / n) : fallback; };
    P.t_fp = ratio(T.T[kFPop], n_fpop, 0.0);
    P.t_fe = ratio(T.T[kFEdge], n_fedge, 0.0);
    P.t_vecq = ratio(T.T[kFVec], n_fvec, P.t_vec);
    P.t_bp = ratio(T.T[kBPop], n_bpop, 0.0);
    P.t_binj = ratio(T.T[kBInj], n_binj, 0.0);
    P.t_bdisc = ratio(T.T[kBDisc], n_bdisc, 0.0);
    P.t_be = ratio(T.T[kBEdge], n_bedge, 0.0);
    P.c_hq = ratio(T.T[kBStream], n_bstream, P.c_h);
    P.n_lm = T.calls[kBLm];
    P.n_hub = T.calls[kBHub];
    P.t_lm_w = lm ? (P.n_lm >= kProfileMinBounds ? std::max(0.0, T.T[kBLm] / (double)P.n_lm) : P.t_lm) : 0.0;
    P.t_hub_w = hubs ? (P.n_hub >= kProfileMinBounds ? std::max(0.0, T.T[kBHub] / (double)P.n_hub) : P.t_hub) : 0.0;
    if (!hubs) P.t_row = 0;
    P.set_weights();

    // how well the weights predict each run's side times
    {
        std::vector<double> yf, pf, yb, pb;
        // each injection evaluates every bound table once
        const double ub_w = (lm || hubs) ? (P.t_lm_w + P.t_hub_w) / (double)((lm ? 1 : 0) + (hubs ? 1 : 0)) : 0.0;
        for (const Run& r : runs) {
            const VecPathStats& S = r.S;
            yf.push_back(r.tf);
            pf.push_back(P.t_fp * S.fwd_heap_pops + P.t_fe * S.fwd_edges + P.t_vecq * S.inball_scored);
            yb.push_back(r.tb);
            pb.push_back(P.t_bp * S.bwd_pops + P.t_binj * (S.injected - r.s0.injected) +
                         P.t_bdisc * (S.bwd_heap_pops - S.bwd_pops) + P.t_be * S.bwd_scans +
                         P.c_hq * (S.stream_evals - r.s0.stream_evals) +
                         ub_w * (S.ub_evals - r.s0.ub_evals));
        }
        P.fwd_r2 = detail::r2(yf, pf);
        P.bwd_r2 = detail::r2(yb, pb);
    }
    P.calib_ms = detail::ns_since(t_all) / 1e6;
    (void)sink;
    return P;
}

// Profile file: one text line per measured profile. Line 1 is the WorkProfile; an ablation that
// measures costs of its own appends its line (vecpath_ch.h: a line starting with "ch ").
inline std::vector<std::string> read_profile_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read profile " + path);
    std::vector<std::string> lines;
    for (std::string l; std::getline(in, l);)
        if (!l.empty()) lines.push_back(l);
    if (lines.empty()) throw std::runtime_error("empty profile " + path);
    return lines;
}

inline void write_profile_file(const std::string& path, const std::vector<std::string>& lines) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write profile " + path);
    for (const auto& l : lines) out << l << "\n";
}

// Replays the WorkProfile of profile_in, or measures one (on the calling thread; pin it first).
template <class Stream, class Data, class ScaleOf>
WorkProfile replay_or_measure_work_profile(const std::string& profile_in, const Graph& G,
                                           const Landmarks* lm, const HubTable* hubs, Stream& H,
                                           const Data& D, VecPathWorkspace& W, size_t k,
                                           ScaleOf&& scale_of) {
    if (!profile_in.empty()) return WorkProfile::parse(read_profile_file(profile_in).front());
    return measure_work_profile(G, lm, hubs, H, D, W, k, scale_of);
}

}  // namespace vecpath
