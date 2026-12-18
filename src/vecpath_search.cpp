// VecPath (vecpath_search.h) over a query set: writes the raw results CSV and the counters CSV.
//
// Method name written to the CSVs: vecpath, vecpath-alt<R> with --landmarks, then "-hub" with
// --hub_table ("-hub<B>" for a budget other than 64) and "-nopause" / "-nocostbal" / "-nodelay"
// for the ablation switches (overridable with --label).
//
// Costs: the nanosecond profile (work_profile.h) is measured at start-up on the pinned CPU, or
// replayed from --profile_in (a file an earlier measurement wrote). Its event weights drive the
// cost-balanced scheduling and its t_switch is the delayed-start threshold. The profile used is
// written to --profile_out (default <out_raw>.profile) and printed. Per-(eps, alpha) means of the
// pausing counters (paused and resumed labels) are printed at the end.
//
// Ablations (one component each; the ablation study replays the main run's profile):
//   --no_pause    never pause a label (w/o Pause)
//   --no_costbal  1:1 step alternation instead of cost balance after the stream start (w/o Cost-Bal)
//   --no_delay    start the candidate stream before the first step, t_switch = 0 (w/o Delay)
// --stats_out FILE writes per-query statistics (columns below). It makes the search keep extra
// per-object marks, so a run with --stats_out is not a timing run; its results equal those of the
// same run without it.
//   one row per timed query (warm-up runs are not written): eps, alpha, query, stop_side
//   (1 source-side stop, 2 candidate-side stop, 0 other), stream_started, event counts (fwd_heap_pops, fwd_pops,
//   fwd_edges, inball_scored, bwd_heap_pops, bwd_pops, bwd_scans, injected, stream_evals,
//   start_evals, ub_evals, hub_bounded, paused, resumed, overflow_labels), cost estimates in ns:
//   fwd_cost_ns (source side: graph + vector distances), bwd_cost_ns (candidate side: HNSW +
//   graph search), fvec_cost_ns (source-side vector distances), hnsw_cost_ns (stream distances),
//   then resumed_origins (|R|), max_admitted (labels admitted at one vertex), k_plus_R, ans,
//   ans_zero, ans_pushed, ans_pushed_zero (VecPathTrace in vecpath_search.h), pop_cap, and
//   bound_violated (max_admitted > k + |R|, must be 0).
//   The four cost phases of the paper: source graph = fwd_cost_ns - fvec_cost_ns, source vectors
//   = fvec_cost_ns, HNSW = hnsw_cost_ns, candidate graph = bwd_cost_ns - hnsw_cost_ns.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include "vecpath/bench.h"
#include "vecpath/vecpath_search.h"
#include "vecpath/hub_table.h"
#include "vecpath/work_profile.h"

using namespace vecpath;

namespace {

struct Args : CommonArgs {
    std::string landmarks, hub_table, profile_in, profile_out, stats_out;
    u32 num_landmarks = 64;
    u64 max_pops = kDefaultMaxPops;
    bool no_pause = false, no_costbal = false, no_delay = false;
};

// Sums of the pausing counters over the queries of one (eps, alpha) cell (warm-up excluded).
struct PauseSums {
    u64 queries = 0, paused = 0, resumed = 0, overflow = 0, hub_bounded = 0, not_started = 0;
    u64 bound_violations = 0, max_admitted = 0;
};

template <class Stream>
int run(const Args& A, Dataset& D, const Landmarks* lm, const HubTable* hubs, VecPathWorkspace& W,
        const WorkProfile& P) {
    const Graph& G = D.G;
    Stream H(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    TopK ex(A.k);
    VecPathOptions opt;
    opt.max_pops = A.max_pops;
    opt.weights = &P.w;
    opt.start_work = A.no_delay ? 0.0 : P.t_switch;
    opt.no_pause = A.no_pause;
    opt.no_costbal = A.no_costbal;
    VecPathTrace trace;
    std::ofstream st;
    if (!A.stats_out.empty()) {
        opt.trace = &trace;
        st.open(A.stats_out);
        if (!st) throw std::runtime_error("cannot write --stats_out " + A.stats_out);
        st << "eps,alpha,query,stop_side,stream_started,fwd_heap_pops,fwd_pops,fwd_edges,inball_scored,"
              "bwd_heap_pops,bwd_pops,bwd_scans,injected,stream_evals,start_evals,ub_evals,hub_bounded,"
              "paused,resumed,overflow_labels,fwd_cost_ns,bwd_cost_ns,fvec_cost_ns,hnsw_cost_ns,"
              "resumed_origins,max_admitted,k_plus_R,ans,ans_zero,ans_pushed,ans_pushed_zero,pop_cap,"
              "bound_violated\n"
           << std::setprecision(12);
    }

    std::string method = A.label;
    if (method.empty()) {
        method = lm ? "vecpath-alt" + std::to_string(lm->count) : std::string("vecpath");
        if (hubs) method += hubs->B == HubTable::kDefaultHubs ? "-hub" : "-hub" + std::to_string(hubs->B);
        if (A.no_pause) method += "-nopause";
        if (A.no_costbal) method += "-nocostbal";
        if (A.no_delay) method += "-nodelay";
    }
    const size_t nq = D.num_queries();

    pin_single_thread(A.cpu);
    std::cerr << "vecpath_search " << method << " ef " << A.ef << " dim " << A.dim << " candidates "
              << A.candidates << " start_work_ns " << opt.start_work << " (profile t_switch "
              << P.t_switch << ")" << (A.no_pause ? " no_pause" : "") << (A.no_costbal ? " no_costbal" : "")
              << (A.stats_out.empty() ? "" : " stats_out " + A.stats_out) << "\n";
    auto raw = open_raw(A.out_raw);
    std::map<std::pair<double, double>, PauseSums> sums;
    auto rows = run_grid(method, parse_double_list(A.eps), parse_double_list(A.alphas), nq, raw,
                         [&](size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* query = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(query, o); };
        opt.eps = eps;
        VecPathStats S;
        vecpath_search(G, lm, hubs, opt, D.scale.vector_weight(alpha), so, qo, query, delta_of, H, W, ex, S);
        R.stream_started = S.stream_started;
        R.start_fwd_work = S.start_fwd_work;
        R.start_work = S.start_work;
        R.taken = S.injected;
        R.lb_drop = S.inj_drop_lb;
        R.ub_resolved = S.inj_ub_resolved;
        R.tf_drop = S.inj_drop_tf;
        R.fwd_pops = S.fwd_pops;
        R.bwd_pops = S.bwd_pops;
        R.fwd_work = S.fwd_work;
        R.bwd_work = S.bwd_work;
        R.pop_cap = S.fwd_pops + S.bwd_pops >= opt.max_pops;
        // a query that never started the stream reports 0 (H still holds the previous query)
        R.yield_cap = S.stream_started ? H.yield_capped() : false;
        R.yielded = S.stream_started ? H.yielded() : 0;
        PauseSums& C = sums[{eps, alpha}];
        // run_grid runs queries 0 and 1 once as warm-up before the nq queries of a cell
        const long qi = (long)(++C.queries) - 3;
        const bool violated = trace.max_admitted > A.k + trace.resumed_origins;
        if (qi >= 0) {
            C.paused += S.paused;
            C.resumed += S.resumed;
            C.overflow += S.overflow_labels;
            C.hub_bounded += S.hub_bounded;
            C.not_started += !S.stream_started;
            C.bound_violations += violated;
            C.max_admitted = std::max(C.max_admitted, trace.max_admitted);
        }
        if (opt.trace && qi >= 0) {
            const double hnsw = (double)S.start_evals * P.w.start_eval +
                                (double)(S.stream_evals - S.start_evals) * P.w.stream_eval;
            st << eps << ',' << alpha << ',' << qi << ',' << S.stop_side << ',' << S.stream_started << ','
               << S.fwd_heap_pops << ',' << S.fwd_pops << ',' << S.fwd_edges << ',' << S.inball_scored << ','
               << S.bwd_heap_pops << ',' << S.bwd_pops << ',' << S.bwd_scans << ',' << S.injected << ','
               << S.stream_evals << ',' << S.start_evals << ',' << S.ub_evals << ',' << S.hub_bounded << ','
               << S.paused << ',' << S.resumed << ',' << S.overflow_labels << ',' << S.fwd_cost << ','
               << S.bwd_cost << ',' << (double)S.inball_scored * P.w.fwd_vec << ',' << hnsw << ','
               << trace.resumed_origins << ',' << trace.max_admitted << ',' << (A.k + trace.resumed_origins)
               << ',' << trace.answers << ',' << trace.answers_zero << ',' << trace.answers_pushed << ','
               << trace.answers_pushed_zero << ',' << R.pop_cap << ',' << violated << '\n';
        }
        return ex;
    });
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    for (const auto& [key, C] : sums) {
        const double n = (double)(C.queries - 2);
        std::cerr << "eps " << key.first << " alpha " << key.second << " per query: paused "
                  << C.paused / n << " resumed " << C.resumed / n << " overflow_labels "
                  << C.overflow / n << " hub_bounded " << C.hub_bounded / n
                  << "; queries without stream start " << C.not_started;
        if (opt.trace)
            std::cerr << "; max labels admitted at a vertex " << C.max_admitted << ", label-bound violations "
                      << C.bound_violations;
        std::cerr << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args A;
    po::options_description desc("vecpath_search: VecPath over a query set");
    A.add_to(desc, true, true);
    desc.add_options()
        ("landmarks", po::value(&A.landmarks)->default_value(""),
         "ALT landmark table (lm_build output); empty: none")
        ("num_landmarks", po::value(&A.num_landmarks)->default_value(64), "landmarks in the table")
        ("hub_table", po::value(&A.hub_table)->default_value(""),
         "hub distance table (hub_build output); empty: none")
        ("max_pops", po::value(&A.max_pops)->default_value(kDefaultMaxPops), "pop cap per query")
        ("no_pause", po::bool_switch(&A.no_pause), "ablation w/o Pause: never pause a label")
        ("no_costbal", po::bool_switch(&A.no_costbal),
         "ablation w/o Cost-Bal: 1:1 step alternation instead of cost balance")
        ("no_delay", po::bool_switch(&A.no_delay), "ablation w/o Delay: start the candidate stream at once")
        ("stats_out", po::value(&A.stats_out)->default_value(""),
         "per-query statistics CSV (not a timing run); empty: none")
        ("profile_in", po::value(&A.profile_in)->default_value(""),
         "replay this cost profile (work_profile.h); empty: measure at start-up")
        ("profile_out", po::value(&A.profile_out)->default_value(""),
         "write the profile used here (default: <out_raw>.profile)");
    if (!parse_args(argc, argv, desc)) return 0;

    Dataset D = Dataset::load(A);
    Landmarks L;
    const Landmarks* lm = nullptr;
    if (!A.landmarks.empty()) {
        L = Landmarks::load(A.landmarks, D.G.nv, A.num_landmarks);
        lm = &L;
        std::cerr << "landmarks loaded " << L.bytes() << " bytes from " << A.landmarks << "\n";
    }
    HubTable HT;
    const HubTable* hubs = nullptr;
    if (!A.hub_table.empty()) {
        HT = HubTable::load(A.hub_table, D.G.nv);
        hubs = &HT;
        std::cerr << "hub table loaded: " << HT.B << " hubs, " << HT.file_bytes() << " bytes from "
                  << A.hub_table << "\n";
    }
    // The profile is always measured on the HNSW stream (also with --candidates exact).
    VecPathWorkspace W(D.G.nv, D.G.n, A.k);
    pin_single_thread(A.cpu);
    HnswCandidateStream calib(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    const WorkProfile P = replay_or_measure_work_profile(
        A.profile_in, D.G, lm, hubs, calib, D, W, A.k,
        [&](double a) { return D.scale.vector_weight(a); });
    std::cerr << (A.profile_in.empty() ? "PROFILE measured " : "PROFILE replayed ") << P.line()
              << "\n";
    write_profile_file(A.profile_out.empty() ? A.out_raw + ".profile" : A.profile_out, {P.line()});

    if (A.candidates == "exact") return run<ExactCandidateStream>(A, D, lm, hubs, W, P);
    if (A.candidates == "hnsw") return run<HnswCandidateStream>(A, D, lm, hubs, W, P);
    std::cerr << "unknown --candidates " << A.candidates << "\n";
    return 2;
}
