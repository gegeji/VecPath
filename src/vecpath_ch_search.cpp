// VecPath-Sched + CH (+ ALT) (include/vecpath/ablations/vecpath_ch.h) over a query set, optionally
// paired with Vector-First + CH (+ ALT) in the same process (the CH extension experiment).
//
// --method: one name or a comma-separated list of
//   vecpath-ch      VecPath scheduling, one pruned CH query per candidate
//   vecpath-ch-alt  the same with the ALT lower-bound filter (needs --landmarks)
//   vf-ch           Vector-First + CH (baselines/vector_first_ch.h)
//   vf-ch-alt       VF + CH + ALT, the matched internal control (needs --landmarks)
// One method runs the usual grid (eps x alpha). Several methods run alpha by alpha: for each alpha
// every listed method in the given order over all eps values (same process, same core, same
// profile, same CH); all rows go to the same CSVs, told apart by the method column.
//
// CH engine: --rkch FILE loads a RoutingKit hierarchy (rk_ch_build output; needs a build with
// RoutingKit), otherwise the built-in hierarchy (ch.h) is built at start-up from the on-disk
// adjacency. Either is checked against Dijkstra on 20 random pairs (exit code 6 on a mismatch).
// Method labels gain "rk" with --rkch (vecpath-rkch-alt, vf-rkch-alt, ...); --label overrides
// the label of a single method.
//
// Costs: the ns profile of our method with the same landmarks (or none) and no hub table, plus the
// measured CH costs (prepare, one query, start threshold), both measured at start-up on the pinned
// CPU or replayed from --profile_in (line 1 the WorkProfile, e.g. from vecpath_search; a "ch " line
// if present, else the CH costs are measured on the engine in use). The profile used is written
// to --profile_out (default <out_raw>.profile).
// Candidate cap: --max_cands N objects per query (default 200,000 as for the other methods;
// 0: no cap).
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "vecpath/ablations/vecpath_ch.h"
#include "vecpath/baselines/vector_first_ch.h"
#include "vecpath/bench.h"
#include "vecpath/ch.h"
#ifdef VECPATH_WITH_ROUTINGKIT
#include "vecpath/routingkit_ch.h"
#endif

using namespace vecpath;

namespace {

struct Args : CommonArgs {
    std::string method, rkch, landmarks, profile_in, profile_out;
    u32 num_landmarks = 64;
    size_t max_cands = HnswCandidateStream::kDefaultMaxYield;
};

bool known_method(const std::string& m) {
    return m == "vecpath-ch" || m == "vecpath-ch-alt" || m == "vf-ch" || m == "vf-ch-alt";
}
bool uses_alt(const std::string& m) { return m.size() > 4 && m.compare(m.size() - 4, 4, "-alt") == 0; }

// "vecpath-ch-alt" -> "vecpath-rkch-alt" with the RoutingKit engine
std::string label_of(const Args& A, const std::string& m, size_t n_methods) {
    if (n_methods == 1 && !A.label.empty()) return A.label;
    if (A.rkch.empty()) return m;
    const size_t p = m.find("-ch");
    return m.substr(0, p) + "-rkch" + m.substr(p + 3);
}

template <class Stream, class ChEngine>
int run(const Args& A, const std::vector<std::string>& methods, Dataset& D, ChEngine& ch,
        const Landmarks* lm, const WorkProfile& WP, const VecPathChProfile& CP) {
    const Graph& G = D.G;
    Stream H(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    H.set_max_yield(A.max_cands ? A.max_cands : std::numeric_limits<size_t>::max());
    VecPathChWorkspace F(G.nv);
    TopK ex(A.k);
    const size_t nq = D.num_queries();
    pin_single_thread(A.cpu);
    auto raw = open_raw(A.out_raw);
    // one query of method m (index into methods)
    auto query = [&](const std::string& m, size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* q = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(q, o); };
        const Landmarks* l = uses_alt(m) ? lm : nullptr;
        if (m.rfind("vf-", 0) == 0) {
            VectorFirstChStats S;
            vector_first_ch_search(G, ch, l, D.scale.vector_weight(alpha), eps, so, qo, q, delta_of, H, ex, S);
            R.taken = S.taken;
            R.ch_calls = S.ch_calls;
            R.ch_found = S.ch_found;
            R.lb_drop = S.lb_drop;
            R.yield_cap = H.yield_capped();
            R.yielded = H.yielded();
            return ex;
        }
        VecPathChStats S;
        vecpath_ch_search(G, ch, l, WP.w, CP, D.scale.vector_weight(alpha), eps, so, qo, q, delta_of, H, F,
                             ex, S);
        R.taken = S.taken;
        R.fwd_pops = S.fwd_pops;
        R.ch_calls = S.ch_calls;
        R.ch_found = S.ch_found;
        R.lb_drop = S.lb_drop;
        R.fwd_work = S.fwd_work;
        R.bwd_work = S.bwd_work;
        if (S.stream_started) {
            R.yield_cap = H.yield_capped();
            R.yielded = H.yielded();
        }
        return ex;
    };
    const auto eps = parse_double_list(A.eps), alphas = parse_double_list(A.alphas);
    std::vector<CounterRow> rows;
    if (methods.size() == 1) {
        const std::string& m = methods[0];
        rows = run_grid(label_of(A, m, 1), eps, alphas, nq, raw,
                        [&](size_t i, double a, double e, CounterRow& R) -> const TopK& { return query(m, i, a, e, R); });
    } else {
        for (double a : alphas)
            for (const std::string& m : methods) {
                auto r = run_grid(label_of(A, m, methods.size()), eps, {a}, nq, raw,
                                  [&](size_t i, double al, double e, CounterRow& R) -> const TopK& {
                                      return query(m, i, al, e, R);
                                  });
                rows.insert(rows.end(), r.begin(), r.end());
                std::cerr << label_of(A, m, methods.size()) << " alpha " << a << " done\n";
            }
    }
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    return 0;
}

template <class ChEngine>
int run_engine(const Args& A, const std::vector<std::string>& methods, Dataset& D, ChEngine& ch,
               const Landmarks* lm) {
    if (!verify_ch(D.G, ch)) return 6;
    pin_single_thread(A.cpu);
    WorkProfile WP;
    VecPathChProfile CP;
    {
        // measured on the HNSW stream; our search's workspace is freed before the queries
        HnswCandidateStream calib(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
        std::vector<std::string> in;
        if (!A.profile_in.empty()) in = read_profile_file(A.profile_in);
        if (!in.empty()) {
            WP = WorkProfile::parse(in.front());
        } else {
            VecPathWorkspace W(D.G.nv, D.G.n, A.k);
            WP = measure_work_profile(D.G, lm, nullptr, calib, D, W, A.k,
                                      [&](double a) { return D.scale.vector_weight(a); });
        }
        bool have_ch = false;
        for (const auto& l : in)
            if (l.rfind("ch ", 0) == 0) CP = VecPathChProfile::parse(l), have_ch = true;
        if (!have_ch) CP = measure_vecpath_ch_profile(D.G, ch, calib, D, A.k);
        std::cerr << "PROFILE " << (in.empty() ? "measured " : "replayed ") << WP.line() << "\n"
                  << "CH_PROFILE " << (have_ch ? "replayed " : "measured ") << CP.line() << "\n";
    }
    write_profile_file(A.profile_out.empty() ? A.out_raw + ".profile" : A.profile_out,
                       {WP.line(), CP.line()});
    if (A.candidates == "exact") return run<ExactCandidateStream>(A, methods, D, ch, lm, WP, CP);
    if (A.candidates == "hnsw") return run<HnswCandidateStream>(A, methods, D, ch, lm, WP, CP);
    std::cerr << "unknown --candidates " << A.candidates << "\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    Args A;
    po::options_description desc("vecpath_ch_search: VecPath-Sched + CH (+ ALT), optionally paired with VF + CH (+ ALT)");
    A.add_to(desc, true, true);
    desc.add_options()
        ("method", po::value(&A.method)->required(),
         "vecpath-ch, vecpath-ch-alt, vf-ch, vf-ch-alt, or a comma-separated list")
        ("rkch", po::value(&A.rkch)->default_value(""),
         "RoutingKit hierarchy (rk_ch_build output); empty: built-in CH built at start-up")
        ("landmarks", po::value(&A.landmarks)->default_value(""), "ALT landmark table (the -alt methods)")
        ("num_landmarks", po::value(&A.num_landmarks)->default_value(64), "landmarks in the table")
        ("max_cands", po::value(&A.max_cands)->default_value(HnswCandidateStream::kDefaultMaxYield),
         "candidate cap per query (0: none)")
        ("profile_in", po::value(&A.profile_in)->default_value(""),
         "replay this cost profile; empty: measure at start-up")
        ("profile_out", po::value(&A.profile_out)->default_value(""),
         "write the profile used here (default: <out_raw>.profile)");
    if (!parse_args(argc, argv, desc)) return 0;
    std::vector<std::string> methods;
    bool any_alt = false;
    {
        std::stringstream ss(A.method);
        std::string m;
        while (std::getline(ss, m, ','))
            if (!m.empty()) {
                if (!known_method(m)) {
                    std::cerr << "unknown --method " << m
                              << " (vecpath-ch, vecpath-ch-alt, vf-ch, vf-ch-alt)\n";
                    return 2;
                }
                methods.push_back(m);
                any_alt |= uses_alt(m);
            }
    }
    if (methods.empty()) {
        std::cerr << "--method is empty\n";
        return 2;
    }
    if (any_alt && A.landmarks.empty()) {
        std::cerr << "the -alt methods need --landmarks\n";
        return 2;
    }
    Dataset D = Dataset::load(A);
    Landmarks L;
    const Landmarks* lm = nullptr;
    if (any_alt) {
        L = Landmarks::load(A.landmarks, D.G.nv, A.num_landmarks);
        lm = &L;
    }
    if (!A.rkch.empty()) {
#ifdef VECPATH_WITH_ROUTINGKIT
        RoutingKitCh ch = RoutingKitCh::load(A.rkch);
        if (ch.node_count() != D.G.nv) {
            std::cerr << "--rkch " << A.rkch << " has " << ch.node_count() << " nodes, graph " << D.G.nv << "\n";
            return 2;
        }
        return run_engine(A, methods, D, ch, lm);
#else
        std::cerr << "--rkch needs a build with RoutingKit (cmake -DROUTINGKIT_DIR=<checkout>)\n";
        return 2;
#endif
    }
    ContractionHierarchy ch;
    ch.build(CsrGraph::load(A.graph_dir));
    return run_engine(A, methods, D, ch, lm);
}
