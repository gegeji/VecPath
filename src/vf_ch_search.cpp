// Vector-First + CH (literature baseline, include/vecpath/baselines/vector_first_ch.h) over a query
// set; with --landmarks the matched internal control VF + CH + ALT.
//
// CH engine: --rkch FILE loads a RoutingKit hierarchy (rk_ch_build output; needs a build with
// RoutingKit), otherwise the built-in hierarchy (ch.h) is built at start-up from the on-disk
// adjacency. Either is checked against Dijkstra on 20 random pairs (exit code 6 on a mismatch).
// Default label: vf-ch (built-in CH) or vf-rkch (RoutingKit), "-alt" appended with --landmarks.
//   --max_cands N   candidate cap per query (0, the default: no cap); reaching it is written to
//                   the yield_cap counter column.
//   --max_queries N run only the first N queries (0: all); for estimating slow cells.
#include <algorithm>
#include <iostream>
#include <limits>

#include "vecpath/baselines/vector_first_ch.h"
#include "vecpath/bench.h"
#include "vecpath/ch.h"
#ifdef VECPATH_WITH_ROUTINGKIT
#include "vecpath/routingkit_ch.h"
#endif

using namespace vecpath;

namespace {

struct Args : CommonArgs {
    std::string rkch, landmarks;
    u32 num_landmarks = 64;
    size_t max_cands = 0, max_queries = 0;
};

template <class Stream, class ChEngine>
int run(const Args& A, Dataset& D, ChEngine& ch, const Landmarks* lm) {
    const Graph& G = D.G;
    Stream H(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    H.set_max_yield(A.max_cands ? A.max_cands : std::numeric_limits<size_t>::max());
    TopK ex(A.k);
    const std::string method = !A.label.empty() ? A.label
                                                : std::string(A.rkch.empty() ? "vf-ch" : "vf-rkch") + (lm ? "-alt" : "");
    size_t nq = D.num_queries();
    if (A.max_queries) nq = std::min(nq, A.max_queries);
    pin_single_thread(A.cpu);
    std::cerr << "vf_ch_search " << method << " ef " << A.ef << " candidates " << A.candidates
              << " max_cands " << A.max_cands << " queries " << nq << "\n";
    auto raw = open_raw(A.out_raw);
    auto rows = run_grid(method, parse_double_list(A.eps), parse_double_list(A.alphas), nq, raw,
                         [&](size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* query = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(query, o); };
        VectorFirstChStats S;
        vector_first_ch_search(G, ch, lm, D.scale.vector_weight(alpha), eps, so, qo, query, delta_of,
                               H, ex, S);
        R.taken = S.taken;
        R.ch_calls = S.ch_calls;
        R.ch_found = S.ch_found;
        R.lb_drop = S.lb_drop;
        R.yield_cap = H.yield_capped();
        R.yielded = H.yielded();
        return ex;
    });
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    return 0;
}

template <class ChEngine>
int run_engine(const Args& A, Dataset& D, ChEngine& ch, const Landmarks* lm) {
    if (!verify_ch(D.G, ch)) return 6;
    if (A.candidates == "exact") return run<ExactCandidateStream>(A, D, ch, lm);
    if (A.candidates == "hnsw") return run<HnswCandidateStream>(A, D, ch, lm);
    std::cerr << "unknown --candidates " << A.candidates << "\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    Args A;
    po::options_description desc("vf_ch_search: Vector-First + CH (SPA-CH / IER-CH literature baseline)");
    A.add_to(desc, true, true);
    desc.add_options()
        ("rkch", po::value(&A.rkch)->default_value(""),
         "RoutingKit hierarchy (rk_ch_build output); empty: built-in CH built at start-up")
        ("landmarks", po::value(&A.landmarks)->default_value(""),
         "ALT landmark table (lm_build output): VF + CH + ALT; empty: the literature baseline")
        ("num_landmarks", po::value(&A.num_landmarks)->default_value(64), "landmarks in the table")
        ("max_cands", po::value(&A.max_cands)->default_value(0), "candidate cap per query (0: none)")
        ("max_queries", po::value(&A.max_queries)->default_value(0), "first N queries only (0: all)");
    if (!parse_args(argc, argv, desc)) return 0;
    Dataset D = Dataset::load(A);
    Landmarks L;
    const Landmarks* lm = nullptr;
    if (!A.landmarks.empty()) {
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
        return run_engine(A, D, ch, lm);
#else
        std::cerr << "--rkch needs a build with RoutingKit (cmake -DROUTINGKIT_DIR=<checkout>)\n";
        return 2;
#endif
    }
    ContractionHierarchy ch;
    ch.build(CsrGraph::load(A.graph_dir));
    return run_engine(A, D, ch, lm);
}
