// Literature baseline SSRQ (include/vecpath/baselines/ssrq.h) over a query set. Default label: ssrq,
// or ssrq-alt<R> with --landmarks (R = landmarks used).
//   --use_landmarks R  use the first R columns of the table (farthest-point order), 0 = all
//   --max_pops N       cap on source-side + candidate-side pops per query (default 500,000)
#include <iostream>

#include "vecpath/baselines/ssrq.h"
#include "vecpath/bench.h"

using namespace vecpath;

namespace {

struct Args : CommonArgs {
    std::string landmarks;
    u32 num_landmarks = 64, use_landmarks = 0;
    u64 max_pops = kDefaultMaxPops;
};

template <class Stream>
int run(const Args& A, Dataset& D, const Landmarks* lm) {
    const Graph& G = D.G;
    Stream H(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    SsrqWorkspace W(G.nv);
    TopK ex(A.k);
    const std::string method =
        !A.label.empty() ? A.label : (lm ? "ssrq-alt" + std::to_string(lm->count) : "ssrq");
    const size_t nq = D.num_queries();
    pin_single_thread(A.cpu);
    std::cerr << "ssrq_search " << method << " ef " << A.ef << " candidates " << A.candidates
              << " landmarks " << (lm ? lm->count : 0) << " max_pops " << A.max_pops << "\n";
    auto raw = open_raw(A.out_raw);
    auto rows = run_grid(method, parse_double_list(A.eps), parse_double_list(A.alphas), nq, raw,
                         [&](size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* query = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(query, o); };
        SsrqStats S;
        ssrq_search(G, lm, D.scale.vector_weight(alpha), eps, so, qo, query, delta_of, H, W, ex, S,
                    A.max_pops);
        R.taken = S.nn;
        R.lb_drop = S.eliminated;
        R.processed_skip = S.fprocessed_skip;
        R.reused = S.reused;
        R.exact_calls = S.calls;
        R.exact_done = S.exact;
        R.abandoned = S.abandoned;
        R.bwd_pops = S.rev_pops;
        R.fwd_pops = S.fwd_pops;
        R.pop_cap = S.capped;
        R.yield_cap = H.yield_capped();
        R.yielded = H.yielded();
        return ex;
    });
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args A;
    po::options_description desc("ssrq_search: adapted SSRQ over a query set");
    A.add_to(desc, true, true);
    desc.add_options()
        ("landmarks", po::value(&A.landmarks)->default_value(""),
         "ALT landmark table; empty: plain Dijkstra candidate-side search")
        ("num_landmarks", po::value(&A.num_landmarks)->default_value(64), "landmarks in the table")
        ("use_landmarks", po::value(&A.use_landmarks)->default_value(0),
         "use the first R landmarks of the table (0: all)")
        ("max_pops", po::value(&A.max_pops)->default_value(kDefaultMaxPops), "pop cap per query");
    if (!parse_args(argc, argv, desc)) return 0;
    Dataset D = Dataset::load(A);
    Landmarks L;
    const Landmarks* lm = nullptr;
    if (!A.landmarks.empty()) {
        L = Landmarks::load_prefix(A.landmarks, D.G.nv, A.num_landmarks, A.use_landmarks);
        lm = &L;
    }
    if (A.candidates == "exact") return run<ExactCandidateStream>(A, D, lm);
    if (A.candidates == "hnsw") return run<HnswCandidateStream>(A, D, lm);
    std::cerr << "unknown --candidates " << A.candidates << "\n";
    return 2;
}
