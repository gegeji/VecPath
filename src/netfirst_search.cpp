// Network-First (literature baseline, include/vecpath/baselines/netfirst.h) over a query set. --eps 0
// (the default) is the exact Network-First, one run per alpha, label netfirst; other eps values
// give Network-First(eps), label netfirst-eps. The index is only used as the store of the object
// vectors.
#include <iostream>

#include "vecpath/baselines/netfirst.h"
#include "vecpath/bench.h"

using namespace vecpath;

int main(int argc, char** argv) {
    CommonArgs A;
    po::options_description desc("netfirst_search: Network-First / Network-First(eps) over a query set");
    A.add_to(desc, false, false);
    desc.add_options()("dedup_dir", po::value(&A.dedup_dir)->default_value(""),
                       "dedup map directory if the index holds deduplicated vectors")
        ("eps", po::value(&A.eps)->default_value("0"), "(1 + eps) stop values; 0: exact Network-First");
    if (!parse_args(argc, argv, desc)) return 0;
    Dataset D = Dataset::load(A);
    const Graph& G = D.G;
    NetFirstWorkspace N(G.nv);
    TopK ex(A.k);
    const auto eps_values = parse_double_list(A.eps);
    bool exact = true;
    for (double e : eps_values) exact &= e == 0;
    const std::string method = !A.label.empty() ? A.label : exact ? "netfirst" : "netfirst-eps";
    const size_t nq = D.num_queries();
    pin_single_thread(A.cpu);
    auto raw = open_raw(A.out_raw);
    auto rows = run_grid(method, eps_values, parse_double_list(A.alphas), nq, raw,
                         [&](size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* query = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(query, o); };
        NetFirstStats S;
        netfirst_search(G, D.scale.vector_weight(alpha), eps, so, qo, delta_of, N, ex, S);
        R.fwd_pops = S.fwd_pops;
        return ex;
    });
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    return 0;
}
