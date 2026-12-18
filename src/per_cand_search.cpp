// Structural control w/o Shared (include/vecpath/ablations/per_cand.h) over a query set: VecPath's
// scheduling, one A* per candidate instead of the shared candidate-side search. Default label
// per-cand. --landmarks is optional (none: no landmark filter, LB = 0). Costs: the ns profile
// of VecPath with the same landmarks and no hub table (work_profile.h), measured at start-up on
// the pinned CPU or replayed from --profile_in (e.g. the profile vecpath_search wrote for this
// graph); the profile used is written to --profile_out (default <out_raw>.profile).
#include <iostream>

#include "vecpath/ablations/per_cand.h"
#include "vecpath/bench.h"
#include "vecpath/work_profile.h"

using namespace vecpath;

namespace {

struct Args : CommonArgs {
    std::string landmarks, profile_in, profile_out;
    u32 num_landmarks = 64;
    u64 max_pops = kDefaultMaxPops;
};

template <class Stream>
int run(const Args& A, Dataset& D, const Landmarks* lm, const WorkProfile& WP) {
    const Graph& G = D.G;
    Stream H(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
    PerCandWorkspace P(G.nv);
    TopK ex(A.k);
    const std::string method = !A.label.empty() ? A.label : "per-cand";
    const size_t nq = D.num_queries();
    pin_single_thread(A.cpu);
    std::cerr << "per_cand_search ef " << A.ef << " dim " << A.dim << " candidates " << A.candidates
              << " start_work_ns " << WP.t_switch << "\n";
    auto raw = open_raw(A.out_raw);
    auto rows = run_grid(method, parse_double_list(A.eps), parse_double_list(A.alphas), nq, raw,
                         [&](size_t i, double alpha, double eps, CounterRow& R) -> const TopK& {
        const u32 so = D.source_object(i), qo = D.query_object(i);
        const float* query = D.vec(qo);
        auto delta_of = [&](u32 o) { return D.delta(query, o); };
        PerCandStats S;
        per_cand_search(G, lm, WP.w, WP.t_switch, D.scale.vector_weight(alpha), eps, so, qo,
                            query, delta_of, H, P, ex, S, A.max_pops);
        R.taken = S.taken;
        R.processed_skip = S.processed_skip;
        R.lb_drop = S.lb_drop;
        R.exact_calls = S.exact_calls;
        R.exact_done = S.exact_done;
        R.abandoned = S.abandoned;
        R.bwd_pops = S.rev_pops;
        R.fwd_pops = S.fwd_pops;
        R.bwd_edges = S.rev_edges;
        R.pop_cap = S.pop_cap;
        R.fwd_work = S.fwd_work;
        R.bwd_work = S.bwd_work;
        if (S.stream_started) {
            R.yield_cap = H.yield_capped();
            R.yielded = H.yielded();
        }
        return ex;
    });
    if (!A.out_counts.empty()) write_counters(A.out_counts, rows, nq);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args A;
    po::options_description desc("per_cand_search: w/o Shared (VecPath scheduling, one A* per candidate)");
    A.add_to(desc, true, true);
    desc.add_options()
        ("landmarks", po::value(&A.landmarks)->default_value(""),
         "ALT landmark table (lm_build output); empty: no landmark filter")
        ("num_landmarks", po::value(&A.num_landmarks)->default_value(64), "landmarks in the table")
        ("max_pops", po::value(&A.max_pops)->default_value(kDefaultMaxPops), "pop cap per query")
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
    }
    pin_single_thread(A.cpu);
    WorkProfile WP;
    {
        // measured on the HNSW stream with our search's workspace (freed before the queries)
        VecPathWorkspace W(D.G.nv, D.G.n, A.k);
        HnswCandidateStream calib(*D.index, *D.space, A.ef, D.has_dedup ? &D.dedup : nullptr);
        WP = replay_or_measure_work_profile(A.profile_in, D.G, lm, nullptr, calib, D, W, A.k,
                                            [&](double a) { return D.scale.vector_weight(a); });
    }
    std::cerr << (A.profile_in.empty() ? "PROFILE measured " : "PROFILE replayed ") << WP.line()
              << "\n";
    write_profile_file(A.profile_out.empty() ? A.out_raw + ".profile" : A.profile_out, {WP.line()});
    if (A.candidates == "exact") return run<ExactCandidateStream>(A, D, lm, WP);
    if (A.candidates == "hnsw") return run<HnswCandidateStream>(A, D, lm, WP);
    std::cerr << "unknown --candidates " << A.candidates << "\n";
    return 2;
}
