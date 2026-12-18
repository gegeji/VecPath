// Tests of the literature baselines (include/vecpath/baselines/) and the ablations
// (include/vecpath/ablations/) against brute force, without data files; run by ctest.
//
// Brute force: Dijkstra from s + every vector distance gives the true score of every object. Every
// method runs on the exact candidate stream (brute-force order), k in {1, 3, 10}, every alpha of
// the grid, on random graphs (tree + extra edges, 0-2 objects per vertex) and on star graphs
// (sources on a path far from the centres):
//   eps = 0: the result is a correct top k (recall 1.0; ties at the k-th score: any of the tied
//            objects) and every reported score is >= the true score (equal for the exact methods);
//   eps > 0: no object outside the result has a true score below k-th reported / (1 + eps).
// Methods: Network-First, Network-First(eps), SSRQ, SSRQ+ALT (8 landmarks and the 4-landmark prefix),
// Vector-First + CH (no candidate cap), VF + CH + ALT, VecPath-Sched + CH, VecPath-Sched + CH + ALT,
// w/o Shared (per_cand) with and without landmarks. With RoutingKit in the build, on graphs whose weights are multiples of 0.1, the CH
// methods also run on the RoutingKit hierarchy (routingkit_ch.h), which is first checked against
// Dijkstra on every vertex pair (also with pruning limits); routingkit_build() must reject other
// weights.
// The ablations run with random positive work weights and CH costs (test inputs only: correctness
// must not depend on the costs) and three start thresholds (at once, after some source-side cost,
// never before the source-side search is exhausted).
// Also: Vector-First + CH with a candidate cap reports the cap; the measured CH profile of
// VecPath-Sched + CH is finite and positive and replays exactly through line() / parse().
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <tuple>

#include "vecpath/ablations/per_cand.h"
#include "vecpath/ablations/vecpath_ch.h"
#include "vecpath/baselines/netfirst.h"
#include "vecpath/baselines/ssrq.h"
#include "vecpath/baselines/vector_first_ch.h"
#include "vecpath/candidate_iterator.h"
#include "vecpath/ch.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"
#ifdef VECPATH_WITH_ROUTINGKIT
#include "vecpath/routingkit_ch.h"
#endif

using namespace vecpath;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

using Edges = std::vector<std::tuple<u32, u32, double>>;

static Graph make_graph(u32 nv, const Edges& edges, const std::vector<u32>& objv) {
    Graph G;
    G.nv = nv;
    G.n = objv.size();
    std::vector<std::vector<std::pair<double, u32>>> adj(nv);
    for (auto [a, b, w] : edges) {
        adj[a].push_back({w, b});
        adj[b].push_back({w, a});
    }
    G.off.assign(nv + 1, 0);
    for (u32 v = 0; v < nv; ++v) {
        std::sort(adj[v].begin(), adj[v].end());
        G.off[v + 1] = G.off[v] + adj[v].size();
        for (auto& [w, x] : adj[v]) {
            G.adj.push_back(x);
            G.w.push_back(w);
        }
    }
    G.objv = objv;
    G.voff.assign(nv + 1, 0);
    for (u32 v : objv) ++G.voff[v + 1];
    for (u64 i = 0; i < nv; ++i) G.voff[i + 1] += G.voff[i];
    G.vobj.resize(G.n);
    std::vector<u64> pos(G.voff.begin(), G.voff.end() - 1);
    for (u32 o = 0; o < G.n; ++o) G.vobj[pos[objv[o]]++] = o;
    return G;
}

static CsrGraph to_csr(const Graph& G) {
    CsrGraph C;
    C.nv = G.nv;
    C.off = G.off;
    C.adj = G.adj;
    C.w = G.w;
    return C;
}

static std::vector<double> dijkstra(const Graph& G, u32 s) {
    std::vector<double> d(G.nv, kInf);
    using P = std::pair<double, u32>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    d[s] = 0;
    pq.emplace(0.0, s);
    while (!pq.empty()) {
        auto [x, u] = pq.top();
        pq.pop();
        if (x > d[u]) continue;
        for (u64 e = G.off[u]; e < G.off[u + 1]; ++e)
            if (x + G.w[e] < d[G.adj[e]]) {
                d[G.adj[e]] = x + G.w[e];
                pq.emplace(d[G.adj[e]], G.adj[e]);
            }
    }
    return d;
}

struct Instance {
    Graph G;
    int dim = 8;
    std::vector<float> data;
    std::unique_ptr<hnswlib::L2Space> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
    double delta0 = 1, d0 = 1;
    std::vector<u32> sources;
};

static void finish_instance(Instance& I, u32 nv, const Edges& edges, const std::vector<u32>& objv,
                            std::mt19937_64& rng) {
    I.G = make_graph(nv, edges, objv);
    const u32 n = I.G.n;
    std::normal_distribution<float> N(0, 1);
    std::vector<float> centers(8 * I.dim);
    for (auto& x : centers) x = 3 * N(rng);
    I.data.resize((size_t)n * I.dim);
    for (u32 o = 0; o < n; ++o) {
        const int c = (int)(rng() % 8);
        for (int t = 0; t < I.dim; ++t) I.data[(size_t)o * I.dim + t] = centers[c * I.dim + t] + N(rng);
    }
    I.space = std::make_unique<hnswlib::L2Space>(I.dim);
    I.index = std::make_unique<hnswlib::HierarchicalNSW<float>>(I.space.get(), n, 16, 100, 100);
    for (u32 o = 0; o < n; ++o) I.index->addPoint(&I.data[(size_t)o * I.dim], o);
    std::vector<double> ds, gs;
    auto df = I.space->get_dist_func();
    auto dp = I.space->get_dist_func_param();
    for (int i = 0; i < 400; ++i) {
        u32 a = rng() % n, b = rng() % n;
        ds.push_back(df(&I.data[(size_t)a * I.dim], &I.data[(size_t)b * I.dim], dp));
        if (i < 20) {
            auto d = dijkstra(I.G, I.G.objv[a]);
            for (int j = 0; j < 20; ++j) gs.push_back(d[I.G.objv[rng() % n]]);
        }
    }
    std::nth_element(ds.begin(), ds.begin() + ds.size() / 2, ds.end());
    std::nth_element(gs.begin(), gs.begin() + gs.size() / 2, gs.end());
    I.delta0 = ds[ds.size() / 2];
    I.d0 = gs[gs.size() / 2];
}

// decimal: weights rounded to multiples of 0.1 (road-like; RoutingKit needs them).
static Instance random_instance(u32 nv, u32 extra, u64 seed, bool decimal = false) {
    Instance I;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> W0(0.05, 1.0);
    auto W = [&](std::mt19937_64& r) {
        const double w = W0(r);
        return decimal ? std::max(1.0, std::round(w * 10)) / 10 : w;
    };
    Edges edges;
    std::vector<u32> objv;
    for (u32 v = 1; v < nv; ++v) edges.push_back({v, (u32)(rng() % v), W(rng)});
    for (u32 i = 0; i < extra; ++i) {
        u32 a = rng() % nv, b = rng() % nv;
        if (a != b) edges.push_back({a, b, W(rng)});
    }
    for (u32 v = 0; v < nv; ++v)
        for (int j = (int)(rng() % 3); j > 0; --j) objv.push_back(v);
    finish_instance(I, nv, edges, objv, rng);
    return I;
}

static Instance star_instance(u32 nv, u32 extra, u64 seed) {
    Instance I;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> W(0.05, 1.0), Ws(0.02, 0.3);
    Edges edges;
    const u32 plen = 12, nc = 3, leaves = nv / 3;
    for (u32 v = 1; v < plen; ++v) edges.push_back({v - 1, v, W(rng)});
    u32 next = plen;
    for (u32 c = 0; c < nc; ++c) {
        const u32 centre = next++;
        edges.push_back({plen - 1, centre, W(rng)});
        for (u32 l = 0; l < leaves; ++l) edges.push_back({centre, next++, Ws(rng)});
    }
    nv = next;
    for (u32 i = 0; i < extra; ++i) {
        u32 a = plen + rng() % (nv - plen), b = plen + rng() % (nv - plen);
        if (a != b) edges.push_back({a, b, W(rng)});
    }
    std::vector<u32> objv;
    for (u32 v = 0; v < nv; ++v) objv.push_back(v);
    for (u32 v = 0; v < plen; ++v) {
        I.sources.push_back((u32)objv.size());
        objv.push_back(v);
    }
    finish_instance(I, nv, edges, objv, rng);
    return I;
}

// Per method: runs, eps = 0 runs, and the sum of eps = 0 recalls (must equal the eps = 0 runs).
struct Tally {
    u64 runs = 0, exact_runs = 0;
    double recall_sum = 0;
};

// Checks one result against the true scores; returns the recall against the true top k (ties at
// the k-th score count as hits).
static double check_result(const char* name, const TopK& ex, const std::vector<double>& truth, double kth, size_t kk,
                           u32 so, u32 qo, double eps, double tol, bool exact_scores) {
    const auto& items = ex.items();
    bool ok = items.size() == kk;
    std::set<u32> ids;
    size_t hits = 0;
    for (const auto& [score, o] : items) {
        ids.insert(o);
        ok &= o != so && o != qo;
        ok &= score >= truth[o] * (1 - tol) - tol;
        if (exact_scores) ok &= score <= truth[o] * (1 + tol) + tol;
        if (truth[o] <= kth * (1 + tol) + tol) ++hits;
    }
    if (eps == 0) ok &= hits == kk;
    ok &= ids.size() == items.size();
    if (eps > 0 && ok && !items.empty()) {
        const double reported = items.back().first;
        for (u32 o = 0; o < truth.size(); ++o)
            if (o != so && o != qo && !ids.count(o)) ok &= truth[o] * (1 + eps) >= reported * (1 - tol) - tol;
    }
    if (!ok) std::fprintf(stderr, "mismatch %s so=%u qo=%u eps=%.2f size=%zu/%zu hits=%zu\n", name, so, qo, eps,
                          items.size(), kk, hits);
    CHECK(ok);
    return kk ? double(std::min(hits, kk)) / double(kk) : 1.0;
}

// Random positive work weights (test input, not a cost model), each field in [0.25, 4).
static WorkWeights test_weights(u64 seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.25, 4.0);
    WorkWeights w;
    for (double* f : {&w.fwd_process, &w.fwd_stale, &w.fwd_edge, &w.fwd_vec, &w.bwd_label, &w.bwd_discard,
                      &w.bwd_inject, &w.bwd_edge, &w.bwd_scan, &w.stream_eval, &w.start_eval, &w.lm_ub,
                      &w.hub_ub, &w.hub_row})
        *f = u(rng);
    return w;
}

// Weights all multiples of 0.1 (the RoutingKit hierarchy is run on such graphs).
static bool decimal_weights(const Graph& G) {
    for (double w : G.w)
        if (std::abs(w * 10 - std::round(w * 10)) > 1e-9) return false;
    return true;
}

#ifdef VECPATH_WITH_ROUTINGKIT
// RoutingKit hierarchy against Dijkstra on every vertex pair, without and with pruning limits
// (limit just above, at and just below the distance).
static void check_routingkit_pairs(const Graph& G, RoutingKitCh& rk) {
    u64 pairs = 0;
    for (u32 s = 0; s < G.nv; ++s) {
        const auto d = dijkstra(G, s);
        rk.prepare_source(s);
        for (u32 t = 0; t < G.nv; ++t) {
            ++pairs;
            CHECK(same_distance(rk.query_from_prepared(t, kInf), d[t]));
            if (!std::isfinite(d[t])) continue;
            CHECK(same_distance(rk.query_from_prepared(t, d[t] + 0.05), d[t]));
            CHECK(rk.query_from_prepared(t, d[t] - 0.05) == kInf);
        }
    }
    CHECK(pairs == G.nv * G.nv);
}
#endif

template <class ChEngine>
static void check_instance_engine(const Instance& I, ChEngine& ch, const char* engine, size_t k, int nq, u64 seed,
                                  std::vector<std::pair<std::string, Tally>>& T);

static void check_instance(const Instance& I, size_t k, int nq, u64 seed, std::vector<std::pair<std::string, Tally>>& T) {
    ContractionHierarchy ch;
    ch.build(to_csr(I.G));
    CHECK(verify_ch(I.G, ch));
    check_instance_engine(I, ch, "", k, nq, seed, T);
#ifdef VECPATH_WITH_ROUTINGKIT
    if (decimal_weights(I.G)) {
        RoutingKitCh rk(routingkit_build(to_csr(I.G)));
        CHECK(verify_ch(I.G, rk));
        if (k == 1) check_routingkit_pairs(I.G, rk);
        check_instance_engine(I, rk, " [RoutingKit]", k, nq, seed, T);
    }
#endif
}

template <class ChEngine>
static void check_instance_engine(const Instance& I, ChEngine& ch, const char* engine, size_t k, int nq, u64 seed,
                                  std::vector<std::pair<std::string, Tally>>& T) {
    const Graph& G = I.G;
    const u32 n = G.n;
    const bool non_ch = engine[0] == 0;  // the non-CH methods run once per instance
    const Landmarks L8 = Landmarks::build(G, 8);
    const Landmarks L4 = Landmarks::build(G, 4);
    ExactCandidateStream H(*I.index, *I.space, 0, nullptr);
    ExactCandidateStream Hcap(*I.index, *I.space, 0, nullptr);
    NetFirstWorkspace NW(G.nv);
    SsrqWorkspace SW(G.nv);
    VecPathChWorkspace CW(G.nv);
    PerCandWorkspace PW(G.nv);
    TopK ex(k);
    auto df = I.space->get_dist_func();
    auto dp = I.space->get_dist_func_param();
    ScoreScale sc;
    sc.delta0 = I.delta0;
    sc.d0 = I.d0;
    std::mt19937_64 rng(seed);
    auto tally = [&](const std::string& name) -> Tally& {
        for (auto& [nm, t] : T)
            if (nm == name) return t;
        T.push_back({name, Tally()});
        return T.back().second;
    };
    for (int qi = 0; qi < nq; ++qi) {
        const u32 so = I.sources.empty() ? (u32)(rng() % n) : I.sources[rng() % I.sources.size()];
        u32 qo = rng() % n;
        if (qo == so) qo = (qo + 1) % n;
        const float* query = &I.data[(size_t)qo * I.dim];
        auto delta_of = [&](u32 o) { return df(query, &I.data[(size_t)o * I.dim], dp); };
        const auto dist = dijkstra(G, G.objv[so]);
        for (double alpha : {0.1, 0.3, 0.5, 0.7, 0.8, 0.9}) {
            const double scale = sc.vector_weight(alpha);
            std::vector<double> truth(n, kInf), all;
            for (u32 o = 0; o < n; ++o)
                if (o != so && o != qo) {
                    truth[o] = scale * (double)delta_of(o) + dist[G.objv[o]];
                    all.push_back(truth[o]);
                }
            std::sort(all.begin(), all.end());
            const size_t kk = std::min(k, all.size());
            const double kth = all[kk - 1];
            auto record = [&](const std::string& name0, double eps, double tol, bool exact_scores) {
                const std::string name = name0 + engine;
                Tally& t = tally(name);
                ++t.runs;
                const double r = check_result(name.c_str(), ex, truth, kth, kk, so, qo, eps, tol, exact_scores);
                if (eps == 0) {
                    ++t.exact_runs;
                    t.recall_sum += r;
                }
            };
            if (non_ch) {
                NetFirstStats S;
                netfirst_search(G, scale, 0.0, so, qo, delta_of, NW, ex, S);
                record("Network-First", 0.0, 1e-12, true);
            }
            for (double eps : {0.0, 0.05, 0.25}) {
                if (non_ch) {
                    NetFirstStats S;
                    netfirst_search(G, scale, eps, so, qo, delta_of, NW, ex, S);
                    record("Network-First(eps)", eps, 1e-12, true);
                }
                if (non_ch) {
                    SsrqStats S;
                    ssrq_search(G, nullptr, scale, eps, so, qo, query, delta_of, H, SW, ex, S);
                    CHECK(!S.capped);
                    record("SSRQ", eps, 1e-12, true);
                    ssrq_search(G, &L8, scale, eps, so, qo, query, delta_of, H, SW, ex, S);
                    CHECK(!S.capped);
                    record("SSRQ+ALT (8)", eps, 1e-6, false);
                    ssrq_search(G, &L4, scale, eps, so, qo, query, delta_of, H, SW, ex, S);
                    CHECK(!S.capped);
                    record("SSRQ+ALT (4)", eps, 1e-6, false);
                }
                {
                    VectorFirstChStats S;
                    vector_first_ch_search(G, ch, nullptr, scale, eps, so, qo, query, delta_of, H, ex, S);
                    CHECK(!H.yield_capped());
                    CHECK(S.ch_calls <= S.taken);
                    CHECK(S.lb_drop == 0);
                    record("Vector-First + CH", eps, 1e-9, true);
                    const u64 calls = S.ch_calls;
                    vector_first_ch_search(G, ch, &L8, scale, eps, so, qo, query, delta_of, H, ex, S);
                    CHECK(S.ch_calls + S.lb_drop <= S.taken);
                    CHECK(S.ch_calls <= calls);
                    record("VF + CH + ALT", eps, 1e-9, true);
                }
                for (double start : {0.0, 60.0, 1e18}) {
                    const WorkWeights w = test_weights(seed * 31 + qi * 3 + (u64)(start > 0) + (start > 100));
                    VecPathChProfile cp;
                    cp.t_prepare = w.hub_row * 10;
                    cp.t_ch = w.hub_ub * 10;
                    cp.t_switch = start;
                    {
                        VecPathChStats S;
                        vecpath_ch_search(G, ch, nullptr, w, cp, scale, eps, so, qo, query, delta_of, H, CW, ex,
                                             S);
                        record("VecPath-Sched + CH", eps, 1e-9, true);
                        vecpath_ch_search(G, ch, &L8, w, cp, scale, eps, so, qo, query, delta_of, H, CW, ex, S);
                        record("VecPath-Sched + CH + ALT", eps, 1e-6, true);
                    }
                    if (non_ch) {
                        PerCandStats S;
                        per_cand_search(G, &L8, w, start, scale, eps, so, qo, query, delta_of, H, PW, ex, S);
                        CHECK(!S.pop_cap);
                        record("w/o Shared + ALT", eps, 1e-6, false);
                        per_cand_search(G, nullptr, w, start, scale, eps, so, qo, query, delta_of, H, PW, ex,
                                            S);
                        CHECK(!S.pop_cap);
                        record("w/o Shared", eps, 1e-9, false);
                    }
                }
            }
            // candidate cap: with a cap of 2 objects the stream stops early and reports it
            {
                Hcap.set_max_yield(2);
                VectorFirstChStats S;
                vector_first_ch_search(G, ch, nullptr, scale, 0.0, so, qo, query, delta_of, Hcap, ex, S);
                CHECK(S.taken <= 2);
                if (S.stream_exhausted) CHECK(Hcap.yield_capped());
            }
        }
    }
}

struct TestData {
    const Instance& I;
    const float* vec(u32 o) const { return &I.data[(size_t)o * I.dim]; }
};

// Measured CH costs of VecPath-Sched + CH on a small graph: finite, positive, exact line round trip.
static void test_vecpath_ch_profile() {
    const Instance I = random_instance(400, 300, 61);
    ContractionHierarchy ch;
    ch.build(to_csr(I.G));
    ExactCandidateStream H(*I.index, *I.space, 0, nullptr);
    const VecPathChProfile P = measure_vecpath_ch_profile(I.G, ch, H, TestData{I}, 5);
    CHECK(P.samples == (u64)kProfileStartSamples && P.ch_queries == 5 * P.samples);
    for (double v : {P.t_prepare, P.t_ch, P.t_switch}) CHECK(std::isfinite(v) && v > 0);
    CHECK(P.t_switch >= P.t_prepare);
    const VecPathChProfile R = VecPathChProfile::parse(P.line());
    CHECK(R.line() == P.line());
    std::printf("sched-ch profile: %s\n", P.line().c_str());
}

int main() {
    test_vecpath_ch_profile();
    std::vector<std::pair<std::string, Tally>> T;
    for (u64 seed : {31ull, 32ull, 33ull}) {
        const Instance I = random_instance(seed == 33 ? 600 : 300, seed == 32 ? 1500 : 450, seed);
        for (size_t k : {1, 3, 10}) check_instance(I, k, 8, 3000 + seed + k, T);
    }
    for (u64 seed : {41ull, 42ull}) {
        const Instance I = star_instance(seed == 41 ? 300 : 600, seed == 41 ? 0 : 40, seed);
        for (size_t k : {1, 3, 10}) check_instance(I, k, 8, 4000 + seed + k, T);
    }
    // road-like weights (multiples of 0.1): the CH methods also run on RoutingKit when built with it
    for (u64 seed : {51ull, 52ull}) {
        const Instance I = random_instance(seed == 51 ? 300 : 500, seed == 51 ? 150 : 600, seed, true);
        CHECK(decimal_weights(I.G));
        for (size_t k : {1, 3, 10}) check_instance(I, k, 8, 5000 + seed + k, T);
    }
#ifdef VECPATH_WITH_ROUTINGKIT
    {
        // weights that are not multiples of 0.1 are rejected
        const Instance I = random_instance(50, 20, 53);
        bool threw = false;
        try {
            routingkit_build(to_csr(I.G));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    bool rk_ran = false;
    for (const auto& [name, t] : T) rk_ran |= name.find("[RoutingKit]") != std::string::npos && t.exact_runs > 0;
    CHECK(rk_ran);
    std::printf("RoutingKit CH checked\n");
#endif
    for (const auto& [name, t] : T) {
        const double recall = t.exact_runs ? t.recall_sum / double(t.exact_runs) : 1.0;
        std::printf("%-24s runs %6llu  eps=0 runs %5llu  eps=0 mean recall %.6f\n", name.c_str(),
                    (unsigned long long)t.runs, (unsigned long long)t.exact_runs, recall);
        CHECK(t.exact_runs > 0);
        CHECK(recall == 1.0);
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all baseline tests passed\n");
    return 0;
}
