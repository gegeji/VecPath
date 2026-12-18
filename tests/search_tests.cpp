// Tests of VecPath (vecpath_search.h) and the hub table (hub_table.h) without data files; run by
// ctest.
//
//   1. Hub table quantisation: decode(encode(d)) >= d, and the code is the smallest valid one.
//   2. Hub table on random graphs: ub(s, v) >= d_G(s, v) for every pair, no build violation.
//   3. PausedLabels: pausing into per-origin buckets, resuming a subset, bucket reuse.
//   4. Search against brute force (Dijkstra from s + every vector distance), exact candidate
//      stream: for k in {2, 3, 5, 10}, every alpha of the grid, without / with landmarks, without
//      / with the hub table, three start thresholds (start at once, after some source-side work,
//      never before the source-side search is exhausted), random positive work weights per
//      configuration (test inputs only: correctness must not depend on the costs):
//        eps = 0: the result is a correct top k (ties at the k-th score: any of the tied
//                 objects), and every reported score is >= the true score;
//        eps > 0: no object outside the result has a true score below k-th reported / (1 + eps).
//      Graph families: random trees + extra edges, and stars behind a path (sources far from the
//      centres); labels must be paused and resumed there.
//      Every configuration also runs with each ablation switch (no_pause: nothing paused;
//      no_costbal) and with a trace: a traced search returns the same ids, scores and event
//      counts as the untraced one, the admitted-label bound max_admitted <= k + |R| holds, and
//      the answer counts are consistent.
//   5. Overflow labels (a resumed label that finds the k slots of a vertex taken by costlier
//      labels): a graph built so that this happens in every query (overflow_instance), checked
//      against brute force in all configurations, traced (so the admitted-label bound is checked
//      where overflow labels exist); with the hub table and the stream started at once it must
//      occur in every query.
//   6. The workspace query counter wraps (2^24): results stay correct right before and after.
//   7. Stopping condition over an eps grid: against brute force on the random and star graphs
//      for eps in {0, 0.02, 0.1, 0.25, 0.8}; the true k-th score of the returned set is
//      <= (1 + eps) * the true k-th score (and no outside object below reported / (1 + eps)).
//   8. Calibration: block-timed calibration queries (uncapped, eps = 0) return a correct
//      top k (instrumentation does not change the search); block times add up to the run times
//      and stay within the wall-clock span; the profile has finite non-negative weights and
//      replays exactly through line() / parse() and through a profile file; searches with the
//      measured weights and t_switch are correct and give identical counts when replayed.
//   9. A search without work weights is rejected (there is no built-in cost).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <memory>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#include "vecpath/vecpath_search.h"
#include "vecpath/work_profile.h"
#include "vecpath/candidate_iterator.h"
#include "vecpath/hub_table.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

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

// Graph from an undirected edge list (both directions stored), adjacency sorted by weight as in
// Graph::load, object maps built the same way.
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

// ---------------------------------------------------------------------------------------------
// 1-2. Hub table

static void test_quantisation() {
    for (double M : {1e-7, 0.3, 1.0, 3.0, 7.25, 1234.5678, 327252.09999999957, 1e9}) {
        const float st = HubTable::step_for(M);
        CHECK((double)st * HubTable::kMaxCode >= M);
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> U(0, M);
        for (int i = 0; i < 20000; ++i) {
            const double d = i == 0 ? M : (i == 1 ? 0.0 : U(rng));
            const uint16_t c = HubTable::encode(d, st);
            CHECK(c <= HubTable::kMaxCode);
            CHECK(HubTable::decode(c, st) >= d);
            if (c > 0) CHECK(HubTable::decode(c - 1, st) < d);  // smallest valid code
        }
    }
    CHECK(HubTable::encode(kInf, 1.0f) == HubTable::kUnreachable);
}

static void test_hub_bounds(const Graph& G) {
    const HubTable H = HubTable::build(G, 2);
    CHECK(H.violations == 0);
    CHECK(H.B == std::min<u64>(HubTable::kDefaultHubs, G.nv));
    // a smaller budget: the first hubs of the larger table, never a smaller bound
    const HubTable H8 = HubTable::build(G, 2, 8);
    CHECK(H8.B == std::min<u64>(8, G.nv) && H8.violations == 0);
    CHECK(std::equal(H8.hubs.begin(), H8.hubs.end(), H.hubs.begin()));
    {
        std::vector<double> r8, r;
        for (u32 s = 0; s < G.nv; s += 7) {
            H8.source_row(s, r8);
            H.source_row(s, r);
            for (u32 v = 0; v < G.nv; v += 5) CHECK(H.upper_bound(r.data(), v) <= H8.upper_bound(r8.data(), v));
        }
    }
    std::vector<double> hs;
    for (u32 s = 0; s < G.nv; s += 7) {
        const auto d = dijkstra(G, s);
        H.source_row(s, hs);
        for (u32 v = 0; v < G.nv; ++v) {
            const double ub = H.upper_bound(hs.data(), v);
            CHECK(ub >= d[v]);
            CHECK(ub < kInf);  // connected graphs only
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. PausedLabels

static void test_paused_labels() {
    PausedLabels P(10);
    P.reset(1);
    CHECK(P.empty());
    P.pause({1.0, 1.0, 0, 3});
    P.pause({2.0, 2.0, 1, 5});
    P.pause({1.5, 1.5, 2, 3});
    P.pause({0.5, 0.5, 3, 7});
    CHECK(!P.empty());
    std::vector<CandidateLabel> out;
    auto push = [&](const CandidateLabel& l) { out.push_back(l); };
    // origin 3 leaves: both of its labels come back, in pausing order
    CHECK(P.resume([](u32 o) { return o == 3; }, push) == 2);
    CHECK(out.size() == 2 && out[0].u == 0 && out[1].u == 2);
    // origin 3 pauses again into a fresh bucket; 5 and 7 are still paused
    P.pause({3.0, 3.0, 4, 3});
    out.clear();
    CHECK(P.resume([](u32 o) { return o == 7; }, push) == 1);
    CHECK(out.size() == 1 && out[0].oid == 7);
    out.clear();
    CHECK(P.resume([](u32) { return true; }, push) == 2);
    CHECK(P.empty());
    std::set<u32> origins;
    for (auto& l : out) origins.insert(l.oid);
    CHECK(origins == std::set<u32>({3, 5}));
    // a new query forgets everything paused before
    P.pause({1.0, 1.0, 0, 2});
    P.reset(2);
    CHECK(P.empty());
    out.clear();
    CHECK(P.resume([](u32) { return true; }, push) == 0);
}

// ---------------------------------------------------------------------------------------------
// 4-5. Search against brute force

struct Instance {
    Graph G;
    int dim = 8;
    std::vector<float> data;
    std::unique_ptr<hnswlib::L2Space> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
    double delta0 = 1, d0 = 1;
    std::vector<u32> sources;  // objects used as query sources (empty: any object)
};

// Vectors in 8 clusters, so that graph neighbours are not vector neighbours; delta0 and d0 are
// medians over random pairs, as for the real data.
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

// Random spanning tree + extra edges, 0-2 objects per vertex.
static Instance random_instance(u32 nv, u32 extra, u64 seed) {
    Instance I;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> W(0.05, 1.0);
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

// A path of 12 vertices (more objects on it, used as sources), 3 centres hanging off the path end,
// each with nv / 3 leaves at short edges, one object per vertex. Many candidates' candidate-side
// searches funnel through a centre while an origin paused at its leaf waits.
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

// Overflow case, built so that it happens in every query. Vertices: the source s; v at distance
// D = 50 from s; dummy leaves of s at tiny distances (they make the first source-side step expensive,
// so the candidate side handles all candidates at v first); "near" vertices at distance 0.1-1 from
// s; z far away, holding the query object. Vectors differ only in the first coordinate a, so
// delta = a^2 and the exact stream hands out: 2k - 1 objects at v (a in [1, 2), ascending), then
// the near objects (a in [2, 3)). s is the highest-degree vertex, hence a hub, so the hub upper
// bound of every candidate is exact.
//   - The first k - 1 objects at v get their exact score at injection, are in the top k - 1
//     while fewer than k objects are known, and their labels at v are paused.
//   - The next k objects at v are not inside the top k - 1; their labels fill the k slots of v
//     with costs above those of the paused labels.
//   - The first near object beats every object at v (score <= 9 * scale + 1 < 50), so it pushes
//     the last paused origin to the k-th place; that origin's label resumes, pops at v, finds the
//     k slots taken by costlier labels and becomes an overflow label. Later near objects do the
//     same unless the search has stopped or the source-side search reached them first.
struct OverflowCase {
    Instance I;
    u32 so = 0, qo = 0;
};

static OverflowCase overflow_instance(size_t k, u32 near, u64 seed) {
    OverflowCase C;
    Instance& I = C.I;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> Wl(0.001, 0.002), Wn(0.1, 1.0);
    const u32 s = 0, v = 1, z = 2, leaves = 1000, first_near = 3 + leaves;
    const u32 nv = first_near + near;
    Edges edges = {{s, v, 50.0}, {s, z, 1000.0}};
    for (u32 l = 0; l < leaves; ++l) edges.push_back({s, 3 + l, Wl(rng)});
    for (u32 j = 0; j < near; ++j) edges.push_back({s, first_near + j, Wn(rng)});
    std::vector<u32> objv;
    std::vector<float> a;
    auto ascending = [&](size_t m, double lo, double hi) {
        std::vector<double> x(m);
        std::uniform_real_distribution<double> U(lo, hi);
        for (auto& t : x) t = U(rng);
        std::sort(x.begin(), x.end());
        return x;
    };
    for (double t : ascending(2 * k - 1, 1.0, 2.0)) {
        objv.push_back(v);
        a.push_back((float)t);
    }
    const auto an = ascending(near, 2.0, 3.0);
    for (u32 j = 0; j < near; ++j) {
        objv.push_back(first_near + j);
        a.push_back((float)an[j]);
    }
    C.so = (u32)objv.size();
    objv.push_back(s);
    a.push_back(100.0f);
    C.qo = (u32)objv.size();
    objv.push_back(z);
    a.push_back(0.0f);
    I.G = make_graph(nv, edges, objv);
    const u32 n = I.G.n;
    I.data.assign((size_t)n * I.dim, 0.0f);
    for (u32 o = 0; o < n; ++o) I.data[(size_t)o * I.dim] = a[o];
    I.space = std::make_unique<hnswlib::L2Space>(I.dim);
    I.index = std::make_unique<hnswlib::HierarchicalNSW<float>>(I.space.get(), n, 16, 100, 100);
    for (u32 o = 0; o < n; ++o) I.index->addPoint(&I.data[(size_t)o * I.dim], o);
    return C;
}

struct Totals {
    u64 runs = 0, paused = 0, resumed = 0, overflow = 0, hub_bounded = 0, not_started = 0;
    u64 traced = 0, traced_resumed_origins = 0, traced_beyond_k = 0, ablation_runs = 0;
};

// One configuration of the search for the instance.
struct Config {
    bool landmarks = false, hubs = false;
    double start_work = 0;
    WorkWeights w{};
    bool no_pause = false, no_costbal = false;  // ablation switches
    bool trace = false;  // also run with a VecPathTrace and compare with the untraced run
};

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

// Tables of an instance, built once.
struct Tables {
    Landmarks L;
    HubTable HT;
    explicit Tables(const Graph& G) : L(Landmarks::build(G, 8)), HT(HubTable::build(G, 2)) {}
};

// Runs one query with configuration c and checks it against brute force (true scores from a
// Dijkstra from s and every vector distance). Ties at the k-th score: any of the tied objects.
// Landmark distances are stored as float (rounded to nearest), so a landmark upper bound can be
// below the true distance by a relative ~1e-7; reported scores are compared with that tolerance
// when landmarks are used.
static VecPathStats run_and_check(const Instance& I, const Tables& tb, size_t k, const Config& c, u32 so,
                                u32 qo, double scale, double eps, VecPathWorkspace& W, Totals& T,
                                std::vector<std::pair<double, u32>>* out = nullptr) {
    const Graph& G = I.G;
    const u32 n = G.n;
    ExactCandidateStream H(*I.index, *I.space, 0, nullptr);
    TopK ex(k);
    auto df = I.space->get_dist_func();
    auto dp = I.space->get_dist_func_param();
    const float* query = &I.data[(size_t)qo * I.dim];
    auto delta_of = [&](u32 o) { return df(query, &I.data[(size_t)o * I.dim], dp); };
    const auto dist = dijkstra(G, G.objv[so]);
    std::vector<double> truth(n, kInf), all;
    for (u32 o = 0; o < n; ++o)
        if (o != so && o != qo) {
            truth[o] = scale * (double)delta_of(o) + dist[G.objv[o]];
            all.push_back(truth[o]);
        }
    std::sort(all.begin(), all.end());
    const size_t kk = std::min(k, all.size());
    const double kth = all[kk - 1];

    VecPathOptions opt;
    opt.weights = &c.w;
    opt.eps = eps;
    opt.start_work = c.start_work;
    opt.no_pause = c.no_pause;
    opt.no_costbal = c.no_costbal;
    VecPathTrace tr;
    if (c.trace) opt.trace = &tr;
    VecPathStats S;
    const Landmarks* lm = c.landmarks ? &tb.L : nullptr;
    const HubTable* hubs = c.hubs ? &tb.HT : nullptr;
    vecpath_search(G, lm, hubs, opt, scale, so, qo, query, delta_of, H, W, ex, S);
    ++T.runs;
    T.ablation_runs += c.no_pause || c.no_costbal;
    if (c.no_pause) CHECK(S.paused == 0 && S.resumed == 0);
    if (c.trace) {
        // the trace does not change the search: same result and counts without it
        VecPathOptions o2 = opt;
        o2.trace = nullptr;
        TopK ex2(k);
        VecPathStats S2;
        ExactCandidateStream H2(*I.index, *I.space, 0, nullptr);
        vecpath_search(G, lm, hubs, o2, scale, so, qo, query, delta_of, H2, W, ex2, S2);
        CHECK(ex2.items() == ex.items());
        CHECK(S2.fwd_heap_pops == S.fwd_heap_pops && S2.bwd_heap_pops == S.bwd_heap_pops &&
              S2.paused == S.paused && S2.resumed == S.resumed && S2.overflow_labels == S.overflow_labels &&
              S2.injected == S.injected && S2.fwd_cost == S.fwd_cost && S2.bwd_cost == S.bwd_cost);
        // admitted-label bound and answer counts
        CHECK(tr.max_admitted <= k + tr.resumed_origins);
        if (tr.resumed_origins == 0 && S.resumed == 0) CHECK(tr.max_admitted <= k);
        CHECK(tr.answers == ex.items().size());
        CHECK(tr.answers_zero <= tr.answers && tr.answers_pushed <= tr.answers &&
              tr.answers_pushed_zero <= std::min(tr.answers_zero, tr.answers_pushed));
        CHECK((tr.resumed_origins > 0) == (S.resumed > 0));
        ++T.traced;
        T.traced_resumed_origins += tr.resumed_origins;
        T.traced_beyond_k += tr.max_admitted > k;
    }
    T.paused += S.paused;
    T.resumed += S.resumed;
    T.overflow += S.overflow_labels;
    T.hub_bounded += S.hub_bounded;
    T.not_started += !S.stream_started;

    const double tol = c.landmarks ? 1e-6 : 1e-12;
    const auto& items = ex.items();
    bool ok = items.size() == kk;
    std::set<u32> ids;
    for (const auto& [score, o] : items) {
        ids.insert(o);
        ok &= o != so && o != qo;
        ok &= score >= truth[o] * (1 - tol) - tol;  // reported scores are upper bounds
        if (eps == 0) ok &= truth[o] <= kth * (1 + 1e-12) + 1e-12;
    }
    ok &= ids.size() == items.size();
    {
        // true k-th score of the returned set within (1 + eps) of the true k-th score
        double worst = 0;
        for (const auto& it : items) worst = std::max(worst, truth[it.second]);
        ok &= worst <= kth * (1 + eps) * (1 + tol) + tol;
    }
    if (out) {
        out->clear();
        for (const auto& it : items) out->push_back({it.first, it.second});
    }
    if (eps > 0 && ok) {
        const double reported = items.back().first;
        for (u32 o = 0; o < n; ++o)
            if (o != so && o != qo && !ids.count(o)) ok &= truth[o] * (1 + eps) >= reported * (1 - tol) - tol;
    }
    if (!ok)
        std::fprintf(stderr,
                     "mismatch k=%zu so=%u qo=%u scale=%g eps=%.2f lm=%d hubs=%d start=%g no_pause=%d "
                     "no_costbal=%d trace=%d\n",
                     k, so, qo, scale, eps, c.landmarks, c.hubs, c.start_work, c.no_pause,
                     c.no_costbal, c.trace);
    CHECK(ok);
    return S;
}

// nq random (source, query) pairs x the alpha grid x eps in {0, 0.1}; mutate(W) runs before
// every query.
template <class Mutate>
static void check_search(const Instance& I, const Tables& tb, size_t k, const Config& c, int nq, u64 seed,
                         Totals& T, Mutate&& mutate) {
    const u32 n = I.G.n;
    VecPathWorkspace W(I.G.nv, n, k);
    std::mt19937_64 rng(seed);
    ScoreScale sc;
    sc.delta0 = I.delta0;
    sc.d0 = I.d0;
    for (int qi = 0; qi < nq; ++qi) {
        const u32 so = I.sources.empty() ? (u32)(rng() % n) : I.sources[rng() % I.sources.size()];
        u32 qo = rng() % n;
        if (qo == so) qo = (qo + 1) % n;
        for (double alpha : {0.1, 0.3, 0.5, 0.7, 0.8, 0.9})
            for (double eps : {0.0, 0.1}) {
                mutate(W);
                run_and_check(I, tb, k, c, so, qo, sc.vector_weight(alpha), eps, W, T);
            }
    }
}

static void check_all_configs(const Instance& I, size_t k, int nq, u64 seed, Totals& T) {
    const Tables tb(I.G);
    for (bool lm : {false, true})
        for (bool hubs : {false, true})
            for (double start : {0.0, 60.0, 1e18})
                for (int variant = 0; variant < 4; ++variant) {  // default, w/o Pause, w/o Cost-Bal, traced
                    Config c;
                    c.landmarks = lm;
                    c.hubs = hubs;
                    c.start_work = start;
                    c.no_pause = variant == 1;
                    c.no_costbal = variant == 2;
                    c.trace = variant == 3;
                    c.w = test_weights(seed * 131 + lm * 2 + hubs + (u64)start);
                    check_search(I, tb, k, c, nq, seed, T, [](VecPathWorkspace&) {});
                }
}

// Overflow case: every query with the hub table, no landmarks and the stream started at once must
// store at least one overflow label; every query of every configuration must be correct.
static void test_overflow(Totals& T) {
    u64 checked = 0;
    for (size_t k : {2, 3, 5, 10})
        for (u64 seed = 0; seed < 25; ++seed) {
            const u32 near = 1 + (u32)(seed % 3);
            const OverflowCase C = overflow_instance(k, near, 500 + seed);
            const Tables tb(C.I.G);
            VecPathWorkspace W(C.I.G.nv, C.I.G.n, k);
            for (bool lm : {false, true})
                for (bool hubs : {false, true})
                    for (double start : {0.0, 60.0, 1e18})
                        for (double scale : {0.5, 1.0, 2.0})
                            for (double eps : {0.0, 0.1}) {
                                Config c;
                                c.landmarks = lm;
                                c.hubs = hubs;
                                c.start_work = start;
                                c.trace = true;
                                c.w = test_weights(seed * 7 + k);
                                const VecPathStats S = run_and_check(C.I, tb, k, c, C.so, C.qo, scale, eps, W, T);
                                if (hubs && !lm && start == 0) {
                                    ++checked;
                                    CHECK(S.overflow_labels >= 1);
                                }
                            }
        }
    CHECK(checked == 4 * 25 * 3 * 2);
}

// 6. Query counter wrap: a few queries just below 2^24, then past it, in every configuration and
// with k = 3 (pausing, resumes and landmark caches active), so that every stamped array (vertex,
// object, landmark cache, overflow marks, paused buckets) is used on both sides of the wrap.
static void test_counter_wrap(const Instance& I, Totals& T) {
    const Tables tb(I.G);
    for (bool lm : {false, true})
        for (bool hubs : {false, true})
            for (size_t k : {3, 5}) {
                Config c;
                c.landmarks = lm;
                c.hubs = hubs;
                c.w = test_weights(k * 4 + lm * 2 + hubs);
                u32 left = 8;
                check_search(I, tb, k, c, 4, 99, T, [&](VecPathWorkspace& W) {
                    if (left) {
                        --left;
                        if (W.cur < VecPathWorkspace::kMaxQuery - 4) W.cur = VecPathWorkspace::kMaxQuery - 4;
                    }
                });
            }
}

// 7. Stopping condition over an eps grid, against brute force (run_and_check).
static u64 g_eps_runs = 0;
static void check_eps_grid(const Instance& I, size_t k, int nq, u64 seed, Totals& T) {
    const Tables tb(I.G);
    const u32 n = I.G.n;
    VecPathWorkspace W(I.G.nv, n, k);
    std::mt19937_64 rng(seed);
    ScoreScale sc;
    sc.delta0 = I.delta0;
    sc.d0 = I.d0;
    for (bool lm : {false, true})
        for (bool hubs : {false, true})
            for (double start : {0.0, 60.0, 1e18})
                for (int qi = 0; qi < nq; ++qi) {
                    const u32 so = I.sources.empty() ? (u32)(rng() % n) : I.sources[rng() % I.sources.size()];
                    u32 qo = rng() % n;
                    if (qo == so) qo = (qo + 1) % n;
                    for (double alpha : {0.1, 0.3, 0.5, 0.7, 0.9})
                        for (double eps : {0.0, 0.02, 0.1, 0.25, 0.8}) {
                            Config c;
                            c.landmarks = lm;
                            c.hubs = hubs;
                            c.start_work = start;
                            c.w = test_weights(seed + qi);
                            run_and_check(I, tb, k, c, so, qo, sc.vector_weight(alpha), eps, W, T);
                            ++g_eps_runs;
                        }
                }
}

// 8. Calibration
struct TestData {
    const Instance& I;
    const float* vec(u32 o) const { return &I.data[(size_t)o * I.dim]; }
    float delta(const float* q, u32 o) const {
        return I.space->get_dist_func()(q, vec(o), I.space->get_dist_func_param());
    }
};

static void test_calibration(const Instance& I) {
    const Tables tb(I.G);
    const Graph& G = I.G;
    const size_t k = 5;
    VecPathWorkspace W(G.nv, G.n, k);
    ExactCandidateStream H(*I.index, *I.space, 0, nullptr);
    TestData D{I};
    ScoreScale sc;
    sc.delta0 = I.delta0;
    sc.d0 = I.d0;
    std::mt19937_64 rng(77);
    u64 checked = 0;
    for (bool lm : {false, true}) {
        detail::BlockTimer T;
        T.clock_ns = 0;
        double runs_sum = 0, wall = 0, max_gap = 0;
        for (int qi = 0; qi < 40; ++qi) {
            const u32 so = rng() % G.n;
            u32 qo = rng() % G.n;
            if (qo == so) qo = (qo + 1) % G.n;
            const double alpha = 0.1 + 0.2 * (qi % 5);
            const double scale = sc.vector_weight(alpha);
            const float* q = D.vec(qo);
            auto delta_of = [&](u32 o) { return D.delta(q, o); };
            const WorkWeights no_weights{};  // the calibration run schedules by the clock
            VecPathOptions opt;
            opt.weights = &no_weights;
            TopK ex(k);
            VecPathStats S, s0;
            detail::VecPathQuery<ExactCandidateStream, decltype(delta_of)> Q(
                G, lm ? &tb.L : nullptr, nullptr, opt, scale, so, qo, q, delta_of, H, W, ex, S);
            const auto t0 = std::chrono::steady_clock::now();
            Q.calib_run_timed(T, 1e18, s0);
            wall += detail::ns_since(t0);
            runs_sum += T.run_fwd + T.run_bwd;
            // conservation: with clock_ns = 0 the laps add up to first-to-last clock read
            const double span = std::chrono::duration<double, std::nano>(T.t_prev - T.t_run0).count();
            max_gap = std::max(max_gap, std::abs(span - (T.run_fwd + T.run_bwd)));
            // brute force
            const auto dist = dijkstra(G, G.objv[so]);
            std::vector<double> truth(G.n, kInf), all;
            for (u32 o = 0; o < G.n; ++o)
                if (o != so && o != qo) {
                    truth[o] = scale * (double)delta_of(o) + dist[G.objv[o]];
                    all.push_back(truth[o]);
                }
            std::sort(all.begin(), all.end());
            const double kth = all[std::min(k, all.size()) - 1];
            const double tol = lm ? 1e-6 : 1e-12;
            bool ok = ex.items().size() == std::min(k, all.size());
            for (const auto& it : ex.items()) ok &= truth[it.second] <= kth * (1 + tol) + tol;
            CHECK(ok);
            ++checked;
        }
        double fields = 0;
        for (double t : T.T) fields += t;
        CHECK(std::abs(fields - runs_sum) <= 1e-6 * std::max(1.0, fields));  // conservation
        CHECK(runs_sum <= wall * 1.0001 + 1000);                              // inside the span
        CHECK(max_gap <= 1e-3);                                               // exact conservation
        std::printf("calibration lm=%d timed %.0f ns of %.0f ns wall (start excluded), max span gap %.3g ns\n", lm,
                    runs_sum, wall, max_gap);
    }
    // profile + round trip, without / with landmarks and the hub table
    for (int cfg = 0; cfg < 4; ++cfg) {
        const bool lm = cfg & 1, hb = cfg & 2;
        const WorkProfile P = measure_work_profile(G, lm ? &tb.L : nullptr, hb ? &tb.HT : nullptr, H, D, W, k,
                                                   [&](double a) { return sc.vector_weight(a); });
        CHECK(P.runs == 48 && P.start_samples == 1000);
        for (double v : {P.t_fp, P.t_fe, P.t_vecq, P.t_bp, P.t_binj, P.t_bdisc, P.t_be, P.c_h, P.c_hq,
                         P.t_lm_w, P.t_switch, P.t_start})
            CHECK(std::isfinite(v) && v >= 0);
        CHECK(P.t_switch > 0 && P.t_fp > 0);
        const WorkProfile R = WorkProfile::parse(P.line());
        CHECK(R.line() == P.line());
        CHECK(std::memcmp(&R.w, &P.w, sizeof(WorkWeights)) == 0);
        // through a profile file (as --profile_in replays it)
        if (hb) CHECK(P.t_row > 0 && P.t_hub_w > 0);
        const std::string path = "search_tests_profile_" + std::to_string(cfg) + ".txt";
        write_profile_file(path, {P.line()});
        const WorkProfile F = WorkProfile::parse(read_profile_file(path).front());
        std::remove(path.c_str());
        CHECK(std::memcmp(&F.w, &P.w, sizeof(WorkWeights)) == 0 && F.t_switch == P.t_switch);
        // searches with the measured weights and threshold: correct, and a replay gives the same
        // counts and results
        Totals T2;
        Config c;
        c.landmarks = lm;
        c.hubs = hb;
        c.start_work = P.t_switch;
        c.w = P.w;
        Config cr = c;
        cr.w = F.w;
        cr.start_work = F.t_switch;
        std::mt19937_64 qr(4100 + cfg);
        u64 same = 0, total = 0;
        for (int qi = 0; qi < 10; ++qi) {
            const u32 so = qr() % G.n;
            u32 qo = qr() % G.n;
            if (qo == so) qo = (qo + 1) % G.n;
            for (double alpha : {0.1, 0.5, 0.9})
                for (double eps : {0.0, 0.1}) {
                    std::vector<std::pair<double, u32>> a, b;
                    const VecPathStats S1 = run_and_check(I, tb, k, c, so, qo, sc.vector_weight(alpha), eps, W, T2, &a);
                    const VecPathStats S2 = run_and_check(I, tb, k, cr, so, qo, sc.vector_weight(alpha), eps, W, T2, &b);
                    ++total;
                    same += a == b && S1.fwd_heap_pops == S2.fwd_heap_pops && S1.bwd_heap_pops == S2.bwd_heap_pops &&
                            S1.injected == S2.injected && S1.stream_evals == S2.stream_evals &&
                            S1.fwd_cost == S2.fwd_cost && S1.bwd_cost == S2.bwd_cost;
                }
        }
        CHECK(same == total);
        std::printf("calibration lm=%d hubs=%d: %s\n  replayed searches identical %llu / %llu\n", lm, hb, P.line().c_str(),
                    (unsigned long long)same, (unsigned long long)total);
    }
    std::printf("calibration timed queries checked %llu\n", (unsigned long long)checked);
}

int main() {
    test_quantisation();
    test_paused_labels();
    Totals T;
    for (u64 seed : {11ull, 12ull, 13ull}) {
        const Instance I = random_instance(seed == 13 ? 600 : 300, seed == 12 ? 1500 : 450, seed);
        test_hub_bounds(I.G);
        for (size_t k : {3, 10}) check_all_configs(I, k, 12, 1000 + seed + k, T);
        if (seed == 11) test_counter_wrap(I, T);
    }
    for (u64 seed : {21ull, 22ull}) {
        const Instance I = star_instance(seed == 21 ? 300 : 600, seed == 21 ? 0 : 40, seed);
        test_hub_bounds(I.G);
        for (size_t k : {2, 3, 5, 10}) check_all_configs(I, k, 12, 2000 + seed + k, T);
        if (seed == 21) test_counter_wrap(I, T);
    }
    for (u64 seed : {31ull, 32ull, 33ull}) {
        const Instance I = random_instance(400, seed == 32 ? 1200 : 300, seed);
        for (size_t k : {3, 10}) check_eps_grid(I, k, 6, 3000 + seed + k, T);
    }
    {
        const Instance I = star_instance(450, 20, 34);
        for (size_t k : {2, 5, 10}) check_eps_grid(I, k, 6, 3400 + k, T);
    }
    std::printf("eps-grid runs %llu\n", (unsigned long long)g_eps_runs);
    test_calibration(random_instance(500, 600, 41));
    {
        // 9. no weights: rejected
        const Instance I = random_instance(50, 20, 51);
        VecPathWorkspace W(I.G.nv, I.G.n, 3);
        ExactCandidateStream H(*I.index, *I.space, 0, nullptr);
        TopK ex(3);
        VecPathStats S;
        const float* q = &I.data[(size_t)1 * I.dim];
        auto delta_of = [&](u32 o) {
            return I.space->get_dist_func()(q, &I.data[(size_t)o * I.dim], I.space->get_dist_func_param());
        };
        VecPathOptions opt;
        bool threw = false;
        try {
            vecpath_search(I.G, nullptr, nullptr, opt, 1.0, 0, 1, q, delta_of, H, W, ex, S);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    const Totals random_graphs = T;
    test_overflow(T);
    std::printf("search runs %llu paused %llu resumed %llu overflow_labels %llu (random graphs %llu, overflow "
                "case %llu) hub_bounded %llu without stream start %llu\n",
                (unsigned long long)T.runs, (unsigned long long)T.paused, (unsigned long long)T.resumed,
                (unsigned long long)T.overflow, (unsigned long long)random_graphs.overflow,
                (unsigned long long)(T.overflow - random_graphs.overflow), (unsigned long long)T.hub_bounded,
                (unsigned long long)T.not_started);
    std::printf("traced runs %llu (resumed origins %llu, runs with more than k labels at a vertex %llu), "
                "ablation runs %llu\n",
                (unsigned long long)T.traced, (unsigned long long)T.traced_resumed_origins,
                (unsigned long long)T.traced_beyond_k, (unsigned long long)T.ablation_runs);
    // the scenarios must actually occur
    CHECK(T.traced_resumed_origins > 0);
    CHECK(T.traced_beyond_k > 0);
    CHECK(T.ablation_runs > 0);
    CHECK(random_graphs.paused > 0);
    CHECK(random_graphs.resumed > 0);
    CHECK(T.hub_bounded > 0);
    CHECK(T.not_started > 0);
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all search tests passed\n");
    return 0;
}
