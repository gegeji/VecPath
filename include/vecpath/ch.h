// Built-in contraction hierarchy (CH) for exact point-to-point road distances (Geisberger,
// Sanders, Schultes, Delling, WEA 2008), needing no external library. The paper's CH numbers use
// RoutingKit's hierarchy instead (routingkit_ch.h, same query interface); this one is the
// fallback of a build without RoutingKit and the engine of the tests.
//
// Build: greedy node ordering by (shortcuts added - degree) * 2 + contracted neighbours, lazy
// priority updates, bounded witness search (5 hops, 64 pops). The order depends on the adjacency
// order of the input, so it is built from the on-disk CSR (CsrGraph), not the weight-sorted Graph.
// Query: one-to-many with stall-on-demand. prepare_source(s) runs the upward search of s once per
// query; query_from_prepared(t, limit) runs the upward search of t and returns d(s, t) if it is
// strictly below limit, else +inf.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <queue>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"

namespace vecpath {

class ContractionHierarchy {
public:
    double build_seconds = 0;

    void build(const CsrGraph& G) {
        const double t0 = now_seconds();
        nv_ = (u32)G.nv;
        // Dynamic adjacency list of uncontracted edges (self loops dropped)
        std::vector<std::vector<std::pair<u32, double>>> g(nv_);
        for (u32 u = 0; u < nv_; ++u) {
            g[u].reserve(G.off[u + 1] - G.off[u]);
            for (u64 e = G.off[u]; e < G.off[u + 1]; ++e)
                if (G.adj[e] != u) g[u].push_back({G.adj[e], G.w[e]});
        }
        std::vector<uint8_t> contracted(nv_, 0);
        std::vector<u32> c_nbrs(nv_, 0);
        rank_.assign(nv_, 0);

        // Witness search workspace
        std::vector<double> wdist(nv_, kInf);
        std::vector<u32> wstamp(nv_, 0);
        u32 wcur = 0;
        const int kMaxHops = 5;
        const int kMaxPops = 64;

        auto witness = [&](u32 src,
                           u32 skip,
                           double limit,
                           const std::vector<std::pair<u32, double>>& targets,
                           std::vector<uint8_t>& covered) {
            ++wcur;
            struct WIt {
                double d;
                u32 u;
                int hop;
                bool operator>(const WIt& o) const { return d > o.d; }
            };
            std::priority_queue<WIt, std::vector<WIt>, std::greater<WIt>> pq;
            wstamp[src] = wcur;
            wdist[src] = 0.0;
            pq.push({0.0, src, 0});
            int pops = 0;
            while (!pq.empty() && pops < kMaxPops) {
                auto [d, u, hop] = pq.top();
                pq.pop();
                if (d > wdist[u] || d > limit) continue;
                ++pops;
                if (hop >= kMaxHops) continue;
                for (auto [v, w] : g[u]) {
                    if (v == skip || contracted[v]) continue;
                    double nd = d + w;
                    if (nd > limit) continue;
                    if (wstamp[v] != wcur || nd < wdist[v]) {
                        wstamp[v] = wcur;
                        wdist[v] = nd;
                        pq.push({nd, v, hop + 1});
                    }
                }
            }
            for (size_t i = 0; i < targets.size(); ++i) {
                u32 t = targets[i].first;
                if (wstamp[t] == wcur && wdist[t] <= targets[i].second + 1e-9) covered[i] = 1;
            }
        };

        auto eval_node = [&](u32 u, bool add_sc, std::vector<std::tuple<u32, u32, double>>& out_sc) -> int {
            std::vector<std::pair<u32, double>> nbrs;
            nbrs.reserve(g[u].size());
            for (auto& p : g[u])
                if (!contracted[p.first]) nbrs.push_back(p);
            int deg = (int)nbrs.size();
            int n_sc = 0;
            out_sc.clear();
            if (deg >= 2) {
                for (int i = 0; i < deg; ++i) {
                    u32 a = nbrs[i].first;
                    double wa = nbrs[i].second;
                    std::vector<std::pair<u32, double>> targs;
                    double max_lim = 0.0;
                    for (int j = i + 1; j < deg; ++j) {
                        double lim = wa + nbrs[j].second;
                        targs.push_back({nbrs[j].first, lim});
                        if (lim > max_lim) max_lim = lim;
                    }
                    std::vector<uint8_t> cov(targs.size(), 0);
                    witness(a, u, max_lim, targs, cov);
                    for (size_t k = 0; k < targs.size(); ++k) {
                        if (!cov[k]) {
                            ++n_sc;
                            if (add_sc) out_sc.push_back({a, targs[k].first, targs[k].second});
                        }
                    }
                }
            }
            return (n_sc - deg) * 2 + (int)c_nbrs[u];
        };

        using PQIt = std::pair<int, u32>;
        std::priority_queue<PQIt, std::vector<PQIt>, std::greater<PQIt>> pq;
        std::vector<std::tuple<u32, u32, double>> tmp_sc;
        for (u32 u = 0; u < nv_; ++u) pq.emplace(eval_node(u, false, tmp_sc), u);

        auto add_edge = [&](u32 a, u32 b, double w) {
            for (auto& p : g[a]) {
                if (p.first == b) {
                    if (w < p.second) p.second = w;
                    return;
                }
            }
            g[a].push_back({b, w});
        };

        u32 cur_rank = 0;
        u64 total_sc = 0;
        while (!pq.empty()) {
            auto [p, u] = pq.top();
            (void)p;
            pq.pop();
            if (contracted[u]) continue;
            int np = eval_node(u, false, tmp_sc);
            if (!pq.empty() && np > pq.top().first) {
                pq.emplace(np, u);
                continue;
            }
            eval_node(u, true, tmp_sc);
            contracted[u] = 1;
            rank_[u] = cur_rank++;
            for (auto& q : g[u])
                if (!contracted[q.first]) ++c_nbrs[q.first];
            for (auto& [a, b, w] : tmp_sc) {
                add_edge(a, b, w);
                add_edge(b, a, w);
                ++total_sc;
            }
        }

        // Upward CSR: edges u -> v with rank[v] > rank[u]
        up_off_.assign(nv_ + 1, 0);
        for (u32 u = 0; u < nv_; ++u)
            for (auto& [v, w] : g[u])
                if (rank_[v] > rank_[u]) ++up_off_[u + 1];
        for (u32 u = 0; u < nv_; ++u) up_off_[u + 1] += up_off_[u];
        up_adj_.resize(up_off_[nv_]);
        up_w_.resize(up_off_[nv_]);
        std::vector<u64> pos(up_off_.begin(), up_off_.end() - 1);
        for (u32 u = 0; u < nv_; ++u) {
            for (auto& [v, w] : g[u]) {
                if (rank_[v] > rank_[u]) {
                    u64 i = pos[u]++;
                    up_adj_[i] = v;
                    up_w_[i] = w;
                }
            }
        }

        df_.assign(nv_, kInf);
        db_.assign(nv_, kInf);
        sf_.assign(nv_, 0);
        sb_.assign(nv_, 0);
        build_seconds = now_seconds() - t0;
        std::printf("[CH] built in %.1fs, shortcuts=%lu, up_arcs=%zu\n",
                    build_seconds,
                    (unsigned long)total_sc,
                    up_adj_.size());
        std::fflush(stdout);
    }

    // Upward search from s with stall-on-demand; kept until the next prepare_source().
    void prepare_source(u32 s) {
        ++s_cur_;
        using P = std::pair<double, u32>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pqf;
        sf_[s] = s_cur_;
        df_[s] = 0.0;
        pqf.emplace(0.0, s);
        while (!pqf.empty()) {
            auto [d, u] = pqf.top();
            pqf.pop();
            if (d > df_[u]) continue;
            bool stalled = false;
            for (u64 e = up_off_[u]; e < up_off_[u + 1]; ++e) {
                u32 w = up_adj_[e];
                if (sf_[w] == s_cur_ && df_[w] + up_w_[e] < d) {
                    stalled = true;
                    break;
                }
            }
            if (stalled) continue;
            for (u64 e = up_off_[u]; e < up_off_[u + 1]; ++e) {
                u32 v = up_adj_[e];
                double nd = d + up_w_[e];
                if (sf_[v] != s_cur_ || nd < df_[v]) {
                    sf_[v] = s_cur_;
                    df_[v] = nd;
                    pqf.emplace(nd, v);
                }
            }
        }
    }

    // d(s, t) for the prepared s if it is < limit, else +inf. The candidate-side search is pruned at
    // limit; limit itself is never reported as a distance.
    double query_from_prepared(u32 t, double limit = kInf) {
        ++cur_;
        double best = (sf_[t] == s_cur_) ? df_[t] : kInf;
        const double cap = limit;
        if (best > limit) best = limit;
        using P = std::pair<double, u32>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pqb;
        sb_[t] = cur_;
        db_[t] = 0.0;
        pqb.emplace(0.0, t);
        while (!pqb.empty()) {
            auto [d, u] = pqb.top();
            pqb.pop();
            if (d > db_[u] || d >= best) continue;
            bool stalled = false;
            for (u64 e = up_off_[u]; e < up_off_[u + 1]; ++e) {
                u32 w = up_adj_[e];
                if (sb_[w] == cur_ && db_[w] + up_w_[e] < d) {
                    stalled = true;
                    break;
                }
            }
            if (stalled) continue;
            if (sf_[u] == s_cur_ && d + df_[u] < best) best = d + df_[u];
            for (u64 e = up_off_[u]; e < up_off_[u + 1]; ++e) {
                u32 v = up_adj_[e];
                double nd = d + up_w_[e];
                if (nd < best && (sb_[v] != cur_ || nd < db_[v])) {
                    sb_[v] = cur_;
                    db_[v] = nd;
                    pqb.emplace(nd, v);
                }
            }
        }
        return best < cap ? best : kInf;
    }

private:
    u32 nv_ = 0;
    std::vector<u32> rank_;
    std::vector<u64> up_off_;
    std::vector<u32> up_adj_;
    std::vector<double> up_w_;
    // query workspace
    std::vector<double> df_, db_;
    std::vector<u32> sf_, sb_;
    u32 cur_ = 0, s_cur_ = 0;
};


// Plain Dijkstra distance from src to dst on the double weights (dist: scratch of size nv).
inline double dijkstra_distance(const Graph& G, u32 src, u32 dst, std::vector<double>& dist) {
    std::fill(dist.begin(), dist.end(), kInf);
    dist[src] = 0;
    using Item = std::pair<double, u32>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    pq.emplace(0, src);
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d != dist[u]) continue;
        if (u == dst) break;
        for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
            const u32 v = G.adj[e];
            const double nd = d + G.w[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                pq.emplace(nd, v);
            }
        }
    }
    return dist[dst];
}

// A CH distance against the Dijkstra distance: equal, or both finite and within a relative 1e-8
// (the summation order differs; the RoutingKit hierarchy sums integer units of 0.1).
inline bool same_distance(double got, double ref) {
    return got == ref || (std::isfinite(got) && std::isfinite(ref) &&
                          std::abs(got - ref) <= 1e-8 * std::max(1., ref));
}

// Checks a CH engine (this file or routingkit_ch.h) against plain Dijkstra on 20 random vertex
// pairs (seed 7); prints the count to stderr and returns true if all 20 distances match. Used by
// every driver that queries a CH.
template <class ChEngine>
bool verify_ch(const Graph& G, ChEngine& ch) {
    std::mt19937 rng(7);
    std::vector<double> dist(G.nv);
    int matches = 0;
    for (int i = 0; i < 20; ++i) {
        u32 src = rng() % G.nv, dst = rng() % G.nv;
        const double ref = dijkstra_distance(G, src, dst, dist);
        ch.prepare_source(src);
        if (same_distance(ch.query_from_prepared(dst, kInf), ref)) ++matches;
    }
    std::cerr << "CH vs Dijkstra " << matches << "/20\n";
    return matches == 20;
}

}  // namespace vecpath
