// ALT landmarks (Goldberg & Harrelson): distances from R landmark vertices to every vertex.
//   lower_bound(s, u) = max_j |d(L_j, s) - d(L_j, u)|   (consistent A* heuristic)
//   upper_bound(s, v) = min_j  d(L_j, s) + d(L_j, v)
// Table layout (also the file layout): float[nv * R], row u holds d(L_0, u) .. d(L_{R-1}, u);
// unreachable = +inf.
#pragma once

#include <cmath>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/utils.h"

namespace vecpath {

struct Landmarks {
    u32 count = 0;
    std::vector<float> table;
    double build_seconds = 0;

    size_t bytes() const { return table.size() * sizeof(float); }

    double lower_bound(u32 s, u32 u) const {
        const float* sd = &table[(size_t)s * count];
        const float* ud = &table[(size_t)u * count];
        float lb = 0.0f;
        for (u32 j = 0; j < count; ++j) {
            float a = sd[j], b = ud[j];
            if (a < kInfF && b < kInfF) {
                float diff = a > b ? (a - b) : (b - a);
                if (diff > lb) lb = diff;
            }
        }
        return (double)lb;
    }

    double upper_bound(u32 s, u32 v) const {
        const float* sd = &table[(size_t)s * count];
        const float* vd = &table[(size_t)v * count];
        float best = kInfF;
        for (u32 j = 0; j < count; ++j) {
            float sm = sd[j] + vd[j];
            if (sm < best) best = sm;
        }
        return (double)best;
    }

    static Landmarks load(const std::string& path, u64 nv, u32 count) {
        Landmarks L;
        L.count = count;
        L.table = read_raw<float>(path);
        if (L.table.size() != (size_t)nv * count)
            throw std::runtime_error("landmark file " + path + " does not hold nv * " +
                                     std::to_string(count) + " floats");
        return L;
    }

    // First `use` landmarks of a table with `count` columns. With farthest-point selection (build)
    // the first R columns of a 64-landmark table are exactly the table build(G, R) would produce.
    static Landmarks load_prefix(const std::string& path, u64 nv, u32 count, u32 use) {
        Landmarks full = load(path, nv, count);
        if (use == 0 || use >= count) return full;
        Landmarks L;
        L.count = use;
        L.table.resize((size_t)nv * use);
        for (u64 u = 0; u < nv; ++u)
            for (u32 j = 0; j < use; ++j) L.table[(size_t)u * use + j] = full.table[(size_t)u * count + j];
        return L;
    }

    // Farthest-point selection: the first landmark is the vertex farthest from vertex 0, each next
    // one maximises the minimum distance to the landmarks chosen so far. Single threaded.
    static Landmarks build(const Graph& G, u32 count) {
        Landmarks L;
        L.count = count;
        const double t0 = now_seconds();
        std::vector<double> min_d(G.nv, kInf);
        std::vector<double> dist(G.nv, kInf);
        using P = std::pair<double, u32>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;

        auto dijkstra = [&](u32 s) {
            std::fill(dist.begin(), dist.end(), kInf);
            dist[s] = 0.0;
            pq.emplace(0.0, s);
            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();
                if (d > dist[u]) continue;
                for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                    u32 v = G.adj[e];
                    double nd = d + G.w[e];
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        pq.emplace(nd, v);
                    }
                }
            }
        };
        u32 cur_lm = 0;
        dijkstra(0);
        double best = -1.0;
        for (u32 u = 0; u < G.nv; ++u)
            if (std::isfinite(dist[u]) && dist[u] > best) {
                best = dist[u];
                cur_lm = u;
            }

        L.table.assign((size_t)G.nv * count, kInfF);
        for (u32 j = 0; j < count; ++j) {
            dijkstra(cur_lm);
            u32 next_lm = 0;
            double far = -1.0;
            for (u64 u = 0; u < G.nv; ++u) {
                L.table[(size_t)u * count + j] = (float)dist[u];
                if (dist[u] < min_d[u]) min_d[u] = dist[u];
                if (std::isfinite(min_d[u]) && min_d[u] > far) {
                    far = min_d[u];
                    next_lm = (u32)u;
                }
            }
            cur_lm = next_lm;
        }
        L.build_seconds = now_seconds() - t0;
        return L;
    }
};

}  // namespace vecpath
