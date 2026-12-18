// Compact hub table: graph distances from the B highest-degree vertices (hubs; hub budget B, 64 by
// default) to every vertex, stored as uint16 codes that are rounded up, so that a decoded distance
// is never smaller than the true one. For a query source s and a candidate vertex v,
//     ub(s, v) = min_h  dhat(h, s) + dhat(h, v)  >=  d(h, s) + d(h, v)  >=  d_G(s, v),
// i.e. a valid upper bound on the graph distance (triangle inequality, undirected graph).
//
// Quantisation, per hub h: M_h = largest finite distance from h, step_h = a float with
// step_h * 65534 >= M_h (M_h / 65534 rounded up to the next float if needed), and
//     code(d) = smallest integer c in [0, 65534] with c * step_h >= d,   65535 = unreachable.
// Decoding is double(c) * double(step_h); the product of a 16-bit integer and a 24-bit float
// mantissa is exact in double, so dhat = decode(code(d)) >= d holds exactly (checked at build
// time for every entry). Half the memory of a float table with the same hubs.
//
// The table takes 2B bytes per vertex. The file stores B, so a table of any budget is read the same
// way; the default B = 64 is the paper's setting (the sensitivity experiment varies B).
//
// File layout (little endian):
//   char[8] "VPHUB016" | u64 nv | u32 B | u32 0 | u32 hubs[B] | float step[B] | u16 code[nv * B]
// Row v of the code table holds the codes of hubs 0 .. B-1 for vertex v.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "vecpath/common.h"
#include "vecpath/graph.h"

namespace vecpath {

struct HubTable {
    static constexpr u32 kDefaultHubs = 64;  // default hub budget B of build()

    static constexpr uint16_t kUnreachable = 65535;
    static constexpr uint16_t kMaxCode = 65534;

    u64 nv = 0;
    u32 B = 0;
    std::vector<u32> hubs;        // hub vertices, in descending degree
    std::vector<float> step;      // per hub
    std::vector<uint16_t> code;   // nv * B

    // Build statistics (not stored in the file).
    double build_seconds = 0;
    u64 violations = 0;           // entries with decode(code) < d (must be 0)
    double max_abs_slack = 0;     // max decode(code) - d over finite entries

    size_t table_bytes() const { return code.size() * sizeof(uint16_t); }
    size_t file_bytes() const {
        return 8 + 8 + 4 + 4 + hubs.size() * 4 + step.size() * 4 + table_bytes();
    }

    static double decode(uint16_t c, float st) { return (double)c * (double)st; }

    // Decoded distances from every hub to s (one row), +inf for unreachable. Done once per query.
    void source_row(u32 s, std::vector<double>& out) const {
        out.resize(B);
        const uint16_t* r = &code[(size_t)s * B];
        for (u32 j = 0; j < B; ++j) out[j] = r[j] == kUnreachable ? kInf : decode(r[j], step[j]);
    }

    // min_h hs[h] + dhat(h, v); hs from source_row(). +inf if no hub reaches both.
    double upper_bound(const double* hs, u32 v) const {
        const uint16_t* r = &code[(size_t)v * B];
        double best = kInf;
        for (u32 j = 0; j < B; ++j) {
            if (r[j] == kUnreachable) continue;
            const double x = hs[j] + decode(r[j], step[j]);
            if (x < best) best = x;
        }
        return best;
    }

    // Smallest valid code for distance d >= 0 under step st (st * kMaxCode >= d assumed).
    static uint16_t encode(double d, float st) {
        if (!(d < kInf)) return kUnreachable;
        if (st <= 0.0f) return 0;  // hub reaches only distance-0 vertices
        double c = std::ceil(d / (double)st);
        if (c < 0) c = 0;
        if (c > kMaxCode) c = kMaxCode;
        while (c < kMaxCode && decode((uint16_t)c, st) < d) c += 1;
        return (uint16_t)c;
    }

    // Step for a hub whose largest finite distance is M: smallest float with step * 65534 >= M.
    static float step_for(double M) {
        if (!(M > 0)) return 0.0f;
        float st = (float)(M / (double)kMaxCode);
        while ((double)st * (double)kMaxCode < M) st = std::nextafter(st, std::numeric_limits<float>::infinity());
        return st;
    }

    // The B highest-degree vertices (ties: smaller vertex id first).
    static std::vector<u32> top_degree(const Graph& G, u32 B) {
        std::vector<u32> ids(G.nv);
        std::iota(ids.begin(), ids.end(), 0u);
        const u32 b = (u32)std::min<u64>(B, G.nv);
        std::partial_sort(ids.begin(), ids.begin() + b, ids.end(), [&](u32 a, u32 c) {
            const u64 da = G.off[a + 1] - G.off[a], dc = G.off[c + 1] - G.off[c];
            return da != dc ? da > dc : a < c;
        });
        ids.resize(b);
        return ids;
    }

    // The num_hubs highest-degree vertices as hubs (all vertices if fewer), one full Dijkstra per
    // hub, hubs in parallel (OpenMP, `threads` threads; <= 0: one thread).
    static HubTable build(const Graph& G, int threads, u32 num_hubs = kDefaultHubs) {
        HubTable H;
        const double t0 = now_seconds();
        H.nv = G.nv;
        H.hubs = top_degree(G, num_hubs);
        H.B = (u32)H.hubs.size();
        H.step.assign(H.B, 0.0f);
        H.code.assign((size_t)G.nv * H.B, kUnreachable);
        u64 viol = 0;
        double slack = 0;
        if (threads <= 0) threads = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : viol) reduction(max : slack)
#endif
        {
            std::vector<double> dist(G.nv);
            using P = std::pair<double, u32>;
            std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t j = 0; j < (int64_t)H.B; ++j) {
                std::fill(dist.begin(), dist.end(), kInf);
                const u32 h = H.hubs[j];
                dist[h] = 0.0;
                pq.emplace(0.0, h);
                while (!pq.empty()) {
                    auto [d, u] = pq.top();
                    pq.pop();
                    if (d > dist[u]) continue;
                    for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                        const double nd = d + G.w[e];
                        const u32 v = G.adj[e];
                        if (nd < dist[v]) {
                            dist[v] = nd;
                            pq.emplace(nd, v);
                        }
                    }
                }
                double M = 0;
                for (u64 v = 0; v < G.nv; ++v)
                    if (dist[v] < kInf && dist[v] > M) M = dist[v];
                const float st = step_for(M);
                H.step[j] = st;
                for (u64 v = 0; v < G.nv; ++v) {
                    const uint16_t c = encode(dist[v], st);
                    H.code[v * H.B + j] = c;
                    if (dist[v] < kInf) {
                        const double dh = decode(c, st);
                        if (c == kUnreachable || dh < dist[v]) ++viol;
                        else slack = std::max(slack, dh - dist[v]);
                    } else if (c != kUnreachable) {
                        ++viol;
                    }
                }
            }
        }
        H.violations = viol;
        H.max_abs_slack = slack;
        H.build_seconds = now_seconds() - t0;
        return H;
    }

    void save(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        const u32 zero = 0;
        bool ok = std::fwrite("VPHUB016", 1, 8, f) == 8 && std::fwrite(&nv, 8, 1, f) == 1 &&
                  std::fwrite(&B, 4, 1, f) == 1 && std::fwrite(&zero, 4, 1, f) == 1 &&
                  std::fwrite(hubs.data(), 4, B, f) == B && std::fwrite(step.data(), 4, B, f) == B &&
                  std::fwrite(code.data(), 2, code.size(), f) == code.size();
        std::fclose(f);
        if (!ok) throw std::runtime_error("short write " + path);
    }

    static HubTable load(const std::string& path, u64 expect_nv) {
        HubTable H;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[8];
        u32 zero = 0;
        bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "VPHUB016", 8) == 0 &&
                  std::fread(&H.nv, 8, 1, f) == 1 && std::fread(&H.B, 4, 1, f) == 1 &&
                  std::fread(&zero, 4, 1, f) == 1;
        if (ok) {
            H.hubs.resize(H.B);
            H.step.resize(H.B);
            H.code.resize((size_t)H.nv * H.B);
            ok = std::fread(H.hubs.data(), 4, H.B, f) == H.B && std::fread(H.step.data(), 4, H.B, f) == H.B &&
                 std::fread(H.code.data(), 2, H.code.size(), f) == H.code.size();
        }
        std::fclose(f);
        if (!ok) throw std::runtime_error("bad hub table " + path);
        if (H.nv != expect_nv) throw std::runtime_error("hub table " + path + " does not match the graph");
        return H;
    }
};

}  // namespace vecpath
