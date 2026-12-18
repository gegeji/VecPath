// Data graph G = (V, E, w) in CSR form, the object <-> vertex maps, the score scale and the
// optional deduplication map of the vector index.
//
// On-disk layout of a graph directory:
//   graph.off  u64[nv + 1]   CSR offsets (undirected graph: every edge stored in both directions)
//   graph.adj  u32[arcs]     neighbour vertex ids
//   graph.w    f64[arcs]     edge weights
//   objv.u32   u32[n]        vertex of each object (object = vector carrier)
//   queries.u32 u32[2 * nq]  per query: (source object s, query object q); the query vector is x_q
#pragma once

#include <algorithm>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/utils.h"

namespace vecpath {

// Adjacency exactly as stored on disk (used by the CH build, which was tuned on this order).
struct CsrGraph {
    u64 nv = 0;
    std::vector<u64> off;
    std::vector<u32> adj;
    std::vector<double> w;

    static CsrGraph load(const std::string& dir) {
        CsrGraph g;
        g.off = read_raw<u64>(dir + "/graph.off");
        g.adj = read_raw<u32>(dir + "/graph.adj");
        g.w = read_raw<double>(dir + "/graph.w");
        g.nv = g.off.size() - 1;
        return g;
    }
};

// Search graph: adjacency of every vertex sorted by (weight, neighbour id), so that edge loops can
// stop at the first edge that exceeds a bound.
struct Graph {
    u64 nv = 0;              // vertices
    u64 n = 0;               // objects
    std::vector<u64> off;    // CSR offsets
    std::vector<u32> adj;    // neighbours, sorted by weight within a vertex
    std::vector<double> w;   // weights, ascending within a vertex
    std::vector<u32> objv;   // object -> vertex
    std::vector<u64> voff;   // vertex -> range in vobj
    std::vector<u32> vobj;   // objects grouped by vertex, ascending object id within a vertex

    static Graph load(const std::string& dir) {
        Graph G;
        G.off = read_raw<u64>(dir + "/graph.off");
        G.adj = read_raw<u32>(dir + "/graph.adj");
        G.w = read_raw<double>(dir + "/graph.w");
        G.objv = read_raw<u32>(dir + "/objv.u32");
        G.nv = G.off.size() - 1;
        G.n = G.objv.size();
#pragma omp parallel
        {
            std::vector<std::pair<double, u32>> tmp;
#pragma omp for schedule(dynamic, 4096)
            for (int64_t v = 0; v < (int64_t)G.nv; ++v) {
                tmp.clear();
                for (u64 e = G.off[v]; e < G.off[v + 1]; ++e) tmp.push_back({G.w[e], G.adj[e]});
                std::sort(tmp.begin(), tmp.end());
                for (u64 e = G.off[v], i = 0; e < G.off[v + 1]; ++e, ++i) {
                    G.w[e] = tmp[i].first;
                    G.adj[e] = tmp[i].second;
                }
            }
        }
        G.voff.assign(G.nv + 1, 0);
        for (u32 v : G.objv) ++G.voff[v + 1];
        for (u64 i = 0; i < G.nv; ++i) G.voff[i + 1] += G.voff[i];
        G.vobj.resize(G.n);
        std::vector<u64> pos(G.voff.begin(), G.voff.end() - 1);
        for (u32 o = 0; o < G.n; ++o) G.vobj[pos[G.objv[o]]++] = o;
        return G;
    }
};

// Normalisation constants of the score f(o) = alpha * delta / delta0 + (1 - alpha) * d_G / d0,
// read from "<prefix>.scale" (first two numbers: delta0 d0).
struct ScoreScale {
    double delta0 = 1;
    double d0 = 1;

    static ScoreScale load(const std::string& path) {
        ScoreScale s;
        if (!(std::ifstream(path) >> s.delta0 >> s.d0)) throw std::runtime_error("bad scale file " + path);
        return s;
    }

    // All searches rank by scale * delta + d_G, which is the score above multiplied by
    // d0 / (1 - alpha) (same order). Keep this exact expression: another form rounds differently.
    double vector_weight(double alpha) const { return (alpha / (1.0 - alpha)) * (d0 / delta0); }
};

// Optional deduplication of the vector index: objects with byte-identical vectors share one index
// entry. Index label i stands for objects vec_ids[vec_off[i] .. vec_off[i + 1]).
struct DedupMap {
    std::vector<u32> obj2vec;                // object -> index label
    std::vector<unsigned long long> vec_off; // label -> range in vec_ids
    std::vector<u32> vec_ids;                // objects grouped by label

    static DedupMap load(const std::string& dir) {
        DedupMap m;
        m.obj2vec = read_raw<u32>(dir + "/obj2vec.u32");
        m.vec_off = read_raw<unsigned long long>(dir + "/vec2obj.off");
        m.vec_ids = read_raw<u32>(dir + "/vec2obj.ids");
        return m;
    }
};

}  // namespace vecpath
