// Builds the hnswlib index (squared L2) over the object vectors of a dataset.
//
// Input: --vectors, an .fbin file (u32 n, u32 dim, then n * dim float32, row i = object i).
// Output: --out, an hnswlib index whose label i is object i.
// With --dedup_dir, objects with byte-identical vectors share one index entry (used on the road
// networks, where many places share a name and category): the index holds the distinct vectors,
// label j = j-th distinct vector in object order, and --dedup_dir receives the map read by the
// search programs:
//   obj2vec.u32   u32[n]              index label of each object
//   vec2obj.off   u64[labels + 1]     label j stands for objects vec2obj.ids[off[j] .. off[j + 1])
//   vec2obj.ids   u32[n]              objects grouped by label, ascending within a label
// The first vector is inserted alone, the rest in parallel (as hnswlib's Python bindings do), so
// the graph depends on thread scheduling; the paper used M = 32, ef_construction = 200, 64
// threads.
#include <omp.h>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "vecpath/bench.h"
#include "vecpath/hnswlib_include.h"

using namespace vecpath;

namespace {

u64 hash_bytes(const float* x, size_t dim) {
    // FNV-1a over the raw bytes
    const unsigned char* p = reinterpret_cast<const unsigned char*>(x);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < dim * sizeof(float); ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    std::string vectors, out, dedup_dir;
    size_t M = 32, efc = 200, seed = 100;
    int threads = 64;
    po::options_description desc("hnsw_build: hnswlib index over the object vectors");
    desc.add_options()("help,h", "show help")
        ("vectors", po::value(&vectors)->required(), ".fbin vectors (row i = object i)")
        ("out", po::value(&out)->required(), "index file to write")
        ("dedup_dir", po::value(&dedup_dir)->default_value(""),
         "index distinct vectors only and write the dedup map here (directory must exist)")
        ("M", po::value(&M)->default_value(32), "hnswlib M")
        ("ef_construction", po::value(&efc)->default_value(200), "hnswlib ef_construction")
        ("seed", po::value(&seed)->default_value(100), "hnswlib random seed (level assignment)")
        ("threads", po::value(&threads)->default_value(64), "insertion threads");
    if (!parse_args(argc, argv, desc)) return 0;

    FILE* f = std::fopen(vectors.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + vectors);
    u32 hdr[2];
    if (std::fread(hdr, sizeof(u32), 2, f) != 2) throw std::runtime_error("short read " + vectors);
    const size_t n = hdr[0], dim = hdr[1];
    std::vector<float> X(n * dim);
    if (std::fread(X.data(), sizeof(float), X.size(), f) != X.size())
        throw std::runtime_error("short read " + vectors + " (header says " + std::to_string(n) + " x " +
                                 std::to_string(dim) + ")");
    std::fclose(f);
    std::cerr << "vectors " << n << " x " << dim << "\n";

    // rows to index: every object, or the first object of each distinct vector
    std::vector<u32> rows;
    if (dedup_dir.empty()) {
        rows.resize(n);
        for (u32 i = 0; i < n; ++i) rows[i] = i;
    } else {
        std::vector<u32> obj2vec(n);
        std::unordered_multimap<u64, u32> seen;  // hash -> label
        seen.reserve(n);
        for (u32 o = 0; o < n; ++o) {
            const float* x = &X[(size_t)o * dim];
            const u64 h = hash_bytes(x, dim);
            u32 label = ~0u;
            auto [b, e] = seen.equal_range(h);
            for (auto it = b; it != e; ++it)
                if (std::memcmp(&X[(size_t)rows[it->second] * dim], x, dim * sizeof(float)) == 0) {
                    label = it->second;
                    break;
                }
            if (label == ~0u) {
                label = (u32)rows.size();
                rows.push_back(o);
                seen.emplace(h, label);
            }
            obj2vec[o] = label;
        }
        std::vector<u64> off(rows.size() + 1, 0);
        for (u32 o = 0; o < n; ++o) ++off[obj2vec[o] + 1];
        for (size_t j = 0; j < rows.size(); ++j) off[j + 1] += off[j];
        std::vector<u32> ids(n);
        std::vector<u64> pos(off.begin(), off.end() - 1);
        for (u32 o = 0; o < n; ++o) ids[pos[obj2vec[o]]++] = o;
        write_raw(dedup_dir + "/obj2vec.u32", obj2vec);
        write_raw(dedup_dir + "/vec2obj.off", off);
        write_raw(dedup_dir + "/vec2obj.ids", ids);
        std::cerr << "dedup: " << rows.size() << " distinct vectors for " << n << " objects\n";
    }

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, rows.size(), M, efc, seed);
    const double t0 = now_seconds();
    if (!rows.empty()) index.addPoint(&X[(size_t)rows[0] * dim], 0);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (int64_t j = 1; j < (int64_t)rows.size(); ++j) index.addPoint(&X[(size_t)rows[j] * dim], (size_t)j);
    const double build_s = now_seconds() - t0;
    index.saveIndex(out);
    std::cerr << "index " << out << ": " << rows.size() << " entries, M " << M << ", ef_construction " << efc
              << ", " << threads << " threads, " << build_s << " s\n";
    return 0;
}
