// Shared benchmark harness for the search executables in src/:
//   - common command-line options (Boost.program_options)
//   - Dataset: graph, queries, score scale, HNSW index, optional dedup map
//   - run_grid(): the query protocol (alpha x query, 2 warm-up queries per alpha) writing the raw
//     results CSV  method,eps,alpha,query,ms,ids
//   - CounterRow + the writer of the counters CSV
//
// Protocol: for every eps value, for every alpha, queries
// 0 and 1 are run once as warm-up (not written to the raw CSV, written to the counters CSV with
// query index -2 and -1), then queries 0 .. nq-1. "ms" is the wall time of one query call.
#pragma once

#include <boost/program_options.hpp>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "vecpath/candidate_iterator.h"
#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"
#include "vecpath/utils.h"
#include "vecpath/hnswlib_include.h"

namespace vecpath {

namespace po = boost::program_options;

inline const char* kDefaultAlphas = "0.1,0.3,0.5,0.7,0.8,0.9";
inline const char* kDefaultEps = "0,0.02,0.05,0.10,0.15,0.25,0.40,0.50,0.60,0.80,1.0";

struct CommonArgs {
    std::string graph_dir, index_path, scale_path, dedup_dir, out_raw, out_counts, label;
    std::string alphas = kDefaultAlphas, eps = kDefaultEps, candidates = "hnsw";
    size_t dim = 0, ef = 96, k = 10;
    int cpu = -1;

    // with_stream: options of the candidate stream (index, dedup, ef, candidates).
    void add_to(po::options_description& d, bool with_stream, bool with_eps) {
        d.add_options()("help,h", "show help")
            ("graph_dir", po::value(&graph_dir)->required(),
             "graph directory (graph.off/adj/w, objv.u32, queries.u32)")
            ("index_path", po::value(&index_path)->required(),
             "hnswlib index over the object vectors (or over the deduplicated vectors)")
            ("scale", po::value(&scale_path)->required(), "score scale file: delta0 d0")
            ("dim", po::value(&dim)->required(), "vector dimension")
            ("out_raw", po::value(&out_raw)->required(), "raw results CSV to write")
            ("out_counts", po::value(&out_counts)->default_value(""),
             "counters CSV to write (empty: none)")
            ("label", po::value(&label)->default_value(""),
             "method name written to the CSVs (default: derived from the options)")
            ("alphas", po::value(&alphas)->default_value(kDefaultAlphas), "alpha values")
            ("k", po::value(&k)->default_value(10), "results per query")
            ("cpu", po::value(&cpu)->default_value(-1),
             "pin the query loop to this CPU (-1: no pinning); always single threaded");
        if (with_eps)
            d.add_options()("eps", po::value(&eps)->default_value(kDefaultEps),
                            "(1 + eps)-approximation values");
        if (with_stream)
            d.add_options()("dedup_dir", po::value(&dedup_dir)->default_value(""),
                            "dedup map directory (obj2vec.u32, vec2obj.off, vec2obj.ids)")
                ("ef", po::value(&ef)->default_value(96), "buffer size of the layer-0 iterator")
                ("candidates", po::value(&candidates)->default_value("hnsw"),
                 "candidate stream: hnsw (resumable layer-0 search) or exact (brute force)");
    }
};

// Parses argv; returns false (after printing help) if --help was given.
inline bool parse_args(int argc, char** argv, po::options_description& desc) {
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    if (vm.count("help")) {
        std::cout << desc << "\n";
        return false;
    }
    po::notify(vm);
    return true;
}

struct Dataset {
    Graph G;
    ScoreScale scale;
    std::vector<u32> queries;  // pairs (source object, query object)
    std::unique_ptr<hnswlib::L2Space> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
    bool has_dedup = false;
    DedupMap dedup;
    std::vector<u32> obj2vec;         // object -> index label
    std::vector<u32> label_internal;  // index label -> internal id
    hnswlib::DISTFUNC<float> distfn = nullptr;
    void* distparam = nullptr;

    size_t num_queries() const { return queries.size() / 2; }
    u32 source_object(size_t i) const { return queries[i * 2]; }
    u32 query_object(size_t i) const { return queries[i * 2 + 1]; }

    // Stored vector of object o (inside the index).
    const float* vec(u32 o) const {
        return reinterpret_cast<const float*>(index->getDataByInternalId(label_internal[obj2vec[o]]));
    }
    float delta(const float* q, u32 o) const { return distfn(q, vec(o), distparam); }

    static Dataset load(const CommonArgs& a) {
        Dataset D;
        D.G = Graph::load(a.graph_dir);
        D.queries = read_raw<u32>(a.graph_dir + "/queries.u32");
        D.space = std::make_unique<hnswlib::L2Space>(a.dim);
        D.index = std::make_unique<hnswlib::HierarchicalNSW<float>>(D.space.get(), a.index_path);
        const size_t nidx = D.index->cur_element_count;
        D.obj2vec.resize(D.G.n);
        if (!a.dedup_dir.empty()) {
            D.has_dedup = true;
            D.dedup = DedupMap::load(a.dedup_dir);
            D.obj2vec = D.dedup.obj2vec;
            if (D.dedup.obj2vec.size() != D.G.n || D.dedup.vec_ids.size() != D.G.n ||
                D.dedup.vec_off.size() != nidx + 1 || D.dedup.vec_off.back() != D.G.n)
                throw std::runtime_error("dedup map does not match graph / index");
            std::cerr << "dedup " << a.dedup_dir << " vectors " << nidx << " objects " << D.G.n << "\n";
        } else {
            if (nidx != D.G.n) throw std::runtime_error("index size != number of objects");
            for (u32 i = 0; i < D.G.n; ++i) D.obj2vec[i] = i;
        }
        D.label_internal.assign(nidx, ~0u);
        for (u32 i = 0; i < nidx; ++i) D.label_internal.at(D.index->getExternalLabel(i)) = i;
        D.distfn = D.space->get_dist_func();
        D.distparam = D.space->get_dist_func_param();
        D.scale = ScoreScale::load(a.scale_path);
        return D;
    }
};

// Graph + queries + scale only (methods without a candidate stream).
inline void load_graph_only(const CommonArgs& a, Dataset& D) {
    D.G = Graph::load(a.graph_dir);
    D.queries = read_raw<u32>(a.graph_dir + "/queries.u32");
    D.scale = ScoreScale::load(a.scale_path);
}

// Counters of one query run; the union of the fields of all methods.
struct CounterRow {
    std::string method;
    double value = 0, alpha = 0;
    u64 taken = 0, yielded = 0, lb_drop = 0, ub_resolved = 0, tf_drop = 0, processed_skip = 0,
        reused = 0;
    u64 exact_calls = 0, exact_done = 0, abandoned = 0, bwd_pops = 0, fwd_pops = 0, bwd_edges = 0;
    u64 fwd_work = 0, bwd_work = 0;
    u64 ch_calls = 0, ch_found = 0;
    bool pop_cap = false, yield_cap = false;
    u64 stream_started = 1, start_fwd_work = 0, start_work = 0;
};

// Counters CSV (--out_counts): one row per query run, warm-up runs included with query index
// -2 and -1. Columns a method does not use stay 0. "fwd" = source-side search, "bwd" =
// candidate-side search; pop_cap / yield_cap mark a query stopped by a cap (evaluate.py excludes
// such cells).
inline void write_counters(const std::string& path, const std::vector<CounterRow>& rows, size_t nq) {
    std::ofstream cf(path);
    if (!cf) throw std::runtime_error("cannot write " + path);
    cf << "method,eps,alpha,query,taken,yielded,lb_drop,ub_resolved,tf_drop,processed_skip,reused,"
          "exact_calls,exact_done,abandoned,fwd_pops,bwd_pops,bwd_edges,ch_calls,ch_found,fwd_work,"
          "bwd_work,pop_cap,yield_cap,hnsw_started,start_fwd_work,start_work\n"
       << std::setprecision(12);
    for (size_t j = 0; j < rows.size(); ++j) {
        const auto& r = rows[j];
        cf << r.method << ',' << r.value << ',' << r.alpha << ',' << (long(j % (nq + 2)) - 2) << ','
           << r.taken << ',' << r.yielded << ',' << r.lb_drop << ',' << r.ub_resolved << ',' << r.tf_drop
           << ',' << r.processed_skip << ',' << r.reused << ',' << r.exact_calls << ',' << r.exact_done
           << ',' << r.abandoned << ',' << r.fwd_pops << ',' << r.bwd_pops << ',' << r.bwd_edges << ','
           << r.ch_calls << ',' << r.ch_found << ',' << r.fwd_work << ',' << r.bwd_work << ','
           << r.pop_cap << ',' << r.yield_cap << ',' << r.stream_started << ',' << r.start_fwd_work
           << ',' << r.start_work << '\n';
    }
}

// Runs the protocol for one method over eps x alpha x (2 warm-up + nq) queries.
// call(query_index, alpha, eps, CounterRow&) runs one query and returns the TopK.
template <class Fn>
std::vector<CounterRow> run_grid(const std::string& method,
                                 const std::vector<double>& eps_values,
                                 const std::vector<double>& alphas,
                                 size_t nq,
                                 std::ofstream& raw,
                                 Fn&& call) {
    std::vector<CounterRow> rows;
    rows.reserve(eps_values.size() * alphas.size() * (nq + 2));
    for (double eps : eps_values) {
        for (double a : alphas) {
            for (int i = -2; i < int(nq); ++i) {
                const size_t q = i < 0 ? size_t(i + 2) : size_t(i);
                CounterRow R;
                R.method = method;
                R.value = eps;
                R.alpha = a;
                const auto start = std::chrono::steady_clock::now();
                const TopK& res = call(q, a, eps, R);
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
                rows.push_back(R);
                if (i < 0) continue;
                raw << method << ',' << eps << ',' << a << ',' << i << ',' << ms << ',';
                bool first = true;
                for (const auto& hit : res.items()) {
                    if (!first) raw << ' ';
                    raw << hit.second;
                    first = false;
                }
                raw << '\n';
            }
            raw.flush();
        }
    }
    return rows;
}

inline std::ofstream open_raw(const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "method,eps,alpha,query,ms,ids\n" << std::setprecision(12);
    return out;
}

}  // namespace vecpath
