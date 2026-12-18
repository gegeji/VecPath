// Exact top-k ground truth for several k at once (recall of every method is computed against it).
//
// Per query (s = vertex of the source object, q = vector of the query object) and alpha:
//   score(o) = (alpha / delta0) * delta(q, x_o) + ((1 - alpha) / d0) * d_G(s, v_o)
// over all objects except the source and query objects, unreachable objects excluded (one full
// Dijkstra from s, every vector distance). For each k: tau = k-th smallest score, eligible = every
// object with score <= tau (ties included), denominator = min(k, number of scored objects).
// Recall@k of a returned list = min(|returned ∩ eligible|, denominator) / denominator.
// Queries run in parallel (OpenMP); not a timing tool.
//
// Output CSV: query,alpha,k,denominator,kth_score,eligible_ids (ids ascending, space separated)
#include <omp.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

#include "vecpath/bench.h"

using namespace vecpath;

int main(int argc, char** argv) {
    CommonArgs A;
    std::string ks_s = "10", out;
    int threads = 32;
    po::options_description desc("truth_k: exact top-k ground truth for several k");
    desc.add_options()("help,h", "show help")
        ("graph_dir", po::value(&A.graph_dir)->required(), "graph directory")
        ("index_path", po::value(&A.index_path)->required(), "hnswlib index (holds the vectors)")
        ("scale", po::value(&A.scale_path)->required(), "score scale file: delta0 d0")
        ("dim", po::value(&A.dim)->required(), "vector dimension")
        ("dedup_dir", po::value(&A.dedup_dir)->default_value(""), "dedup map directory")
        ("alphas", po::value(&A.alphas)->default_value(kDefaultAlphas), "alpha values")
        ("ks", po::value(&ks_s)->default_value(ks_s), "k values, e.g. 1,5,10,20,50,100")
        ("out", po::value(&out)->required(), "output CSV")
        ("threads", po::value(&threads)->default_value(32), "OpenMP threads");
    if (!parse_args(argc, argv, desc)) return 0;
    Dataset D = Dataset::load(A);
    const Graph& G = D.G;
    const auto alphas = parse_double_list(A.alphas);
    std::vector<size_t> ks;
    for (double x : parse_double_list(ks_s)) ks.push_back((size_t)x);
    if (ks.empty()) {
        std::cerr << "--ks is empty\n";
        return 2;
    }
    const size_t nq = D.num_queries();
    std::vector<std::string> rows(nq);
    const double t0 = now_seconds();
#pragma omp parallel num_threads(threads)
    {
        std::vector<double> ds(G.nv);
        std::vector<float> dv(G.n);
        std::vector<std::pair<double, u32>> sc;
        using P = std::pair<double, u32>;
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)nq; ++i) {
            const u32 so = D.source_object(i), qo = D.query_object(i);
            std::fill(ds.begin(), ds.end(), kInf);
            std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
            const u32 s = G.objv[so];
            ds[s] = 0;
            pq.emplace(0.0, s);
            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();
                if (d > ds[u]) continue;
                for (u64 e = G.off[u]; e < G.off[u + 1]; ++e) {
                    const double nd = d + G.w[e];
                    if (nd < ds[G.adj[e]]) {
                        ds[G.adj[e]] = nd;
                        pq.emplace(nd, G.adj[e]);
                    }
                }
            }
            const float* q = D.vec(qo);
            for (u32 o = 0; o < G.n; ++o) dv[o] = D.delta(q, o);
            std::ostringstream os;
            os << std::setprecision(17);
            for (double a : alphas) {
                sc.clear();
                for (u32 o = 0; o < G.n; ++o) {
                    const double h = ds[G.objv[o]];
                    if (o != so && o != qo && h < kInf)
                        sc.emplace_back((a / D.scale.delta0) * dv[o] + ((1 - a) / D.scale.d0) * h, o);
                }
                const size_t kmax = std::min<size_t>(*std::max_element(ks.begin(), ks.end()) + 1, sc.size());
                std::partial_sort(sc.begin(), sc.begin() + kmax, sc.end());
                for (size_t k0 : ks) {
                    const size_t k = std::min(k0, sc.size());
                    const double tau = k ? sc[k - 1].first : -1;
                    std::vector<u32> ids;
                    // ties anywhere in the array are collected by a full scan
                    for (const auto& p : sc)
                        if (p.first <= tau) ids.push_back(p.second);
                    std::sort(ids.begin(), ids.end());
                    os << i << ',' << std::setprecision(2) << a << ',' << k0 << ',' << k << ','
                       << std::setprecision(17) << tau << ',';
                    for (size_t j = 0; j < ids.size(); ++j) os << (j ? " " : "") << ids[j];
                    os << '\n';
                }
            }
            rows[i] = os.str();
        }
    }
    std::ofstream f(out);
    f << "query,alpha,k,denominator,kth_score,eligible_ids\n";
    for (auto& r : rows) f << r;
    std::cerr << "truth_k " << nq << " queries, " << alphas.size() << " alphas, " << ks.size() << " k values, "
              << (now_seconds() - t0) << " s\n";
    return f ? 0 : 1;
}
