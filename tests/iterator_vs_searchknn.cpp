// Compares the first k entries of the resumable layer-0 iterator (HnswLayer0Iterator) with
// hnswlib's own HierarchicalNSW::searchKnn(q, k) on the same index, for the query vectors of a
// query set (x_q of every (s, q) pair). Both are also compared with the exact top k (brute force).
// For every (k, iterator buffer, searchKnn ef) combination it prints:
//   identical   queries whose iterator top-k set equals the searchKnn top-k set
//   same_order  queries whose iterator top-k list equals the searchKnn list (ascending distance)
//   rec_vs_knn  mean |iter ∩ knn| / k
//   iter_rec    mean recall of the iterator against the exact top k
//   knn_rec     mean recall of searchKnn against the exact top k
//   descents    queries whose iterator top-k distances are not ascending (some d_i < d_{i-1}),
//               and the total number of such descents
// and writes one CSV row per query and combination to --out.
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>

#include "vecpath/bench.h"

using namespace vecpath;

int main(int argc, char** argv) {
    CommonArgs A;
    std::string ks_s, iter_ef_s, knn_ef_s, out;
    po::options_description desc("iterator_vs_searchknn");
    desc.add_options()("help,h", "show help")
        ("graph_dir", po::value(&A.graph_dir)->required(), "graph directory (queries.u32, objv.u32)")
        ("index_path", po::value(&A.index_path)->required(), "hnswlib index")
        ("dim", po::value(&A.dim)->required(), "vector dimension")
        ("dedup_dir", po::value(&A.dedup_dir)->default_value(""), "dedup map directory")
        ("k", po::value(&ks_s)->default_value("10,50,100"), "k values")
        ("iter_ef", po::value(&iter_ef_s)->default_value("96,100"), "iterator buffer sizes")
        ("knn_ef", po::value(&knn_ef_s)->default_value("96,100"), "searchKnn ef values")
        ("out", po::value(&out)->required(), "per-query CSV");
    if (!parse_args(argc, argv, desc)) return 0;

    // Graph + index only (no scale needed).
    Graph G = Graph::load(A.graph_dir);
    auto queries = read_raw<u32>(A.graph_dir + "/queries.u32");
    hnswlib::L2Space space(A.dim);
    hnswlib::HierarchicalNSW<float> index(&space, A.index_path);
    const size_t nidx = index.cur_element_count;
    std::vector<u32> obj2vec(G.n);
    if (!A.dedup_dir.empty())
        obj2vec = DedupMap::load(A.dedup_dir).obj2vec;
    else
        for (u32 i = 0; i < G.n; ++i) obj2vec[i] = i;
    std::vector<u32> label_internal(nidx);
    for (u32 i = 0; i < nidx; ++i) label_internal[index.getExternalLabel(i)] = i;
    auto distfn = space.get_dist_func();
    auto distparam = space.get_dist_func_param();

    std::vector<size_t> ks, iefs, kefs;
    for (double x : parse_double_list(ks_s)) ks.push_back((size_t)x);
    for (double x : parse_double_list(iter_ef_s)) iefs.push_back((size_t)x);
    for (double x : parse_double_list(knn_ef_s)) kefs.push_back((size_t)x);
    const size_t kmax = *std::max_element(ks.begin(), ks.end());
    const size_t nq = queries.size() / 2;

    // Exact top kmax per query (labels), by brute force.
    std::vector<std::vector<u32>> exact(nq);
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < nq; ++i) {
        const float* q = (const float*)index.getDataByInternalId(label_internal[obj2vec[queries[i * 2 + 1]]]);
        std::vector<std::pair<float, u32>> all(nidx);
        for (size_t j = 0; j < nidx; ++j)
            all[j] = {distfn(q, index.getDataByInternalId(j), distparam), (u32)index.getExternalLabel(j)};
        std::partial_sort(all.begin(), all.begin() + kmax, all.end());
        for (size_t j = 0; j < kmax; ++j) exact[i].push_back(all[j].second);
    }

    std::ofstream csv(out);
    csv << "k,iter_ef,knn_ef,query,identical,same_order,overlap,iter_exact,knn_exact,descents\n";
    std::cout << std::fixed << std::setprecision(4)
              << "k iter_ef knn_ef queries identical same_order rec_vs_knn iter_rec knn_rec "
                 "desc_queries desc_total\n";
    for (size_t k : ks)
        for (size_t ie : iefs)
            for (size_t ke : kefs) {
                HnswLayer0Iterator it(index, space, ie);
                index.setEf(ke);
                size_t ident = 0, order = 0, desc_q = 0, desc_t = 0;
                double s_ov = 0, s_it = 0, s_kn = 0;
                for (size_t i = 0; i < nq; ++i) {
                    const float* q = (const float*)index.getDataByInternalId(
                        label_internal[obj2vec[queries[i * 2 + 1]]]);
                    std::vector<u32> a, b;
                    it.start(q);
                    u32 l;
                    float d;
                    size_t desc = 0;
                    float prev = -1;
                    while (a.size() < k && it.next(l, d)) {
                        a.push_back(l);
                        desc += d < prev;
                        prev = d;
                    }
                    desc_q += desc > 0;
                    desc_t += desc;
                    auto pq = index.searchKnn(q, k);
                    while (!pq.empty()) {
                        b.push_back((u32)pq.top().second);
                        pq.pop();
                    }
                    std::reverse(b.begin(), b.end());
                    std::set<u32> sa(a.begin(), a.end()), sb(b.begin(), b.end());
                    std::set<u32> se(exact[i].begin(), exact[i].begin() + k);
                    size_t ov = 0, ia = 0, ib = 0;
                    for (u32 x : sa) ov += sb.count(x), ia += se.count(x);
                    for (u32 x : sb) ib += se.count(x);
                    const bool same = sa == sb, ord = a == b;
                    ident += same;
                    order += ord;
                    s_ov += (double)ov / k;
                    s_it += (double)ia / k;
                    s_kn += (double)ib / k;
                    csv << k << ',' << ie << ',' << ke << ',' << i << ',' << same << ',' << ord << ','
                        << ov << ',' << ia << ',' << ib << ',' << desc << '\n';
                }
                std::cout << k << ' ' << ie << ' ' << ke << ' ' << nq << ' ' << ident << ' ' << order
                          << ' ' << s_ov / nq << ' ' << s_it / nq << ' ' << s_kn / nq << ' ' << desc_q << ' '
                          << desc_t << std::endl;
            }
    return 0;
}
