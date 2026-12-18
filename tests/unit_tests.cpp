// Self-contained unit tests (no data files): run by ctest.
//   1. alpha grid: an alpha given as lam = (1 - alpha) / alpha * unit and recovered as
//      round(10 / (1 + lam / unit)) / 10 is exactly alpha for the grid values, so both encodings
//      give bit-identical scales.
//   2. TopK keeps the k smallest (score, id), lowers scores of known ids, ignores worse ones.
//   3. Candidate streams on a small random hnswlib index: the exact stream is sorted and
//      complete; the layer-0 iterator returns every entry exactly once (the index is connected
//      at layer 0 for this size), and its first entries match the exact order closely.
//   4. Dedup groups: every object of a group is handed out with the group's distance and the
//      object cap counts objects.
//   5. 16-bit visited marks of the layer-0 iterator: after more than 65,536 searches (the stamp
//      wraps and the marks are cleared) the iterator hands out the same sequence as before.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "vecpath/candidate_iterator.h"
#include "vecpath/topk.h"

using namespace vecpath;

static int failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

static void test_alpha_grid() {
    const double unit = 0.87365260720252991 / 341154.95000000065;  // any positive unit
    for (double a : {0.1, 0.3, 0.5, 0.7, 0.8, 0.9}) {
        const double lam = (1 - a) / a * unit;
        const double back = std::round(10.0 / (1 + lam / unit)) / 10.0;
        CHECK(back == a);
    }
}

static void test_topk() {
    TopK t(3);
    CHECK(t.worst() == kInf);
    t.push(5, 1);
    t.push(3, 2);
    t.push(4, 3);
    CHECK(t.worst() == 5);
    t.push(6, 4);  // worse than the k-th: ignored
    CHECK(t.items().size() == 3 && t.worst() == 5);
    t.push(1, 1);  // known id, lower score
    CHECK(t.items()[0].second == 1 && t.items()[0].first == 1 && t.worst() == 4);
    t.push(2, 5);
    CHECK(t.items().size() == 3 && t.worst() == 3);
}

static void test_streams() {
    const int dim = 8, n = 2000;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> U(0, 1);
    std::vector<float> data((size_t)n * dim);
    for (auto& x : data) x = U(rng);
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, n, 16, 200, 100);
    for (int i = 0; i < n; ++i) index.addPoint(&data[(size_t)i * dim], i);

    std::vector<float> q(dim);
    for (auto& x : q) x = U(rng);
    std::vector<std::pair<float, u32>> truth(n);
    for (int i = 0; i < n; ++i)
        truth[i] = {space.get_dist_func()(q.data(), &data[(size_t)i * dim], space.get_dist_func_param()),
                    (u32)i};
    std::sort(truth.begin(), truth.end());

    ExactCandidateStream ex(index, space, 0, nullptr);
    ex.start(q.data());
    u32 o;
    float d;
    size_t cnt = 0;
    float prev = -1;
    while (ex.next(o, d)) {
        CHECK(d >= prev);
        prev = d;
        ++cnt;
    }
    CHECK(cnt == (size_t)n);

    HnswCandidateStream it(index, space, 32, nullptr);
    it.start(q.data());
    std::set<u32> seen;
    std::vector<u32> first;
    while (it.next(o, d)) {
        CHECK(seen.insert(o).second);
        if (first.size() < 10) first.push_back(o);
    }
    CHECK(seen.size() == (size_t)n);
    size_t hit = 0;
    for (u32 x : first)
        for (int j = 0; j < 10; ++j) hit += truth[j].second == x;
    CHECK(hit >= 9);

    // dedup: 2 objects per index entry, cap of 5 objects
    DedupMap m;
    for (int i = 0; i <= n; ++i) m.vec_off.push_back(2ull * i);
    for (int i = 0; i < 2 * n; ++i) m.vec_ids.push_back(i);
    HnswCandidateStream g(index, space, 32, &m);
    g.start(q.data());
    std::vector<std::pair<u32, float>> got;
    while (g.next(o, d)) got.push_back({o, d});
    CHECK(got.size() == 2 * (size_t)n);
    CHECK(got[0].first / 2 == got[1].first / 2 && got[0].second == got[1].second);
    g.set_max_yield(5);
    g.start(q.data());
    size_t capped = 0;
    while (g.next(o, d)) ++capped;
    CHECK(capped == 5);
}

static void test_visited_wrap() {
    const int dim = 8, n = 1000;
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> U(0, 1);
    std::vector<float> data((size_t)n * dim);
    for (auto& x : data) x = U(rng);
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, n, 16, 200, 100);
    for (int i = 0; i < n; ++i) index.addPoint(&data[(size_t)i * dim], i);
    std::vector<float> q(dim);
    for (auto& x : q) x = U(rng);
    HnswLayer0Iterator it(index, space, 16);
    auto all_entries = [&]() {
        it.start(q.data());
        std::vector<std::pair<float, u32>> v;
        u32 l;
        float d;
        while (it.next(l, d)) v.push_back({d, l});
        return v;
    };
    const auto before = all_entries();
    CHECK(before.size() == (size_t)n);
    for (int i = 0; i < 70000; ++i) {
        it.start(q.data());
        u32 l;
        float d;
        it.next(l, d);  // leave some marks of the current stamp behind
    }
    CHECK(all_entries() == before);

    VisitedMarks m(10);
    m.next_query();
    m.set(3);
    CHECK(m.seen(3) && !m.seen(4));
    m.set_stamp(65535);
    m.set(5);
    m.next_query();  // wraps: all marks cleared, stamp 1
    CHECK(!m.seen(3) && !m.seen(5));
}

int main() {
    test_alpha_grid();
    test_topk();
    test_streams();
    test_visited_wrap();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all unit tests passed\n");
    return 0;
}
