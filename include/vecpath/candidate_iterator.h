// Candidate streams: objects in (approximately) ascending vector distance to the query.
//
//   HnswLayer0Iterator   resumable version of hnswlib's layer-0 search (approximate order)
//   ExactEntryStream     brute force over all index entries, exactly sorted (correctness checks)
//   CandidateStream<E>   maps index entries to objects (optional dedup groups) and caps the number
//                        of objects handed out
//
// All searches take the stream type as a template parameter, so the exact stream can be selected
// at run time (--candidates exact) without any cost for the HNSW path.
#pragma once

#include <algorithm>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/hnswlib_include.h"

namespace vecpath {

// Visited marks of a layer-0 search: one 16-bit stamp per index entry (as hnswlib's
// VisitedList), half the cache footprint of 32-bit stamps. When the stamp wraps to 0 all marks
// are cleared and stamping restarts at 1.
class VisitedMarks {
public:
    explicit VisitedMarks(size_t n) : mark_(n, 0) {}
    void next_query() {
        if (++stamp_ == 0) {
            std::fill(mark_.begin(), mark_.end(), 0);
            stamp_ = 1;
        }
    }
    bool seen(u32 v) const { return mark_[v] == stamp_; }
    void set(u32 v) { mark_[v] = stamp_; }
    const void* addr(u32 v) const { return &mark_[v]; }
    // for tests: move the stamp close to the wrap
    void set_stamp(uint16_t s) { stamp_ = s; }

private:
    std::vector<uint16_t> mark_;
    uint16_t stamp_ = 0;
};

// Resumable version of hnswlib's layer-0 search.
//
// start(q) performs the same greedy descent through the upper layers as
// HierarchicalNSW::searchKnn. Layer 0 is then explored best-first, driven by the consumer and
// without discarding anything: every visited entry goes into an output heap and stays there until
// it is returned. next() expands the closest unexpanded node while
//   (a) the output heap holds fewer than ef_buffer entries, or
//   (b) that node is closer than the best entry in the output heap,
// and then returns the best entry of the output heap. Because every unexpanded node is also in the
// output heap unless it was returned already, (b) only fires for a node that was returned but not
// yet expanded; (a) refills the heap after each return.
//
// Consequence: the first entry is returned as soon as ef_buffer entries have been visited, and
// later entries after roughly one more expansion each. Unlike searchKnn, which keeps expanding
// until no candidate beats its ef-th best result, entries are handed out before the search has
// converged. The stream is therefore only approximately ascending, and its first k are less
// accurate than searchKnn(k) with ef = ef_buffer; the agreement grows with ef_buffer
// (tests/iterator_vs_searchknn.cpp). All methods share this iterator, and the paper results were
// measured with it.
//
// As in hnswlib's searchBaseLayerST, the visited mark and the stored vector of the next neighbour
// are prefetched while the current one is processed.
//
// Only reads hnswlib's public members (entry point, max level, link lists, stored vectors); the
// index itself is never modified.
class HnswLayer0Iterator {
public:
    HnswLayer0Iterator(const hnswlib::HierarchicalNSW<float>& index,
                       hnswlib::SpaceInterface<float>& space,
                       size_t ef_buffer)
        : idx_(&index),
          distfn_(space.get_dist_func()),
          distparam_(space.get_dist_func_param()),
          ef_buffer_(ef_buffer),
          visited_(index.cur_element_count) {}

    void start(const float* q) {
        q_ = q;
        dist_evals_ = 0;
        visited_.next_query();
        while (!cand_.empty()) cand_.pop();
        while (!out_.empty()) out_.pop();

        hnswlib::tableint cur_obj = idx_->enterpoint_node_;
        float cur_dist = distfn_(q_, idx_->getDataByInternalId(cur_obj), distparam_);
        ++dist_evals_;
        for (int level = idx_->maxlevel_; level > 0; --level) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int* data = (unsigned int*)idx_->get_linklist(cur_obj, level);
                int sz = idx_->getListCount(data);
                hnswlib::tableint* datal = (hnswlib::tableint*)(data + 1);
                for (int i = 0; i < sz; ++i) {
                    hnswlib::tableint cand = datal[i];
                    float d = distfn_(q_, idx_->getDataByInternalId(cand), distparam_);
                    ++dist_evals_;
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_obj = cand;
                        changed = true;
                    }
                }
            }
        }
        visited_.set(cur_obj);
        cand_.emplace(cur_dist, (u32)cur_obj);
        out_.emplace(cur_dist, (u32)cur_obj);
    }

    // Next index entry: its external label and its squared L2 distance to q.
    bool next(u32& label, float& dist) {
        while (!cand_.empty() && (out_.size() < ef_buffer_ || cand_.top().first < out_.top().first))
            expand_one();
        if (out_.empty()) return false;
        auto [d, id] = out_.top();
        out_.pop();
        label = (u32)idx_->getExternalLabel(id);
        dist = d;
        return true;
    }

    // Vector distance evaluations since the last start() (deterministic work measure).
    u64 dist_evals() const { return dist_evals_; }
    size_t ef_buffer() const { return ef_buffer_; }

private:
    using P = std::pair<float, u32>;
    using MinHeap = std::priority_queue<P, std::vector<P>, std::greater<P>>;

    void expand_one() {
        auto [cd, u] = cand_.top();
        (void)cd;
        cand_.pop();
        int* data = (int*)idx_->get_linklist0(u);
        size_t sz = idx_->getListCount((hnswlib::linklistsizeint*)data);
        hnswlib::tableint* datal = (hnswlib::tableint*)(data + 1);
        if (sz) prefetch((u32)datal[0]);
        for (size_t i = 0; i < sz; ++i) {
            u32 v = (u32)datal[i];
            if (i + 1 < sz) prefetch((u32)datal[i + 1]);
            if (visited_.seen(v)) continue;
            visited_.set(v);
            float d = distfn_(q_, idx_->getDataByInternalId(v), distparam_);
            ++dist_evals_;
            cand_.emplace(d, v);
            out_.emplace(d, v);
        }
    }

    void prefetch(u32 v) const {
        __builtin_prefetch(visited_.addr(v));
        __builtin_prefetch(idx_->getDataByInternalId(v));
    }

    const hnswlib::HierarchicalNSW<float>* idx_;
    hnswlib::DISTFUNC<float> distfn_;
    void* distparam_;
    size_t ef_buffer_;
    const float* q_ = nullptr;
    u64 dist_evals_ = 0;
    VisitedMarks visited_;
    MinHeap cand_;  // unexpanded nodes
    MinHeap out_;   // visited, not yet returned
};

// Exact stream: all index entries sorted by (distance, internal id). The sorted list of a query
// vector is cached by its address, so repeated queries (warm-up, other alphas / eps) reuse it.
// dist_evals() is always 0, as in the original EXACT_STREAM build.
class ExactEntryStream {
public:
    ExactEntryStream(const hnswlib::HierarchicalNSW<float>& index,
                     hnswlib::SpaceInterface<float>& space,
                     size_t /*ef_buffer*/)
        : idx_(&index), distfn_(space.get_dist_func()), distparam_(space.get_dist_func_param()) {}

    void start(const float* q) {
        pos_ = 0;
        auto& v = cache_[q];
        if (v.empty()) {
            size_t n = idx_->cur_element_count;
            v.resize(n);
            for (size_t i = 0; i < n; ++i)
                v[i] = {distfn_(q, idx_->getDataByInternalId(i), distparam_), (u32)i};
            std::sort(v.begin(), v.end());
        }
        cur_ = &v;
    }

    bool next(u32& label, float& dist) {
        if (pos_ >= cur_->size()) return false;
        auto [d, id] = (*cur_)[pos_++];
        label = (u32)idx_->getExternalLabel(id);
        dist = d;
        return true;
    }

    u64 dist_evals() const { return 0; }
    size_t ef_buffer() const { return 0; }

private:
    const hnswlib::HierarchicalNSW<float>* idx_;
    hnswlib::DISTFUNC<float> distfn_;
    void* distparam_;
    std::unordered_map<const float*, std::vector<std::pair<float, u32>>> cache_;
    const std::vector<std::pair<float, u32>>* cur_ = nullptr;
    size_t pos_ = 0;
};

// Object stream on top of an entry stream. Without a dedup map an index label is an object id.
// With a dedup map every entry expands to its group of objects (same distance). At most
// max_yield objects are handed out per query; the cap counts objects, not entries.
template <class Entries>
class CandidateStream {
public:
    static constexpr size_t kDefaultMaxYield = 200000;

    CandidateStream(const hnswlib::HierarchicalNSW<float>& index,
                    hnswlib::SpaceInterface<float>& space,
                    size_t ef_buffer,
                    const DedupMap* dedup)
        : entries_(index, space, ef_buffer), dedup_(dedup) {}

    void start(const float* q) {
        gpos_ = gend_ = 0;
        yielded_ = 0;
        entries_.start(q);
    }

    bool next(u32& object, float& dist) {
        if (yielded_ >= max_yield_) return false;
        if (!dedup_) {
            if (!entries_.next(object, dist)) return false;
            ++yielded_;
            return true;
        }
        while (gpos_ == gend_) {
            u32 label;
            float d;
            if (!entries_.next(label, d)) return false;
            gpos_ = dedup_->vec_off[label];
            gend_ = dedup_->vec_off[label + 1];
            gdist_ = d;
        }
        object = dedup_->vec_ids[gpos_++];
        dist = gdist_;
        ++yielded_;
        return true;
    }

    u64 dist_evals() const { return entries_.dist_evals(); }
    size_t yielded() const { return yielded_; }
    size_t max_yield() const { return max_yield_; }
    void set_max_yield(size_t m) { max_yield_ = m; }
    bool yield_capped() const { return yielded_ >= max_yield_; }
    size_t ef_buffer() const { return entries_.ef_buffer(); }

private:
    Entries entries_;
    const DedupMap* dedup_;
    size_t max_yield_ = kDefaultMaxYield;
    size_t yielded_ = 0;
    unsigned long long gpos_ = 0, gend_ = 0;
    float gdist_ = 0;
};

using HnswCandidateStream = CandidateStream<HnswLayer0Iterator>;
using ExactCandidateStream = CandidateStream<ExactEntryStream>;

}  // namespace vecpath
