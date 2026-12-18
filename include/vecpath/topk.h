// Result set of the k best (score, object) pairs, kept sorted ascending by (score, object id).
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "vecpath/common.h"

namespace vecpath {

class TopK {
public:
    using Item = std::pair<double, u32>;

    explicit TopK(size_t k) : k_(k) { items_.reserve(k + 1); }

    void clear() { items_.clear(); }

    // Score of the k-th result, +inf while fewer than k results are known.
    double worst() const { return items_.size() >= k_ ? items_[k_ - 1].first : kInf; }

    // Inserts (score, id) or lowers the score of id if it is already present.
    void push(double score, u32 id) {
        if (score >= worst()) return;
        for (auto& p : items_) {
            if (p.second == id) {
                if (score < p.first) {
                    p.first = score;
                    std::sort(items_.begin(), items_.end());
                }
                return;
            }
        }
        items_.push_back({score, id});
        std::sort(items_.begin(), items_.end());
        if (items_.size() > k_) items_.pop_back();
    }

    const std::vector<Item>& items() const { return items_; }
    size_t k() const { return k_; }

private:
    size_t k_;
    std::vector<Item> items_;
};

}  // namespace vecpath
