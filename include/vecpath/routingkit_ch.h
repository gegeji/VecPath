// RoutingKit contraction hierarchy as the CH distance engine of Vector-First + CH and
// VecPath-Sched + CH (RoutingKit: Dibbelt, Strasser, Wagner, "Customizable Contraction Hierarchies",
// JEA 2016; github.com/RoutingKit/RoutingKit). Needs a build with RoutingKit (CMake
// -DROUTINGKIT_DIR=<checkout>, which defines VECPATH_WITH_ROUTINGKIT); without it the drivers use the
// built-in hierarchy of ch.h.
//
// Hierarchy: RoutingKit's own node ordering and contraction (ContractionHierarchy::build), stored
// as a .rkch file (rk_ch_build). RoutingKit needs integer arc weights; road weights have one
// decimal, so the hierarchy holds round(kRoutingKitWeightScale * w) and distances come back
// divided by kRoutingKitWeightScale. routingkit_build() rejects a graph whose weights are not
// multiples of 1 / kRoutingKitWeightScale.
//
// Query: the interface of ContractionHierarchy (ch.h), on RoutingKit's rank-space upward graphs,
// with RoutingKit's 4-ary MinIDQueue and timestamped arrays (no allocation per call):
//   prepare_source(s)              full upward search of s with stall-on-demand, once per query;
//   query_from_prepared(t, limit)  upward search of t on the backward graph with stall-on-demand,
//                                  pruned at limit; returns d(s, t) if it is < limit, else +inf.
// RoutingKit's ContractionHierarchyQuery answers one point-to-point query per call and cannot
// stop at a limit; the methods issue many targets per source with a shrinking limit, which this
// one-to-many search serves directly.
#pragma once

#include <routingkit/contraction_hierarchy.h>
#include <routingkit/id_queue.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"

namespace vecpath {

inline constexpr double kRoutingKitWeightScale = 10.0;  // arc weight unit of the hierarchy: 0.1

class RoutingKitCh {
public:
    explicit RoutingKitCh(RoutingKit::ContractionHierarchy ch)
        : ch_(std::move(ch)), n_(ch_.node_count()), fq_(n_), bq_(n_), fd_(n_), bd_(n_), fst_(n_, 0),
          bst_(n_, 0) {}

    static RoutingKitCh load(const std::string& path) {
        return RoutingKitCh(RoutingKit::ContractionHierarchy::load_file(path));
    }

    unsigned node_count() const { return n_; }
    const RoutingKit::ContractionHierarchy& hierarchy() const { return ch_; }

    void prepare_source(u32 s) {
        if (++fcur_ == 0) {
            std::fill(fst_.begin(), fst_.end(), 0);
            fcur_ = 1;
        }
        const unsigned rs = ch_.rank[s];
        fq_.clear();
        fst_[rs] = fcur_;
        fd_[rs] = 0;
        fq_.push({rs, 0});
        const auto& Fo = ch_.forward.first_out;
        const auto& Fh = ch_.forward.head;
        const auto& Fw = ch_.forward.weight;
        const auto& Bo = ch_.backward.first_out;
        const auto& Bh = ch_.backward.head;
        const auto& Bw = ch_.backward.weight;
        while (!fq_.empty()) {
            const auto p = fq_.pop();
            const unsigned u = p.id, d = p.key;
            bool stall = false;
            for (unsigned a = Bo[u]; a < Bo[u + 1]; ++a) {
                const unsigned x = Bh[a];
                if (fst_[x] == fcur_ && fd_[x] + Bw[a] <= d) {
                    stall = true;
                    break;
                }
            }
            if (stall) continue;
            for (unsigned a = Fo[u]; a < Fo[u + 1]; ++a) {
                const unsigned h = Fh[a], nd = d + Fw[a];
                if (fst_[h] == fcur_) {
                    if (nd < fd_[h]) {
                        fd_[h] = nd;
                        if (fq_.contains_id(h))
                            fq_.decrease_key({h, nd});
                        else
                            fq_.push({h, nd});
                    }
                } else {
                    fst_[h] = fcur_;
                    fd_[h] = nd;
                    fq_.push({h, nd});
                }
            }
        }
    }

    double query_from_prepared(u32 t, double limit = kInf) {
        if (++bcur_ == 0) {
            std::fill(bst_.begin(), bst_.end(), 0);
            bcur_ = 1;
        }
        const unsigned cap = to_units(limit);
        unsigned best = cap;
        const unsigned rt = ch_.rank[t];
        bq_.clear();
        bst_[rt] = bcur_;
        bd_[rt] = 0;
        bq_.push({rt, 0});
        const auto& Fo = ch_.forward.first_out;
        const auto& Fh = ch_.forward.head;
        const auto& Fw = ch_.forward.weight;
        const auto& Bo = ch_.backward.first_out;
        const auto& Bh = ch_.backward.head;
        const auto& Bw = ch_.backward.weight;
        while (!bq_.empty()) {
            if (bq_.peek().key >= best) break;
            const auto p = bq_.pop();
            const unsigned u = p.id, d = p.key;
            if (fst_[u] == fcur_ && fd_[u] + d < best) best = fd_[u] + d;
            bool stall = false;
            for (unsigned a = Fo[u]; a < Fo[u + 1]; ++a) {
                const unsigned x = Fh[a];
                if (bst_[x] == bcur_ && bd_[x] + Fw[a] <= d) {
                    stall = true;
                    break;
                }
            }
            if (stall) continue;
            for (unsigned a = Bo[u]; a < Bo[u + 1]; ++a) {
                const unsigned h = Bh[a], nd = d + Bw[a];
                if (nd >= best) continue;
                if (bst_[h] == bcur_) {
                    if (nd < bd_[h]) {
                        bd_[h] = nd;
                        if (bq_.contains_id(h))
                            bq_.decrease_key({h, nd});
                        else
                            bq_.push({h, nd});
                    }
                } else {
                    bst_[h] = bcur_;
                    bd_[h] = nd;
                    bq_.push({h, nd});
                }
            }
        }
        if (best >= cap) return kInf;
        const double d = (double)best / kRoutingKitWeightScale;
        return d < limit ? d : kInf;
    }

private:
    // limit in hierarchy units, rounded up; RoutingKit::inf_weight if it does not fit
    static unsigned to_units(double limit) {
        if (!(limit < (double)RoutingKit::inf_weight / kRoutingKitWeightScale)) return RoutingKit::inf_weight;
        return (unsigned)std::ceil(limit * kRoutingKitWeightScale);
    }

    RoutingKit::ContractionHierarchy ch_;
    unsigned n_;
    RoutingKit::MinIDQueue fq_, bq_;
    std::vector<unsigned> fd_, bd_;
    std::vector<u32> fst_, bst_;
    u32 fcur_ = 0, bcur_ = 0;
};

// Builds RoutingKit's hierarchy of a graph as stored on disk (both arc directions, self loops
// dropped) on the integer weights round(kRoutingKitWeightScale * w). Throws if a weight is not a
// multiple of 1 / kRoutingKitWeightScale (tolerance 1e-6 units) or does not fit RoutingKit's
// weight range. log: RoutingKit's progress messages (may be empty).
inline RoutingKit::ContractionHierarchy routingkit_build(
    const CsrGraph& C, const std::function<void(std::string)>& log = {}) {
    std::vector<unsigned> tail, head, weight;
    tail.reserve(C.adj.size());
    head.reserve(C.adj.size());
    weight.reserve(C.adj.size());
    for (u64 u = 0; u < C.nv; ++u)
        for (u64 e = C.off[u]; e < C.off[u + 1]; ++e) {
            if (C.adj[e] == u) continue;
            const double x = C.w[e] * kRoutingKitWeightScale, r = std::round(x);
            if (!(std::abs(x - r) <= 1e-6) || r < 0 || r >= (double)RoutingKit::inf_weight)
                throw std::runtime_error("routingkit_build: weight " + std::to_string(C.w[e]) +
                                         " is not a non-negative multiple of 0.1");
            tail.push_back((unsigned)u);
            head.push_back(C.adj[e]);
            weight.push_back((unsigned)r);
        }
    return RoutingKit::ContractionHierarchy::build((unsigned)C.nv, tail, head, weight, log);
}

}  // namespace vecpath
