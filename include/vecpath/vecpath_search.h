// VecPath (Algorithm 1 of the paper): the k objects with the smallest score
//     score(o) = scale * delta(q, x_o) + d_G(s, v_o)
// (scale * delta is the scaled vector distance c_o of object o, v_o its vertex, s the source).
//
// Naming: in identifiers "fwd" / "f" is the source-side search and "bwd" / "b" the candidate-side
// search.
//
// Source-side search: Dijkstra from s. Processing a vertex scores its objects exactly.
//
// Candidate-side search: one shared multi-source search. A candidate stream (HNSW) hands out
// objects in ascending vector distance; candidate o enters the candidate-side queue at v_o with
// cost c_o, and its labels (origin o, cost c_o + d_G(u, v_o)) spread over the graph. A label that
// reaches a vertex the source-side search has reached gives its origin the score upper bound
// label cost + source distance (checked when the label is pushed and when it is popped). A vertex
// keeps at most k labels; more cannot help, since k other origins already reach that vertex at
// lower cost.
//
// Pausing top-(k-1) candidates: a label is not expanded while its origin's best known score is
// strictly below the k-th score. Such an origin is in the result whatever its exact score is,
// and lowering its score changes neither the result set nor the k-th score. Its labels wait in a
// per-origin bucket and go back into the queue when the k-th score drops to or below the origin's
// score. After such a resume the queue is no longer popped in key order, and the per-vertex rule
// becomes "prune if k labels with cost <= this cost are already here"; labels beyond the k slots
// of a vertex are kept in an overflow list of that vertex. Consequence: the result SET is exact
// (for an exact stream and eps = 0), but the score reported for a paused origin is only an upper
// bound on its true score, so the order inside the top k can differ from the true order.
//
// Optional bounds (input files, not switches): ALT landmarks give an A* heuristic for the
// candidate side, the injection filter c_o + LB(s, v_o) and a score upper bound for every
// injected candidate; a hub table (hub_table.h) gives another such upper bound. With an upper
// bound a candidate can enter the top k - 1 when it is injected and then never needs a
// candidate-side pop.
//
// Delayed start: the candidate stream is started only after the source side alone has spent
// start_work (C in the paper, the measured cost of one stream start, t_switch in work_profile.h),
// or when the source side is exhausted. Queries whose answer lies next to s finish before the
// stream is ever started.
//
// Cost-balanced scheduling: the source side steps while its accumulated cost is not above the
// candidate side's. The cost of an event is its time in nanoseconds, measured once per process
// (work_profile.h) or replayed from a profile that such a measurement wrote. A query only adds
// these costs, it never reads a clock, so a run with a fixed profile is reproducible.
//
// Stopping condition. Let F be the source-side head, and let each candidate-side bound be a sum
// x + y of a candidate-side cost x and a source-side part y:
//   queue:  x = cost g of the head label, y = LB(s, u) with landmarks (key f - g), else the
//           source radius;
//   stream: x = scaled vector distance of the next candidate, y = source radius; before the
//           stream starts the bound is the source radius (x = 0); started and empty: infinity.
// The search stops when (1 + eps) * F >= k-th score (source side) or when both candidate-side
// bounds, each relaxed only in its smaller term, x + y + eps * min(x, y) <= (1 + eps / 2)(x + y),
// are >= the k-th score (candidate side). Either test implies (1 + eps) * max(F, B) >= k-th score
// for the unrelaxed bound B, so the returned k-th score is at most (1 + eps) times the true k-th
// score of the candidates the stream hands out; eps = 0 is exact for an exact candidate stream.
// The source side only relaxes edges with (1 + eps) * (d + w) < k-th score: a vertex beyond that
// is never processed before the stop.
//
// Ablations (VecPathOptions, all off by default; ablation study of the paper):
//   no_pause    w/o Pause: a label is never paused;
//   no_costbal  w/o Cost-Bal: once the stream has started and both sides have work, the two sides
//               alternate 1:1 by step count instead of by cost (the delayed start still uses
//               the source-side cost);
//   w/o Delay is start_work = 0 (the stream starts before the first step), no switch needed.
// A trace (VecPathOptions::trace, VecPathTrace below) records per-query statistics. Searches with an
// ablation switch or a trace run a separate instantiation of the search (VecPathQuery<..., true>);
// the default instantiation contains none of these tests, so the default search is unchanged.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vecpath/common.h"
#include "vecpath/graph.h"
#include "vecpath/hub_table.h"
#include "vecpath/landmarks.h"
#include "vecpath/topk.h"

namespace vecpath {

// Cost charged per executed event, nanoseconds measured by work_profile.h. No defaults: the
// fields are filled from a measured profile only (value-initialised WorkWeights{} is all zero and
// charges nothing; the calibration runs use it because they schedule by the clock).
struct WorkWeights {
    double fwd_process;       // source-side heap pop that processes a vertex
    double fwd_stale;        // source-side heap pop of an already processed / outdated entry
    double fwd_edge;         // source-side edge scanned below the threshold
    double fwd_vec;          // vector distance computed by the source side
    double bwd_label;        // candidate-side pop that stores and expands a label
    double bwd_discard;      // candidate-side pop discarded (score known, paused, dominated)
    double bwd_inject;       // candidate moved from the stream into the candidate-side queue
    double bwd_edge;         // candidate-side edge pushed (not dominated)
    double bwd_scan;         // candidate-side edge scanned below the threshold (pushed or not)
    double stream_eval;      // one vector distance inside the candidate stream after its start
    double start_eval;       // one vector distance of the stream start (descent + first hand-out)
    double lm_ub;            // landmark upper bound of an injected candidate
    double hub_ub;           // hub upper bound of an injected candidate
    double hub_row;          // decoding the hub row of the source (once per query)
};

// Per-query statistics of one search, filled when VecPathOptions::trace points to it (reset at the
// start of every query). They need per-object marks that the search itself does not keep.
//   resumed_origins      |R|: distinct origins whose paused labels were resumed at least once
//   max_admitted         largest number of labels admitted at one vertex (k slots + overflow);
//                        the admitted-label bound of the paper: max_admitted <= k + |R|
//   answers              objects returned
//   answers_zero         ... whose origin admitted no label anywhere (zero candidate-side
//                        expansions: the score came from the source side or an upper bound)
//   answers_pushed       ... whose initial label entered the candidate-side queue
//   answers_pushed_zero  ... both of the above
class VecPathTrace {
public:
    u64 resumed_origins = 0, max_admitted = 0;
    u64 answers = 0, answers_zero = 0, answers_pushed = 0, answers_pushed_zero = 0;

    void begin(u64 n_obj) {
        if (stamp_.size() != n_obj) {
            stamp_.assign(n_obj, 0);
            admitted_.assign(n_obj, 0);
            flags_.assign(n_obj, 0);
            q_ = 0;
        }
        if (++q_ == 0) {
            std::fill(stamp_.begin(), stamp_.end(), 0);
            q_ = 1;
        }
        resumed_origins = max_admitted = 0;
        answers = answers_zero = answers_pushed = answers_pushed_zero = 0;
    }
    // origin o admitted a label at a vertex that now holds `at_vertex` labels
    void admitted(u32 o, u64 at_vertex) {
        touch(o);
        ++admitted_[o];
        if (at_vertex > max_admitted) max_admitted = at_vertex;
    }
    void resumed(u32 o) {
        touch(o);
        if (!(flags_[o] & kResumed)) {
            flags_[o] |= kResumed;
            ++resumed_origins;
        }
    }
    void pushed(u32 o) {
        touch(o);
        flags_[o] |= kPushed;
    }
    void finish(const TopK& ex) {
        for (const auto& it : ex.items()) {
            const u32 o = it.second;
            const bool mine = stamp_[o] == q_;
            const bool zero = !(mine && admitted_[o] > 0);
            ++answers;
            answers_zero += zero;
            if (mine && (flags_[o] & kPushed)) {
                ++answers_pushed;
                answers_pushed_zero += zero;
            }
        }
    }

private:
    static constexpr std::uint8_t kPushed = 1, kResumed = 2;
    void touch(u32 o) {
        if (stamp_[o] != q_) {
            stamp_[o] = q_;
            admitted_[o] = 0;
            flags_[o] = 0;
        }
    }
    std::vector<u32> stamp_, admitted_;
    std::vector<std::uint8_t> flags_;
    u32 q_ = 0;
};

struct VecPathOptions {
    double eps = 0;          // (1 + eps)-approximate stop
    double start_work = 0;   // source-side cost (ns) before the candidate stream starts: t_switch
    u64 max_pops = kDefaultMaxPops;
    const WorkWeights* weights = nullptr;  // measured ns per event; required
    bool no_pause = false;    // ablation w/o Pause: never pause a label
    bool no_costbal = false;  // ablation w/o Cost-Bal: 1:1 step alternation after the stream start
    VecPathTrace* trace = nullptr;  // per-query statistics (nullptr: none)
};

struct VecPathStats {
    u64 fwd_pops = 0, bwd_pops = 0;
    u64 injected = 0;         // candidates taken from the stream
    u64 inj_drop_lb = 0;      // dropped: c_o + LB(s, v_o) >= k-th score
    u64 inj_ub_resolved = 0;  // dropped: an upper bound already gave o a score <= c_o + LB(s, v_o)
    u64 inj_drop_tf = 0;      // dropped: c_o + source radius >= o's best known score
    u64 inball_scored = 0;    // vector distances computed by the source side
    u64 fwd_work = 0, bwd_work = 0;
    u64 stream_started = 0, start_fwd_work = 0, start_work = 0;
    u64 paused = 0;           // labels paused
    u64 resumed = 0;          // paused labels put back into the queue
    u64 overflow_labels = 0;  // labels stored beyond the k slots of a vertex (after a resume)
    u64 hub_bounded = 0;      // injected candidates with a finite hub upper bound
    // event counts (all events, also those the unit weights charge 0 for)
    u64 fwd_heap_pops = 0, fwd_edges = 0, bwd_heap_pops = 0, bwd_edges = 0, bwd_scans = 0;
    u64 stream_evals = 0, ub_evals = 0;
    u64 start_evals = 0;      // vector distances of the stream start (H.start), part of stream_evals
    u32 stop_side = 0;        // 1 source-side stop, 2 candidate-side stop, 0 other
    double fwd_cost = 0, bwd_cost = 0, start_fwd_cost = 0;  // ns (sum of weights)
};

// Candidate-side label: origin oid reaches vertex u with cost g = c_o + d_G(u, v_o).
struct CandidateLabel {
    double f;  // queue key: g + LB(s, u) (= g without landmarks)
    double g;
    u32 u;
    u32 oid;
    bool operator>(const CandidateLabel& o) const { return f > o.f; }
};

// Per-vertex search state in one 16-byte record, so that touching a vertex costs one cache line:
//   fdist  source distance, valid while the vertex is reached in the current query
//   fmark  2q: reached by the source-side search in query q; 2q + 1: processed (q = query counter)
//   bmark  (q << 8) | number of labels in the vertex's k slots, valid while bmark >> 8 == q
struct VState {
    double fdist;
    u32 fmark;
    u32 bmark;
};
static_assert(sizeof(VState) == 16, "VState must stay 16 bytes");

// Per-object state (16 bytes): best known score and vector distance, with one mark
// (q << 2) | 1 (best valid) | 2 (delta valid).
struct OState {
    double best;
    float delta;
    u32 mark;
};
static_assert(sizeof(OState) == 16, "OState must stay 16 bytes");

// Paused labels, one bucket per origin. At most k - 1 origins are paused at any time (only
// origins strictly inside the top k - 1 pause), so resuming scans a handful of buckets.
class PausedLabels {
public:
    explicit PausedLabels(u64 n_obj) : stamp_(n_obj, 0), slot_(n_obj, 0) {}

    // Empties all buckets for query q.
    void reset(u32 q) {
        for (size_t i = 0; i < used_; ++i) buckets_[i].labels.clear();
        used_ = 0;
        q_ = q;
    }
    // Forgets all marks (query counter wrap).
    void clear_marks() { std::fill(stamp_.begin(), stamp_.end(), 0); }

    bool empty() const { return used_ == 0; }

    void pause(const CandidateLabel& l) {
        const u32 o = l.oid;
        if (stamp_[o] != q_) {
            if (used_ == buckets_.size()) buckets_.emplace_back();
            stamp_[o] = q_;
            slot_[o] = (u32)used_;
            buckets_[used_++].oid = o;
        }
        buckets_[slot_[o]].labels.push_back(l);
    }

    // Moves the labels of every origin with leaves(origin) == true to push(label); returns the
    // number of labels moved.
    template <class Leaves, class Push>
    u64 resume(Leaves&& leaves, Push&& push) {
        u64 moved = 0;
        for (size_t i = 0; i < used_;) {
            Bucket& b = buckets_[i];
            if (!leaves(b.oid)) {
                ++i;
                continue;
            }
            for (const CandidateLabel& l : b.labels) push(l);
            moved += b.labels.size();
            b.labels.clear();
            stamp_[b.oid] = 0;
            if (i != --used_) {
                std::swap(buckets_[i], buckets_[used_]);
                slot_[buckets_[i].oid] = (u32)i;
            }
        }
        return moved;
    }

private:
    struct Bucket {
        u32 oid = 0;
        std::vector<CandidateLabel> labels;
    };
    std::vector<u32> stamp_, slot_;  // object -> bucket index, valid if stamp_ == q_
    std::vector<Bucket> buckets_;    // first used_ in use; the rest keep their capacity
    size_t used_ = 0;
    u32 q_ = 0;
};

// Per-thread workspace, reused across queries. Arrays are stamped with the query counter q
// instead of being cleared per query; q stays below 2^24 (8 bits of bmark hold the label count,
// k <= 255) and all marks are cleared when it would reach 2^24.
struct VecPathWorkspace {
    static constexpr u32 kMaxQuery = 1u << 24;

    std::vector<VState> vs;     // per vertex
    std::vector<OState> os;     // per object
    std::vector<u32> borig;     // nv * k label origins (the k slots of each vertex)
    std::vector<double> bg;     // nv * k label costs
    std::vector<double> hcache; // LB(s, u), computed once per query and vertex
    std::vector<u32> hstamp;
    std::vector<u32> ovf_mark;  // vertex has overflow labels in this query
    std::unordered_map<u32, std::vector<std::pair<u32, double>>> ovf;  // vertex -> (origin, cost)
    PausedLabels paused;
    std::vector<double> hub_row;  // hub distances of the current source
    u32 cur = 0;
    size_t K;

    VecPathWorkspace(u64 nv, u64 n_obj, size_t k)
        : vs(nv, VState{kInf, 0, 0}), os(n_obj, OState{kInf, 0.0f, 0}), borig(nv * k, ~0u),
          bg(nv * k, kInf), hcache(nv, 0.0), hstamp(nv, 0), ovf_mark(nv, 0), paused(n_obj), K(k) {
        if (k == 0 || k > 255) throw std::invalid_argument("VecPathWorkspace: k must be in 1..255");
    }

    // Starts a new query; returns its counter.
    u32 next_query() {
        if (++cur >= kMaxQuery) {
            for (auto& v : vs) v.fmark = v.bmark = 0;
            for (auto& o : os) o.mark = 0;
            std::fill(hstamp.begin(), hstamp.end(), 0);
            std::fill(ovf_mark.begin(), ovf_mark.end(), 0);
            paused.clear_marks();
            cur = 1;
        }
        paused.reset(cur);
        return cur;
    }
};

namespace detail {

// Block timing of the calibration (work_profile.h). Every lap(f) charges the time since the
// previous lap, minus the measured cost of one lap, to exactly one field f, so the fields add up
// to the whole timed span (loop control included). Queries use NoLap, which compiles away.
enum LapField : int { kFPop, kFVec, kFEdge, kBPop, kBInj, kBDisc, kBEdge, kBStream, kBLm, kBHub, kLapFields };

struct NoLap {
    void operator()(int) {}
};

struct BlockTimer {
    using clk = std::chrono::steady_clock;
    double clock_ns = 0;
    double T[kLapFields] = {};  // ns per field, over all runs
    u64 calls[kLapFields] = {};
    double run_fwd = 0, run_bwd = 0;  // ns of the current run per side
    clk::time_point t_prev, t_run0;  // last lap, start of the current run
    void start_run() {
        run_fwd = run_bwd = 0;
        t_prev = t_run0 = clk::now();
    }
    void operator()(int f) {
        const auto now = clk::now();
        const double dt = std::chrono::duration<double, std::nano>(now - t_prev).count() - clock_ns;
        t_prev = now;
        T[f] += dt;
        ++calls[f];
        (f <= kFEdge ? run_fwd : run_bwd) += dt;
    }
};

inline const WorkWeights& require_weights(const WorkWeights* w) {
    if (!w) throw std::invalid_argument("vecpath_search: no work weights (measure or replay a WorkProfile)");
    return *w;
}

// State and steps of one query. vecpath_search() below is the entry point. kVariant = true compiles
// the ablation switches and the trace of VecPathOptions in; with false they are ignored.
template <class Stream, class DeltaFn, bool kVariant = false>
class VecPathQuery {
public:
    VecPathQuery(const Graph& G, const Landmarks* lm, const HubTable* hubs, const VecPathOptions& opt,
               double scale, u32 so, u32 qo, const float* query, DeltaFn& delta_of, Stream& H,
               VecPathWorkspace& W, TopK& ex, VecPathStats& S)
        : G_(G), lm_(lm), hubs_(hubs), opt_(opt), scale_(scale), so_(so), qo_(qo), query_(query),
          delta_of_(delta_of), H_(H), W_(W), ex_(ex), S_(S), K_(W.K), eps_mul_(1.0 + opt.eps),
          w_(require_weights(opt.weights)), cur_(W.next_query()),
          sv_(G.objv[so]),
          vs_(W.vs.data()), os_(W.os.data()), f_reached_(cur_ * 2), f_processed_(cur_ * 2 + 1),
          b_cur_(cur_ << 8), o_cur_(cur_ << 2), tr_(kVariant ? opt.trace : nullptr) {}

    void run() {
        S_ = VecPathStats();
        ex_.clear();
        if constexpr (kVariant) {
            if (tr_) tr_->begin(G_.n);
        }
        if (hubs_) {
            hubs_->source_row(sv_, W_.hub_row);
            work_bwd_ += w_.hub_row;
        }
        if (opt_.start_work <= 0) start_stream();
        vs_[sv_].fmark = f_reached_;
        vs_[sv_].fdist = 0.0;
        fpq_.emplace(0.0, sv_);

        while (true) {
            const double fk = ex_.worst();
            const double head_f = source_head();
            if (head_f < kInf) tf_ = head_f;
            const double lb_b = candidate_lower_bound();
            if (eps_mul_ * head_f >= fk) {
                S_.stop_side = 1;
                break;
            }
            if (candidate_side_stop(fk)) {
                S_.stop_side = 2;
                break;
            }
            if (head_f == kInf && lb_b == kInf) break;
            if (S_.fwd_pops + S_.bwd_pops >= opt_.max_pops) break;
            if (!started_ && ((double)work_fwd_ >= opt_.start_work || head_f == kInf)) {
                start_stream();
                continue;
            }
            bool fwd;
            if constexpr (kVariant) {
                if (opt_.no_costbal && head_f < kInf && started_ && lb_b < kInf) {
                    fwd = rr_fwd_;  // w/o Cost-Bal: steps alternate 1:1
                    rr_fwd_ = !rr_fwd_;
                } else {
                    fwd = head_f < kInf && (!started_ || lb_b == kInf || work_fwd_ <= work_bwd_);
                }
            } else {
                fwd = head_f < kInf && (!started_ || lb_b == kInf || work_fwd_ <= work_bwd_);
            }
            if (fwd) {
                source_step();
            } else if (!candidate_step()) {
                break;
            }
        }
        finish_stats();
        if constexpr (kVariant) {
            if (tr_) tr_->finish(ex_);
        }
    }

    // ---- calibration hooks (work_profile.h); a query never calls them ----
    void calib_begin_source() {
        S_ = VecPathStats();
        ex_.clear();
        vs_[sv_].fmark = f_reached_;
        vs_[sv_].fdist = 0.0;
        fpq_.emplace(0.0, sv_);
    }
    bool calib_source_step() {
        if (fpq_.empty()) return false;
        source_step();
        return true;
    }
    // Hub row of the source (a query decodes it once, charged as hub_row); call before calib_start.
    void calib_source_row() {
        if (hubs_) hubs_->source_row(sv_, W_.hub_row);
    }
    void calib_start() {
        S_ = VecPathStats();
        ex_.clear();
        start_stream();
    }
    bool calib_inject() {
        if (!has_peek_) return false;
        inject_candidate();
        return true;
    }
    // Pops every queued label first, then expands each once (the initial labels of the injected
    // candidates, in key order).
    size_t calib_expand_queued() {
        std::vector<CandidateLabel> ls;
        while (!bpq_.empty()) {
            ls.push_back(bpq_.top());
            bpq_.pop();
        }
        for (const auto& l : ls) expand_label(l);
        return ls.size();
    }
    bool calib_candidate_step() {
        if (!has_peek_ && bpq_.empty()) return false;
        return candidate_step();
    }
    // Calibration query: source-side Dijkstra and candidate-side search from the start (same stop
    // rule and thresholds as a query, stream started at once), the side with less measured time so
    // far takes the next step, block-timed by T (see BlockTimer). Stops naturally, at max_pops or
    // when the run has used cap_ns. s0 gets the counts at the end of the start.
    void calib_run_timed(BlockTimer& T, double cap_ns, VecPathStats& s0) {
        S_ = VecPathStats();
        ex_.clear();
        if (hubs_) hubs_->source_row(sv_, W_.hub_row);
        start_stream();
        s0 = S_;
        vs_[sv_].fmark = f_reached_;
        vs_[sv_].fdist = 0.0;
        fpq_.emplace(0.0, sv_);
        T.start_run();
        while (true) {
            const double fk = ex_.worst();
            const double head_f = source_head();
            if (head_f < kInf) tf_ = head_f;
            const double lb_b = candidate_lower_bound();
            if (eps_mul_ * head_f >= fk || candidate_side_stop(fk)) break;
            if (head_f == kInf && lb_b == kInf) break;
            if (S_.fwd_pops + S_.bwd_pops >= opt_.max_pops) break;
            if (T.run_fwd + T.run_bwd >= cap_ns) break;
            const bool fwd = head_f < kInf && (lb_b == kInf || T.run_fwd <= T.run_bwd);
            if (fwd) {
                source_step_t(T);
            } else if (!candidate_step_t(T)) {
                break;
            }
        }
        finish_stats();
    }

    const VecPathStats& calib_stats() {
        finish_stats();
        return S_;
    }

private:
    void finish_stats() {
        S_.fwd_work = (u64)work_fwd_;
        S_.bwd_work = (u64)work_bwd_;
        S_.fwd_cost = work_fwd_;
        S_.bwd_cost = work_bwd_;
    }

    // Candidate-side stopping test: both bounds, each relaxed only in its smaller term.
    bool candidate_side_stop(double fk) const {
        return std::min(relaxed_queue_bound(), relaxed_stream_bound()) >= fk;
    }

    using FwdItem = std::pair<double, u32>;
    using FwdQueue = std::priority_queue<FwdItem, std::vector<FwdItem>, std::greater<FwdItem>>;
    using BwdQueue =
        std::priority_queue<CandidateLabel, std::vector<CandidateLabel>, std::greater<CandidateLabel>>;

    // ---- per-vertex and per-object state ----

    bool reached(u32 v) const { return vs_[v].fmark >= f_reached_; }
    bool processed(u32 v) const { return vs_[v].fmark == f_processed_; }
    u32 nlabels(u32 v) const { return (vs_[v].bmark >> 8) == cur_ ? (vs_[v].bmark & 0xffu) : 0u; }

    double best_score(u32 o) const {
        const OState& s = os_[o];
        return (s.mark & ~3u) == o_cur_ && (s.mark & 1u) ? s.best : kInf;
    }
    bool has_delta(u32 o) const { return (os_[o].mark & ~1u) == (o_cur_ | 2u); }
    void set_delta(u32 o, float dl) {
        OState& s = os_[o];
        if ((s.mark & ~3u) != o_cur_) s.mark = o_cur_;
        s.mark |= 2u;
        s.delta = dl;
    }

    // LB(s, u) from the landmarks, cached per query; 0 without landmarks.
    double lower_bound(u32 u) {
        if (!lm_) return 0.0;
        if (W_.hstamp[u] == cur_) return W_.hcache[u];
        const double h = lm_->lower_bound(sv_, u);
        W_.hstamp[u] = cur_;
        W_.hcache[u] = h;
        return h;
    }

    // ---- result set ----

    // Records score sc for object o. If the k-th score drops, paused origins that are no longer
    // strictly inside the top k - 1 get their labels back.
    void offer(u32 o, double sc) {
        OState& s = os_[o];
        if ((s.mark & ~3u) != o_cur_) {
            s.mark = o_cur_ | 1u;
            s.best = sc;
        } else if (!(s.mark & 1u) || sc < s.best) {
            s.mark |= 1u;
            s.best = sc;
        }
        if (W_.paused.empty()) {
            ex_.push(sc, o);
            return;
        }
        const double before = ex_.worst();
        ex_.push(sc, o);
        if (ex_.worst() < before) resume_paused();
    }

    // ---- labels at a vertex: the k slots, plus overflow labels after a resume ----

    // Labels at v meet the source-side search at distance d.
    void meet(u32 v, double d) {
        const u32 c = nlabels(v);
        const u32* orow = &W_.borig[(size_t)v * K_];
        const double* grow = &W_.bg[(size_t)v * K_];
        for (u32 j = 0; j < c; ++j) offer(orow[j], d + grow[j]);
        if (any_resumed_ && W_.ovf_mark[v] == cur_) meet_overflow(v, d);
    }

    __attribute__((noinline)) void meet_overflow(u32 v, double d) {
        // offer() may resume paused labels but never touches the overflow lists
        for (const auto& [o, g] : W_.ovf[v]) offer(o, d + g);
    }

    // True if a label with cost g at v cannot help: at least k labels with cost <= g are at v
    // (distinct origins). Any score the label could give its origin through v is then >= the
    // score each of those k origins gets through v, so the origin cannot enter the top k this
    // way (if one of them is the origin itself, it already reached v more cheaply).
    // While pops are in key order every stored label costs <= g, so "k slots full" is the test;
    // after a resume the cheaper labels are counted. Overflow labels exist only at vertices whose
    // k slots are full, so a vertex with free slots is never dominated.
    bool dominated(u32 v, double g) const {
        if (nlabels(v) < K_) return false;
        if (!any_resumed_) return true;
        return count_cheaper(v, g) >= K_;
    }

    __attribute__((noinline)) size_t count_cheaper(u32 v, double g) const {
        size_t n = 0;
        const double* grow = &W_.bg[(size_t)v * K_];
        for (size_t j = 0; j < K_; ++j) n += grow[j] <= g;
        if (n < K_ && W_.ovf_mark[v] == cur_)
            for (const auto& pr : W_.ovf.at(v)) n += pr.second <= g;
        return n;
    }

    // True if origin o already has a label at v.
    bool has_label(u32 v, u32 o) const {
        const u32 c = nlabels(v);
        const u32* orow = &W_.borig[(size_t)v * K_];
        for (u32 j = 0; j < c; ++j)
            if (orow[j] == o) return true;
        if (any_resumed_ && W_.ovf_mark[v] == cur_)
            for (const auto& pr : W_.ovf.at(v))
                if (pr.first == o) return true;
        return false;
    }

    void store_label(u32 v, u32 o, double g) {
        const u32 c = nlabels(v);
        if constexpr (kVariant) {
            if (tr_)
                tr_->admitted(o, c < K_ ? (u64)c + 1
                                        : (u64)K_ + 1 + (W_.ovf_mark[v] == cur_ ? W_.ovf[v].size() : 0));
        }
        if (c < K_) {
            W_.borig[(size_t)v * K_ + c] = o;
            W_.bg[(size_t)v * K_ + c] = g;
            vs_[v].bmark = b_cur_ | (c + 1);
            return;
        }
        store_overflow(v, o, g);
    }

    __attribute__((noinline)) void store_overflow(u32 v, u32 o, double g) {
        if (W_.ovf_mark[v] != cur_) {
            W_.ovf_mark[v] = cur_;
            W_.ovf[v].clear();
        }
        W_.ovf[v].push_back({o, g});
        ++S_.overflow_labels;
    }

    // ---- pausing ----

    __attribute__((noinline)) void pause(const CandidateLabel& l) {
        W_.paused.pause(l);
        ++S_.paused;
    }

    __attribute__((noinline)) void resume_paused() {
        const double fk = ex_.worst();
        u64 moved;
        if constexpr (kVariant) {
            moved = W_.paused.resume(
                [&](u32 o) {
                    const bool r = best_score(o) >= fk;
                    if (r && tr_) tr_->resumed(o);
                    return r;
                },
                [&](const CandidateLabel& l) { bpq_.push(l); });
        } else {
            moved = W_.paused.resume([&](u32 o) { return best_score(o) >= fk; },
                                     [&](const CandidateLabel& l) { bpq_.push(l); });
        }
        if (moved) {
            S_.resumed += moved;
            any_resumed_ = true;
        }
    }

    // ---- candidate stream ----

    // Takes the next candidate other than s's and q's object into the look-ahead.
    void advance_peek() {
        const u64 before = H_.dist_evals();
        has_peek_ = false;
        u32 o;
        float dl;
        while (H_.next(o, dl)) {
            if (o == so_ || o == qo_) continue;
            has_peek_ = true;
            peek_o_ = o;
            peek_dl_ = dl;
            peek_c_ = scale_ * (double)dl;
            break;
        }
        const u64 n = H_.dist_evals() - before;
        S_.stream_evals += n;
        work_bwd_ += (double)n * w_.stream_eval;
    }

    void start_stream() {
        started_ = true;
        S_.stream_started = 1;
        S_.start_fwd_work = (u64)work_fwd_;
        S_.start_fwd_cost = work_fwd_;
        const double before = work_bwd_;
        H_.start(query_);
        S_.start_evals = H_.dist_evals();
        S_.stream_evals += H_.dist_evals();
        work_bwd_ += (double)H_.dist_evals() * w_.start_eval;
        advance_peek();
        S_.start_work = (u64)(work_bwd_ - before);
    }

    // Moves the look-ahead candidate into the candidate-side queue. Its upper bounds (landmarks, hubs)
    // are offered right away. It is queued only if both of its lower bounds are below the k-th
    // score and below its best known score (otherwise the label can neither enter the result nor
    // improve the origin):
    //   c_o + LB(s, v_o)       LB is a lower bound on d_G(s, v_o);
    //   c_o + source radius   if v_o is not processed yet, d_G(s, v_o) >= source radius; if it
    //                          is, o was scored exactly when v_o was processed, so its best known
    //                          score is <= c_o + source radius and the test fails anyway.
    void inject_candidate() { inject_candidate_t(nolap_); }

    template <class Lap>
    void inject_candidate_t(Lap& lap) {
        const u32 o = peek_o_;
        const double c = peek_c_;
        set_delta(o, peek_dl_);
        ++S_.injected;
        work_bwd_ += w_.bwd_inject;
        const u32 v = G_.objv[o];
        lap(kBInj);
        advance_peek();
        lap(kBStream);
        if (lm_) {
            const double ub = lm_->upper_bound(sv_, v);
            ++S_.ub_evals;
            work_bwd_ += w_.lm_ub;
            if (ub < kInf) offer(o, c + ub);
            lap(kBLm);
        }
        if (hubs_) {
            const double ub = hubs_->upper_bound(W_.hub_row.data(), v);
            ++S_.ub_evals;
            work_bwd_ += w_.hub_ub;
            if (ub < kInf) {
                ++S_.hub_bounded;
                offer(o, c + ub);
            }
            lap(kBHub);
        }
        const double f = c + lower_bound(v);
        const double lim = std::min(ex_.worst(), best_score(o));
        if (f < lim && c + tf_ < lim) {
            bpq_.push({f, c, v, o});
            if constexpr (kVariant) {
                if (tr_) tr_->pushed(o);
            }
        } else if (f >= ex_.worst()) {
            ++S_.inj_drop_lb;
        } else if (f >= best_score(o)) {
            ++S_.inj_ub_resolved;
        } else {
            ++S_.inj_drop_tf;
        }
        lap(kBInj);
    }

    // ---- bounds used by the stop rule ----

    double source_head() const { return fpq_.empty() ? kInf : fpq_.top().first; }

    // Lower bound on the score of anything the candidate side can still produce: the queue head
    // (key + source radius without landmarks), and c + source radius for the next candidate.
    // Before the stream starts every candidate has score >= 0 + source radius. Paused labels
    // are left out: their origins are in the result already.
    double candidate_lower_bound() const {
        return std::min(candidate_queue_bound(), candidate_stream_bound());
    }
    double candidate_queue_bound() const {
        if (bpq_.empty()) return kInf;
        return lm_ ? bpq_.top().f : bpq_.top().g + tf_;
    }
    double candidate_stream_bound() const {
        return has_peek_ ? peek_c_ + tf_ : (started_ ? kInf : tf_);
    }

    // Bounds of the stopping test, relaxed in their smaller term only: x + y + eps * min(x, y)
    // for B = x + y.
    double relaxed_queue_bound() const {
        if (bpq_.empty()) return kInf;
        // x + y is the queue bound itself (key f with landmarks, g + source radius without);
        // it is taken as is, not re-added, so that eps = 0 gives bit-identical bounds.
        const CandidateLabel& t = bpq_.top();
        const double x = t.g, y = lm_ ? std::max(0.0, t.f - t.g) : tf_;
        return (lm_ ? t.f : t.g + tf_) + opt_.eps * std::min(x, y);
    }
    double relaxed_stream_bound() const {
        if (has_peek_) return peek_c_ + tf_ + opt_.eps * std::min(peek_c_, tf_);
        return started_ ? kInf : tf_;
    }

    // ---- source-side step: process the head vertex, score its objects, relax its edges ----

    void source_step() { source_step_t(nolap_); }

    template <class Lap>
    void source_step_t(Lap& lap) {
        const auto [d, u] = fpq_.top();
        fpq_.pop();
        ++S_.fwd_heap_pops;
        if (processed(u) || d > vs_[u].fdist) {
            work_fwd_ += w_.fwd_stale;
            lap(kFPop);
            return;
        }
        vs_[u].fmark = f_processed_;
        tf_ = d;
        ++S_.fwd_pops;
        work_fwd_ += w_.fwd_process;

        meet(u, d);
        lap(kFPop);

        const u64 inb_before = S_.inball_scored;
        for (u64 i = G_.voff[u]; i < G_.voff[u + 1]; ++i) {
            const u32 o = G_.vobj[i];
            if (o == so_ || o == qo_) continue;
            float dl;
            if (has_delta(o)) {
                dl = os_[o].delta;
            } else {
                dl = delta_of_(o);
                set_delta(o, dl);
                ++S_.inball_scored;
                work_fwd_ += w_.fwd_vec;
            }
            offer(o, scale_ * (double)dl + d);
        }
        if (G_.voff[u] < G_.voff[u + 1]) lap(S_.inball_scored > inb_before ? kFVec : kFPop);

        // Adjacency is sorted by weight: stop at the first edge past the threshold. A vertex with
        // (1 + eps) * (d + w) >= k-th score would be popped only after the stop rule has fired
        // (its key, the source-side head then, already satisfies the rule, and the k-th score only
        // drops), so it is never processed; meetings at it give scores >= d + w, which the stop
        // rule's (1 + eps) bound already covers.
        const double fk = ex_.worst();
        const u64 fe_before = S_.fwd_edges;
        for (u64 e = G_.off[u]; e < G_.off[u + 1]; ++e) {
            const double nd = d + G_.w[e];
            if (eps_mul_ * nd >= fk) break;
            const u32 v = G_.adj[e];
            ++S_.fwd_edges;
            work_fwd_ += w_.fwd_edge;
            VState& st = vs_[v];
            if (st.fmark < f_reached_ || nd < st.fdist) {
                // a processed vertex never gets here (weights >= 0), so its mark stays "processed"
                if (st.fmark < f_reached_) st.fmark = f_reached_;
                st.fdist = nd;
                fpq_.emplace(nd, v);
                meet(v, nd);
            }
        }
        lap(S_.fwd_edges > fe_before ? kFEdge : kFPop);
    }

    // ---- candidate-side step: inject the next candidate or pop and expand one label ----
    // Returns false when the search is over (a popped label reached the k-th score; every label
    // and candidate left has a key at least as large).

    bool candidate_step() { return candidate_step_t(nolap_); }

    template <class Lap>
    bool candidate_step_t(Lap& lap) {
        const double top_key = bpq_.empty() ? kInf : (lm_ ? bpq_.top().f : bpq_.top().g);
        // The stream is ascending: once c + source radius reaches the k-th score, no later
        // candidate can enter the result.
        if (has_peek_ && peek_c_ + tf_ >= ex_.worst()) has_peek_ = false;
        // A candidate enters the queue before any label with a larger key is popped; otherwise
        // those labels could fill the k slots of its vertex first.
        if (has_peek_ && peek_c_ <= top_key) {
            inject_candidate_t(lap);
            return true;
        }
        if (bpq_.empty()) {
            lap(kBDisc);
            return true;
        }

        const CandidateLabel l = bpq_.top();
        bpq_.pop();
        return expand_label_t(l, lap);
    }

    // The popped label l: stop, discard, pause, or store and push to the neighbours.
    bool expand_label(const CandidateLabel& l) { return expand_label_t(l, nolap_); }

    template <class Lap>
    bool expand_label_t(const CandidateLabel& l, Lap& lap) {
        ++S_.bwd_heap_pops;
        const double fk = ex_.worst();
        if ((lm_ ? l.f : l.g + tf_) >= fk) {
            work_bwd_ += w_.bwd_discard;
            lap(kBDisc);
            return false;
        }
        // the origin already has a score no larger than anything this label can give it
        if (std::max(l.f, l.g + tf_) >= best_score(l.oid)) {
            work_bwd_ += w_.bwd_discard;
            lap(kBDisc);
            return true;
        }
        // the origin is strictly inside the top k - 1: pause the label (not under w/o Pause)
        if ((!kVariant || !opt_.no_pause) && best_score(l.oid) < fk) {
            work_bwd_ += w_.bwd_discard;
            pause(l);
            lap(kBDisc);
            return true;
        }
        // k cheaper labels at u (from k other origins) or an earlier label of the same origin
        const u32 u = l.u;
        if (dominated(u, l.g) || has_label(u, l.oid)) {
            work_bwd_ += w_.bwd_discard;
            lap(kBDisc);
            return true;
        }
        store_label(u, l.oid, l.g);
        ++S_.bwd_pops;
        work_bwd_ += w_.bwd_label;

        if (reached(u)) {
            offer(l.oid, l.g + vs_[u].fdist);
            // the source-side search has processed u: the exact distance from u to s is known, and
            // expanding the label further cannot give its origin a lower score
            if (processed(u)) {
                lap(kBPop);
                return true;
            }
        }
        lap(kBPop);

        // Push the label to the neighbours. Through neighbour v the origin can score at best
        // ng + d_G(s, v) >= ng + source radius (v not processed; a processed v is met right here),
        // and ng + LB(s, v) with landmarks; a label whose bound reaches the k-th score or the
        // origin's best known score cannot change the result. Edges are sorted by weight, so the
        // first such edge ends the loop.
        const double lim = std::min(ex_.worst(), best_score(l.oid));
        const u64 bs_before = S_.bwd_scans;
        for (u64 e = G_.off[u]; e < G_.off[u + 1]; ++e) {
            const double ng = l.g + G_.w[e];
            if (ng + tf_ >= lim) break;
            const u32 v = G_.adj[e];
            ++S_.bwd_scans;
            work_bwd_ += w_.bwd_scan;
            if (reached(v)) offer(l.oid, ng + vs_[v].fdist);
            if (dominated(v, ng)) continue;
            ++S_.bwd_edges;
            work_bwd_ += w_.bwd_edge;
            const double nf = ng + lower_bound(v);
            if (nf < lim) bpq_.push({nf, ng, v, l.oid});
        }
        lap(S_.bwd_scans > bs_before ? kBEdge : kBPop);
        return true;
    }

    // ---- inputs ----
    const Graph& G_;
    const Landmarks* lm_;
    const HubTable* hubs_;
    const VecPathOptions& opt_;
    const double scale_;
    const u32 so_, qo_;
    const float* query_;
    DeltaFn& delta_of_;
    Stream& H_;
    VecPathWorkspace& W_;
    TopK& ex_;
    VecPathStats& S_;
    const size_t K_;
    const double eps_mul_;
    const WorkWeights w_;

    // ---- query-local marks ----
    const u32 cur_, sv_;
    VState* const vs_;
    OState* const os_;
    const u32 f_reached_, f_processed_;  // fmark values of this query
    const u32 b_cur_;                  // bmark with 0 labels
    const u32 o_cur_;                  // OState mark with no field valid
    VecPathTrace* const tr_;             // kVariant only

    // ---- search state ----
    FwdQueue fpq_;
    BwdQueue bpq_;
    double tf_ = 0.0;  // source radius: key of the last processed vertex or of the source-side head
    double work_fwd_ = 0, work_bwd_ = 0;  // accumulated weights (ns)
    bool started_ = false;
    bool has_peek_ = false;  // one-candidate look-ahead on the stream
    u32 peek_o_ = 0;
    float peek_dl_ = 0.0f;
    double peek_c_ = kInf;
    bool any_resumed_ = false;  // until the first resume, pops are in key order
    bool rr_fwd_ = true;        // w/o Cost-Bal: the side of the next step
    NoLap nolap_;
};

}  // namespace detail

// so: source object (s = its vertex); qo: query object (excluded from the result, like so).
// lm, hubs: optional bound tables (nullptr: none). delta_of(o): squared L2 distance of object o
// to the query. The result is left in ex. With an ablation switch or a trace in opt the search
// runs the variant instantiation; otherwise the default one.
template <class Stream, class DeltaFn>
void vecpath_search(const Graph& G,
                  const Landmarks* lm,
                  const HubTable* hubs,
                  const VecPathOptions& opt,
                  double scale,
                  u32 so,
                  u32 qo,
                  const float* query,
                  DeltaFn&& delta_of,
                  Stream& H,
                  VecPathWorkspace& W,
                  TopK& ex,
                  VecPathStats& S) {
    using D = std::remove_reference_t<DeltaFn>;
    if (opt.no_pause || opt.no_costbal || opt.trace) {
        detail::VecPathQuery<Stream, D, true> q(G, lm, hubs, opt, scale, so, qo, query, delta_of, H, W, ex, S);
        q.run();
    } else {
        detail::VecPathQuery<Stream, D> q(G, lm, hubs, opt, scale, so, qo, query, delta_of, H, W, ex, S);
        q.run();
    }
}

}  // namespace vecpath
