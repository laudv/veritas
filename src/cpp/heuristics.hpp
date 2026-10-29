/**
 * \file heuristics.hpp
 *
 * Heuristic policies used by SearchImpl (fp_search.cpp): how a search state's
 * g/h/f scores are computed and updated as trees are merged in. This file
 * has no knowledge of the open/focal list mechanics of the search engine
 * itself -- see fp_search.cpp for that.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_HEURISTICS_HPP
#define VERITAS_HEURISTICS_HPP

#include "addtree.hpp"
#include "basics.hpp"
#include "block_store.hpp"
#include "box.hpp"
#include "fp_search.hpp" // Config
#include "interval.hpp"
#include "leafiter.hpp"

#include <algorithm>
#include <cmath> // isinf
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace veritas {

/**
 * A state for ensemble output optimization.
 */
struct OutputState {
    /**
     * Sum of uniquely selected leaf values so far.
     */
    FloatT gscore;

    /**
     * Overestimate (maximization) or underestimate (minimization) of output
     * that can still be added to g by trees for which multiple leaves are
     * still reachable.
     */
    FloatT hscore;

    /**
     * Cached focal score, computed by heuristic computation.
     */
    FloatT fscore;

    /**
     * Which tree do we merge into this state next? This is determined by
     * the heuristic computation.
     */
    int next_tree;

    /**
     * The input space restrictions of this state.
     */
    BoxRefFp box;

    /**
     * Scoring function for this state for the open list.
     */
    FloatT open_score() const {
        return gscore + hscore;
    }

    /**
     * Scoring function for this state for the focal list.
     */
    FloatT focal_score() const {
        return fscore;
    }

    /**
     * Does this state represent a valid path through the branches of the trees?
     * A state is invalid if the hscore is infinite, which happens when there is
     * at least one tree with not a remaining overlapping root-to-leaf branch.
     */
    bool is_valid_state() const {
        return !std::isinf(hscore);
    }

    /** Default constructor produces invalid state */
    OutputState()
        : gscore{}
        , hscore{Limits<FloatT>::max} // invalid
        , fscore{}
        , next_tree{-1}
        , box{}
    {}
};

struct LessIsWorse {
    using ValueT = FloatT;

    constexpr bool operator()(ValueT a, ValueT b) const {
        return std::less<ValueT>()(a, b);
    }
};

struct GreaterIsWorse {
    using ValueT = FloatT;

    constexpr bool operator()(ValueT a, ValueT b) const {
        return std::greater<ValueT>()(a, b);
    }
};

template <typename IsWorse>
struct OutputStateOpenIsWorse {
    IsWorse cmp;
    OutputStateOpenIsWorse() : cmp(IsWorse()) {}

    operator IsWorse() const { return cmp; }

    bool operator()(FloatT a, FloatT b) const {
        return cmp(a, b);
    }

    /**
     * Generic over any state type with an open_score() -- not just
     * OutputState -- so this comparator can be reused as-is by other
     * heuristics' State types (e.g. PointerOutputState).
     */
    template <typename State>
    bool operator()(const State& a, const State& b) const {
        return cmp(a.open_score(), b.open_score());
    }

    FloatT relax_open_score(FloatT open_score, FloatT eps) const {
        FloatT relaxation = std::abs(open_score) * (1.0 - eps);
        if constexpr (std::is_same_v<LessIsWorse, IsWorse>) {
            return open_score - relaxation;
        } else {
            static_assert(std::is_same_v<GreaterIsWorse, IsWorse>);
            return open_score + relaxation;
        }
    }
};

/** One feature constraint of a leaf's box. */
struct LeafConstraint {
    FeatId feat_id;
    IntervalFp ival;
};

/**
 * Expansion: every heuristic has a member
 *
 *     template <typename Sink>
 *     void expand(const AddTreeFp& at, const FlatBoxFp& prune_box,
 *                 const State& parent, Sink& sink);
 *
 * that generates the children of `parent`, one per leaf of
 * `parent.next_tree` that overlaps the parent's box. The Sink is
 * SearchImpl::ChildSink (fp_search.cpp):
 *
 * - `BoxRefFp sink.make_box(parent, cbegin, cend)` returns the parent's box
 *   refined by the LeafConstraints [cbegin, cend), in a scratch buffer that
 *   is valid until the next make_box call.
 * - `sink.push(std::move(child), success)` pushes a scored child, whose box
 *   was made by the last make_box call, to open. `success` is what
 *   update_scores would return. Only a child that is not ignored stores
 *   its box and the heuristic's payload() if it has one; this may throw
 *   BlockStoreOOM.
 * - `bool sink.ignore(bound)`: true if a child whose open score is at best
 *   `bound` would be ignored (Config::ignore_state_when_worse_than). It is
 *   then counted as ignored, and the heuristic skips it.
 * - `sink.requeue(std::move(state))` puts a partially expanded state back on
 *   open, see PointerOutputHeuristic::expand_partial. Its box and payload
 *   are its parent's, already stored.
 * - `sink.payload_data(state)`: write access to the stored payload of
 *   `state`, which must be its single owner (a popped state).
 *
 * expand_from_box is the expansion of a heuristic that scores a state from
 * its box alone, with `h.update_scores(at, prune_box, state)`. The children
 * are generated in LeafIter order, and their constraints are the splits on
 * the leaf's root path (a feature can occur more than once).
 */
template <typename H, typename Sink>
void expand_from_box(H& h, LeafIter<TreeFp>& iter,
                     std::vector<LeafConstraint>& path,
                     const AddTreeFp& at, const FlatBoxFp& prune_box,
                     const typename H::State& parent, Sink& sink) {
    const TreeFp& t = at[parent.next_tree];
    iter.clear(); // the sink may have thrown BlockStoreOOM mid-iteration
    iter.setup(t, parent.box, prune_box);
    for (NodeId leaf_id = iter.next(); leaf_id != -1; leaf_id = iter.next()) {
        path.clear();
        for (NodeId n = leaf_id; !t.is_root(n);) {
            bool is_left = t.is_left_child(n);
            n = t.parent(n);
            const LtSplitFp& s = t.get_split(n);
            auto ivals = s.get_intervals();
            path.push_back({s.feat_id,
                            is_left ? std::get<0>(ivals) : std::get<1>(ivals)});
        }
        typename H::State child;
        child.box = sink.make_box(parent, path.data(),
                                  path.data() + path.size());
        bool success = h.update_scores(at, prune_box, child);
        sink.push(std::move(child), success);
    }
}


template <typename OpenIsWorse, typename FocalIsWorse, typename Sub>
struct OutputHeuristic {
    using State = OutputState;

    // *IsWorse has an operator()(a, b) which returns true when a is 'worse'
    // than b, i.e., b should be tried before a
    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;
    LeafIter<TreeFp> leafiter;

private:
    LeafIter<TreeFp> child_iter_; // see expand; leafiter is used by update_scores
    std::vector<LeafConstraint> path_; // see expand_from_box

public:
    OutputHeuristic()
        : open_isworse{}, focal_isworse{}, leafiter{}, child_iter_{}, path_{} {}

    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       State &state) {

        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best_of_best = OrdLim::worst(open_isworse);

        static_cast<Sub *>(this)->initialize_state(at, state);

        leafiter.setup_flatbox(state.box, prune_box);
        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            FloatT best = OrdLim::worst(open_isworse);
            const auto& t = at[tree_index];
            leafiter.setup_tree(t);
            int num_leaves = 0;
            NodeId leaf_id = leafiter.next();
            for (NodeId i = leaf_id; i != -1; i = leafiter.next()) {
                ++num_leaves;
                leaf_id = i; // store the last valid leaf_id (avoid -1)
                best = std::max(t.leaf_value(leaf_id, 0), best, open_isworse);
            }
#ifdef VERITAS_SANITY_CHECKS
            if (leaf_id == -1)
                throw std::runtime_error("leaf_id == -1?");
#endif
            if (num_leaves > 1) { // multiple leaves reachable still
                state.hscore += best;
                if (open_isworse(best_of_best, best)) {
                    best_of_best = best;
                    state.next_tree = static_cast<int>(tree_index);
                }
            } else {
                static_cast<Sub *>(this)->update_gscore(
                        at, state, tree_index, leaf_id);
            }
        }
        return true; // true = success
    }

    /** See expand_from_box. */
    template <typename Sink>
    void expand(const AddTreeFp& at, const FlatBoxFp& prune_box,
                const State& parent, Sink& sink) {
        expand_from_box(static_cast<Sub&>(*this), child_iter_, path_, at,
                        prune_box, parent, sink);
    }

    /** Sub needs to implement this: */
    void initialize_gscore(const AddTreeFp & /*at*/,
                               OutputState & /*state*/, size_t /*tree_index*/,
                               NodeId /*leaf_id*/) {
        throw std::runtime_error("override in Sub!");
    };

    /** Sub needs to implement this: */
    void update_gscore(const AddTreeFp& /*at*/, OutputState& /*state*/,
                       size_t /*tree_index*/, NodeId /*leaf_id*/) {
        throw std::runtime_error("override in Sub!");
    };

    void update_hscore(const AddTreeFp& /*at*/ ) {
        throw std::runtime_error("override in Sub!");
    }

    /** Sub needs to implement this: */
    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        throw std::runtime_error("override in Sub!");
    }

    /**
     * Factory used by Config::get_search to construct a heuristic from just
     * a Config and an AddTree, uniformly across heuristic types (see
     * MultiOutputHeuristic::create for the other shape this takes).
     */
    static std::shared_ptr<Sub> create(const Config& conf,
                                       const AddTree& /*at*/) {
        if (conf.partial_expansion)
            throw std::runtime_error("partial_expansion needs a pointer heuristic");
        return std::make_shared<Sub>();
    }
};

template <typename OpenIsWorse, typename FocalIsWorse>
struct BasicOutputHeuristic
    : public OutputHeuristic<OpenIsWorse, FocalIsWorse,
                             BasicOutputHeuristic<OpenIsWorse, FocalIsWorse>> {

    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = BasicOutputHeuristic<OpenIsWorse, FocalIsWorse>;
    using BaseT = OutputHeuristic<OpenIsWorse, FocalIsWorse, SelfT>;
    using State = typename BaseT::State;

    BasicOutputHeuristic() : BaseT() {}

    void initialize_state(const AddTreeFp& at, OutputState& state) {
        state.gscore = at.base_score(0);
        state.hscore = 0.0;
        state.next_tree = -1;
    }

    void update_gscore(const AddTreeFp& at, OutputState& state,
                       size_t tree_index, NodeId leaf_id) {
        state.gscore += at[tree_index].leaf_value(leaf_id, 0);
        state.fscore += 1; // deeper solution first
    };

    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        // nothing to do here
    }
};

template <typename OpenIsWorse, typename FocalIsWorse>
struct CountingOutputHeuristic
    : public OutputHeuristic<OpenIsWorse, FocalIsWorse,
                             CountingOutputHeuristic<OpenIsWorse, FocalIsWorse>> {

    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = CountingOutputHeuristic<OpenIsWorse, FocalIsWorse>;
    using BaseT = OutputHeuristic<OpenIsWorse, FocalIsWorse, SelfT>;
    using State = typename BaseT::State;

    std::vector<std::vector<int>> counts;
    int num_solutions = 0;

    CountingOutputHeuristic() : BaseT(), counts{} {}

    void initialize_state(const AddTreeFp& at, OutputState& state) {
        state.gscore = at.base_score(0);
        state.hscore = 0.0;
        state.next_tree = -1;
    }

    void update_gscore(const AddTreeFp& at, OutputState& state,
                       size_t tree_index, NodeId leaf_id) {
        state.gscore += at[tree_index].leaf_value(leaf_id, 0);
        state.fscore += get_count_for(tree_index, leaf_id);
    };

    FloatT get_count_for(size_t tree_index, NodeId leaf_id) const {
        if (tree_index >= counts.size())
            return 1;
        const std::vector<int>& counts_for_tree = counts[tree_index];
        if (counts_for_tree.size() <= static_cast<size_t>(leaf_id))
            return 1;

        FloatT value = 1.0 + static_cast<FloatT>(counts_for_tree[leaf_id]) /
                             static_cast<FloatT>(num_solutions);

        return value;
    }

    void incr_count_for(size_t tree_index, NodeId leaf_id) {
        if (tree_index >= counts.size())
            counts.resize(tree_index+1);
        std::vector<int>& counts_for_tree = counts[tree_index];
        size_t leaf_id_size_t = static_cast<size_t>(leaf_id);
        if (counts_for_tree.size() <= leaf_id_size_t)
            counts_for_tree.resize(leaf_id_size_t+1);
        ++counts_for_tree[leaf_id];
    }

    void notify_new_solution(const AddTreeFp& at,
                             const FlatBoxFp& prune_box,
                             const State& state) {
        this->leafiter.setup_flatbox(state.box, prune_box);
        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            const auto& t = at[tree_index];
            this->leafiter.setup_tree(t);
            NodeId leaf_id = this->leafiter.next();
            if (leaf_id == -1)
                throw std::runtime_error("leaf_id == -1?");
            if (this->leafiter.next() != -1)
                throw std::runtime_error("not a unique leaf");
            incr_count_for(tree_index, leaf_id);
        }
        ++num_solutions;
    }
};

template <typename OpenIsWorse, typename FocalIsWorse, typename ClassIsWorse>
struct MultiOutputHeuristic {
    using State = OutputState;

    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using ClassIsWorseT = ClassIsWorse;
    using SelfT = MultiOutputHeuristic<OpenIsWorse, FocalIsWorse, ClassIsWorse>;

    const int num_leaf_values;
    const int num_trees;
    FloatT fail_when_class0_worse_than;

    std::vector<FloatT> buf;
    FloatT *gc;
    FloatT *hc;
    FloatT *hcmin;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;
    ClassIsWorseT class_isworse;

    LeafIter<TreeFp> leafiter;

private:
    LeafIter<TreeFp> child_iter_; // see expand; leafiter is used by update_scores
    std::vector<LeafConstraint> path_; // see expand_from_box

public:
    MultiOutputHeuristic(const Config& conf, int num_leaf_values,
                         size_t num_trees)
        : num_leaf_values(num_leaf_values)
        , num_trees(static_cast<int>(num_trees))
        , fail_when_class0_worse_than(
                conf.multi_ignore_state_when_class0_worse_than)
        , buf(num_leaf_values*(this->num_trees + 2))
        , open_isworse()
        , focal_isworse()
        , class_isworse()
        , leafiter()
        , child_iter_()
        , path_()
    {
        gc =    &buf[0 * num_leaf_values];
        hc =    &buf[1 * num_leaf_values];
        hcmin = &buf[2 * num_leaf_values];
    }

    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       State &state) {
        using OrdLimOpen = OrdLimit<FloatT, OpenIsWorse>;
        using OrdLimClass = OrdLimit<FloatT, ClassIsWorse>;

        this->initialize_state(at, state);
        leafiter.setup_flatbox(state.box, prune_box);

        std::fill(hcmin, hcmin + (num_trees * num_leaf_values),
                  OrdLimClass::best(class_isworse));

        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            FloatT *hcmin_tree = hcmin + (tree_index * num_leaf_values);
            hcmin_tree[0] = OrdLimOpen::worst(open_isworse);

            const TreeFp& tree = at[tree_index];
            leafiter.setup_tree(tree);

            int num_leaves_accessible = 0;
            NodeId leaf_id = leafiter.next();
            for (NodeId i = leaf_id; i != -1; i = leafiter.next()) {
                ++num_leaves_accessible;
                leaf_id = i; // store the last valid leaf_id (avoid -1)
                hcmin_tree[0] = std::max(tree.leaf_value(leaf_id, 0),
                                         hcmin_tree[0], open_isworse);
                for (int c = 1; c < num_leaf_values; ++c) {
                    hcmin_tree[c] = std::min(tree.leaf_value(leaf_id, c),
                                             hcmin_tree[c], class_isworse);
                }
            }

            if (num_leaves_accessible > 1) { // tree's contribution to hc
                for (int c = 0; c < num_leaf_values; ++c)
                    hc[c] += hcmin_tree[c];
            } else { // tree contributes to gscore (unique leaf)
                for (int c = 0; c < num_leaf_values; ++c)
                    gc[c] += tree.leaf_value(leaf_id, c);
                hcmin_tree[0] = std::numeric_limits<FloatT>::quiet_NaN();
                state.fscore += 1;
            }
        }

        int best_c = 1;
        FloatT best_class_score = gc[1] + hc[1];
        for (int c = 2; c < num_leaf_values; ++c) {
            FloatT class_score = gc[c] + hc[c];
            if (class_isworse(best_class_score, class_score)) {
                best_class_score = class_score;
                best_c = c;
            }
        }
        state.gscore = gc[0] - gc[best_c];
        state.hscore = hc[0] - hc[best_c];

        // Set best next tree without considering `best_c`
        FloatT next_tree_best = OrdLimOpen::worst(open_isworse);
        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            FloatT *hcmin_tree = hcmin + (tree_index * num_leaf_values);
            if (std::isnan(hcmin_tree[0]))
                continue;
            for (int cc = 1; cc < num_leaf_values; ++cc) {
                FloatT next_tree_value = hcmin_tree[0] - hcmin_tree[cc];
                if (open_isworse(next_tree_best, next_tree_value)) {
                    next_tree_best = next_tree_value;
                    state.next_tree = static_cast<int>(tree_index);
                }
            }
        }

        bool g0_good_enough = open_isworse(gc[0] + hc[0],
                fail_when_class0_worse_than);

        // Make this update_scores fail if the heuristic estimate of the output
        // for the first class is not good enough.
        return !g0_good_enough;
    }

    /** See expand_from_box. */
    template <typename Sink>
    void expand(const AddTreeFp& at, const FlatBoxFp& prune_box,
                const State& parent, Sink& sink) {
        expand_from_box(*this, child_iter_, path_, at, prune_box, parent, sink);
    }

    void initialize_state(const AddTreeFp& at, OutputState& state) {
        for (int i = 0; i < num_leaf_values; ++i) {
            gc[i] = at.base_score(i);
            hc[i] = 0.0;
        }
        state.gscore = 0.0;
        state.hscore = 0.0;
        state.next_tree = -1;
    }

    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        // nothing to do here
    }

    /** See OutputHeuristic::create -- MultiOutputHeuristic's constructor
     * additionally needs the ensemble's number of leaf values and trees. */
    static std::shared_ptr<SelfT> create(const Config& conf, const AddTree& at) {
        if (conf.partial_expansion)
            throw std::runtime_error("partial_expansion needs a pointer heuristic");
        return std::make_shared<SelfT>(conf, at.num_leaf_values(), at.size());
    }
};

/** Same shape as OutputState, plus a per-tree pointer into the tree's
 * best-first sorted leaves (see PointerOutputHeuristic). The pointers are
 * stored by SearchImpl (fp_search.cpp), see PointerOutputHeuristic::payload. */
template <typename PtrT>
struct PointerOutputState {
    FloatT gscore;
    FloatT hscore;
    FloatT fscore;
    int next_tree;
    BoxRefFp box;
    typename BlockStore<PtrT>::Ref payload; // the pointers, one per tree

    FloatT open_score() const { return gscore + hscore; }
    FloatT focal_score() const { return fscore; }

    /** Same invariant as OutputState::is_valid_state(). */
    bool is_valid_state() const { return !std::isinf(hscore); }

    /** Default constructor produces invalid state (not yet computed). */
    PointerOutputState()
        : gscore{}
        , hscore{Limits<FloatT>::max}
        , fscore{}
        , next_tree{-1}
        , box{}
        , payload{}
    {}
};

/**
 * Computes the same bounds as BasicOutputHeuristic, but stores per tree only
 * a pointer k into the tree's leaves sorted best-first (according to
 * OpenIsWorse): all leaves before k are unreachable, leaf k is reachable, so
 * leaf k's value is the tree's bound. The reachable set itself is not stored.
 *
 * - Boxes only shrink along a search path, so k only moves forward. A child
 *   starts from its parent's k and skips leaves whose box no longer overlaps
 *   the child's box. Each leaf box is precomputed as at most `depth`
 *   per-feature Fp rank intervals.
 * - Only trees with a split on a refined feature whose threshold the
 *   refinement crossed can lose leaves. The internal nodes are grouped per
 *   feature and sorted by Fp rank r; Fp ranks are dense, so a dense offset
 *   table maps a rank to the first node with that rank or higher. When a
 *   child shrinks lo_f from a to b, the left branches of the nodes with r in
 *   (a, b] become unreachable; when it shrinks hi_f from c to d, the right
 *   branches of the nodes with r in [d, c).
 * - A tree is resolved iff the state's box is contained in leaf k's box:
 *   leaf boxes partition the input space. Its leaf value is then added to
 *   gscore, and its pointer is set to RESOLVED.
 *
 * gscore is summed in the order in which trees are resolved, not in tree
 * order as in BasicOutputHeuristic, so the scores can differ from Basic's in
 * the last bits.
 *
 * The pointers are the heuristic's per-state payload: update_scores fills
 * `payload()`, and SearchImpl stores it next to the state's box, under the
 * same `Config::max_memory` budget.
 *
 * PtrT is uint8_t or uint16_t; Config::get_search picks the smallest that
 * fits the largest tree (see `max_num_leaves`).
 */
template <typename OpenIsWorse, typename FocalIsWorse, typename PtrT>
struct PointerOutputHeuristic {
    using State = PointerOutputState<PtrT>;
    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = PointerOutputHeuristic<OpenIsWorse, FocalIsWorse, PtrT>;
    using Payload = PtrT;

    static_assert(std::is_unsigned_v<PtrT>);
    static constexpr PtrT RESOLVED = std::numeric_limits<PtrT>::max();

    /** Leaf indices 0..RESOLVED-1 are valid pointers. */
    static constexpr size_t max_num_leaves = RESOLVED;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;
    LeafIter<TreeFp> leafiter; // only used for its flatbox

    /** One internal node in a per-feature list, sorted by rank. */
    struct NodeEntry {
        FpT rank;
        uint32_t tree;
    };

    struct TreeInfo {
        uint32_t num_leaves;
        uint32_t leaf_offset; // into values_ and constraint_begin_
        uint32_t node_offset; // into node_leaf_
    };

    std::vector<TreeInfo> trees_;
    std::vector<FloatT> values_; // per tree, best leaf first
    std::vector<uint32_t> node_leaf_; // tree i, leaf node n: node_leaf_[node_offset + n] indexes values_
    std::vector<size_t> constraint_begin_; // leaf i: [constraint_begin_[i], constraint_begin_[i+1])
    std::vector<LeafConstraint> constraints_;
    std::vector<NodeEntry> entries_; // grouped by feature, sorted by rank
    std::vector<size_t> feat_begin_; // feature f: entries_[feat_begin_[f], feat_begin_[f+1])
    std::vector<size_t> rank_offset_begin_; // feature f: rank_offsets_[rank_offset_begin_[f] + rank]
    std::vector<size_t> rank_offsets_;

    // Reused scratch buffers -- avoid a heap allocation on every state.
    std::vector<PtrT> buf_; // the pointers of the state last updated
    FlatBoxFp parent_flatbox_; // flatbox of the state last passed to expand
    FlatBoxFp child_flatbox_; // == parent_flatbox_ between update_child calls
    std::vector<uint8_t> touched_;
    std::vector<uint32_t> touched_trees_;

    bool partial_expansion_ = false; // Config::partial_expansion

    PointerOutputHeuristic()
        : open_isworse{}
        , focal_isworse{}
        , leafiter{}
    {}

    static std::shared_ptr<SelfT> create(const Config& conf, const AddTree& /*at*/) {
        auto h = std::make_shared<SelfT>();
        h->partial_expansion_ = conf.partial_expansion;
        return h;
    }

    /**
     * The pointers of the state last passed to update_scores. SearchImpl
     * stores them in `state.payload` after a successful update_scores.
     */
    const std::vector<PtrT>& payload() const { return buf_; }

    size_t num_features() const { return feat_begin_.size() - 1; }

    /**
     * Build the tables of the class doc. Called by the root update_scores,
     * the only place where the Fp-transformed AddTree is available.
     */
    void build_tables(const AddTreeFp& at) {
        trees_.clear();
        values_.clear();
        node_leaf_.clear();
        constraint_begin_.assign(1, 0);
        constraints_.clear();

        struct RawEntry { FeatId feat_id; NodeEntry e; };
        std::vector<RawEntry> raw;
        std::vector<size_t> order;

        for (const TreeFp& t : at) {
            std::vector<NodeId> leaves;
            std::vector<NodeId> stack{t.root()};
            while (!stack.empty()) {
                NodeId n = stack.back();
                stack.pop_back();
                if (t.is_leaf(n)) {
                    leaves.push_back(n);
                } else {
                    const LtSplitFp& s = t.get_split(n);
                    raw.push_back({s.feat_id, {s.split_value,
                                   static_cast<uint32_t>(trees_.size())}});
                    stack.push_back(t.right(n));
                    stack.push_back(t.left(n));
                }
            }
            if (leaves.size() > max_num_leaves)
                throw std::runtime_error("PointerOutputHeuristic: too many leaves");

            order.resize(leaves.size());
            for (size_t i = 0; i < order.size(); ++i)
                order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
                return open_isworse(t.leaf_value(leaves[j], 0),
                                    t.leaf_value(leaves[i], 0));
            });

            trees_.push_back({static_cast<uint32_t>(leaves.size()),
                              static_cast<uint32_t>(values_.size()),
                              static_cast<uint32_t>(node_leaf_.size())});
            node_leaf_.resize(node_leaf_.size() + t.num_nodes());
            for (size_t i : order) {
                NodeId leaf = leaves[i];
                values_.push_back(t.leaf_value(leaf, 0));
                node_leaf_[trees_.back().node_offset + static_cast<size_t>(leaf)]
                    = static_cast<uint32_t>(values_.size() - 1);

                // The leaf's box, one interval per feature on its root path
                size_t begin = constraints_.size();
                for (NodeId n = leaf; !t.is_root(n);) {
                    bool is_left = t.is_left_child(n);
                    n = t.parent(n);
                    const LtSplitFp& s = t.get_split(n);
                    auto ivals = s.get_intervals();
                    IntervalFp ival = is_left ? std::get<0>(ivals) : std::get<1>(ivals);
                    auto it = std::find_if(
                        constraints_.begin() + static_cast<std::ptrdiff_t>(begin),
                        constraints_.end(),
                        [&s](const LeafConstraint& c) { return c.feat_id == s.feat_id; });
                    if (it == constraints_.end())
                        constraints_.push_back({s.feat_id, ival});
                    else
                        it->ival = it->ival.intersect(ival);
                }
                constraint_begin_.push_back(constraints_.size());
            }
        }

        std::stable_sort(raw.begin(), raw.end(), [](const RawEntry& a, const RawEntry& b) {
            return a.feat_id < b.feat_id
                || (a.feat_id == b.feat_id && a.e.rank < b.e.rank);
        });

        FeatId nfeat = raw.empty() ? 0 : raw.back().feat_id + 1;
        entries_.clear();
        feat_begin_.assign(1, 0);
        rank_offset_begin_.clear();
        rank_offsets_.clear();
        size_t i = 0;
        for (FeatId f = 0; f < nfeat; ++f) {
            size_t begin = entries_.size();
            for (; i < raw.size() && raw[i].feat_id == f; ++i)
                entries_.push_back(raw[i].e);
            size_t end = entries_.size();
            feat_begin_.push_back(end);

            // rank_offsets_ for ranks 0..max_rank+1, the last is `end`
            size_t max_rank = begin == end ? 0 : entries_[end-1].rank;
            rank_offset_begin_.push_back(rank_offsets_.size());
            size_t k = begin;
            for (size_t r = 0; r <= max_rank + 1; ++r) {
                while (k < end && entries_[k].rank < r)
                    ++k;
                rank_offsets_.push_back(k);
            }
        }

        buf_.resize(trees_.size());
        touched_.assign(trees_.size(), 0);
    }

    /** Index of first entry of feature f with rank >= r. */
    size_t rank_offset(FeatId f, size_t r) const {
        size_t b = rank_offset_begin_[f];
        size_t n = (f+1 < static_cast<FeatId>(rank_offset_begin_.size())
                ? rank_offset_begin_[f+1] : rank_offsets_.size()) - b;
        return rank_offsets_[b + std::min(r, n - 1)];
    }

    void touch(size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            uint32_t tree = entries_[k].tree;
            if (!touched_[tree]) {
                touched_[tree] = 1;
                touched_trees_.push_back(tree);
            }
        }
    }

    /** Mark the trees with a split threshold crossed by the box shrinking
     * from `from` to `to` on feature f. */
    void touch_refinement(FeatId f, IntervalFp from, IntervalFp to) {
        if (f >= static_cast<FeatId>(num_features()))
            return; // no tree splits on f
        size_t from_lo = from.lo, to_lo = to.lo, from_hi = from.hi, to_hi = to.hi;
        if (to_lo > from_lo) // left unreachable for r in (from_lo, to_lo]
            touch(rank_offset(f, from_lo + 1), rank_offset(f, to_lo + 1));
        if (to_hi < from_hi) // right unreachable for r in [to_hi, from_hi)
            touch(rank_offset(f, to_hi), rank_offset(f, from_hi));
    }

    IntervalFp box_interval(const FlatBoxFp& flatbox, FeatId f) const {
        return static_cast<size_t>(f) < flatbox.size() ? flatbox[f] : IntervalFp();
    }

    bool leaf_overlaps(size_t leaf, const FlatBoxFp& flatbox) const {
        for (size_t c = constraint_begin_[leaf]; c < constraint_begin_[leaf+1]; ++c) {
            const LeafConstraint& lc = constraints_[c];
            if (!box_interval(flatbox, lc.feat_id).overlaps(lc.ival))
                return false;
        }
        return true;
    }

    bool leaf_contains(size_t leaf, const FlatBoxFp& flatbox) const {
        for (size_t c = constraint_begin_[leaf]; c < constraint_begin_[leaf+1]; ++c) {
            const LeafConstraint& lc = constraints_[c];
            IntervalFp d = box_interval(flatbox, lc.feat_id);
            if (d.lo < lc.ival.lo || d.hi > lc.ival.hi)
                return false;
        }
        return true;
    }

    /**
     * Move unresolved tree i's pointer in buf_ to its best leaf overlapping
     * `flatbox`. If that leaf contains `flatbox`, the tree is resolved: add
     * the leaf's value to state.gscore. False if no leaf overlaps.
     */
    bool advance(size_t i, const FlatBoxFp& flatbox, State& state) {
        const TreeInfo& info = trees_[i];
        size_t k = buf_[i];
        for (; k < info.num_leaves; ++k)
            if (leaf_overlaps(info.leaf_offset + k, flatbox))
                break;
        if (k == info.num_leaves) // empty box, should not happen
            return false;
        if (leaf_contains(info.leaf_offset + k, flatbox)) {
            state.gscore += values_[info.leaf_offset + k];
            state.fscore += 1; // deeper solution first
            buf_[i] = RESOLVED;
        } else {
            buf_[i] = static_cast<PtrT>(k);
        }
        return true;
    }

    /**
     * Fill hscore and next_tree of `state` from buf_. gscore and fscore are
     * already up to date.
     */
    bool finalize_state(State& state) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best_of_best = OrdLim::worst(open_isworse);

        state.hscore = 0.0;
        state.next_tree = -1;
        for (size_t i = 0; i < trees_.size(); ++i) {
            PtrT p = buf_[i];
            if (p == RESOLVED)
                continue;
            FloatT best = values_[trees_[i].leaf_offset + p];
            state.hscore += best;
            if (open_isworse(best_of_best, best)) {
                best_of_best = best;
                state.next_tree = static_cast<int>(i);
            }
        }

        return true;
    }

    /** From-scratch computation, used only for the root state. */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       State& state) {
        build_tables(at);
        leafiter.setup_flatbox(state.box, prune_box);
        std::fill(buf_.begin(), buf_.end(), PtrT{0});
        state.gscore = at.base_score(0);
        state.fscore = 0;
        for (size_t i = 0; i < trees_.size(); ++i) {
            if (!advance(i, leafiter.flatbox, state)) {
                state.hscore = Limits<FloatT>::max;
                return false;
            }
        }
        return finalize_state(state);
    }

    /** The constraints of leaf `leaf` (index into values_), see LeafConstraint. */
    const LeafConstraint *constraints_begin(size_t leaf) const {
        return constraints_.data() + constraint_begin_[leaf];
    }
    const LeafConstraint *constraints_end(size_t leaf) const {
        return constraints_.data() + constraint_begin_[leaf+1];
    }

    /**
     * See expand_from_box for the interface. The children are generated in
     * LeafIter order, but unlike expand_from_box, the expanded tree resolves
     * to the leaf directly, and the child's box is refined by the leaf's
     * precomputed constraints (at most one per feature) instead of its root
     * path.
     *
     * The leaves are found with a LeafIter, not by scanning the expanded
     * tree's sorted leaves from its pointer: the scan tests every remaining
     * leaf, the LeafIter only the subtrees that overlap the box, which is
     * cheaper when few leaves overlap. Emitting in LeafIter order also keeps
     * the search identical to BasicOutputHeuristic's: open breaks ties by
     * insertion order (see compare_lockstep in test_search.cpp).
     *
     * Early cutoff: the bounds of the other trees can only get worse in a
     * child, so the open score of the child of leaf j is at best
     * `parent.open_score() - v_k + v_j`, with v_k the expanded tree's bound
     * in the parent. A child for which that is ignored by the sink is
     * skipped before its scores and box are computed.
     *
     * With Config::partial_expansion, see expand_partial instead.
     */
    template <typename Sink>
    void expand(const AddTreeFp& at, const FlatBoxFp& prune_box,
                const State& parent, Sink& sink) {
        leafiter.setup_flatbox(parent.box, prune_box);
        parent_flatbox_ = leafiter.flatbox;
        if (parent_flatbox_.size() < num_features())
            parent_flatbox_.resize(num_features(), IntervalFp());
        child_flatbox_ = parent_flatbox_;

        if (partial_expansion_) {
            expand_partial(parent, sink);
            return;
        }

        size_t tree = static_cast<size_t>(parent.next_tree);
        size_t node_offset = trees_[tree].node_offset;
        FloatT other_bound = parent.open_score()
            - values_[trees_[tree].leaf_offset + parent.payload.begin[tree]];
        leafiter.clear(); // the sink may have thrown BlockStoreOOM mid-iteration
        leafiter.setup_tree(at[tree]);
        for (NodeId n = leafiter.next(); n != -1; n = leafiter.next()) {
            size_t leaf = node_leaf_[node_offset + static_cast<size_t>(n)];
            if (sink.ignore(other_bound + values_[leaf]))
                continue;
            State child;
            bool success = update_child(parent, tree, leaf, child);
            child.box = sink.make_box(parent, constraints_begin(leaf),
                                      constraints_end(leaf));
            sink.push(std::move(child), success);
        }
    }

    /**
     * Partial expansion (Config::partial_expansion). Let T be the expanded
     * tree and k its pointer in `parent`. Only the children of the best
     * overlapping leaves of T, those with value v_k, are generated, in
     * sorted order. They are found by scanning T's sorted leaves from k up
     * to the next overlapping leaf k' with a worse value. The parent is then
     * put back on open as a residual state: the same box, with T's pointer
     * at k'. Every pointer excludes the leaves before it, so the residual is
     * the parent minus the children generated so far, and its open score is
     * parent_open - v_k + v_k'.
     *
     * The residual reuses the parent: the same stored box and payload, with
     * T's pointer overwritten in place. After its expansion, the popped
     * parent is the payload's single owner (its children store their own),
     * so a residual uses no store memory. Its hscore is updated in O(1).
     *
     * The residual's next_tree stays T, although T's bound is now worse:
     * its box still includes T's excluded leaves, so the other trees keep
     * the parent's (looser) bounds, and expanding it on another tree would
     * split a box with excluded regions into fragments, many of them empty.
     * Expanding T again generates T's next children with their own boxes.
     *
     * A residual's scan starts where its parent's stopped, so over all
     * re-expansions of a state, each leaf of T is scanned once. When the
     * residual or the next child would be ignored, so would be all later
     * children: the expansion stops (early cutoff).
     */
    template <typename Sink>
    void expand_partial(const State& parent, Sink& sink) {
        size_t tree = static_cast<size_t>(parent.next_tree);
        const TreeInfo& info = trees_[tree];
        FloatT vk = values_[info.leaf_offset + parent.payload.begin[tree]];
        FloatT other_bound = parent.open_score() - vk;

        size_t k = parent.payload.begin[tree];
        for (; k < info.num_leaves; ++k) {
            size_t leaf = info.leaf_offset + k;
            if (!leaf_overlaps(leaf, parent_flatbox_))
                continue;
            if (values_[leaf] != vk)
                break; // the residual's pointer k'
            if (sink.ignore(other_bound + vk))
                return;
            State child;
            bool success = update_child(parent, tree, leaf, child);
            child.box = sink.make_box(parent, constraints_begin(leaf),
                                      constraints_end(leaf));
            sink.push(std::move(child), success);
        }

        if (k == info.num_leaves) // no leaf left: the parent is done
            return;
        if (sink.ignore(other_bound + values_[info.leaf_offset + k]))
            return;

        State residual = parent;
        residual.hscore = parent.hscore - vk + values_[info.leaf_offset + k];
        sink.payload_data(parent)[tree] = static_cast<PtrT>(k);
        sink.requeue(std::move(residual));
    }

    /**
     * Scores of the child of `parent` whose box is the parent's box refined
     * by leaf `leaf` (index into values_) of tree `tree` == parent.next_tree.
     * That tree resolves to the leaf directly; only the others are advanced.
     */
    bool update_child(const State& parent, size_t tree, size_t leaf,
                      State& state) {
        std::copy(parent.payload.begin, parent.payload.end, buf_.begin());
        state.gscore = parent.gscore + values_[leaf];
        state.fscore = parent.fscore + 1; // deeper solution first
        buf_[tree] = RESOLVED;

        // A leaf has at most one constraint per feature.
        for (auto c = constraints_begin(leaf); c != constraints_end(leaf); ++c) {
            IntervalFp& d = child_flatbox_[c->feat_id];
            d = d.intersect(c->ival);
            touch_refinement(c->feat_id, parent_flatbox_[c->feat_id], d);
        }

        bool success = true;
        for (uint32_t t : touched_trees_) {
            touched_[t] = 0;
            if (success && buf_[t] != RESOLVED)
                success = advance(t, child_flatbox_, state);
        }
        touched_trees_.clear();
        for (auto c = constraints_begin(leaf); c != constraints_end(leaf); ++c)
            child_flatbox_[c->feat_id] = parent_flatbox_[c->feat_id];

        if (!success) {
            state.hscore = Limits<FloatT>::max;
            return false;
        }
        return finalize_state(state);
    }

    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        // nothing to do here
    }
};

template <typename PtrT>
using MaxPointerOutputHeuristic = PointerOutputHeuristic<LessIsWorse, LessIsWorse, PtrT>;
template <typename PtrT>
using MinPointerOutputHeuristic = PointerOutputHeuristic<GreaterIsWorse, LessIsWorse, PtrT>;


using MaxBasicOutputHeuristic = BasicOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinBasicOutputHeuristic = BasicOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxCountingOutputHeuristic = CountingOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinCountingOutputHeuristic = CountingOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxMaxMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse, LessIsWorse>;
using MinMaxMultiOutputHeuristic = MultiOutputHeuristic<GreaterIsWorse, LessIsWorse, LessIsWorse>;
using MaxMinMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse, GreaterIsWorse>;

} // namespace veritas

#endif // VERITAS_HEURISTICS_HPP
