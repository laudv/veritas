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
     * heuristics' State types (e.g. IncrementalOutputState).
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

    OutputHeuristic()
        : open_isworse{}, focal_isworse{}, leafiter{} {}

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

    /**
     * Trivial forwarding overload for the wider incremental-friendly
     * interface used by construct_and_push_state_ (fp_search.cpp): this
     * heuristic recomputes from scratch regardless of parent/leaf_id, so
     * it just ignores them. See IncrementalOutputHeuristic for a heuristic
     * that actually uses them.
     */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       const State& /*parent*/, NodeId /*leaf_id*/,
                       State& state) {
        return update_scores(at, prune_box, state);
    }

    /** Called by SearchImpl::expand_ once before the children of `parent`
     * are constructed. No-op here; see ExpandCachedOutputHeuristic. */
    void prepare_expand(const AddTreeFp& /*at*/, const FlatBoxFp& /*prune_box*/,
                        const State& /*parent*/) {}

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
    static std::shared_ptr<Sub> create(const Config& /*conf*/,
                                       const AddTree& /*at*/) {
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

    /** See OutputHeuristic's overload of the same name -- trivial
     * forwarding for the incremental-friendly interface. */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       const State& /*parent*/, NodeId /*leaf_id*/,
                       State& state) {
        return update_scores(at, prune_box, state);
    }

    /** See OutputHeuristic::prepare_expand. */
    void prepare_expand(const AddTreeFp& /*at*/, const FlatBoxFp& /*prune_box*/,
                        const State& /*parent*/) {}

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
        return std::make_shared<SelfT>(conf, at.num_leaf_values(), at.size());
    }
};

/**
 * Walk deterministically from `node` down through single-child-forced
 * splits (as determined by `flatbox`) until reaching either a leaf (the
 * tree is fully resolved) or a split whose own interval still straddles
 * its threshold -- the "frontier": the deepest node such that every point
 * still consistent with the box is guaranteed to pass through it.
 *
 * The box is always non-empty by construction: `SearchImpl::expand_` only
 * ever enumerates leaves already confirmed reachable (via LeafIter) under
 * the parent's box, so refining along that specific leaf's ancestor path
 * can never make an interval empty. Hence "neither branch reachable" never
 * arises here.
 */
inline NodeId find_frontier(const TreeFp& t, NodeId node, const FlatBoxFp& flatbox) {
    while (t.is_internal(node)) {
        const LtSplitFp& s = t.get_split(node);
        IntervalFp d;
        if (static_cast<size_t>(s.feat_id) < flatbox.size())
            d = flatbox[s.feat_id];

        bool can_left = d.lo < s.split_value;
        bool can_right = d.hi > s.split_value;
        if (can_left && can_right)
            return node; // frontier: still ambiguous here

        node = can_left ? t.left(node) : t.right(node);
    }
    return node; // leaf: fully resolved
}

/**
 * Per-tree cache entry for IncrementalOutputHeuristic. `frontier == -1`
 * marks a tree as already resolved (folded into gscore) -- box refinement
 * is monotonic, so a resolved tree never needs revisiting again. `bound`
 * (meaningless when frontier == -1) is the best/worst leaf value reachable
 * under `frontier`'s subtree given the current box.
 */
struct IncrementalTreeCacheEntry {
    NodeId frontier;
    FloatT bound;
};

/** Same shape as OutputState, plus a cache of each tree's current
 * frontier/bound (see IncrementalTreeCacheEntry), backed by an arena owned
 * by IncrementalOutputHeuristic. */
struct IncrementalOutputState {
    FloatT gscore;
    FloatT hscore;
    FloatT fscore;
    int next_tree;
    BoxRefFp box;
    BlockStore<IncrementalTreeCacheEntry>::Ref tree_cache;

    FloatT open_score() const { return gscore + hscore; }
    FloatT focal_score() const { return fscore; }

    /** Same invariant as OutputState::is_valid_state(). */
    bool is_valid_state() const { return !std::isinf(hscore); }

    /** Default constructor produces invalid state (not yet computed). */
    IncrementalOutputState()
        : gscore{}
        , hscore{Limits<FloatT>::max}
        , fscore{}
        , next_tree{-1}
        , box{}
        , tree_cache{}
    {}
};

/**
 * Like BasicOutputHeuristic, but instead of recomputing every tree's
 * best/worst-reachable-leaf bound from scratch on every new state
 * (OutputHeuristic::update_scores), it caches each tree's current
 * "frontier" node (see find_frontier) and bound on the state, and on each
 * new child state only re-derives the trees whose cached frontier's own
 * (feature, threshold) was actually crossed by this specific box
 * refinement -- see the 5-arg update_scores overload below.
 */
template <typename OpenIsWorse, typename FocalIsWorse>
struct IncrementalOutputHeuristic {
    using State = IncrementalOutputState;
    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = IncrementalOutputHeuristic<OpenIsWorse, FocalIsWorse>;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;
    LeafIter<TreeFp> leafiter;

    size_t max_memory_;
    BlockStore<IncrementalTreeCacheEntry> cache_store_;

    // Reused scratch buffers -- avoid a heap allocation on every state.
    std::vector<IncrementalTreeCacheEntry> buf_;
    std::vector<FeatId> refined_feats_;

    IncrementalOutputHeuristic(const Config& conf, size_t num_trees)
        : open_isworse{}
        , focal_isworse{}
        , leafiter{}
        , max_memory_{conf.max_memory}
        , cache_store_{conf.memory_min_block_size}
        , buf_(num_trees)
        , refined_feats_{}
    {}

    static std::shared_ptr<SelfT> create(const Config& conf, const AddTree& at) {
        return std::make_shared<SelfT>(conf, at.size());
    }

    /**
     * See Search::get_remaining_unallocated_memory_() (fp_search.cpp) --
     * same idea, but this arena has its own independent budget of up to
     * `max_memory_` rather than sharing Search's box-arena budget. See
     * TODO.md for why this is a deliberate v1 simplification.
     */
    size_t get_remaining_capacity() const {
        size_t used = cache_store_.get_mem_size();
        return used < max_memory_ ? max_memory_ - used : 0;
    }

    /** Best/worst leaf value reachable under `frontier`'s subtree, given
     * the box currently set up in `leafiter` (via setup_flatbox). */
    FloatT compute_bound(const TreeFp& t, NodeId frontier) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best = OrdLim::worst(open_isworse);
        leafiter.setup_tree_from(t, frontier);
        for (NodeId leaf_id = leafiter.next(); leaf_id != -1;
             leaf_id = leafiter.next())
            best = std::max(t.leaf_value(leaf_id, 0), best, open_isworse);
        return best;
    }

    /** From-scratch computation, used only for the root state (no parent
     * to derive from). */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       State& state) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;

        state.gscore = at.base_score(0);
        state.hscore = 0.0;
        state.fscore = 0;
        state.next_tree = -1;

        buf_.resize(at.size());
        leafiter.setup_flatbox(state.box, prune_box);

        FloatT best_of_best = OrdLim::worst(open_isworse);
        for (size_t i = 0; i < at.size(); ++i) {
            const TreeFp& t = at[i];
            NodeId frontier = find_frontier(t, t.root(), leafiter.flatbox);
            if (t.is_leaf(frontier)) {
                state.gscore += t.leaf_value(frontier, 0);
                state.fscore += 1;
                buf_[i] = {-1, 0.0};
            } else {
                FloatT bound = compute_bound(t, frontier);
                state.hscore += bound;
                buf_[i] = {frontier, bound};
                if (open_isworse(best_of_best, bound)) {
                    best_of_best = bound;
                    state.next_tree = static_cast<int>(i);
                }
            }
        }

        state.tree_cache = cache_store_.store(buf_, get_remaining_capacity());
        return true;
    }

    /**
     * Incremental computation for a child state. `leaf_id` is the leaf
     * just merged into `parent.next_tree` -- the same leaf
     * SearchImpl::construct_and_push_state_ used to build `state.box`
     * (already set by the time this is called).
     */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       const State& parent, NodeId leaf_id, State& state) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;

        size_t num_trees = at.size();
        buf_.assign(parent.tree_cache.begin, parent.tree_cache.end);
        leafiter.setup_flatbox(state.box, prune_box);

        state.gscore = parent.gscore;
        state.hscore = parent.hscore;
        state.fscore = parent.fscore;

        // 1. Resolve the merged tree -- leaf_id is already known, no walk
        // needed.
        int merged = parent.next_tree;
        const TreeFp& merged_tree = at[merged];
        state.hscore -= buf_[static_cast<size_t>(merged)].bound;
        state.gscore += merged_tree.leaf_value(leaf_id, 0);
        state.fscore += 1;
        buf_[static_cast<size_t>(merged)] = {-1, 0.0};

        // 2. The refined feature set: leaf_id's ancestor-path features in
        // the merged tree -- the same path construct_and_push_state_
        // already refined the box along.
        refined_feats_.clear();
        for (NodeId n = leaf_id; !merged_tree.is_root(n);) {
            n = merged_tree.parent(n);
            refined_feats_.push_back(merged_tree.get_split(n).feat_id);
        }

        // 3. Dirty-check every other unresolved tree: O(1) unless its
        // cached frontier's own feature was just refined AND the
        // refinement actually crossed its threshold.
        for (size_t i = 0; i < num_trees; ++i) {
            if (static_cast<int>(i) == merged || buf_[i].frontier == -1)
                continue;

            const TreeFp& t = at[i];
            const LtSplitFp& fs = t.get_split(buf_[i].frontier);

            bool touched = std::find(refined_feats_.begin(), refined_feats_.end(),
                                     fs.feat_id) != refined_feats_.end();
            if (!touched)
                continue;

            IntervalFp d;
            if (static_cast<size_t>(fs.feat_id) < leafiter.flatbox.size())
                d = leafiter.flatbox[fs.feat_id];

            bool can_left = d.lo < fs.split_value;
            bool can_right = d.hi > fs.split_value;
            if (can_left && can_right)
                continue; // still the same frontier, bound unchanged

            // Threshold crossed: walk into the now-forced child and find
            // the new frontier.
            state.hscore -= buf_[i].bound;
            NodeId forced_child = can_left ? t.left(buf_[i].frontier)
                                           : t.right(buf_[i].frontier);
            NodeId new_frontier = find_frontier(t, forced_child, leafiter.flatbox);

            if (t.is_leaf(new_frontier)) {
                state.gscore += t.leaf_value(new_frontier, 0);
                state.fscore += 1;
                buf_[i] = {-1, 0.0};
            } else {
                FloatT bound = compute_bound(t, new_frontier);
                state.hscore += bound;
                buf_[i] = {new_frontier, bound};
            }
        }

        // 4. Pick next_tree: O(T) scan over cached bounds, no tree walks.
        FloatT best_of_best = OrdLim::worst(open_isworse);
        state.next_tree = -1;
        for (size_t i = 0; i < num_trees; ++i) {
            if (buf_[i].frontier == -1)
                continue;
            if (open_isworse(best_of_best, buf_[i].bound)) {
                best_of_best = buf_[i].bound;
                state.next_tree = static_cast<int>(i);
            }
        }

        state.tree_cache = cache_store_.store(buf_, get_remaining_capacity());
        return true;
    }

    /** See OutputHeuristic::prepare_expand. */
    void prepare_expand(const AddTreeFp& /*at*/, const FlatBoxFp& /*prune_box*/,
                        const State& /*parent*/) {}

    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        // nothing to do here
    }
};

/**
 * Like IncrementalOutputHeuristic, but the per-tree frontier/bound cache is
 * not stored on the states. prepare_expand computes it from scratch once per
 * expansion, under the expanded state's box, and the 5-arg update_scores
 * derives each child's scores from it. States stay plain OutputStates, so
 * there is no per-state memory cost, and a child's bound can only miss the
 * refinements made by its own leaf merge (never older ones).
 *
 * The root state uses OutputHeuristic's from-scratch update_scores, exactly
 * like BasicOutputHeuristic.
 */
template <typename OpenIsWorse, typename FocalIsWorse>
struct ExpandCachedOutputHeuristic
    : public OutputHeuristic<OpenIsWorse, FocalIsWorse,
                             ExpandCachedOutputHeuristic<OpenIsWorse, FocalIsWorse>> {

    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = ExpandCachedOutputHeuristic<OpenIsWorse, FocalIsWorse>;
    using BaseT = OutputHeuristic<OpenIsWorse, FocalIsWorse, SelfT>;
    using State = typename BaseT::State;

    // Frontier/bound per tree under the box of the state last passed to
    // prepare_expand. Only valid for that state's children.
    std::vector<IncrementalTreeCacheEntry> cache_;

    ExpandCachedOutputHeuristic() : BaseT() {}

    // From-scratch overload, used for the root state.
    using BaseT::update_scores;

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

    /** Best/worst leaf value reachable under `frontier`'s subtree, given
     * the box currently set up in `leafiter` (via setup_flatbox). */
    FloatT compute_bound(const TreeFp& t, NodeId frontier) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best = OrdLim::worst(this->open_isworse);
        this->leafiter.setup_tree_from(t, frontier);
        for (NodeId leaf_id = this->leafiter.next(); leaf_id != -1;
             leaf_id = this->leafiter.next())
            best = std::max(t.leaf_value(leaf_id, 0), best, this->open_isworse);
        return best;
    }

    void prepare_expand(const AddTreeFp& at, const FlatBoxFp& prune_box,
                        const State& parent) {
        cache_.resize(at.size());
        this->leafiter.setup_flatbox(parent.box, prune_box);
        for (size_t i = 0; i < at.size(); ++i) {
            const TreeFp& t = at[i];
            NodeId frontier = find_frontier(t, t.root(), this->leafiter.flatbox);
            if (t.is_leaf(frontier))
                cache_[i] = {-1, 0.0};
            else
                cache_[i] = {frontier, compute_bound(t, frontier)};
        }
    }

    /**
     * Child of the state last passed to prepare_expand. `leaf_id` is the
     * leaf merged into `parent.next_tree`. hscore is summed from the
     * per-tree bounds rather than updated from parent.hscore.
     */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& prune_box,
                       const State& parent, NodeId leaf_id, State& state) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;

        this->leafiter.setup_flatbox(state.box, prune_box);

        int merged = parent.next_tree;
        state.gscore = parent.gscore + at[merged].leaf_value(leaf_id, 0);
        state.fscore = parent.fscore + 1;
        state.hscore = 0.0;
        state.next_tree = -1;

        FloatT best_of_best = OrdLim::worst(this->open_isworse);
        for (size_t i = 0; i < at.size(); ++i) {
            IncrementalTreeCacheEntry e = cache_[i];
            if (static_cast<int>(i) == merged || e.frontier == -1)
                continue;

            // Only the frontier's own split can change which node is the
            // frontier; a refinement below it leaves the bound loose.
            const TreeFp& t = at[i];
            const LtSplitFp& s = t.get_split(e.frontier);
            IntervalFp d;
            if (static_cast<size_t>(s.feat_id) < this->leafiter.flatbox.size())
                d = this->leafiter.flatbox[s.feat_id];

            bool can_left = d.lo < s.split_value;
            bool can_right = d.hi > s.split_value;
            if (!(can_left && can_right)) {
                NodeId forced_child = can_left ? t.left(e.frontier)
                                               : t.right(e.frontier);
                NodeId frontier = find_frontier(t, forced_child,
                                                this->leafiter.flatbox);
                if (t.is_leaf(frontier)) {
                    state.gscore += t.leaf_value(frontier, 0);
                    state.fscore += 1;
                    continue;
                }
                e = {frontier, compute_bound(t, frontier)};
            }

            state.hscore += e.bound;
            if (this->open_isworse(best_of_best, e.bound)) {
                best_of_best = e.bound;
                state.next_tree = static_cast<int>(i);
            }
        }
        return true;
    }

    void notify_new_solution(const AddTreeFp& /*at*/,
                             const FlatBoxFp& /*prune_box*/,
                             const State& /*state*/) {
        // nothing to do here
    }
};

using MaxIncrementalOutputHeuristic = IncrementalOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinIncrementalOutputHeuristic = IncrementalOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxExpandCachedOutputHeuristic = ExpandCachedOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinExpandCachedOutputHeuristic = ExpandCachedOutputHeuristic<GreaterIsWorse, LessIsWorse>;

using MaxBasicOutputHeuristic = BasicOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinBasicOutputHeuristic = BasicOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxCountingOutputHeuristic = CountingOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinCountingOutputHeuristic = CountingOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxMaxMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse, LessIsWorse>;
using MinMaxMultiOutputHeuristic = MultiOutputHeuristic<GreaterIsWorse, LessIsWorse, LessIsWorse>;
using MaxMinMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse, GreaterIsWorse>;

} // namespace veritas

#endif // VERITAS_HEURISTICS_HPP
