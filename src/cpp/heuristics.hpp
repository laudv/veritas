/**
 * \file heuristics.hpp
 *
 * The heuristics used by SearchImpl (fp_search.cpp).
 *
 * A heuristic is the model of the search space: what a state is, how it is
 * scored, how it is split into children, and when it is a solution.
 * SearchImpl is the search engine: the open list, focal selection, the
 * solutions, the stop conditions, and the memory in which states are
 * stored. The engine uses only the members of a state and a heuristic
 * listed here.
 *
 * Types and members a heuristic H provides:
 *
 * - `H::State`, with `open_score()`, `focal_score()`, `is_valid_state()` and
 *   a `BoxRefFp box`. The engine stores the box (see `sink.child`).
 * - `H::OpenIsWorseT`, `H::FocalIsWorseT`, and the members `open_isworse`
 *   (an OutputStateOpenIsWorse) and `focal_isworse`: `open_isworse` orders
 *   the open list by open score and sets the focal band; `focal_isworse`
 *   picks the state to expand among the states in the band, by focal score.
 * - Optionally `H::Payload`, per-state data that the engine stores next to
 *   the box: then `State::payload` is a `BlockStore<Payload>::Ref` and
 *   `payload()` returns the data of the state last scored (see
 *   PointerOutputHeuristic).
 * - `static std::shared_ptr<H> create(const Config&, const AddTree&)`.
 * - `void prepare(const AddTreeFp& at)`: called once, before `score_root`,
 *   with the ensemble in Fp ranks. A heuristic that precomputes tables
 *   builds them here.
 * - `bool score_root(at, fes, flatbox, State& root)`: scores the root
 *   state, whose box is empty: its flat box `flatbox` is the prune box. False
 *   drops the root (counted in `stats.num_update_scores_fails`).
 * - `bool score_child(at, fes, parent, SplitLeaf leaf, box, State& child)`:
 *   scores the child of `parent` whose flat box is `box.child()` (the prune
 *   box included). `box.changes()` are its refinements of the parent's flat
 *   box `box.parent()`, propagated derived-feature intervals included.
 *   `leaf` is the leaf whose box refined the child (see SplitLeaf). False
 *   drops the child (counted in `stats.num_update_scores_fails`).
 * - `bool is_solution(const State&) const`: the state is accepted as a
 *   solution instead of being expanded: it has no tree left to split on.
 * - `template <typename Sink> void expand(at, fes, parent, box, sink)`:
 *   generates the children of `parent` on the main tree
 *   `parent.next_tree`, see below.
 *
 * `fes` is the search's FeatureEnsembles (see feature_ensembles.hpp; empty
 * if there are none). The engine passes it to each call, like the ensemble
 * `at`.
 *
 * Flat boxes: the engine builds every flat box that it passes to a
 * heuristic (the root's, `box.parent()` and `box.child()`) as the prune box
 * intersected with a state's box, with an interval for every feature that a
 * main tree splits on or that an FE ensemble reads or defines (see
 * SearchImpl::load_box_). A heuristic may index them by any such feature
 * without a bounds check.
 *
 * Feature-engineering (FE) ensembles: a state whose main trees are all
 * resolved is a solution only if its box is realizable (see
 * FeatureEnsembles::branch_tree). Otherwise its `next_tree` is a tree of an
 * FE ensemble, numbered after the main trees: `at.size() + g`, with g the
 * tree's global index in FeatureEnsembles. The engine expands such a state
 * itself (SearchImpl::expand_derived_). It propagates every child's box
 * (FeatureEnsembles::propagate) before the child is scored.
 *
 * Expansion: the engine loads the parent's flat box into a BoxWorkspace
 * `box` (`box.parent()`), and calls `expand` if `parent.next_tree` is a main
 * tree. `expand` picks the leaves of that tree that overlap `box.parent()`
 * (with Config::partial_expansion, only some of them, see `sink.requeue`),
 * and passes each to the Sink, SearchImpl::ChildSink (fp_search.cpp):
 *
 * - `sink.child(parent, leaf, ivals)` generates the child of `leaf`, whose
 *   box is the parent's box refined by `ivals` (the leaf's box or root
 *   path): the engine refines the workspace's child, propagates the FE
 *   bounds, calls `score_child`, pushes the child to open if it is kept
 *   (scored successfully, valid, and not ignored), and restores the
 *   workspace. A kept child stores its box (made from `box.changes()`) and
 *   the heuristic's payload() if it has one; this may throw BlockStoreOOM.
 *   A child whose box the FE bounds empty is not scored; it is counted in
 *   `stats.num_fe_infeasible`.
 * - `bool sink.ignore(bound)`: true if a child whose open score is at best
 *   `bound` would be ignored (Config::ignore_state_when_worse_than). It is
 *   then counted as ignored, and the heuristic skips it.
 * - `sink.requeue(std::move(state))` puts a partially expanded state back on
 *   open, see PointerOutputHeuristic::expand_partial. Its box and payload
 *   are its parent's, already stored.
 * - `sink.payload_data(state)`: write access to the stored payload of
 *   `state`, which must be its single owner (a popped state). This is the
 *   one place where a heuristic writes the engine's storage, for a residual
 *   state that reuses its parent's payload.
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
#include "box_workspace.hpp"
#include "feature_ensembles.hpp"
#include "fp_search.hpp" // Config
#include "interval.hpp"
#include "leafiter.hpp"

#include <algorithm>
#include <cmath> // isinf
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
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

    /** `open_score` made worse by `relaxation` >= 0: the worse of the two
     * candidates, as in OrdLimit::worst. */
    FloatT relax_open_score(FloatT open_score, FloatT relaxation) const {
        return std::min(open_score - relaxation, open_score + relaxation, cmp);
    }
};

/** Tree `next_tree` of a state: a main tree, or a tree of an FE ensemble
 * (see the file doc). */
inline const TreeFp& tree_to_split(const AddTreeFp& at,
                                   const FeatureEnsembles& fes,
                                   int next_tree) {
    size_t i = static_cast<size_t>(next_tree);
    return i < at.size() ? at[i] : fes.tree(i - at.size());
}

/** The `next_tree` of a state whose main trees are all resolved: -1 if its
 * flatbox `box` is realizable, otherwise the FE tree to split on. */
inline int fe_next_tree(FeatureEnsembles& fes, size_t num_main_trees,
                        const FlatBoxFp& box) {
    if (fes.empty())
        return -1;
    int g = fes.branch_tree(box);
    return g < 0 ? -1 : static_cast<int>(num_main_trees) + g;
}

/**
 * The leaf whose box refines a child: leaf `node` of main tree `tree`, which
 * the split resolves to that leaf, or of a derived-feature tree
 * (`tree` == -1), which resolves no main tree.
 */
struct SplitLeaf {
    int tree;
    NodeId node;
};

/** Append the splits on the root-to-leaf path of `leaf_id` to `path`. */
inline void append_root_path(const TreeFp& t, NodeId leaf_id,
                             std::vector<IntervalPairFp>& path) {
    for (NodeId n = leaf_id; !t.is_root(n);) {
        bool is_left = t.is_left_child(n);
        n = t.parent(n);
        const LtSplitFp& s = t.get_split(n);
        auto ivals = s.get_intervals();
        path.push_back({s.feat_id,
                        is_left ? std::get<0>(ivals) : std::get<1>(ivals)});
    }
}

/** Buffers of expand_from_box, reused across expansions. */
struct ExpandFromBoxScratch {
    LeafIter<TreeFp> iter;
    std::vector<IntervalPairFp> path;
};

/**
 * The expansion of a heuristic that scores a child from its flat box alone
 * (see `score_child`): one child per leaf of main tree `parent.next_tree`
 * that overlaps `box.parent()`, in LeafIter order, refined by the leaf's
 * root-to-leaf path.
 */
template <typename State, typename Sink>
void expand_from_box(ExpandFromBoxScratch& s, const AddTreeFp& at,
                     const State& parent, const BoxWorkspace& box,
                     Sink& sink) {
    const TreeFp& t = at[static_cast<size_t>(parent.next_tree)];
    s.iter.clear(); // the sink may have thrown BlockStoreOOM mid-iteration
    s.iter.setup_tree(t);
    s.iter.use_flatbox(box.parent());
    for (NodeId leaf_id = s.iter.next(); leaf_id != -1;
            leaf_id = s.iter.next()) {
        s.path.clear();
        append_root_path(t, leaf_id, s.path);
        sink.child(parent, SplitLeaf{parent.next_tree, leaf_id}, s.path);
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
    ExpandFromBoxScratch expand_scratch_; // leafiter is used by update_scores

public:
    OutputHeuristic()
        : open_isworse{}, focal_isworse{}, leafiter{}, expand_scratch_{} {}

    /** Score `state` on `flatbox`: prune_box ∩ the state's box. */
    bool update_scores(const AddTreeFp& at, FeatureEnsembles& fes,
                       const FlatBoxFp& flatbox, State &state) {

        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best_of_best = OrdLim::worst(open_isworse);

        static_cast<Sub *>(this)->initialize_state(at, state);

        leafiter.use_flatbox(flatbox);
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
        if (state.next_tree == -1)
            state.next_tree = fe_next_tree(fes, at.size(), flatbox);
        return true; // true = success
    }

    /** See expand_from_box. */
    template <typename Sink>
    void expand(const AddTreeFp& at, FeatureEnsembles& /*fes*/,
                const State& parent, const BoxWorkspace& box, Sink& sink) {
        expand_from_box(expand_scratch_, at, parent, box, sink);
    }

    /** Scores from scratch on the child's flat box. */
    bool score_child(const AddTreeFp& at, FeatureEnsembles& fes,
                     const State& /*parent*/, SplitLeaf /*leaf*/,
                     const BoxWorkspace& box, State& child) {
        return update_scores(at, fes, box.child(), child);
    }

    /** Nothing to precompute. */
    void prepare(const AddTreeFp& /*at*/) {}

    bool score_root(const AddTreeFp& at, FeatureEnsembles& fes,
                    const FlatBoxFp& flatbox, State& root) {
        return update_scores(at, fes, flatbox, root);
    }

    /** No tree left to split on: the main trees are resolved and the box
     * is realizable (see fe_next_tree). */
    bool is_solution(const State& state) const {
        return state.next_tree == -1;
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
};

/**
 * Multiclass: maximizes the margin of class 0 over the strongest other
 * class, `f_0(x) - max_{c >= 1} f_c(x)`, for an ensemble with one leaf value
 * per class. Queries that decompose over the other classes, such as
 * `max_x f_0(x) - min_{c >= 1} f_c(x)`, are K-1 ordinary searches instead
 * (see veritas.contrast_searches in Python).
 */
template <typename OpenIsWorse, typename FocalIsWorse>
struct MultiOutputHeuristic {
    using State = OutputState;

    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = MultiOutputHeuristic<OpenIsWorse, FocalIsWorse>;

    const int num_leaf_values;
    const int num_trees;
    FloatT fail_when_class0_worse_than;

    std::vector<FloatT> buf;
    FloatT *gc;
    FloatT *hc;
    FloatT *hcmin;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;

    LeafIter<TreeFp> leafiter;

private:
    ExpandFromBoxScratch expand_scratch_; // leafiter is used by update_scores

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
        , leafiter()
        , expand_scratch_()
    {
        gc =    &buf[0 * num_leaf_values];
        hc =    &buf[1 * num_leaf_values];
        hcmin = &buf[2 * num_leaf_values];
    }

    /** Score `state` on `flatbox`: prune_box ∩ the state's box. */
    bool update_scores(const AddTreeFp& at, FeatureEnsembles& fes,
                       const FlatBoxFp& flatbox, State &state) {
        using OrdLimOpen = OrdLimit<FloatT, OpenIsWorse>;

        this->initialize_state(at, state);
        leafiter.use_flatbox(flatbox);

        // The output is class 0 minus the largest class c >= 1. Class 0's
        // bound is its best reachable leaf and a class c's bound is its
        // worst, both in the open direction (the smallest leaf when
        // maximizing, the largest when minimizing).
        std::fill(hcmin, hcmin + (num_trees * num_leaf_values),
                  OrdLimOpen::best(open_isworse));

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
                                             hcmin_tree[c], open_isworse);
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
            if (class_score > best_class_score) {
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
        if (state.next_tree == -1)
            state.next_tree = fe_next_tree(fes, at.size(), flatbox);

        bool g0_good_enough = open_isworse(gc[0] + hc[0],
                fail_when_class0_worse_than);

        // Make this update_scores fail if the heuristic estimate of the output
        // for the first class is not good enough.
        return !g0_good_enough;
    }

    /** See expand_from_box. */
    template <typename Sink>
    void expand(const AddTreeFp& at, FeatureEnsembles& /*fes*/,
                const State& parent, const BoxWorkspace& box, Sink& sink) {
        expand_from_box(expand_scratch_, at, parent, box, sink);
    }

    /** Scores from scratch on the child's flat box. */
    bool score_child(const AddTreeFp& at, FeatureEnsembles& fes,
                     const State& /*parent*/, SplitLeaf /*leaf*/,
                     const BoxWorkspace& box, State& child) {
        return update_scores(at, fes, box.child(), child);
    }

    /** Nothing to precompute. */
    void prepare(const AddTreeFp& /*at*/) {}

    bool score_root(const AddTreeFp& at, FeatureEnsembles& fes,
                    const FlatBoxFp& flatbox, State& root) {
        return update_scores(at, fes, flatbox, root);
    }

    /** No tree left to split on: the main trees are resolved and the box
     * is realizable (see fe_next_tree). */
    bool is_solution(const State& state) const {
        return state.next_tree == -1;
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
 * The pointers are the heuristic's per-state payload: score_root and
 * score_child fill `payload()`, and SearchImpl stores it next to the
 * state's box, under the same `Config::max_memory` budget.
 *
 * FE ensembles (see the file doc): the engine propagates the child's box
 * before score_child, so the propagated engineered-feature intervals are in
 * `box.changes()`, and the main trees whose thresholds on an engineered
 * feature they crossed are advanced like for any other refinement.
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
    // Iterates the leaves of the expanded tree (expand).
    LeafIter<TreeFp> leafiter;

    /** One internal node in a per-feature list, sorted by rank. */
    struct NodeEntry {
        FpT rank;
        uint32_t tree;
    };

    struct TreeInfo {
        uint32_t num_leaves;
        uint32_t leaf_offset; // into values_ and leaf_box_begin_
        uint32_t node_offset; // into node_leaf_
    };

    std::vector<TreeInfo> trees_;
    std::vector<FloatT> values_; // per tree, best leaf first
    std::vector<uint32_t> node_leaf_; // tree i, leaf node n: node_leaf_[node_offset + n] indexes values_
    std::vector<NodeId> leaf_node_; // leaf i (index into values_): its node in its tree
    // Leaf i's box: leaf_boxes_[leaf_box_begin_[i], leaf_box_begin_[i+1]),
    // one interval per feature on its root path, in the order in which the
    // path meets them from the leaf up (not sorted by feature)
    std::vector<size_t> leaf_box_begin_;
    std::vector<IntervalPairFp> leaf_boxes_;
    std::vector<NodeEntry> entries_; // grouped by feature, sorted by rank
    std::vector<size_t> feat_begin_; // feature f: entries_[feat_begin_[f], feat_begin_[f+1])
    std::vector<size_t> rank_offset_begin_; // feature f: rank_offsets_[rank_offset_begin_[f] + rank]
    std::vector<size_t> rank_offsets_;

    /**
     * Buffers reused across states, to avoid a heap allocation per state.
     * What they contain between calls:
     *
     * - `ptrs` holds the pointers of the state last scored (score_root or
     *   score_child); `payload()` returns them.
     * - `touched` is all zeros and `touched_trees` is empty between
     *   score_child calls: they mark the trees to advance for one child.
     */
    struct Scratch {
        std::vector<PtrT> ptrs; // one per tree
        std::vector<uint8_t> touched; // one per tree
        std::vector<uint32_t> touched_trees;
    } scratch_;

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
     * The pointers of the state last scored (score_root or score_child).
     * SearchImpl stores them in `state.payload` when it keeps the state.
     */
    const std::vector<PtrT>& payload() const { return scratch_.ptrs; }

    size_t num_features() const { return feat_begin_.size() - 1; }

    /** Build the tables of the class doc, see prepare. */
    void build_tables(const AddTreeFp& at) {
        trees_.clear();
        values_.clear();
        node_leaf_.clear();
        leaf_node_.clear();
        leaf_box_begin_.assign(1, 0);
        leaf_boxes_.clear();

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
                leaf_node_.push_back(leaf);
                node_leaf_[trees_.back().node_offset + static_cast<size_t>(leaf)]
                    = static_cast<uint32_t>(values_.size() - 1);

                // The leaf's box, one interval per feature on its root path
                size_t begin = leaf_boxes_.size();
                for (NodeId n = leaf; !t.is_root(n);) {
                    bool is_left = t.is_left_child(n);
                    n = t.parent(n);
                    const LtSplitFp& s = t.get_split(n);
                    auto ivals = s.get_intervals();
                    IntervalFp ival = is_left ? std::get<0>(ivals) : std::get<1>(ivals);
                    auto it = std::find_if(
                        leaf_boxes_.begin() + static_cast<std::ptrdiff_t>(begin),
                        leaf_boxes_.end(),
                        [&s](const IntervalPairFp& p) { return p.feat_id == s.feat_id; });
                    if (it == leaf_boxes_.end())
                        leaf_boxes_.push_back({s.feat_id, ival});
                    else
                        it->interval = it->interval.intersect(ival);
                }
                leaf_box_begin_.push_back(leaf_boxes_.size());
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

        scratch_.ptrs.resize(trees_.size());
        scratch_.touched.assign(trees_.size(), 0);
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
            if (!scratch_.touched[tree]) {
                scratch_.touched[tree] = 1;
                scratch_.touched_trees.push_back(tree);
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

    // `flatbox` has an interval for every feature (see the file doc), so
    // the leaf tests below index it without a bounds check: they run in the
    // innermost loop of advance.

    bool leaf_overlaps(size_t leaf, const FlatBoxFp& flatbox) const {
        for (const IntervalPairFp& p : leaf_box(leaf))
            if (!flatbox[p.feat_id].overlaps(p.interval))
                return false;
        return true;
    }

    bool leaf_contains(size_t leaf, const FlatBoxFp& flatbox) const {
        for (const IntervalPairFp& p : leaf_box(leaf)) {
            const IntervalFp& d = flatbox[p.feat_id];
            if (d.lo < p.interval.lo || d.hi > p.interval.hi)
                return false;
        }
        return true;
    }

    /**
     * Move unresolved tree i's pointer in scratch_.ptrs to its best leaf
     * overlapping `flatbox`. If that leaf contains `flatbox`, the tree is
     * resolved: add the leaf's value to state.gscore. False if no leaf
     * overlaps.
     */
    bool advance(size_t i, const FlatBoxFp& flatbox, State& state) {
        const TreeInfo& info = trees_[i];
        size_t k = scratch_.ptrs[i];
        for (; k < info.num_leaves; ++k)
            if (leaf_overlaps(info.leaf_offset + k, flatbox))
                break;
        if (k == info.num_leaves) // empty box, should not happen
            return false;
        if (leaf_contains(info.leaf_offset + k, flatbox)) {
            state.gscore += values_[info.leaf_offset + k];
            state.fscore += 1; // deeper solution first
            scratch_.ptrs[i] = RESOLVED;
        } else {
            scratch_.ptrs[i] = static_cast<PtrT>(k);
        }
        return true;
    }

    /**
     * Fill hscore and next_tree of `state` from scratch_.ptrs and the
     * state's flatbox `box`. gscore and fscore are already up to date.
     */
    bool finalize_state(FeatureEnsembles& fes, const FlatBoxFp& box,
                        State& state) {
        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT best_of_best = OrdLim::worst(open_isworse);

        state.hscore = 0.0;
        state.next_tree = -1;
        for (size_t i = 0; i < trees_.size(); ++i) {
            PtrT p = scratch_.ptrs[i];
            if (p == RESOLVED)
                continue;
            FloatT best = values_[trees_[i].leaf_offset + p];
            state.hscore += best;
            if (open_isworse(best_of_best, best)) {
                best_of_best = best;
                state.next_tree = static_cast<int>(i);
            }
        }
        if (state.next_tree == -1)
            state.next_tree = fe_next_tree(fes, trees_.size(), box);

        return true;
    }

    void prepare(const AddTreeFp& at) { build_tables(at); }

    /** No tree left to split on: the main trees are resolved and the box
     * is realizable (see fe_next_tree). */
    bool is_solution(const State& state) const {
        return state.next_tree == -1;
    }

    /** From-scratch computation of the root's pointers and scores. Children
     * are scored incrementally, see score_child. */
    bool score_root(const AddTreeFp& at, FeatureEnsembles& fes,
                    const FlatBoxFp& flatbox, State& state) {
        std::fill(scratch_.ptrs.begin(), scratch_.ptrs.end(), PtrT{0});
        state.gscore = at.base_score(0);
        state.fscore = 0;
        for (size_t i = 0; i < trees_.size(); ++i) {
            if (!advance(i, flatbox, state)) {
                state.hscore = Limits<FloatT>::max;
                return false;
            }
        }
        return finalize_state(fes, flatbox, state);
    }

    /** The box of leaf `leaf` (index into values_), see leaf_boxes_. */
    std::span<const IntervalPairFp> leaf_box(size_t leaf) const {
        return {leaf_boxes_.data() + leaf_box_begin_[leaf],
                leaf_boxes_.data() + leaf_box_begin_[leaf+1]};
    }

    /**
     * The children of `parent` on main tree `parent.next_tree`, see
     * expand_from_box. Unlike there, the expanded tree resolves to the
     * leaf directly, and the child's box is refined by the leaf's
     * precomputed box (one interval per feature) instead of its root path.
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
    void expand(const AddTreeFp& at, FeatureEnsembles& /*fes*/,
                const State& parent, const BoxWorkspace& box, Sink& sink) {
        if (partial_expansion_) {
            expand_partial(parent, box, sink);
            return;
        }

        size_t tree = static_cast<size_t>(parent.next_tree);
        size_t node_offset = trees_[tree].node_offset;
        FloatT other_bound = parent.open_score()
            - values_[trees_[tree].leaf_offset + parent.payload.begin[tree]];
        leafiter.clear(); // the sink may have thrown BlockStoreOOM mid-iteration
        leafiter.setup_tree(at[tree]);
        leafiter.use_flatbox(box.parent());
        for (NodeId n = leafiter.next(); n != -1; n = leafiter.next()) {
            size_t leaf = node_leaf_[node_offset + static_cast<size_t>(n)];
            if (sink.ignore(other_bound + values_[leaf]))
                continue;
            sink.child(parent, SplitLeaf{parent.next_tree, n},
                       leaf_box(leaf));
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
    void expand_partial(const State& parent, const BoxWorkspace& box,
                        Sink& sink) {
        size_t tree = static_cast<size_t>(parent.next_tree);
        const TreeInfo& info = trees_[tree];
        FloatT vk = values_[info.leaf_offset + parent.payload.begin[tree]];
        FloatT other_bound = parent.open_score() - vk;

        size_t k = parent.payload.begin[tree];
        for (; k < info.num_leaves; ++k) {
            size_t leaf = info.leaf_offset + k;
            if (!leaf_overlaps(leaf, box.parent()))
                continue;
            if (values_[leaf] != vk)
                break; // the residual's pointer k'
            if (sink.ignore(other_bound + vk))
                return;
            sink.child(parent, SplitLeaf{parent.next_tree, leaf_node_[leaf]},
                       leaf_box(leaf));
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
     * Incremental scoring: the child starts from the parent's pointers and
     * scores, with the split main tree resolved to `leaf` (none for a leaf
     * of a derived-feature tree). Only the trees with a split threshold
     * crossed by the child's refinements (`box.changes()`) are advanced, on
     * the child's flat box. False if such a tree has no overlapping leaf
     * left.
     */
    bool score_child(const AddTreeFp& /*at*/, FeatureEnsembles& fes,
                     const State& parent, SplitLeaf leaf,
                     const BoxWorkspace& box, State& state) {
        resolve_split_leaf(parent, leaf, state);
        for (const Refinement& r : box.changes())
            touch_refinement(r.feat_id, r.from, r.to);
        bool ok = advance_touched(box.child(), state);
        clear_touched();
        if (!ok) {
            state.hscore = Limits<FloatT>::max;
            return false;
        }
        return finalize_state(fes, box.child(), state);
    }

    /** Start the child from its parent's pointers and scores, with the
     * split main tree resolved to `leaf` (none if `leaf.tree` == -1). */
    void resolve_split_leaf(const State& parent, SplitLeaf leaf,
                            State& state) {
        std::copy(parent.payload.begin, parent.payload.end,
                  scratch_.ptrs.begin());
        state.gscore = parent.gscore;
        state.fscore = parent.fscore;
        if (leaf.tree >= 0) {
            size_t tree = static_cast<size_t>(leaf.tree);
            state.gscore += values_[node_leaf_[trees_[tree].node_offset
                                    + static_cast<size_t>(leaf.node)]];
            state.fscore += 1; // deeper solution first
            scratch_.ptrs[tree] = RESOLVED;
        }
    }

    /** Advance the marked trees on `flatbox`. False if a tree has no
     * overlapping leaf left. */
    bool advance_touched(const FlatBoxFp& flatbox, State& state) {
        for (uint32_t t : scratch_.touched_trees)
            if (scratch_.ptrs[t] != RESOLVED && !advance(t, flatbox, state))
                return false;
        return true;
    }

    void clear_touched() {
        for (uint32_t t : scratch_.touched_trees)
            scratch_.touched[t] = 0;
        scratch_.touched_trees.clear();
    }
};

template <typename PtrT>
using MaxPointerOutputHeuristic = PointerOutputHeuristic<LessIsWorse, LessIsWorse, PtrT>;
template <typename PtrT>
using MinPointerOutputHeuristic = PointerOutputHeuristic<GreaterIsWorse, LessIsWorse, PtrT>;


using MaxBasicOutputHeuristic = BasicOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinBasicOutputHeuristic = BasicOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxMaxMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse>;

} // namespace veritas

#endif // VERITAS_HEURISTICS_HPP
