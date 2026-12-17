/**
 * \file heuristic.hpp
 *
 * The heuristics used by SearchImpl (search.cpp).
 *
 * SearchImpl is the search engine: the open list, focal selection, the
 * expansion of a state into children (the leaf loop, the boxes, the derived
 * features), the solutions, the stop conditions, and the memory in which
 * states are stored (see the file doc of search.cpp). A heuristic scores
 * states: it defines what a state is, its open score (a bound on the output
 * in its box) and focal score, and the main tree to expand it on. The engine
 * uses only the members of a state and a heuristic listed here.
 *
 * Types and members a heuristic H provides:
 *
 * - `H::State`, with `open_score()`, `focal_score()` and a `BoxRefFp box`.
 *   The engine stores the box (see `sink.child`).
 * - `H::OpenIsWorseT`, `H::FocalIsWorseT`, and the members `open_isworse`
 *   (an OutputStateOpenIsWorse) and `focal_isworse`: `open_isworse` orders
 *   the open list by open score and sets the focal band; `focal_isworse`
 *   picks the state to expand among the states in the band, by focal score.
 * - Optionally `H::Payload`, per-state data that the engine stores next to
 *   the box: then `State::payload` is a `BlockStore<Payload>::Ref` and
 *   `payload()` returns the data of the state last scored (see
 *   IncrementalOutputHeuristic).
 * - `static std::shared_ptr<H> create(const Config&, const AddTree&)`.
 * - `void prepare(const AddTreeFp& at)`: called once, before `score_root`,
 *   with the ensemble in Fp ranks. A heuristic that precomputes tables
 *   builds them here.
 * - `bool score_root(at, flatbox, State& root)`: scores the root state,
 *   whose box is empty: its flat box `flatbox` is the prune box. False drops
 *   the root (counted in `stats.num_heuristic_rejects`).
 * - `bool score_child(at, parent, ExpansionLeaf leaf, box, State& child)`:
 *   scores the child of `parent` whose flat box is `box.child()` (the prune
 *   box included). `box.changes()` are its refinements of the parent's flat
 *   box `box.parent()`, propagated derived-feature intervals included.
 *   `leaf` is the leaf whose box refined the child (see ExpansionLeaf). False
 *   drops the child (counted in `stats.num_heuristic_rejects`).
 *
 * - `int expansion_tree(at, const State& s, const FlatBoxFp& flatbox)`: the
 *   main tree to expand the popped state `s`, with flat box `flatbox`, on, or
 *   -1, see "Expansion tree".
 *
 * Optional members, which the engine uses if a heuristic has them:
 *
 * - `FloatT child_bound(const State& parent, ExpansionLeaf leaf) const`: a
 *   bound on the open score of the child of `leaf`, a leaf of the parent's
 *   main expansion tree, before the child is scored: its open score is at
 *   best this. The engine skips a child whose bound would be ignored (early
 *   cutoff, see `sink.cut_off_if_worse`).
 * - `std::span<const IntervalPairFp> leaf_box(ExpansionLeaf leaf) const`: the
 *   intervals that refine the child of `leaf`, a leaf of a main tree, if
 *   the heuristic has them precomputed. Otherwise the engine uses the
 *   leaf's root path.
 * - `template <typename Sink> void expand_partial(parent, tree, box,
 *   sink)`: with Config::partial_expansion, generates only some children
 *   of `parent` on its main expansion tree `tree` and puts the rest back on
 *   open (see `sink.requeue`), instead of the engine's expansion.
 *
 * Expansion tree: when a state is popped (SearchImpl::step_,
 * SearchImpl::expansion_tree_), the engine asks the heuristic's
 * `expansion_tree` for the main tree to expand it on, or -1 exactly when all
 * main trees are resolved (each has a single leaf that contains the state's
 * box). The heuristic is responsible for that -1: it is the only way a state
 * can become a solution. A tree other than -1 is the tree the state is
 * expanded on. For -1, the engine checks the derived features: if the box is
 * not realizable, the state is expanded on a derived-feature tree (see
 * below), otherwise it is a solution. `expansion_tree` runs once per popped
 * state, not per scored child (most children are never popped); a heuristic
 * may instead choose while scoring and store the choice in its State (Basic,
 * Multi). A residual state of partial expansion keeps its parent's expansion
 * tree.
 *
 * Choice of the main tree (Config::expansion_tree_choice): the unresolved
 * tree with the largest score is chosen. The scores use the values of the
 * tree's reachable leaves:
 *
 * - the gap, the distance between the best and the second best value. Every
 *   child but that of the best leaf has an open score at least the gap worse
 *   than its parent's, before the other trees are even updated. A gap of 0
 *   leaves two children at the parent's bound.
 * - the mean drop, the mean distance from the best value to all values.
 * - GAP_TIMES_MEAN (the default) is their product: large only if both are. The
 *   gap alone does not see the leaves after the second, and the mean drop can
 *   be large while the best two leaves tie.
 * - BEST_LEAF, the best value itself, was the rule of v0.3.1. It says nothing
 *   about how much an expansion improves the bound.
 *
 * None of them sees how much an expansion improves the bounds of the other
 * trees. The choice changes the number of steps, not the optimum. Incremental
 * supports all of them; Basic always uses GAP_TIMES_MEAN, computed in the same
 * order so that the two choose the same tree, and Multi has its own rule.
 *
 * Flat boxes: the engine builds every flat box that it passes to a
 * heuristic (the root's, `box.parent()` and `box.child()`) as the prune box
 * intersected with a state's box, with an interval for every feature that a
 * main tree splits on or that a derived feature reads or defines (see
 * SearchImpl::load_box_). A heuristic may index them by any such feature
 * without a bounds check.
 *
 * Derived features (derived_features.hpp): a state whose main trees are
 * all resolved is a solution only if its box is realizable (see
 * DerivedFeatures::expansion_tree). Otherwise the engine expands it on a
 * tree of a derived feature's ensemble, numbered after the main trees:
 * `at.size() + g`, with g the tree's global index in DerivedFeatures
 * (SearchImpl::expansion_tree_). It decides this when the state is popped,
 * not when it is scored: most states are never popped. The leaves of a
 * derived-feature tree resolve no main tree, and their values are not
 * bounds on the output: no early cutoff, no precomputed leaf boxes, no
 * partial expansion. The engine propagates every child's box
 * (DerivedFeatures::propagate) before the child is scored. Heuristics do
 * not see the derived features, only their effect on the flat boxes.
 *
 * Expansion (SearchImpl::expand_): the engine loads the parent's flat box
 * into a BoxWorkspace `box` (`box.parent()`), and generates one child per
 * leaf of the expansion tree (the heuristic's, or a derived-feature tree,
 * see "Expansion tree") that overlaps it, in LeafIter order. A heuristic with
 * `expand_partial` takes over instead for main trees when partial expansion
 * is on. The children are passed to SearchImpl::ExpansionSink (search.cpp),
 * which `expand_partial` also uses:
 *
 * - `sink.child(parent, leaf, ivals)` generates the child of `leaf`, whose
 *   box is the parent's box refined by `ivals` (the leaf's box or root path):
 *   the engine refines the workspace's child, propagates the derived-feature
 *   bounds, calls `score_child`, pushes the child to open if it is kept
 *   (scored successfully, valid, and not ignored), and restores the
 *   workspace. A kept child stores its box (made from `box.changes()`) and
 *   the heuristic's payload() if it has one; this may throw BlockStoreOOM. A
 *   child whose box the derived-feature bounds empty is not scored; it is
 *   counted in `stats.num_derived_infeasible`.
 * - `bool sink.cut_off_if_worse(bound)`: true if a child whose open score
 *   is at best `bound` would be ignored
 *   (Config::ignore_state_when_worse_than). It is then counted as ignored
 *   and cut off, and need not be generated.
 * - `sink.requeue(std::move(state))` puts a partially expanded state back on
 *   open, see IncrementalOutputHeuristic::expand_partial. Its box and payload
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

#ifndef VERITAS_HEURISTIC_HPP
#define VERITAS_HEURISTIC_HPP

#include "basics.hpp"
#include "box.hpp"

#include <algorithm>
#include <functional>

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

    /** Not yet scored: the heuristic's score_root or score_child sets the
     * scores. */
    OutputState()
        : gscore{}
        , hscore{}
        , fscore{}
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

    /** `open_score` made worse by `relaxation` >= 0: the worse of the two
     * candidates, as in OrdLimit::worst. */
    FloatT relax_open_score(FloatT open_score, FloatT relaxation) const {
        return std::min(open_score - relaxation, open_score + relaxation, cmp);
    }
};

/**
 * The leaf whose box refines a child: leaf `node` of main tree `tree`, which
 * the expansion resolves to that leaf, or of a derived-feature tree
 * (`tree` == -1), which resolves no main tree.
 */
struct ExpansionLeaf {
    int tree;
    NodeId node;
};

} // namespace veritas

#endif // VERITAS_HEURISTIC_HPP
