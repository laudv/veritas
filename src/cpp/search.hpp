/**
 * \file search.hpp
 *
 * Fixed precision search.
 * Avoid typical floating point issues by reasoning over integers instead of
 * floats.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_SEARCH_HPP
#define VERITAS_SEARCH_HPP

#include "basics.hpp"
#include "block_store.hpp"
#include "box.hpp"
#include "fp.hpp"
#include "addtree.hpp"
#include "derived_features.hpp"

#include <chrono>
#include <memory>
#include <iostream>

namespace veritas {

enum class HeuristicType {
    MAX_OUTPUT,
    MIN_OUTPUT,
    MAX_INCREMENTAL_OUTPUT,
    MIN_INCREMENTAL_OUTPUT,

    MULTI_MAX_MAX_OUTPUT_DIFF,
};

/**
 * How the main tree to expand a state on is chosen. Scores use the values of
 * the tree's leaves that are reachable in the state's box; the unresolved tree
 * with the largest score is chosen. See "Choice of the main tree" in
 * heuristic.hpp.
 */
enum class ExpansionTreeChoice {
    /** The gap times the mean drop: the mean distance from the best leaf to
     * the reachable leaves. */
    GAP_TIMES_MEAN,
    /** The gap between the best and the second best leaf. */
    GAP,
    /** The best leaf, the choice of v0.3.1. */
    BEST_LEAF,
};

class Search; // forward decl for Config

struct Config {

    /**
     * The maximum memory the search can use.
     */
    size_t max_memory = size_t(4) * 1024 * 1024 * 1024;

    /**
     * Veritas allocates blocks of memory to store the boxes of the search
     * states with stable pointers. When a block is full, an additional new
     * block twice the size is allocated. This configures the size of the first
     * block.
     *
     * This is mainly useful for testing.
     */
    size_t memory_min_block_size = 5 * 1024 * 1024;

    /**
     * Type of heuristic for the upcoming Search
     */
    HeuristicType heuristic;

    /**
     * Relative slack of the focal list: the states whose bound is within
     * `|b| * (1 - focal_eps)` of the best bound `b` qualify. 1 disables the
     * focal list (unless `focal_delta` is set). A relative slack needs an
     * output with a meaningful zero, such as a regression output; see
     * `focal_delta` otherwise.
     */
    FloatT focal_eps = 0.8;

    /**
     * Additive slack of the focal list, in output units: when > 0, the
     * states whose bound is within `focal_delta` of the best bound qualify,
     * and `focal_eps` is not used. Until the optimal solution is found,
     * every solution found is within `focal_delta` of it.
     *
     * Use this for outputs without a meaningful zero, such as the log-odds
     * of a classifier: a multiplicative tolerance `r` on the odds is an
     * additive slack `ln(r)` on the log-odds. For the multiclass heuristics,
     * whose output is a difference of two class logits, it is a tolerance
     * `r` on the ratio of the two class probabilities.
     */
    FloatT focal_delta = 0.0;

    /**
     * Maximum size of the focal list: the number of states visited per step
     * to pick the next state to expand. The size of the list is limited by
     * this number and by the number of states that are at least as good as
     * `focal_eps` compared to the current optimal. Counted in
     * `stats.num_focal_visits`.
     */
    size_t max_focal_size = 1000;

    /**
     * [MAX/MIN_INCREMENTAL_OUTPUT only] Partial expansion: expand a state into
     * the children of only the best leaves of its expansion tree, and put the
     * state back on open for the remaining leaves (see
     * IncrementalOutputHeuristic::expand_partial). Children that are never
     * popped are never generated, at the cost of expanding a state more
     * than once. Off by default; the other heuristics throw when it is set.
     */
    bool partial_expansion = false;

    /**
     * [MAX/MIN_INCREMENTAL_OUTPUT only] How the tree to expand a state on is
     * chosen. It changes the number of steps, not the optimum. The other
     * heuristics throw when it is not the default: MAX/MIN_OUTPUT always use
     * GAP_TIMES_MEAN, and MULTI_MAX_MAX_OUTPUT_DIFF has its own rule.
     */
    ExpansionTreeChoice expansion_tree_choice
        = ExpansionTreeChoice::GAP_TIMES_MEAN;

    /**
     * Stop Search::steps(..) and Search::step_for(..) when this number of solutions
     * have been found.
     */
    size_t stop_when_num_solutions_exceeds = 9'999'999;

    /**
     * Stop Search::steps(..) and Seach::step_for(..) when this number of _new_
     * solutions have been found, i.e. new solutions since the last call to
     * Search::steps(..) and Seach::step_for(..).
     */
    size_t stop_when_num_new_solutions_exceeds = 9'999'999;

    /**
     * Stop Search::steps(..) and Seach::step_for(..) when the optimal solution
     * has been found. Disable this if you want to find multiple suboptimal
     * solutions.
     */
    bool stop_when_optimal = true;

    /**
     * Ignore search states with bounds that are worse than this.
     *
     * Counted in `stats.num_states_ignored`
     */
    FloatT ignore_state_when_worse_than;

    /**
     * Stop when Veritas finds a solution with a score that is at least as good
     * as this.
     */
    FloatT stop_when_atleast_bound_better_than;

    /**
     * [Multiclass only] Ignore a search state when it has a score for the
     * first action that is worse than the given score.
     *
     * Counted in `stats.num_heuristic_rejects`
     */
    FloatT multi_ignore_state_when_class0_worse_than;

    /** Constructor */
    Config(HeuristicType h);

    /**
     * Get a Search instance from this configuration using the configured
     * heuristic.
     */
    std::shared_ptr<Search> get_search(const AddTree& at,
                                       const FlatBox& prune_box) const;

    /**
     * Get a Search that optimizes `at(x, E_1(x), ...)`, where feature
     * `derived[i].feat_id` is `derived[i].at.eval(x)`, see
     * derived_features.hpp. The prune box may constrain the derived
     * features.
     */
    std::shared_ptr<Search> get_search(
        const AddTree& at, const FlatBox& prune_box,
        const std::vector<DerivedFeature>& derived) const;
};

struct Statistics {
    size_t num_steps = 0;
    size_t num_states_ignored = 0;

    /** Children ignored before they were scored, because a heuristic's
     * bound on their open score was already worse than
     * Config::ignore_state_when_worse_than (early cutoff, see child_bound in
     * heuristic.hpp). Included in `num_states_ignored`. */
    size_t num_states_cut_off = 0;

    /** States the heuristic rejected: score_root or score_child returned
     * false (see heuristic.hpp). */
    size_t num_heuristic_rejects = 0;

    /** States visited in focal lists, summed over all steps (0 when the
     * focal list is disabled, see Config::focal_eps). */
    size_t num_focal_visits = 0;

    /** States dropped because the bound of a derived feature emptied its
     * interval (see DerivedFeatures). */
    size_t num_derived_infeasible = 0;
};

enum class StopReason {
    NONE,
    NO_MORE_OPEN,
    NUM_SOLUTIONS_EXCEEDED,
    NUM_NEW_SOLUTIONS_EXCEEDED,
    OPTIMAL,
    ATLEAST_BOUND_BETTER_THAN,
    OUT_OF_TIME,
    OUT_OF_MEMORY,
};

std::ostream& operator<<(std::ostream& strm, StopReason r);

struct Bounds {
    /**
     * The optimal solution is at least as good as this bound. This is simply
     * the score of the best (sub-optimal) solution found so far. For a
     * maximization problem, this is a lower bound on the optimal solution.
     */
    FloatT atleast;

    /**
     * The optimal solution cannot be better than this value.
     * For a maximization problem, this is an upper bound on the optimal solution.
     */
    FloatT best;

    /**
     * The heuristic score of the state at the top of the open queue.
     */
    FloatT top_of_open;

    // Depends on optimization task.
    template <typename OpenIsWorse>
    inline Bounds(const OpenIsWorse& cmp)
        : atleast(
                OrdLimit<FloatT, OpenIsWorse>::best(cmp))
        , best(
                OrdLimit<FloatT, OpenIsWorse>::worst(cmp))
        , top_of_open(
                OrdLimit<FloatT, OpenIsWorse>::worst(cmp))
    {}
};

std::ostream& operator<<(std::ostream& s, const Bounds& bounds);

struct Solution {
    Box::BufT box;
    FloatT output;
    double time;
};

std::ostream& operator<<(std::ostream& s, const Solution& bounds);

using time_clock = std::chrono::system_clock;
using time_point = std::chrono::time_point<time_clock>;

class Search {
public:
    const Config config;
    Statistics stats;

protected:
    AddTree at_;
    AddTreeFp atfp_;
    FpMap fpmap_;
    time_point start_time_;

    BlockStore<IntervalPairFp> store_;
    FlatBoxFp prune_box_;

    /** The derived features, empty if there are none. */
    DerivedFeatures derived_;
    /** The derived-feature bounds empty the prune box: the search has no
     * root. */
    bool prune_box_infeasible_;

    Search(const Config& config, const AddTree& at, const FlatBox& prune_box,
           const std::vector<DerivedFeature>& derived);

public:
    virtual ~Search() { /* required, otherwise pybind11 memory leak */ }

public: // abstract interface methods
    virtual StopReason step() = 0;
    virtual StopReason steps(size_t num_steps) = 0;
    virtual StopReason step_for(double num_seconds, size_t num_steps) = 0;

    virtual size_t num_open() const = 0;
    virtual bool is_optimal() const = 0;
    virtual size_t num_solutions() const = 0;

    virtual Solution get_solution(size_t solution_index) const = 0;
    virtual std::vector<NodeId> get_solution_nodes(size_t solution_index) const = 0;

    virtual Bounds current_bounds() const = 0;

public:
    double time_since_start() const;
    virtual size_t get_used_memory() const;

    const AddTree& get_addtree() const;

}; // abstract class Search













} // namespace veritas

#endif // VERITAS_SEARCH_HPP
