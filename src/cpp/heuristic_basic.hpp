/**
 * \file heuristic_basic.hpp
 *
 * BasicOutputHeuristic and MultiOutputHeuristic, which score every state
 * from scratch. See heuristic.hpp for the heuristic interface.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_HEURISTIC_BASIC_HPP
#define VERITAS_HEURISTIC_BASIC_HPP

#include "addtree.hpp"
#include "basics.hpp"
#include "box_workspace.hpp"
#include "heuristic.hpp"
#include "leafiter.hpp"
#include "search.hpp" // Config

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace veritas {

/**
 * OutputState plus the main tree to expand it on, chosen while scoring, for
 * the heuristics that scan every tree per state anyway (Basic, Multi): -1
 * if all main trees are resolved. Their expansion_tree returns it.
 */
struct ScannedOutputState : OutputState {
    int expansion_tree = -1;
};

/**
 * Scores every state from scratch: per tree, the best leaf that overlaps
 * the state's flat box bounds the tree's output (a resolved tree, one
 * overlapping leaf, adds its value to gscore). O(T * reachable leaves) per
 * state; IncrementalOutputHeuristic computes the same bounds incrementally.
 */
template <typename OpenIsWorse, typename FocalIsWorse>
struct BasicOutputHeuristic {
    using State = ScannedOutputState;

    // *IsWorse has an operator()(a, b) which returns true when a is 'worse'
    // than b, i.e., b should be tried before a
    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = BasicOutputHeuristic<OpenIsWorse, FocalIsWorse>;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;
    LeafIter<TreeFp> leafiter; // used by update_scores

    BasicOutputHeuristic()
        : open_isworse{}, focal_isworse{}, leafiter{} {}

    /** Score `state` on `flatbox`: prune_box ∩ the state's box. */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& flatbox,
                       State &state) {

        using OrdLim = OrdLimit<FloatT, OpenIsWorseT>;
        FloatT largest_score = -1.0; // a score is >= 0

        state.gscore = at.base_score(0);
        state.hscore = 0.0;
        state.fscore = 0.0;
        state.expansion_tree = -1;

        leafiter.use_flatbox(flatbox);
        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            FloatT best = OrdLim::worst(open_isworse);
            FloatT second = best; // second best, equal to best on a tie
            const auto& t = at[tree_index];
            leafiter.setup_tree(t);
            int num_leaves = 0;
            FloatT sum = 0.0; // of the leaf values
            NodeId leaf_id = leafiter.next();
            for (NodeId i = leaf_id; i != -1; i = leafiter.next()) {
                ++num_leaves;
                leaf_id = i; // store the last valid leaf_id (avoid -1)
                FloatT value = t.leaf_value(leaf_id, 0);
                sum += value;
                if (open_isworse(best, value)) {
                    second = best;
                    best = value;
                } else {
                    second = std::max(second, value, open_isworse);
                }
            }
#ifdef VERITAS_SANITY_CHECKS
            if (leaf_id == -1)
                throw std::runtime_error("leaf_id == -1?");
#endif
            if (num_leaves > 1) { // multiple leaves reachable still
                state.hscore += best;
                FloatT score = std::abs(best - second)
                    * std::abs(best - sum / num_leaves);
                if (score > largest_score) {
                    largest_score = score;
                    state.expansion_tree = static_cast<int>(tree_index);
                }
            } else {
                state.gscore += t.leaf_value(leaf_id, 0);
                state.fscore += 1; // deeper solution first
            }
        }
        return true; // true = success
    }

    /** Scores from scratch on the child's flat box. */
    bool score_child(const AddTreeFp& at, const State& /*parent*/,
                     ExpansionLeaf /*leaf*/, const BoxWorkspace& box,
                     State& child) {
        return update_scores(at, box.child(), child);
    }

    /** Nothing to precompute. */
    void prepare(const AddTreeFp& /*at*/) {}

    bool score_root(const AddTreeFp& at, const FlatBoxFp& flatbox,
                    State& root) {
        return update_scores(at, flatbox, root);
    }

    /** The main tree chosen by update_scores, with
     * ExpansionTreeChoice::GAP_TIMES_MEAN. */
    int expansion_tree(const AddTreeFp& /*at*/, const State& state,
                       const FlatBoxFp& /*flatbox*/) const {
        return state.expansion_tree;
    }

    /**
     * Factory used by Config::get_search to construct a heuristic from just
     * a Config and an AddTree, uniformly across heuristic types (see
     * MultiOutputHeuristic::create for the other shape this takes).
     */
    static std::shared_ptr<SelfT> create(const Config& /*conf*/,
                                         const AddTree& /*at*/) {
        return std::make_shared<SelfT>();
    }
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
    using State = ScannedOutputState;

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

    LeafIter<TreeFp> leafiter; // used by update_scores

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
    {
        gc =    &buf[0 * num_leaf_values];
        hc =    &buf[1 * num_leaf_values];
        hcmin = &buf[2 * num_leaf_values];
    }

    /** Score `state` on `flatbox`: prune_box ∩ the state's box. */
    bool update_scores(const AddTreeFp& at, const FlatBoxFp& flatbox,
                       State &state) {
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
        FloatT best_value = OrdLimOpen::worst(open_isworse);
        for (size_t tree_index = 0; tree_index < at.size(); ++tree_index) {
            FloatT *hcmin_tree = hcmin + (tree_index * num_leaf_values);
            if (std::isnan(hcmin_tree[0]))
                continue;
            for (int cc = 1; cc < num_leaf_values; ++cc) {
                FloatT value = hcmin_tree[0] - hcmin_tree[cc];
                if (open_isworse(best_value, value)) {
                    best_value = value;
                    state.expansion_tree = static_cast<int>(tree_index);
                }
            }
        }

        bool g0_good_enough = open_isworse(gc[0] + hc[0],
                fail_when_class0_worse_than);

        // Make this update_scores fail if the heuristic estimate of the output
        // for the first class is not good enough.
        return !g0_good_enough;
    }

    /** Scores from scratch on the child's flat box. */
    bool score_child(const AddTreeFp& at, const State& /*parent*/,
                     ExpansionLeaf /*leaf*/, const BoxWorkspace& box,
                     State& child) {
        return update_scores(at, box.child(), child);
    }

    /** Nothing to precompute. */
    void prepare(const AddTreeFp& /*at*/) {}

    bool score_root(const AddTreeFp& at, const FlatBoxFp& flatbox,
                    State& root) {
        return update_scores(at, flatbox, root);
    }

    /** The main tree chosen by update_scores. */
    int expansion_tree(const AddTreeFp& /*at*/, const State& state,
                       const FlatBoxFp& /*flatbox*/) const {
        return state.expansion_tree;
    }

    void initialize_state(const AddTreeFp& at, State& state) {
        for (int i = 0; i < num_leaf_values; ++i) {
            gc[i] = at.base_score(i);
            hc[i] = 0.0;
        }
        state.gscore = 0.0;
        state.hscore = 0.0;
        state.fscore = 0.0;
        state.expansion_tree = -1;
    }

    /** See BasicOutputHeuristic::create -- MultiOutputHeuristic's
     * constructor additionally needs the ensemble's number of leaf values
     * and trees. */
    static std::shared_ptr<SelfT> create(const Config& conf, const AddTree& at) {
        // The margin needs class 0 and at least one other class.
        if (at.num_leaf_values() < 2)
            throw std::runtime_error(
                "the multiclass heuristic needs at least 2 leaf values");
        return std::make_shared<SelfT>(conf, at.num_leaf_values(), at.size());
    }
};

using MaxBasicOutputHeuristic = BasicOutputHeuristic<LessIsWorse, LessIsWorse>;
using MinBasicOutputHeuristic = BasicOutputHeuristic<GreaterIsWorse, LessIsWorse>;
using MaxMaxMultiOutputHeuristic = MultiOutputHeuristic<LessIsWorse, LessIsWorse>;

} // namespace veritas

#endif // VERITAS_HEURISTIC_BASIC_HPP
