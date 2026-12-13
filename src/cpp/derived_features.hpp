/**
 * \file derived_features.hpp
 *
 * Derived features: features defined by an ensemble. Ensemble E_i defines
 * the derived feature `d_i = E_i(x)`, the raw sum of its base score and
 * leaf values (AddTree::eval). The main ensemble M may split on the d_i,
 * and the search optimizes `M(x, E_1(x), ...)`; a prune box interval on d_i
 * filters the inputs instead. E_i may read other derived features d_j, as
 * long as no feature depends on itself.
 *
 * A search state's box constrains the input features and the d_i. It stands
 * for the inputs x in the box whose derived features E_i(x) lie in the
 * box's interval I_i of d_i.
 *
 * - Propagation: the outputs of E_i on the box lie in [lo_i, hi_i], with
 *   lo_i (hi_i) the base score plus the sum of the smallest (largest)
 *   reachable leaf value of each tree. Intersecting I_i with [lo_i, hi_i]
 *   removes no input x, and tightens the bounds of the main trees that split
 *   on d_i. An empty interval means the box contains no input x.
 * - Realizability: when [lo_i, hi_i] lies inside I_i for every i, in
 *   topological order, every input x in the box has E_i(x) in I_i, so the box
 *   is not empty. A state whose main trees are all resolved is a solution
 *   only if its box is realizable; otherwise it is expanded on a tree of an
 *   E_i (see expansion_tree).
 *
 * The bounds are summed in the order of AddTree::eval (the base score, then
 * the trees in order). Rounding is monotone, so E_i(x) lies in
 * [lo_i, hi_i] exactly.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_DERIVED_FEATURES_HPP
#define VERITAS_DERIVED_FEATURES_HPP

#include "addtree.hpp"
#include "basics.hpp"
#include "box.hpp"
#include "box_workspace.hpp"
#include "fp.hpp"
#include "interval.hpp"
#include "tree.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace veritas {

/** A derived feature: feature `feat_id` is `at.eval(x)`. */
struct DerivedFeature {
    AddTree at;
    FeatId feat_id;
};

/** The derived features of a search, see the file doc. */
class DerivedFeatures {
    /** A DerivedFeature in Fp ranks, with the features it reads and the
     * global index of its first tree. */
    struct DerivedFeatureFp {
        AddTreeFp at;
        // The feature id that at's output is linked with: feature feat_id is
        // at.eval(x).
        FeatId feat_id;
        std::vector<FeatId> inputs; // the features its trees split on, sorted
        size_t tree_offset; // the global index of its first tree
    };

    // In topological order: a derived feature comes after the derived
    // features it reads.
    std::vector<DerivedFeatureFp> features_;
    // Global tree index -> (index into features_, tree index).
    std::vector<std::pair<size_t, size_t>> trees_;
    size_t num_features_ = 0;
    // The rank space of the bounds, see ranks. The Search that owns this
    // object owns the FpMap too.
    const FpMap *fpmap_ = nullptr;

    // Reused across calls; all zeros and empty between calls.
    std::vector<uint8_t> dirty_; // one per feature
    std::vector<FeatId> dirty_list_;
    std::vector<NodeId> stack_;

public:
    /** No derived features. */
    DerivedFeatures() = default;

    /**
     * `fpmap` must contain the thresholds of the ensembles in `derived`, and
     * outlive this object. A derived feature that has no thresholds is
     * dropped: nothing reads it. Throws if an ensemble has more than one leaf
     * value, if two derived features define the same feature, or if a feature
     * depends on itself.
     */
    DerivedFeatures(const std::vector<DerivedFeature>& derived,
                    const FpMap& fpmap)
        : fpmap_{&fpmap} {
        size_t n = derived.size();
        std::vector<std::vector<FeatId>> inputs(n);
        for (size_t i = 0; i < n; ++i) {
            if (derived[i].at.num_leaf_values() != 1)
                throw std::runtime_error(
                    "DerivedFeature: only one leaf value is supported");
            if (derived[i].feat_id < 0)
                throw std::runtime_error("DerivedFeature: feat_id < 0");
            for (size_t j = 0; j < i; ++j)
                if (derived[j].feat_id == derived[i].feat_id)
                    throw std::runtime_error(
                        "DerivedFeature: two derived features define feature "
                        + std::to_string(derived[i].feat_id));
            for (const auto& [f, values] : derived[i].at.get_splits())
                inputs[i].push_back(f);
            std::sort(inputs[i].begin(), inputs[i].end());
        }

        // Kahn's algorithm: i can go once every derived feature it reads is
        // placed.
        std::vector<size_t> order;
        std::vector<uint8_t> placed(n, 0);
        while (order.size() < n) {
            size_t before = order.size();
            for (size_t i = 0; i < n; ++i) {
                if (placed[i]) continue;
                bool ready = true;
                for (size_t j = 0; j < n && ready; ++j)
                    if (!placed[j] && reads(inputs[i], derived[j].feat_id))
                        ready = false;
                if (ready) {
                    placed[i] = 1;
                    order.push_back(i);
                }
            }
            if (order.size() == before)
                throw std::runtime_error(
                    "DerivedFeature: a derived feature depends on itself");
        }

        for (size_t i : order) {
            FeatId f = derived[i].feat_id;
            if (static_cast<size_t>(f) >= fpmap.splits_.size()
                    || fpmap.splits_[f].empty())
                continue; // nothing reads d_i
            DerivedFeatureFp d{fpmap.transform(derived[i].at), f, inputs[i],
                               trees_.size()};
            for (size_t t = 0; t < d.at.size(); ++t)
                trees_.push_back({features_.size(), t});
            num_features_ = std::max(num_features_, static_cast<size_t>(f) + 1);
            for (FeatId g : d.inputs)
                num_features_ = std::max(num_features_,
                                         static_cast<size_t>(g) + 1);
            features_.push_back(std::move(d));
        }
        dirty_.assign(num_features_, 0);
    }

    bool empty() const { return features_.empty(); }

    /** One more than the largest feature a derived feature reads or
     * defines. The flatboxes passed to propagate have at least this size. */
    size_t num_features() const { return num_features_; }

    /** Tree `g` in the global numbering of the trees of all derived
     * features. */
    const TreeFp& tree(size_t g) const {
        return features_[trees_[g].first].at[trees_[g].second];
    }

    /**
     * Intersect the d_i intervals of the workspace's child with the bounds
     * of the derived features, with `box.refine`. The parent was
     * propagated. Only the derived features that read a feature that
     * changed (`box.changes()`)
     * are recomputed, in topological order: for the others, the parent's
     * interval of d_i already lies inside the bound. False if an interval
     * became empty: then the child is only partly refined.
     */
    bool propagate(BoxWorkspace& box) {
        if (features_.empty())
            return true;
        check_size(box.child());
        for (const Refinement& r : box.changes())
            if (static_cast<size_t>(r.feat_id) < num_features_)
                mark_dirty(r.feat_id);
        bool feasible = true;
        if (!dirty_list_.empty()) {
            for (const DerivedFeatureFp& d : features_) {
                if (!reads_dirty(d))
                    continue;
                std::optional<IntervalFp> ival = bounded(d, box.child());
                if (!ival) {
                    feasible = false;
                    break;
                }
                if (box.refine(d.feat_id, *ival))
                    mark_dirty(d.feat_id);
            }
        }
        clear_dirty();
        return feasible;
    }

    /** Propagate every derived feature on `box`, see propagate. False if
     * an interval became empty. */
    bool propagate_all(FlatBoxFp& box) {
        check_size(box);
        for (const DerivedFeatureFp& d : features_) {
            std::optional<IntervalFp> ival = bounded(d, box);
            if (!ival)
                return false;
            box[d.feat_id] = *ival;
        }
        return true;
    }

    /**
     * -1 if `box` is realizable (see the file doc). Otherwise the global
     * index of the derived-feature tree to expand on: the tree with the
     * widest range of reachable leaf values of the first derived feature,
     * in topological order, whose bound does not lie inside its interval.
     * Splitting upstream first tightens the inputs of the derived features
     * downstream. `box` was propagated.
     */
    int expansion_tree(const FlatBoxFp& box) {
        for (const DerivedFeatureFp& d : features_) {
            Bound b = bound(d, box);
            IntervalFp r = ranks(d, b.lo, b.hi);
            IntervalFp ival = interval(box, d.feat_id);
            if (ival.lo <= r.lo && r.hi <= ival.hi)
                continue;
            // A bound outside a propagated interval is not a single value,
            // so some tree has leaves with different values.
            if (b.widest_tree == -1)
                throw std::logic_error(
                    "expansion_tree: no tree to expand on");
            return b.widest_tree;
        }
        return -1;
    }

private:
    struct Bound {
        FloatT lo, hi;
        // The global index of the tree with the widest positive range of
        // reachable leaf values, -1 if there is none.
        int widest_tree;
    };

    /** The bound [lo, hi] of the outputs of `d.at` on `box`. */
    Bound bound(const DerivedFeatureFp& d, const FlatBoxFp& box) {
        Bound b{d.at.base_score(0), d.at.base_score(0), -1};
        FloatT widest_range = 0.0;
        for (size_t t = 0; t < d.at.size(); ++t) {
            const TreeFp& tree = d.at[t];
            FloatT mn = Limits<FloatT>::max, mx = Limits<FloatT>::min;
            stack_.push_back(tree.root());
            while (!stack_.empty()) {
                NodeId n = stack_.back();
                stack_.pop_back();
                if (tree.is_leaf(n)) {
                    FloatT v = tree.leaf_value(n, 0);
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                    continue;
                }
                const LtSplitFp& s = tree.get_split(n);
                IntervalFp ival = interval(box, s.feat_id);
                if (ival.hi > s.split_value) // as in LeafIter::next
                    stack_.push_back(tree.right(n));
                if (ival.lo < s.split_value)
                    stack_.push_back(tree.left(n));
            }
            b.lo += mn;
            b.hi += mx;
            if (mx - mn > widest_range) {
                widest_range = mx - mn;
                b.widest_tree = static_cast<int>(d.tree_offset + t);
            }
        }
        return b;
    }

    /** The ranks of the values in [lo, hi] of d's feature, in the same form
     * as FpMap::transform(FeatId, const Interval&). */
    IntervalFp ranks(const DerivedFeatureFp& d, FloatT lo, FloatT hi) const {
        // FpMap::transform(f, v) is the rank of v: the number of thresholds
        // of f that are <= v. hi is included, so the exclusive upper rank is
        // one more than its rank, or unbounded past the last threshold.
        size_t rhi = static_cast<size_t>(fpmap_->transform(d.feat_id, hi)) + 1;
        FpT hi_fp = rhi > fpmap_->splits_[d.feat_id].size()
            ? Limits<FpT>::max : static_cast<FpT>(rhi);
        return {fpmap_->transform(d.feat_id, lo), hi_fp};
    }

    static IntervalFp interval(const FlatBoxFp& box, FeatId f) {
        return static_cast<size_t>(f) < box.size() ? box[f] : IntervalFp();
    }

    static bool reads(const std::vector<FeatId>& inputs, FeatId f) {
        return std::binary_search(inputs.begin(), inputs.end(), f);
    }

    void check_size(const FlatBoxFp& box) const {
        if (box.size() < num_features_)
            throw std::logic_error("DerivedFeatures: flatbox too small");
    }

    void mark_dirty(FeatId f) {
        if (!dirty_[f]) {
            dirty_[f] = 1;
            dirty_list_.push_back(f);
        }
    }

    void clear_dirty() {
        for (FeatId f : dirty_list_)
            dirty_[f] = 0;
        dirty_list_.clear();
    }

    bool reads_dirty(const DerivedFeatureFp& d) const {
        for (FeatId f : d.inputs)
            if (dirty_[f])
                return true;
        return false;
    }

    /** The interval of d's feature in `box` intersected with d's bound;
     * nothing if that is empty. */
    std::optional<IntervalFp> bounded(const DerivedFeatureFp& d,
                                      const FlatBoxFp& box) {
        Bound b = bound(d, box);
        IntervalFp r = ranks(d, b.lo, b.hi);
        const IntervalFp& ival = box[d.feat_id];
        FpT lo = std::max(ival.lo, r.lo);
        FpT hi = std::min(ival.hi, r.hi);
        if (lo >= hi)
            return std::nullopt;
        return IntervalFp(lo, hi);
    }
};

} // namespace veritas

#endif // VERITAS_DERIVED_FEATURES_HPP
