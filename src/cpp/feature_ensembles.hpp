/**
 * \file feature_ensembles.hpp
 *
 * Feature-engineering (FE) ensembles: secondary ensembles whose outputs are
 * features of the main ensemble. FE ensemble E_i defines the engineered
 * feature `e_i = E_i(x)`, the raw sum of its base score and leaf values
 * (AddTree::eval). The main ensemble M may split on the e_i, and the search
 * optimizes `M(x, E_1(x), ...)`. E_i may read other engineered features e_j,
 * as long as no feature depends on itself.
 *
 * A search state's box constrains the input features and the e_i. It stands
 * for the inputs x in the box whose engineered features E_i(x) lie in the
 * box's interval I_i of e_i.
 *
 * - Propagation: the outputs of E_i on the box lie in [lo_i, hi_i], with
 *   lo_i (hi_i) the base score plus the sum of the smallest (largest)
 *   reachable leaf value of each tree. Intersecting I_i with [lo_i, hi_i]
 *   removes no input x, and tightens the bounds of the main trees that split
 *   on e_i. An empty interval means the box contains no input x.
 * - Realizability: when [lo_i, hi_i] lies inside I_i for every i, in
 *   topological order, every input x in the box has E_i(x) in I_i, so the box
 *   is not empty. A state whose main trees are all resolved is a solution
 *   only if its box is realizable; otherwise it is split on a tree of an FE
 *   ensemble (see branch_tree).
 *
 * The bounds are summed in the order of AddTree::eval (the base score, then
 * the trees in order). Rounding is monotone, so E_i(x) lies in
 * [lo_i, hi_i] exactly.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_FEATURE_ENSEMBLES_HPP
#define VERITAS_FEATURE_ENSEMBLES_HPP

#include "addtree.hpp"
#include "basics.hpp"
#include "box.hpp"
#include "fp.hpp"
#include "interval.hpp"
#include "tree.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace veritas {

/** A feature-engineering ensemble: feature `feat_id` is `at.eval(x)`. */
struct FeatureEnsemble {
    AddTree at;
    FeatId feat_id;
};

class FeatureEnsembles {
public:
    struct Ensemble {
        AddTreeFp at;
        FeatId feat_id;
        std::vector<FeatId> inputs; // the features its trees split on, sorted
        size_t tree_offset; // the global index of its first tree
    };

private:
    // In topological order: an ensemble comes after the ensembles whose
    // features it reads.
    std::vector<Ensemble> ens_;
    // Global tree index -> (index into ens_, tree index).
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
    /** No FE ensembles. */
    FeatureEnsembles() = default;

    /**
     * `fpmap` must contain the thresholds of the ensembles in `fes`, and
     * outlive this object. An ensemble whose feature has no thresholds is
     * dropped: nothing reads it. Throws if an ensemble has more than one
     * leaf value, if two ensembles define the same feature, or if a feature
     * depends on itself.
     */
    FeatureEnsembles(const std::vector<FeatureEnsemble>& fes,
                     const FpMap& fpmap)
        : fpmap_{&fpmap} {
        size_t n = fes.size();
        std::vector<std::vector<FeatId>> inputs(n);
        for (size_t i = 0; i < n; ++i) {
            if (fes[i].at.num_leaf_values() != 1)
                throw std::runtime_error(
                    "FeatureEnsemble: only one leaf value is supported");
            if (fes[i].feat_id < 0)
                throw std::runtime_error("FeatureEnsemble: feat_id < 0");
            for (size_t j = 0; j < i; ++j)
                if (fes[j].feat_id == fes[i].feat_id)
                    throw std::runtime_error(
                        "FeatureEnsemble: two ensembles define feature "
                        + std::to_string(fes[i].feat_id));
            for (const auto& [f, values] : fes[i].at.get_splits())
                inputs[i].push_back(f);
            std::sort(inputs[i].begin(), inputs[i].end());
        }

        // Kahn's algorithm: i can go once every ensemble it reads is placed.
        std::vector<size_t> order;
        std::vector<uint8_t> placed(n, 0);
        while (order.size() < n) {
            size_t before = order.size();
            for (size_t i = 0; i < n; ++i) {
                if (placed[i]) continue;
                bool ready = true;
                for (size_t j = 0; j < n && ready; ++j)
                    if (!placed[j] && reads(inputs[i], fes[j].feat_id))
                        ready = false;
                if (ready) {
                    placed[i] = 1;
                    order.push_back(i);
                }
            }
            if (order.size() == before)
                throw std::runtime_error(
                    "FeatureEnsemble: an engineered feature depends on itself");
        }

        for (size_t i : order) {
            FeatId f = fes[i].feat_id;
            if (static_cast<size_t>(f) >= fpmap.splits_.size()
                    || fpmap.splits_[f].empty())
                continue; // nothing reads e_i
            Ensemble e{fpmap.transform(fes[i].at), f, inputs[i],
                       trees_.size()};
            for (size_t t = 0; t < e.at.size(); ++t)
                trees_.push_back({ens_.size(), t});
            num_features_ = std::max(num_features_, static_cast<size_t>(f) + 1);
            for (FeatId g : e.inputs)
                num_features_ = std::max(num_features_,
                                         static_cast<size_t>(g) + 1);
            ens_.push_back(std::move(e));
        }
        dirty_.assign(num_features_, 0);
    }

    bool empty() const { return ens_.empty(); }

    /** One more than the largest feature an FE ensemble reads or defines.
     * The flatboxes passed to propagate have at least this size. */
    size_t num_features() const { return num_features_; }

    size_t num_trees() const { return trees_.size(); }

    /** Tree `g` in the global numbering of all FE trees. */
    const TreeFp& tree(size_t g) const {
        return ens_[trees_[g].first].at[trees_[g].second];
    }

    const std::vector<Ensemble>& ensembles() const { return ens_; }

    /**
     * Intersect the e_i intervals of `child` with the bounds of the FE
     * ensembles. `child` is `parent` refined by the constraints
     * [cbegin, cend); `parent` was propagated. Only the ensembles that read
     * a feature that changed are recomputed, in topological order: for the
     * others, the parent's interval of e_i already lies inside the bound.
     * Appends one constraint to `extra` (cleared first) per e_i interval
     * that changed. False if an interval became empty: then `child` is only
     * partly refined, and `extra` lists the intervals that changed.
     */
    bool propagate(const FlatBoxFp& parent, FlatBoxFp& child,
                   const LeafConstraint *cbegin, const LeafConstraint *cend,
                   std::vector<LeafConstraint>& extra) {
        extra.clear();
        check_size(parent);
        check_size(child);
        for (const LeafConstraint *c = cbegin; c != cend; ++c) {
            size_t f = static_cast<size_t>(c->feat_id);
            if (f < num_features_ && child[f] != parent[f])
                mark_dirty(c->feat_id);
        }
        bool feasible = true;
        if (!dirty_list_.empty()) {
            for (const Ensemble& e : ens_) {
                if (!reads_dirty(e))
                    continue;
                if (!refine(e, child, extra)) {
                    feasible = false;
                    break;
                }
            }
        }
        clear_dirty();
        return feasible;
    }

    /** Propagate every ensemble on `box`, see propagate. False if an
     * interval became empty. */
    bool propagate_all(FlatBoxFp& box) {
        check_size(box);
        std::vector<LeafConstraint> changed; // not needed by the caller
        bool feasible = true;
        for (const Ensemble& e : ens_) {
            if (!refine(e, box, changed)) {
                feasible = false;
                break;
            }
        }
        clear_dirty();
        return feasible;
    }

    /**
     * -1 if `box` is realizable (see the file doc). Otherwise the global
     * index of the FE tree to split on: the tree with the widest range of
     * reachable leaf values of the first ensemble, in topological order,
     * whose bound does not lie inside its interval. Splitting upstream first
     * tightens the inputs of the ensembles downstream. `box` was propagated.
     */
    int branch_tree(const FlatBoxFp& box) {
        for (const Ensemble& e : ens_) {
            Bound b = bound(e, box);
            IntervalFp r = ranks(e, b.lo, b.hi);
            IntervalFp d = interval(box, e.feat_id);
            if (d.lo <= r.lo && r.hi <= d.hi)
                continue;
            // A bound outside a propagated interval is not a single value,
            // so some tree has leaves with different values.
            if (b.widest_tree == -1)
                throw std::logic_error("branch_tree: no tree to split on");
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

    /** The bound [lo, hi] of the outputs of `e` on `box`. */
    Bound bound(const Ensemble& e, const FlatBoxFp& box) {
        Bound b{e.at.base_score(0), e.at.base_score(0), -1};
        FloatT widest_range = 0.0;
        for (size_t t = 0; t < e.at.size(); ++t) {
            const TreeFp& tree = e.at[t];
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
                IntervalFp d = interval(box, s.feat_id);
                if (d.hi > s.split_value) // as in LeafIter::next
                    stack_.push_back(tree.right(n));
                if (d.lo < s.split_value)
                    stack_.push_back(tree.left(n));
            }
            b.lo += mn;
            b.hi += mx;
            if (mx - mn > widest_range) {
                widest_range = mx - mn;
                b.widest_tree = static_cast<int>(e.tree_offset + t);
            }
        }
        return b;
    }

    /** The ranks of the values in [lo, hi] of e's feature, in the same form
     * as FpMap::transform(FeatId, const Interval&). */
    IntervalFp ranks(const Ensemble& e, FloatT lo, FloatT hi) const {
        // FpMap::transform(f, v) is the rank of v: the number of thresholds
        // of f that are <= v. hi is included, so the exclusive upper rank is
        // one more than its rank, or unbounded past the last threshold.
        size_t rhi = static_cast<size_t>(fpmap_->transform(e.feat_id, hi)) + 1;
        FpT hi_fp = rhi > fpmap_->splits_[e.feat_id].size()
            ? Limits<FpT>::max : static_cast<FpT>(rhi);
        return {fpmap_->transform(e.feat_id, lo), hi_fp};
    }

    static IntervalFp interval(const FlatBoxFp& box, FeatId f) {
        return static_cast<size_t>(f) < box.size() ? box[f] : IntervalFp();
    }

    static bool reads(const std::vector<FeatId>& inputs, FeatId f) {
        return std::binary_search(inputs.begin(), inputs.end(), f);
    }

    void check_size(const FlatBoxFp& box) const {
        if (box.size() < num_features_)
            throw std::logic_error("FeatureEnsembles: flatbox too small");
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

    bool reads_dirty(const Ensemble& e) const {
        for (FeatId f : e.inputs)
            if (dirty_[f])
                return true;
        return false;
    }

    /** Intersect the interval of e's feature in `box` with e's bound. If it
     * changed, mark the feature dirty and append it to `extra`. False if the
     * interval became empty; `box` is then unchanged. */
    bool refine(const Ensemble& e, FlatBoxFp& box,
                std::vector<LeafConstraint>& extra) {
        Bound b = bound(e, box);
        IntervalFp r = ranks(e, b.lo, b.hi);
        IntervalFp& d = box[e.feat_id];
        FpT new_lo = std::max(d.lo, r.lo);
        FpT new_hi = std::min(d.hi, r.hi);
        if (new_lo >= new_hi)
            return false;
        if (new_lo != d.lo || new_hi != d.hi) {
            d = IntervalFp(new_lo, new_hi);
            mark_dirty(e.feat_id);
            extra.push_back({e.feat_id, d});
        }
        return true;
    }
};

} // namespace veritas

#endif // VERITAS_FEATURE_ENSEMBLES_HPP
