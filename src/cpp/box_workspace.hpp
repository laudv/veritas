/**
 * \file box_workspace.hpp
 *
 * The boxes of one state expansion, as flat boxes in Fp ranks.
 *
 * Expanding a state generates one child per leaf of the split tree that
 * overlaps the state's box. Every child's box is the parent's box refined by
 * the constraints of its leaf (and, with feature ensembles, by the bounds of
 * the engineered features that propagation derives from it). A
 * BoxWorkspace holds the parent's flat box and one child flat box: the child
 * is refined for one child at a time, scored, and restored to the parent
 * before the next child. The refinements are recorded (`changes()`), so
 * that
 *
 * - restoring the child only rewrites the features that changed;
 * - an incremental heuristic knows which features changed, and from which
 *   interval to which interval, without comparing the two flat boxes.
 *
 * Copyright 2026 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_BOX_WORKSPACE_HPP
#define VERITAS_BOX_WORKSPACE_HPP

#include "box.hpp"
#include "feature_ensembles.hpp"

#include <vector>

namespace veritas {

/** The child's interval of feature `feat_id` narrowed from `from` (the
 * parent's interval) to `to`. */
struct Refinement {
    FeatId feat_id;
    IntervalFp from;
    IntervalFp to;
};

class BoxWorkspace {
    FlatBoxFp parent_;
    FlatBoxFp child_; // equal to parent_ except at the features in changes_
    std::vector<Refinement> changes_;
    std::vector<LeafConstraint> propagated_;

public:
    /**
     * Make `flatbox` the parent, with at least `num_features` intervals
     * (features beyond its size are unconstrained). The child starts equal
     * to the parent, with no changes.
     */
    void load(const FlatBoxFp& flatbox, size_t num_features) {
        parent_ = flatbox;
        if (parent_.size() < num_features)
            parent_.resize(num_features, IntervalFp());
        child_ = parent_;
        changes_.clear();
    }

    const FlatBoxFp& parent() const { return parent_; }
    const FlatBoxFp& child() const { return child_; }

    /**
     * The refinements of the child since the last restore, in the order in
     * which they were made: one per constraint of `apply` that narrowed the
     * child's interval (a feature can appear more than once, with `to` the
     * interval after that constraint), then one per interval that
     * `propagate` changed. `from` is always the parent's interval.
     */
    const std::vector<Refinement>& changes() const { return changes_; }

    /** Refine the child by the constraints [cbegin, cend). */
    void apply(const LeafConstraint *cbegin, const LeafConstraint *cend) {
        for (const LeafConstraint *c = cbegin; c != cend; ++c) {
            IntervalFp& d = child_[c->feat_id];
            IntervalFp refined = d.intersect(c->ival);
            if (refined == d)
                continue;
            d = refined;
            changes_.push_back({c->feat_id, parent_[c->feat_id], d});
        }
    }

    /**
     * Intersect the child's engineered-feature intervals with the bounds of
     * the feature ensembles, after `apply(cbegin, cend)` (see
     * FeatureEnsembles::propagate). The intervals that changed are recorded
     * in `changes()` and in `propagated()`. False if an interval became
     * empty.
     */
    bool propagate(FeatureEnsembles& fes, const LeafConstraint *cbegin,
                   const LeafConstraint *cend) {
        propagated_.clear();
        if (fes.empty())
            return true;
        bool feasible = fes.propagate(parent_, child_, cbegin, cend,
                                      propagated_);
        for (const LeafConstraint& c : propagated_)
            changes_.push_back({c.feat_id, parent_[c.feat_id],
                                child_[c.feat_id]});
        return feasible;
    }

    /** The engineered-feature intervals that the last `propagate` changed,
     * as constraints. Valid until the next `propagate`. */
    const std::vector<LeafConstraint>& propagated() const {
        return propagated_;
    }

    /** Undo `apply` and `propagate`: the child equals the parent again. */
    void restore() {
        for (const Refinement& r : changes_)
            child_[r.feat_id] = parent_[r.feat_id];
        changes_.clear();
    }
};

} // namespace veritas

#endif // VERITAS_BOX_WORKSPACE_HPP
