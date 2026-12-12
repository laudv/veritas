/**
 * \file box_workspace.hpp
 *
 * The boxes of one state expansion, as flat boxes in Fp ranks.
 *
 * Expanding a state generates one child per leaf of the expansion tree that
 * overlaps the state's box. Every child's box is the parent's box refined by
 * the intervals of its leaf (and, with feature ensembles, by the bounds of
 * the engineered features that FeatureEnsembles::propagate derives from
 * them). A BoxWorkspace holds the parent's flat box and one child flat box:
 * the child is refined for one child at a time, scored, and restored to the
 * parent before the next child. The refinements are recorded (`changes()`), so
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

#include <span>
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
     * which they were made: one per `refine` that narrowed the child's
     * interval (a feature can appear more than once, with `to` the interval
     * after that refine). For a child, these are first the intervals of its
     * leaf (`apply`), then the engineered-feature intervals that
     * FeatureEnsembles::propagate narrowed. `from` is always the parent's
     * interval. Valid until the next refine, apply or restore.
     */
    std::span<const Refinement> changes() const { return changes_; }

    /**
     * Intersect the child's interval of feature `feat_id` with `ival`, which
     * must overlap it. Recorded in `changes()` if the interval narrowed;
     * returns whether it did.
     */
    bool refine(FeatId feat_id, IntervalFp ival) {
        IntervalFp& d = child_[feat_id];
        IntervalFp refined = d.intersect(ival);
        if (refined == d)
            return false;
        d = refined;
        changes_.push_back({feat_id, parent_[feat_id], d});
        return true;
    }

    /** Refine the child by each of `ivals`, in order. */
    void apply(std::span<const IntervalPairFp> ivals) {
        for (const IntervalPairFp& p : ivals)
            refine(p.feat_id, p.interval);
    }

    /** Undo the refinements: the child equals the parent again. */
    void restore() {
        for (const Refinement& r : changes_)
            child_[r.feat_id] = parent_[r.feat_id];
        changes_.clear();
    }
};

} // namespace veritas

#endif // VERITAS_BOX_WORKSPACE_HPP
