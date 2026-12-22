/**
 * \file fp.hpp
 *
 * Fixed precision.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
*/

#ifndef VERITAS_FP_HPP
#define VERITAS_FP_HPP

#include "basics.hpp"
#include "box.hpp"
#include "interval.hpp"
#include "tree.hpp"
#include "addtree.hpp"
#include <algorithm>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace veritas {

class FpMap {
public:
    using Id = int;
    using Map = std::vector<std::vector<FloatT>>;

    Map splits_; // FeatId -> {sorted split values}
    bool finalized_;

public:
    FpMap() : splits_{}, finalized_{true} {}

    inline void add(const AddTree& at) {
        for (size_t i = 0; i < at.size(); ++i)
            add(at[i]);
    }

    inline void add(const Tree& t) { add(t, t.root()); }

    inline void add(const LtSplit& s) { add(s.feat_id, s.split_value); }

    inline void add(const Tree& t, NodeId id) {
        if (t.is_internal(id)) {
            add(t.get_split(id));
            add(t, t.left(id));
            add(t, t.right(id));
        }
    }

    inline void add(BoxRef box) {
        for (const IntervalPair& pair : box)
            add(pair);
    }

    inline void add(FlatBox box) {
        for (int feat_id = 0; feat_id < static_cast<int>(box.size()); ++feat_id)
            add(feat_id, box[feat_id]);
    }

    inline void add(const IntervalPair& pair) {
        add(pair.feat_id, pair.interval);
    }

    inline void add(FeatId feat_id, Interval ival) {
        if (!ival.lo_is_unbound()) add(feat_id, ival.lo);
        if (!ival.hi_is_unbound()) add(feat_id, ival.hi);
    }

    inline void add(FeatId fid, FloatT value) {
        if (fid < 0)
            throw std::runtime_error("invalid feat_id < 0");
        while (splits_.size() < static_cast<size_t>(fid)+1)
            splits_.emplace_back(); // new empty vector
        splits_[fid].push_back(value);
        finalized_ = false;
    }

    inline void finalize() {
        // Sort and remove duplicates
        for (auto& v : splits_) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());

            // `transform(FeatId, const Interval&)` computes an exclusive
            // upper-bound rank as `hi_rank + 1`, so ranks up to
            // `v.size() + 1` must fit in FpT without overflowing -- hence
            // `- 1` here rather than allowing `v.size() == Limits<FpT>::max`.
            if (v.size() > static_cast<size_t>(Limits<FpT>::max) - 1) {
                throw std::runtime_error("FpMap: too many distinct split values for one feature");
            }
        }
        finalized_ = true;
    }

    inline void ensure_finalized() const {
        if (!finalized_)
            throw std::runtime_error("FpMap not finalized");
    }

    /**
     * The sorted split values of a feature. A feature that was never added
     * (no split and no finite prune-box bound on it, e.g. a prune box entry
     * `Interval()` past the last feature the trees use) has none, as a
     * feature that was added without values.
     */
    inline const std::vector<FloatT>& feature_splits(FeatId id) const {
        static const std::vector<FloatT> none;
        if (id < 0)
            throw std::runtime_error("invalid feat_id < 0");
        if (static_cast<size_t>(id) >= splits_.size())
            return none;
        return splits_[static_cast<size_t>(id)];
    }

    // invariant: tree.eval(val) == tree_fp.eval(transform(val))
    inline FpT transform(FeatId feat_id, FloatT val) const {
        ensure_finalized();

        const auto& vs = feature_splits(feat_id);
        auto it = std::lower_bound(vs.begin(), vs.end(), val,
                                   std::less_equal<FloatT>());
        // it might be == end()!
        FpT x = static_cast<FpT>(it - vs.begin());
        return x;
    }

    inline FpT transform(const LtSplit& s) const {
        return transform(s.feat_id, s.split_value);
    }

    //inline IntervalFp interval(FeatId feat_id, FloatT val) const {
    //    FpT valfp = transform(feat_id, val);
    //    return {valfp, valfp+1};
    //}

    inline IntervalFp transform(FeatId id, const Interval& ival) const {
        ensure_finalized();

        const auto& vs = feature_splits(id);
        auto it_lo = std::lower_bound(vs.begin(), vs.end(), ival.lo,
                                      std::less_equal<FloatT>());
        auto it_hi = std::upper_bound(it_lo, vs.end(), ival.hi,
                                      std::less_equal<FloatT>());


        FpT lo = static_cast<FpT>(it_lo - vs.begin());
        FpT hi = static_cast<FpT>(it_hi - vs.begin()) + 1;

        // If ival.lo is smaller than any split, then the interval is
        // unconstrained to the left
        if (lo == 0)
            lo = Limits<FpT>::min;

        // If ival.hi is larger than any split, then the interval is
        // unconstrained to the right
        if (hi > static_cast<FpT>(vs.size()))
            hi = Limits<FpT>::max;

        IntervalFp ivalfp{lo, hi};
        return ivalfp;
    }

    /** Convert the tree to a TreeFp with the same node ids. */
    inline TreeFp transform(const Tree& t) const {
        TreeFp tfp = t.copy_structure<TreeFp>(t.num_leaf_values(),
            [this](const LtSplit& s) { return LtSplitFp{s.feat_id, transform(s)}; });
        for (NodeId id : t.get_leaf_ids())
            for (int i = 0; i < t.num_leaf_values(); ++i)
                tfp.leaf_value(id, i) = t.leaf_value(id, i);
        return tfp;
    }

    inline AddTreeFp transform(const AddTree& at) const {
        AddTreeFp atfp(at.num_leaf_values(), at.get_type());
        for (int i = 0; i < at.num_leaf_values(); ++i)
            atfp.base_score(i) = at.base_score(i);
        for (size_t i = 0; i < at.size(); ++i)
            atfp.add_tree(transform(at[i]));
        return atfp;
    }

    inline FloatT itransform(FeatId id, FpT valfp) const {
        if (valfp <= 0)
            return Limits<FloatT>::min;
        const auto& vs = feature_splits(id);
        if (valfp > static_cast<FpT>(vs.size()))
            return Limits<FloatT>::max;
        return vs[valfp-1];
    }

    inline Interval itransform(FeatId id, const IntervalFp& ivalfp) const {
        return {itransform(id, ivalfp.lo), itransform(id, ivalfp.hi)};
    }

    inline void print() const {
        FeatId id = 0;
        for (const auto& vs : splits_) {
            std::cout << "FeatId" << id++ << ": ";
            for (FloatT v : vs)
                std::cout << v << ' ';
            std::cout << "\n";
        }
    }

}; // class FpMap

} // namespace veritas

#endif // VERITAS_FP_HPP
