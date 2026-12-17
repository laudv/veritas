/**
 * \file heuristic_incremental.hpp
 *
 * IncrementalOutputHeuristic, which scores a child incrementally from its
 * parent. See heuristic.hpp for the heuristic interface.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
 */

#ifndef VERITAS_HEURISTIC_INCREMENTAL_HPP
#define VERITAS_HEURISTIC_INCREMENTAL_HPP

#include "addtree.hpp"
#include "basics.hpp"
#include "block_store.hpp"
#include "box_workspace.hpp"
#include "heuristic.hpp"
#include "interval.hpp"
#include "leafiter.hpp"
#include "search.hpp" // Config

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace veritas {

/** OutputState plus, per tree, the rank of its best reachable leaf in the
 * tree's best-first sorted leaves (see IncrementalOutputHeuristic). The best
 * leaves are stored by SearchImpl (search.cpp), see
 * IncrementalOutputHeuristic::payload. */
template <typename LeafRank>
struct IncrementalOutputState : OutputState {
    // the best leaves, one per tree
    typename BlockStore<LeafRank>::Ref payload{};
    /** -1, or for a residual of partial expansion, the main tree it is
     * expanded on again (see IncrementalOutputHeuristic::expand_partial). */
    int residual_tree = -1;
};

/**
 * Computes the same bounds as BasicOutputHeuristic, but stores per tree only
 * its best leaf: the rank k of its best reachable leaf among the tree's
 * leaves sorted best-first (according to OpenIsWorse). All leaves before k
 * are unreachable, leaf k is reachable, so leaf k's value is the tree's
 * bound. The reachable set itself is not stored.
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
 *   gscore, and its best leaf is set to RESOLVED.
 *
 * gscore is summed in the order in which trees are resolved, not in tree
 * order as in BasicOutputHeuristic, and a child's hscore is its parent's
 * updated by the changed bounds (see score_child), so the scores can differ
 * from Basic's in the last bits. States whose bounds tie exactly in Basic
 * may then be popped in another order.
 *
 * The best leaves are the heuristic's per-state payload: score_root and
 * score_child fill `payload()`, and SearchImpl stores it next to the
 * state's box, under the same `Config::max_memory` budget.
 *
 * Derived features (see heuristic.hpp): the engine propagates the child's
 * box before score_child, so the propagated derived-feature intervals are
 * in `box.changes()`, and the main trees whose thresholds on a derived
 * feature they crossed are updated like for any other refinement.
 * Realizability is the engine's: expansion_tree returns -1 when all main
 * trees are resolved.
 *
 * LeafRank is uint8_t or uint16_t; Config::get_search picks the smallest
 * that fits the largest tree (see `max_num_leaves`).
 */
template <typename OpenIsWorse, typename FocalIsWorse, typename LeafRank>
struct IncrementalOutputHeuristic {
    using State = IncrementalOutputState<LeafRank>;
    using OpenIsWorseT = OpenIsWorse;
    using FocalIsWorseT = FocalIsWorse;
    using SelfT = IncrementalOutputHeuristic<OpenIsWorse, FocalIsWorse, LeafRank>;
    using Payload = LeafRank;

    static_assert(std::is_unsigned_v<LeafRank>);
    static constexpr LeafRank RESOLVED = std::numeric_limits<LeafRank>::max();

    /** Ranks 0..RESOLVED-1 are valid best leaves. */
    static constexpr size_t max_num_leaves = RESOLVED;

    OutputStateOpenIsWorse<OpenIsWorseT> open_isworse;
    FocalIsWorseT focal_isworse;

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
     * - `best_leaves` holds the best leaves of the state last scored
     *   (score_root or score_child); `payload()` returns them.
     * - `affected` is all zeros and `affected_trees` is empty between
     *   score_child calls: they mark the trees to update for one child.
     */
    struct Scratch {
        std::vector<LeafRank> best_leaves; // one per tree
        std::vector<uint8_t> affected; // one per tree
        std::vector<uint32_t> affected_trees;
    } scratch_;

    LeafIter<TreeFp> leafiter_; // used by expansion_score

    /** See Config::expansion_tree_choice. */
    const ExpansionTreeChoice expansion_tree_choice;

    explicit IncrementalOutputHeuristic(ExpansionTreeChoice choice)
        : open_isworse{}
        , focal_isworse{}
        , leafiter_{}
        , expansion_tree_choice{choice}
    {}

    static std::shared_ptr<SelfT> create(const Config& conf,
                                         const AddTree& /*at*/) {
        return std::make_shared<SelfT>(conf.expansion_tree_choice);
    }

    /**
     * The best leaves of the state last scored (score_root or score_child).
     * SearchImpl stores them in `state.payload` when it keeps the state.
     */
    std::span<const LeafRank> payload() const { return scratch_.best_leaves; }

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
                throw std::runtime_error("IncrementalOutputHeuristic: too many leaves");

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

        scratch_.best_leaves.resize(trees_.size());
        scratch_.affected.assign(trees_.size(), 0);
    }

    /** Index of first entry of feature f with rank >= r. */
    size_t rank_offset(FeatId f, size_t r) const {
        size_t b = rank_offset_begin_[f];
        size_t n = (f+1 < static_cast<FeatId>(rank_offset_begin_.size())
                ? rank_offset_begin_[f+1] : rank_offsets_.size()) - b;
        return rank_offsets_[b + std::min(r, n - 1)];
    }

    /** Mark the trees of the internal nodes entries_[begin, end). */
    void mark_affected(size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            uint32_t tree = entries_[k].tree;
            if (!scratch_.affected[tree]) {
                scratch_.affected[tree] = 1;
                scratch_.affected_trees.push_back(tree);
            }
        }
    }

    /** Mark the trees with a split threshold crossed by the box shrinking
     * from `from` to `to` on feature f. */
    void mark_affected_trees(FeatId f, IntervalFp from, IntervalFp to) {
        if (f >= static_cast<FeatId>(num_features()))
            return; // no tree splits on f
        size_t from_lo = from.lo, to_lo = to.lo, from_hi = from.hi, to_hi = to.hi;
        if (to_lo > from_lo) // left unreachable for r in (from_lo, to_lo]
            mark_affected(rank_offset(f, from_lo + 1),
                          rank_offset(f, to_lo + 1));
        if (to_hi < from_hi) // right unreachable for r in [to_hi, from_hi)
            mark_affected(rank_offset(f, to_hi), rank_offset(f, from_hi));
    }

    // `flatbox` has an interval for every feature (see the file doc), so
    // the leaf tests below index it without a bounds check: they run in the
    // innermost loop of skip_unreachable_leaves.

    bool leaf_overlaps(size_t leaf, const FlatBoxFp& flatbox) const {
        for (const IntervalPairFp& p : sorted_leaf_box(leaf))
            if (!flatbox[p.feat_id].overlaps(p.interval))
                return false;
        return true;
    }

    bool leaf_contains(size_t leaf, const FlatBoxFp& flatbox) const {
        for (const IntervalPairFp& p : sorted_leaf_box(leaf)) {
            const IntervalFp& d = flatbox[p.feat_id];
            if (d.lo < p.interval.lo || d.hi > p.interval.hi)
                return false;
        }
        return true;
    }

    /**
     * Move unresolved tree i's best leaf in scratch_.best_leaves past the
     * leaves that do not overlap `flatbox`. If the new best leaf contains
     * `flatbox`, the tree is resolved: add the leaf's value to
     * state.gscore. False if no leaf overlaps.
     */
    bool skip_unreachable_leaves(size_t i, const FlatBoxFp& flatbox,
                                 State& state) {
        const TreeInfo& info = trees_[i];
        size_t k = scratch_.best_leaves[i];
        for (; k < info.num_leaves; ++k)
            if (leaf_overlaps(info.leaf_offset + k, flatbox))
                break;
        if (k == info.num_leaves) // empty box, should not happen
            return false;
        if (leaf_contains(info.leaf_offset + k, flatbox)) {
            state.gscore += values_[info.leaf_offset + k];
            state.fscore += 1; // deeper solution first
            scratch_.best_leaves[i] = RESOLVED;
        } else {
            scratch_.best_leaves[i] = static_cast<LeafRank>(k);
        }
        return true;
    }

    /**
     * The unresolved main tree with the largest score of
     * `expansion_tree_choice` (the first in tree order on ties), or -1 if all
     * are resolved; a residual's `residual_tree`. Called when the state is
     * popped, with its flat box.
     */
    int expansion_tree(const AddTreeFp& at, const State& state,
                       const FlatBoxFp& flatbox) {
        if (state.residual_tree != -1)
            return state.residual_tree;
        FloatT largest = -std::numeric_limits<FloatT>::infinity();
        int best_tree = -1;
        for (size_t i = 0; i < trees_.size(); ++i) {
            LeafRank p = state.payload.begin[i];
            if (p == RESOLVED)
                continue;
            FloatT score = expansion_score(at[i], trees_[i], p, flatbox,
                                           largest);
            if (score > largest) {
                largest = score;
                best_tree = static_cast<int>(i);
            }
        }
        return best_tree;
    }

    /**
     * The score of an unresolved tree with best leaf `k`, see "Choice of the
     * main tree" in heuristic.hpp. The second best leaf is the next leaf
     * after k, in sorted order, that overlaps `flatbox`. The mean needs all
     * reachable leaves: a LeafIter skips unreachable subtrees, which a scan of
     * the sorted leaves cannot.
     *
     * Only a score larger than `largest`, the largest score of the trees
     * before this one, matters. The gap and the mean drop are at most the
     * distance from leaf k to the tree's worst leaf, reachable or not, which
     * needs no search for leaves. If that shows that the score is not larger,
     * the rest of the work is skipped and -infinity returned.
     */
    FloatT expansion_score(const TreeFp& tree, const TreeInfo& info, size_t k,
                           const FlatBoxFp& flatbox, FloatT largest) {
        constexpr FloatT SKIP = -std::numeric_limits<FloatT>::infinity();
        const FloatT *values = values_.data() + info.leaf_offset;
        FloatT best = values[k];
        if (expansion_tree_choice == ExpansionTreeChoice::BEST_LEAF)
            return open_isworse(0.0, 1.0) ? best : -best;

        bool times_mean
            = expansion_tree_choice == ExpansionTreeChoice::GAP_TIMES_MEAN;
        FloatT max_drop = std::abs(best - values[info.num_leaves - 1]);
        if ((times_mean ? max_drop * max_drop : max_drop) <= largest)
            return SKIP;

        size_t j = k + 1;
        while (j < info.num_leaves
                && !leaf_overlaps(info.leaf_offset + j, flatbox))
            ++j;
        if (j == info.num_leaves) // an unresolved tree has >= 2 leaves
            throw std::logic_error("expansion_score: no second leaf");
        FloatT gap = std::abs(best - values[j]);
        if (!times_mean)
            return gap;
        if (gap * max_drop <= largest)
            return SKIP;

        // As in BasicOutputHeuristic::update_scores, in the same order
        FloatT sum = 0.0;
        int num_leaves = 0;
        leafiter_.use_flatbox(flatbox);
        leafiter_.setup_tree(tree);
        for (NodeId n = leafiter_.next(); n != -1; n = leafiter_.next()) {
            sum += tree.leaf_value(n, 0);
            ++num_leaves;
        }
        return gap * std::abs(best - sum / num_leaves);
    }

    void prepare(const AddTreeFp& at) { build_tables(at); }

    /** From-scratch computation of the root's best leaves and scores: hscore
     * is the sum of the unresolved trees' bounds, in tree order. Children
     * are scored incrementally, see score_child. */
    bool score_root(const AddTreeFp& at, const FlatBoxFp& flatbox,
                    State& state) {
        std::fill(scratch_.best_leaves.begin(), scratch_.best_leaves.end(),
                  LeafRank{0});
        state.gscore = at.base_score(0);
        state.fscore = 0;
        for (size_t i = 0; i < trees_.size(); ++i)
            if (!skip_unreachable_leaves(i, flatbox, state))
                return false;
        state.hscore = 0.0;
        for (size_t i = 0; i < trees_.size(); ++i) {
            LeafRank p = scratch_.best_leaves[i];
            if (p != RESOLVED)
                state.hscore += values_[trees_[i].leaf_offset + p];
        }
        return true;
    }

    /** Leaf `leaf`'s index into values_ (and leaf_box_begin_). */
    size_t leaf_index(ExpansionLeaf leaf) const {
        return node_leaf_[trees_[static_cast<size_t>(leaf.tree)].node_offset
                          + static_cast<size_t>(leaf.node)];
    }

    /** The box of the leaf with index `leaf` into values_, see leaf_boxes_. */
    std::span<const IntervalPairFp> sorted_leaf_box(size_t leaf) const {
        return {leaf_boxes_.data() + leaf_box_begin_[leaf],
                leaf_boxes_.data() + leaf_box_begin_[leaf+1]};
    }

    /** The precomputed box of `leaf` (one interval per feature), used by the
     * engine instead of the leaf's root path. */
    std::span<const IntervalPairFp> leaf_box(ExpansionLeaf leaf) const {
        return sorted_leaf_box(leaf_index(leaf));
    }

    /**
     * Early cutoff: the bounds of the other trees can only get worse in a
     * child, so the open score of the child of leaf j of the expansion tree
     * is at best `parent.open_score() - v_k + v_j`, with v_k the expansion
     * tree's bound in the parent.
     */
    FloatT child_bound(const State& parent, ExpansionLeaf leaf) const {
        size_t tree = static_cast<size_t>(leaf.tree);
        FloatT vk = values_[trees_[tree].leaf_offset + parent.payload.begin[tree]];
        return (parent.open_score() - vk) + values_[leaf_index(leaf)];
    }

    /**
     * Partial expansion (Config::partial_expansion). Let T be the expanded
     * tree and k its best leaf in `parent`. Only the children of the best
     * overlapping leaves of T, those with value v_k, are generated, in
     * sorted order. They are found by scanning T's sorted leaves from k up
     * to the next overlapping leaf k' with a worse value. The parent is then
     * put back on open as a residual state: the same box, with T's best
     * leaf at k'. Every best leaf excludes the leaves before it, so the
     * residual is the parent minus the children generated so far, and its
     * open score is parent_open - v_k + v_k'.
     *
     * The residual reuses the parent: the same stored box and payload, with
     * T's best leaf overwritten in place. After its expansion, the popped
     * parent is the payload's single owner (its children store their own),
     * so a residual uses no store memory. Its hscore is updated in O(1).
     *
     * The residual's expansion tree stays T (`residual_tree`), although T's
     * bound is now worse: its box still includes T's excluded leaves, so
     * the other trees keep the parent's (looser) bounds, and expanding it
     * on another tree would split a box with excluded regions into
     * fragments, many of them empty. Expanding T again generates T's next
     * children with their own boxes.
     *
     * A residual's scan starts where its parent's stopped, so over all
     * re-expansions of a state, each leaf of T is scanned once. When the
     * residual or the next child would be ignored, so would be all later
     * children: the expansion stops (early cutoff).
     */
    template <typename Sink>
    void expand_partial(const State& parent, int expansion_tree,
                        const BoxWorkspace& box, Sink& sink) {
        size_t tree = static_cast<size_t>(expansion_tree);
        const TreeInfo& info = trees_[tree];
        FloatT vk = values_[info.leaf_offset + parent.payload.begin[tree]];
        FloatT other_bound = parent.open_score() - vk;

        size_t k = parent.payload.begin[tree];
        for (; k < info.num_leaves; ++k) {
            size_t leaf = info.leaf_offset + k;
            if (!leaf_overlaps(leaf, box.parent()))
                continue;
            if (values_[leaf] != vk)
                break; // the residual's best leaf k'
            if (sink.cut_off_if_worse(other_bound + vk))
                return;
            sink.child(parent,
                       ExpansionLeaf{expansion_tree, leaf_node_[leaf]},
                       sorted_leaf_box(leaf));
        }

        if (k == info.num_leaves) // no leaf left: the parent is done
            return;
        if (sink.cut_off_if_worse(other_bound + values_[info.leaf_offset + k]))
            return;

        State residual = parent;
        residual.hscore = parent.hscore - vk + values_[info.leaf_offset + k];
        residual.residual_tree = expansion_tree;
        sink.payload_data(parent)[tree] = static_cast<LeafRank>(k);
        sink.requeue(std::move(residual));
    }

    /**
     * Incremental scoring: the child starts from the parent's best leaves and
     * scores, with the main expansion tree resolved to `leaf` (none for a
     * leaf of a derived-feature tree). Only the trees with a split threshold
     * crossed by the child's refinements (`box.changes()`) are updated, on
     * the child's flat box. False if such a tree has no overlapping leaf
     * left.
     *
     * hscore is updated by the change of each changed tree's bound
     * (`h = parent.h - old + new`, or `- old` for a resolved tree), so a
     * child costs O(affected trees), not O(T). It rounds differently from
     * the tree-order sum of score_root (and of BasicOutputHeuristic); when
     * all trees are resolved, hscore is set to exactly 0, so that a
     * solution's open score is its gscore.
     */
    bool score_child(const AddTreeFp& /*at*/, const State& parent,
                     ExpansionLeaf leaf, const BoxWorkspace& box,
                     State& state) {
        resolve_expansion_leaf(parent, leaf, state);
        for (const Refinement& r : box.changes())
            mark_affected_trees(r.feat_id, r.from, r.to);
        bool ok = update_affected_trees(box.child(), state);
        clear_affected();
        if (!ok)
            return false;
        if (all_resolved(state))
            state.hscore = 0.0;
        return true;
    }

    /** Start the child from its parent's best leaves and scores, with the
     * main expansion tree resolved to `leaf` (none if `leaf.tree` == -1). */
    void resolve_expansion_leaf(const State& parent, ExpansionLeaf leaf,
                                State& state) {
        std::copy(parent.payload.begin, parent.payload.end,
                  scratch_.best_leaves.begin());
        state.gscore = parent.gscore;
        state.hscore = parent.hscore;
        state.fscore = parent.fscore;
        if (leaf.tree >= 0) {
            size_t tree = static_cast<size_t>(leaf.tree);
            state.gscore += values_[leaf_index(leaf)];
            state.hscore -= values_[trees_[tree].leaf_offset
                                    + scratch_.best_leaves[tree]];
            state.fscore += 1; // deeper solution first
            scratch_.best_leaves[tree] = RESOLVED;
        }
    }

    /** Skip the unreachable leaves of the affected trees on `flatbox`,
     * updating hscore by the change of their bounds. False if a tree has no
     * overlapping leaf left. */
    bool update_affected_trees(const FlatBoxFp& flatbox, State& state) {
        for (uint32_t t : scratch_.affected_trees) {
            LeafRank old = scratch_.best_leaves[t];
            if (old == RESOLVED)
                continue;
            if (!skip_unreachable_leaves(t, flatbox, state))
                return false;
            LeafRank p = scratch_.best_leaves[t];
            size_t offset = trees_[t].leaf_offset;
            if (p == RESOLVED)
                state.hscore -= values_[offset + old];
            else if (p != old)
                state.hscore += values_[offset + p] - values_[offset + old];
        }
        return true;
    }

    /** fscore counts the resolved trees (see skip_unreachable_leaves). */
    bool all_resolved(const State& state) const {
        return state.fscore == static_cast<FloatT>(trees_.size());
    }

    void clear_affected() {
        for (uint32_t t : scratch_.affected_trees)
            scratch_.affected[t] = 0;
        scratch_.affected_trees.clear();
    }
};

template <typename LeafRank>
using MaxIncrementalOutputHeuristic = IncrementalOutputHeuristic<LessIsWorse, LessIsWorse, LeafRank>;
template <typename LeafRank>
using MinIncrementalOutputHeuristic = IncrementalOutputHeuristic<GreaterIsWorse, LessIsWorse, LeafRank>;

} // namespace veritas

#endif // VERITAS_HEURISTIC_INCREMENTAL_HPP
