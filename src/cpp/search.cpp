/**
 * \file search.cpp
 *
 * The search engine. Search (search.hpp) is the public interface, in
 * float values; SearchImpl<H> runs the search for heuristic H
 * (heuristic.hpp), chosen at run time by visit_heuristic. The engine works
 * in Fp ranks: Search::Search maps the ensemble, the prune box and the
 * derived features with an FpMap.
 *
 * One step (step_):
 *
 *     pop_from_focal_          best focal score in the focal band of open
 *     load_box_                its flat box (prune box ∩ box) → box_
 *     expansion_tree_          the heuristic's expansion_tree, or a
 *                              derived-feature tree if all main trees are
 *                              resolved and the box is not realizable
 *     -1?                      solution: push_solution_
 *     otherwise expand_:
 *       for each leaf of the expansion tree that overlaps the box (LeafIter),
 *       or the heuristic's expand_partial:
 *         [child_bound]        early cutoff (sink.cut_off_if_worse)
 *         ExpansionSink::child:
 *           box_.apply         the leaf's box or root path
 *           derived_.propagate derived-feature bounds; empty →
 *                              num_derived_infeasible
 *           score_child        the heuristic: scores
 *           keep_state_        valid, scored, not ignored
 *           store_child_       box (from box_.changes()), payload → open
 *           box_.restore
 *     stop checks              optimal, number of solutions, bound
 *
 * init_ does the same for the root: prepare, load_box_, score_root on the
 * prune box, keep_state_, store its payload, push to open. An infeasible
 * prune box (derived-feature bounds) gives no root.
 *
 * Copyright 2023 DTAI Research Group - KU Leuven.
 * License: Apache License 2.0
 * Author: Laurens Devos
*/

#include "search.hpp"
#include "addtree.hpp"
#include "basics.hpp"
#include "block_store.hpp"
#include "box.hpp"
#include "box_workspace.hpp"
#include "derived_features.hpp"
#include "heuristic_basic.hpp"
#include "heuristic_incremental.hpp"
#include "leafiter.hpp"
#include "tree.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace veritas {

std::ostream& operator<<(std::ostream& strm, StopReason r)
{
#define VER_STOP_REASON_CASE(name) case StopReason::name: \
    strm << #name; \
    break;

    switch (r) {
        VER_STOP_REASON_CASE(NONE)
        VER_STOP_REASON_CASE(NO_MORE_OPEN)
        VER_STOP_REASON_CASE(NUM_SOLUTIONS_EXCEEDED)
        VER_STOP_REASON_CASE(NUM_NEW_SOLUTIONS_EXCEEDED)
        VER_STOP_REASON_CASE(OPTIMAL)
        VER_STOP_REASON_CASE(ATLEAST_BOUND_BETTER_THAN)
        VER_STOP_REASON_CASE(OUT_OF_TIME)
        VER_STOP_REASON_CASE(OUT_OF_MEMORY)
    }

    return strm;
#undef VER_STOP_REASON_CASE
}

/**
 * Append the splits on the root-to-leaf path of `leaf_id` to `path`, one
 * interval per split (a feature may occur several times). The engine reuses
 * one `path` buffer for all leaves, hence the output parameter.
 */
static void append_root_path(const TreeFp& t, NodeId leaf_id,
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

/**
 * Throw if a leaf value or base score of `at` is not finite: the bounds of
 * the search would be infinite or NaN.
 */
static void check_finite(const AddTree& at, const char *what) {
    for (int c = 0; c < at.num_leaf_values(); ++c)
        if (!std::isfinite(at.base_score(c)))
            throw std::invalid_argument(std::string(what)
                    + ": base score is not finite");
    for (size_t m = 0; m < at.size(); ++m) {
        const Tree& t = at[m];
        for (NodeId n = 0; static_cast<size_t>(n) < t.num_nodes(); ++n) {
            if (!t.is_leaf(n))
                continue;
            for (int c = 0; c < t.num_leaf_values(); ++c)
                if (!std::isfinite(t.leaf_value(n, c)))
                    throw std::invalid_argument(std::string(what)
                            + ": tree " + std::to_string(m)
                            + " has a leaf value that is not finite");
        }
    }
}

template <typename State>
struct SolutionImpl {
    State state;
    double time;

    SolutionImpl(State&& s, double t) : state(std::move(s)), time(t) {}
};

/**
 * `H::Payload` if heuristic H stores data per state (see
 * IncrementalOutputHeuristic::payload), void otherwise.
 */
template <typename H, typename = void>
struct heuristic_payload { using type = void; };

template <typename H>
struct heuristic_payload<H, std::void_t<typename H::Payload>> {
    using type = typename H::Payload;
};

template <typename Heuristic>
class SearchImpl : public Search {
private:
    using State = typename Heuristic::State;
    using OpenIsWorseT = typename Heuristic::OpenIsWorseT;
    using FocalIsWorseT = typename Heuristic::FocalIsWorseT;
    using Payload = typename heuristic_payload<Heuristic>::type;
    static constexpr bool HAS_PAYLOAD = !std::is_void_v<Payload>;
    struct ExpansionSink;

public:
    // The optional heuristic members that expand_ uses, see heuristic.hpp
    // (checked for the incremental heuristics below visit_heuristic)
    static constexpr bool HAS_CHILD_BOUND = requires(
            const Heuristic& h, const State& s, ExpansionLeaf l) {
        h.child_bound(s, l);
    };
    static constexpr bool HAS_LEAF_BOX = requires(
            const Heuristic& h, ExpansionLeaf l) {
        h.leaf_box(l);
    };
    static constexpr bool HAS_EXPANSION_TREE_CHOICE = requires(
            const Heuristic& h) {
        h.expansion_tree_choice;
    };
    static constexpr bool HAS_EXPAND_PARTIAL = requires(
            Heuristic& h, const State& s, int tree, const BoxWorkspace& b,
            ExpansionSink& sink) {
        h.expand_partial(s, tree, b, sink);
    };

private:

    // The heuristic's per-state data, stored next to the boxes in `store_`
    // and under the same `config.max_memory` budget. Empty and never used if
    // the heuristic has no payload.
    BlockStore<std::conditional_t<HAS_PAYLOAD, Payload, char>> payload_store_;

    std::vector<State> open_;
    std::vector<size_t> focal_;
    // Best first up to `num_sorted_solutions_`, newer solutions are appended
    // unsorted until sorted_solutions_() merges them in.
    mutable std::vector<SolutionImpl<State>> solutions_;
    mutable size_t num_sorted_solutions_;
    mutable size_t best_solution_; // index into solutions_, valid if non-empty
    mutable LeafIter<TreeFp> leafiter_;
    BoxFp::BufT boxbuf_; // buffer to construct box of new state

    // The expansion of one state, see expand_
    // builds the parent's flat box, iterates the leaves of the expansion tree
    LeafIter<TreeFp> expand_iter_;
    BoxWorkspace box_; // the parent's and the child's flat box
    std::vector<IntervalPairFp> path_; // the root path of a leaf
    // box_ has an interval for every feature of the main trees and of the
    // derived features
    size_t num_box_features_;

    bool is_oom_;

public:
    std::shared_ptr<Heuristic> heuristic;

    SearchImpl(const Config& config, std::shared_ptr<Heuristic> h,
            const AddTree& at, const FlatBox& prune_box,
            const std::vector<DerivedFeature>& derived)
        : Search(config, at, prune_box, derived)
        , payload_store_{HAS_PAYLOAD ? config.memory_min_block_size : 0}
        , open_{}
        , focal_{}
        , solutions_{}
        , num_sorted_solutions_{0}
        , best_solution_{0}
        , leafiter_{}
        , boxbuf_{}
        , expand_iter_{}
        , box_{}
        , path_{}
        , num_box_features_{0}
        , is_oom_{false}
        , heuristic{std::move(h)}
    {
        if (config.max_memory < get_allocated_memory_())
            throw std::runtime_error("max_memory too low");
        if (config.partial_expansion && !HAS_EXPAND_PARTIAL)
            throw std::runtime_error(
                "partial_expansion needs MAX/MIN_INCREMENTAL_OUTPUT");
        if (config.expansion_tree_choice != ExpansionTreeChoice::GAP_TIMES_MEAN
                && !HAS_EXPANSION_TREE_CHOICE)
            throw std::runtime_error(
                "expansion_tree_choice needs MAX/MIN_INCREMENTAL_OUTPUT");
        init_();
    }

  public: // virtual Search methods

    size_t get_used_memory() const override {
        return Search::get_used_memory() + payload_store_.get_used_mem_size();
    }

    StopReason step() override {
        return step_(); // call the non-virtual step_
    }

    StopReason steps(size_t num_steps) override {
        size_t num_sols_at_start = num_solutions();
        return steps_(num_steps, num_sols_at_start);
    }

    StopReason step_for(double num_seconds, size_t num_steps) override {
        double start = time_since_start();
        size_t num_sols_at_start = num_solutions();

        while (true) {
            // a reason of the last steps (e.g. OUT_OF_MEMORY) takes
            // precedence over OUT_OF_TIME
            StopReason reason = steps_(num_steps, num_sols_at_start);
            if (reason != StopReason::NONE)
                return reason;
            double dur = time_since_start() - start;
            if (dur >= num_seconds)
                return StopReason::OUT_OF_TIME;
        }
    }

    size_t num_open() const override {
        return open_.size();
    }

    bool is_optimal() const override {
        return !solutions_.empty() &&
               (open_.empty() ||
                heuristic->open_isworse(open_[0], best_solution_state_()));
    }

    size_t num_solutions() const override {
        return solutions_.size();
    }

    Solution get_solution(size_t solution_index) const override {
        const auto& sol = sorted_solutions_().at(solution_index);

        Box::BufT buf;

        // Start from the prune_box...
        int sz = static_cast<int>(prune_box_.size());
        for (NodeId fid = 0; fid < sz; ++fid) {
            const auto& ival = prune_box_[fid];
            if (!ival.is_everything()) {
                buf.emplace_back(fid, fpmap_.itransform(fid, ival));
            }
        }

        // ... and then combine with the state's box
        Box box{buf};
        for (auto&&[fid, ival] : sol.state.box)
            box.refine_box(fid, fpmap_.itransform(fid, ival));

        return {
            std::move(buf),
            sol.state.open_score(),
            sol.time
        };
    }

    std::vector<NodeId> get_solution_nodes(size_t solution_index) const override {
        const auto& sol = sorted_solutions_().at(solution_index);
        std::vector<NodeId> nodes;
        for (const TreeFp& tree : atfp_) {
            leafiter_.setup(tree, sol.state.box, prune_box_);
            NodeId leaf_id = leafiter_.next();
            if (leafiter_.next() != -1)
                throw std::runtime_error("no unique output for box");
            nodes.push_back(leaf_id);
        }
        return nodes;
    }

    Bounds current_bounds() const override {
        Bounds b(heuristic->open_isworse);
        if (open_.size() > 0) {
            b.top_of_open = open_.front().open_score();
            b.best = b.top_of_open;
        }
        if (num_solutions() > 0) {
            // best solution so far
            b.atleast = best_solution_state_().open_score();
            if (is_optimal())
                b.best = b.atleast;
        }
        return b;
    }

private:
    size_t get_allocated_memory_() const {
        return store_.get_mem_size() + payload_store_.get_mem_size();
    }

    size_t get_remaining_unallocated_memory_() const {
#if VERITAS_SANITY_CHECKS
        if (config.max_memory < get_allocated_memory_())
            throw std::runtime_error("max memory underflow");
#endif
        return config.max_memory - get_allocated_memory_();
    }

    /** Store the heuristic's payload for `state`, see heuristic_payload. */
    void store_payload_(State& state) {
        if constexpr (HAS_PAYLOAD) {
            state.payload = payload_store_.store(
                    heuristic->payload(), get_remaining_unallocated_memory_());
        }
    }

    void init_() {
        heuristic->prepare(atfp_);
        num_box_features_ = std::max(
                static_cast<size_t>(atfp_.get_maximum_feat_id()) + 1,
                derived_.num_features());
        if (prune_box_infeasible_) {
            ++stats.num_derived_infeasible;
            return;
        }
        State initial_state;
        load_box_(initial_state);
        bool success = heuristic->score_root(atfp_, box_.parent(),
                                             initial_state);
        if (keep_state_(initial_state, success)) {
            store_payload_(initial_state);
            push_to_open_(std::move(initial_state));
        }
    }

    StopReason step_() {
        if (is_oom_)
            throw std::runtime_error(
                "Cannot continue, previous StopReason was OUT_OF_MEMORY.");
        if (open_.empty())
            return StopReason::NO_MORE_OPEN;

        ++stats.num_steps;

        State state = pop_from_focal_();
        load_box_(state);
        int tree = expansion_tree_(state);

        if (tree == -1) { // no tree left to expand on, see heuristic.hpp
            push_solution_(std::move(state));

        } else {
            try {
                expand_(state, tree);
            } catch (const BlockStoreOOM&) {
                /*
                 * This leaves Veritas in an invalid state because some state
                 * expansions might not have been added to the open list. We
                 * can't really recover from this, so the next call to step_
                 * should lead to an exception.
                 */
                is_oom_ = true;

                return StopReason::OUT_OF_MEMORY;
            }
        }

        if (config.stop_when_optimal && is_optimal()) {
            return StopReason::OPTIMAL;
        }
        if (num_solutions() >= config.stop_when_num_solutions_exceeds) {
            return StopReason::NUM_SOLUTIONS_EXCEEDED;
        }
        if (num_solutions() > 0 && heuristic->open_isworse(
                config.stop_when_atleast_bound_better_than,
                best_solution_state_().open_score())) {
            return StopReason::ATLEAST_BOUND_BETTER_THAN;
        }

        return StopReason::NONE;
    }

    StopReason steps_(size_t num_steps, size_t num_sols_at_start) {
        StopReason reason = StopReason::NONE;
        for (size_t i = 0; i < num_steps; ++i) {
            reason = step_();

            if (reason != StopReason::NONE)
                return reason;

            if (num_sols_at_start +
                    config.stop_when_num_new_solutions_exceeds
                    <= num_solutions()) {
                return StopReason::NUM_NEW_SOLUTIONS_EXCEEDED;
            }
        }
        return reason;
    }

    /**
     * Load the flat box of `state`, the prune box intersected with its box,
     * into box_ as the parent, with an interval for each of the
     * num_box_features_ features (see the file doc of heuristic.hpp).
     */
    void load_box_(const State& state) {
        expand_iter_.clear(); // an exception may have left it mid-iteration
        expand_iter_.setup_flatbox(state.box, prune_box_);
        box_.load(expand_iter_.flatbox, num_box_features_);
    }

    /**
     * The tree to expand the popped `state` on, its box loaded in box_: the
     * heuristic's expansion_tree, or, if all main trees are resolved (-1)
     * and the box is not realizable, the derived-feature tree that
     * DerivedFeatures::expansion_tree picks, numbered `at.size() + g`. -1:
     * the state is a solution (see "Expansion tree" in heuristic.hpp).
     */
    int expansion_tree_(const State& state) {
        int tree = heuristic->expansion_tree(atfp_, state, box_.parent());
        if (tree != -1 || derived_.empty())
            return tree;
        int g = derived_.expansion_tree(box_.parent());
        return g < 0 ? -1 : static_cast<int>(atfp_.size()) + g;
    }

    /**
     * Generate the children of `parent`, whose flat box is loaded in box_
     * (see "Expansion" in heuristic.hpp): one child per leaf of the expansion
     * tree `tree` (see expansion_tree_) that overlaps the parent's flat box,
     * in LeafIter order. A leaf of a main tree resolves that tree
     * (ExpansionLeaf::tree); a leaf of a derived-feature tree resolves none.
     * The child's box is the parent's box refined by the leaf's box if the
     * heuristic has it precomputed (leaf_box, main trees only), and by the
     * leaf's root path otherwise.
     *
     * Early cutoff: for a main tree, a heuristic with child_bound bounds a
     * child's open score before it is scored; a child whose bound would be
     * ignored is skipped. The leaf values of a derived-feature tree are not
     * bounds on the output, so those trees have no cutoff.
     *
     * With Config::partial_expansion, a heuristic with expand_partial
     * expands main trees instead.
     *
     * Iterating the leaves that overlap the box with a LeafIter visits only
     * the subtrees that overlap it, and gives every heuristic the same
     * child order: open breaks ties by insertion order, so heuristics with
     * the same bounds search identically (see compare_lockstep in
     * test_search.cpp).
     */
    void expand_(const State& parent, int tree) {
        ExpansionSink sink{*this};

        size_t s = static_cast<size_t>(tree);
        bool is_main = s < atfp_.size();
        if constexpr (HAS_EXPAND_PARTIAL) {
            if (is_main && config.partial_expansion) {
                heuristic->expand_partial(parent, tree, box_, sink);
                return;
            }
        }

        const TreeFp& t = is_main ? atfp_[s] : derived_.tree(s - atfp_.size());
        int leaf_tree = is_main ? tree : -1; // see ExpansionLeaf
        expand_iter_.setup_tree(t);
        for (NodeId n = expand_iter_.next(); n != -1; n = expand_iter_.next()) {
            ExpansionLeaf leaf{leaf_tree, n};
            if constexpr (HAS_CHILD_BOUND) {
                if (is_main && sink.cut_off_if_worse(
                        heuristic->child_bound(parent, leaf)))
                    continue;
            }
            if constexpr (HAS_LEAF_BOX) {
                if (is_main) {
                    sink.child(parent, leaf, heuristic->leaf_box(leaf));
                    continue;
                }
            }
            path_.clear();
            append_root_path(t, n, path_);
            sink.child(parent, leaf, path_);
        }
    }

    /**
     * Generates the children of a state, for expand_ and a heuristic's
     * expand_partial (see heuristic.hpp).
     */
    struct ExpansionSink {
        SearchImpl& search;

        /**
         * The child of `parent` whose box is the parent's box refined by
         * `ivals`, the box or root path of `leaf`: refine box_'s child,
         * propagate the derived-feature bounds, score it with the heuristic,
         * push it to open if it is kept, and restore box_. Only a kept child
         * stores its box, made from box_.changes(), and the heuristic's
         * payload.
         */
        void child(const State& parent, ExpansionLeaf leaf,
                   std::span<const IntervalPairFp> ivals) {
            BoxWorkspace& box = search.box_;
            box.apply(ivals);
            if (!search.derived_.propagate(box)) {
                ++search.stats.num_derived_infeasible;
            } else {
                State child;
                bool success = search.heuristic->score_child(
                        search.atfp_, parent, leaf, box, child);
                if (search.keep_state_(child, success))
                    search.store_child_(parent, std::move(child));
            }
            box.restore();
        }

        /**
         * Put a partially expanded state back on open. Its box and payload
         * are its parent's, already stored.
         */
        void requeue(State&& state) {
            if (search.keep_state_(state, true))
                search.push_to_open_(std::move(state));
        }

        /**
         * Write access to the stored payload of `state`. Only for a state
         * that is the payload's single owner: a popped state, whose children
         * store their own payloads (see BlockStore::mutable_data).
         */
        auto *payload_data(const State& state) {
            return search.payload_store_.mutable_data(state.payload);
        }

        /**
         * True if a child whose open score is at best `bound` would be
         * ignored (see Config::ignore_state_when_worse_than); it is then
         * counted as ignored and cut off, and need not be constructed.
         */
        bool cut_off_if_worse(FloatT bound) {
            if (!search.heuristic->open_isworse(
                    bound, search.config.ignore_state_when_worse_than))
                return false;
            ++search.stats.num_states_ignored;
            ++search.stats.num_states_cut_off;
            return true;
        }
    };

    /**
     * Store the box of a kept child, the parent's box refined by
     * box_.changes(), and the heuristic's payload, and push the child to
     * open. May throw BlockStoreOOM.
     */
    void store_child_(const State& parent, State&& child) {
        boxbuf_.clear();
        std::copy(parent.box.begin(), parent.box.end(),
                  std::back_inserter(boxbuf_));
        BoxFp box{boxbuf_};
        for (const Refinement& r : box_.changes())
            box.refine_box(r.feat_id, r.to);

        auto ref = store_.store(boxbuf_, get_remaining_unallocated_memory_());
        child.box = BoxRefFp(ref.begin, ref.end);
        store_payload_(child);
        push_to_open_(std::move(child));
    }

    State pop_from_open_() {
        return pop_from_heap_(open_, heuristic->open_isworse);
    }

    void push_to_open_(State&& state) {
        push_to_heap_(open_, std::move(state), heuristic->open_isworse);
    }

    /**
     * Whether a `scored` state goes to open: false if scoring failed or if
     * the state is worse than Config::ignore_state_when_worse_than, both
     * counted in `stats`. Scoring is checked first: a failed scoring may
     * leave the state's scores unset. The open score of a scored state is
     * finite: the leaf values and base scores are (see check_finite).
     */
    bool keep_state_(const State& state, bool scored) {
#ifdef VERITAS_SANITY_CHECKS
        if (scored && !std::isfinite(state.open_score()))
            throw std::logic_error("open score is not finite");
#endif
        if (!scored) {
            ++stats.num_heuristic_rejects;
        } else if (heuristic->open_isworse(
                   state.open_score(),
                   config.ignore_state_when_worse_than)) {
            ++stats.num_states_ignored;
        } else {
            return true;
        }
        return false;
    }


    // J. Pearl and J. H. Kim, "Studies in Semi-Admissible Heuristics," in
    // IEEE Transactions on Pattern Analysis and Machine Intelligence, vol.
    // PAMI-4, no. 4, pp. 392-399, July 1982, doi:
    // 10.1109/TPAMI.1982.4767270.
    State pop_from_focal_() {
        if (config.focal_delta == 0.0 && config.focal_eps == 1.0)
            return pop_from_open_();
        if (config.max_focal_size <= 1)
            return pop_from_open_();

        auto focal_cmp = [this](size_t i, size_t j) -> bool {
            const State& a = open_[i];
            const State& b = open_[j];

            // We _do_ sort by open_score
            // The point is to visit the states in `open_` with open_scores that
            // are better than `orelax`. Out of the visited states, we pick the
            // one state with the best focal_score.
            return heuristic->open_isworse(a.open_score(), b.open_score());
        };

        FloatT oscore = open_.front().open_score();
        FloatT relaxation = config.focal_delta > 0.0
            ? config.focal_delta
            : std::abs(oscore) * (1.0 - config.focal_eps);
        FloatT orelax = heuristic->open_isworse.relax_open_score(
            oscore, relaxation);
        size_t i_best = 0;

        // `focal_` is the frontier of a best-first traversal of the states
        // in `open_` that are better than `orelax`; the focal list is the
        // set of visited states, at most `max_focal_size` of them. (The
        // frontier grows by at most one per visit, so capping its size
        // instead would not bound the number of visits.)
        size_t num_visited = 0;
        focal_.clear();
        focal_.push_back(0);
        while (!focal_.empty()) {
            size_t i = pop_from_heap_(focal_, focal_cmp);
            const State& state = open_[i];
            ++num_visited;

            // keep the old index if equal, earlier ones will have better
            // open_scores
            if (heuristic->focal_isworse(open_[i_best].focal_score(),
                                         state.focal_score())) {
                i_best = i;
            }

            if (num_visited >= config.max_focal_size)
                break;

            for (size_t child : {2*i+1, 2*i+2}) {
                if (child >= open_.size()) continue;

                FloatT oscore_child = open_[child].open_score();

                // Only push when the child state's open_score is better than
                // the relaxed score `orelax`
                if (heuristic->open_isworse(orelax, oscore_child))
                    push_to_heap_(focal_, std::move(child), focal_cmp);
            }
        }

        stats.num_focal_visits += num_visited;

        return pop_index_heap_(open_, i_best, heuristic->open_isworse);
    }

    template <typename T, typename CmpT>
    void push_to_heap_(std::vector<T>& heap, T&& s, const CmpT& cmp) {
        heap.push_back(std::move(s));
        std::push_heap(heap.begin(), heap.end(), cmp);
    }

    template <typename T, typename CmpT>
    T pop_from_heap_(std::vector<T>& heap, const CmpT& cmp) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        T s = heap.back();
        heap.pop_back();
        return s;
    }

    /**
     * max-heap with less-than comparison, i.e.,
     * cmp(a, b) == True <=> a must be lower in the heap than b
     */
    template <typename T, typename Cmp>
    T pop_index_heap_(std::vector<T>& heap, size_t index, Cmp cmp) {
        if (index == 0)
            return pop_from_heap_(heap, cmp);

        // The last element: removing it keeps the heap property. Heapifying
        // would read heap[index], which is past the end after the pop_back.
        if (index == heap.size() - 1) {
            T s = std::move(heap.back());
            heap.pop_back();
            return s;
        }

        std::swap(heap.back(), heap[index]);
        T s = heap.back();
        heap.pop_back();

        // heapify up
        for (size_t i = index; i != 0;) {
            size_t parent = (i-1)/2;
            if (!cmp(heap[parent], heap[i])) // parent lteq than i
                break; // heap prop satisfied
            std::swap(heap[i], heap[parent]);
            i = parent;
        }

        // heapify down:
        // https://courses.cs.duke.edu/spring05/cps130/lectures/littman.lectures/lect08/node16.html
        for (size_t i = index;;) {
            size_t left = i*2 + 1;
            size_t right = i*2 + 2;
            bool has_left = left < heap.size();
            bool has_right = right < heap.size();

            if ((!has_left || !cmp(heap[i], heap[left]))
                    && (!has_right || !cmp(heap[i], heap[right])))
                break;

            size_t larger = left;
            if (has_right && !cmp(heap[right], heap[left]))
                larger = right;

            std::swap(heap[larger], heap[i]);
            i = larger;
        }
        
        return s;
    }

    void push_solution_(State&& state) {
        solutions_.emplace_back(
            std::move(state),
            time_since_start()
        );

        const State& sol_state = solutions_.back().state;

        // Ties keep the older solution first, as a stable sort does.
        size_t i = solutions_.size()-1;
        if (i == 0 || heuristic->open_isworse(best_solution_state_(), sol_state))
            best_solution_ = i;
        if (num_sorted_solutions_ == i && (i == 0 || !heuristic->open_isworse(
                    solutions_[i-1].state, sol_state)))
            num_sorted_solutions_ = i+1; // still sorted
    }

    const State& best_solution_state_() const {
        return solutions_[best_solution_].state;
    }

    /** The solutions, best first. Sorts lazily, see `solutions_`. */
    const std::vector<SolutionImpl<State>>& sorted_solutions_() const {
        if (num_sorted_solutions_ < solutions_.size()) {
            auto better = [this](const auto& s0, const auto& s1) {
                return heuristic->open_isworse(s1.state, s0.state);
            };
            auto mid = solutions_.begin()
                + static_cast<std::ptrdiff_t>(num_sorted_solutions_);
            std::stable_sort(mid, solutions_.end(), better);
            std::inplace_merge(solutions_.begin(), mid, solutions_.end(), better);
            num_sorted_solutions_ = solutions_.size();
            best_solution_ = 0;
        }
        return solutions_;
    }

}; // class SearchImpl






template <typename H>
static void config_set_defaults(Config& c) {
    using OpenIsWorse = typename H::OpenIsWorseT;
    using OrdLim = OrdLimit<FloatT, OpenIsWorse>;

    OpenIsWorse cmp;
    c.ignore_state_when_worse_than = OrdLim::worst(cmp);
    c.stop_when_atleast_bound_better_than = OrdLim::best(cmp);
    c.multi_ignore_state_when_class0_worse_than = OrdLim::worst(cmp);
}

namespace {

// Tags the concrete heuristic type for a HeuristicType so it can be passed
// to a generic lambda (auto tag -> typename decltype(tag)::type). This is
// the single place mapping HeuristicType to its heuristic class -- adding a
// new heuristic means adding one enum value (search.hpp), one case here,
// and one pybind value (bindings/search.cpp).
template <typename H> struct HeuristicTag { using type = H; };

size_t max_num_leaves(const AddTree& at) {
    size_t m = 0;
    for (const Tree& t : at)
        m = std::max(m, t.num_leaves());
    return m;
}

/**
 * Some heuristics have variants that depend on the AddTree: the
 * IncrementalOutputHeuristic uses 8-bit leaf ranks (LeafRank) when all trees
 * are small enough.
 * Without an AddTree (`at == nullptr`), the widest variant is used.
 */
template <typename F>
static auto visit_heuristic(HeuristicType h, F&& f, const AddTree *at = nullptr) {
    bool small_trees = at != nullptr && max_num_leaves(*at)
        <= MaxIncrementalOutputHeuristic<uint8_t>::max_num_leaves;
    switch (h) {
    case HeuristicType::MAX_OUTPUT:
        return f(HeuristicTag<MaxBasicOutputHeuristic>{});
    case HeuristicType::MIN_OUTPUT:
        return f(HeuristicTag<MinBasicOutputHeuristic>{});
    case HeuristicType::MAX_INCREMENTAL_OUTPUT:
        if (small_trees)
            return f(HeuristicTag<MaxIncrementalOutputHeuristic<uint8_t>>{});
        return f(HeuristicTag<MaxIncrementalOutputHeuristic<uint16_t>>{});
    case HeuristicType::MIN_INCREMENTAL_OUTPUT:
        if (small_trees)
            return f(HeuristicTag<MinIncrementalOutputHeuristic<uint8_t>>{});
        return f(HeuristicTag<MinIncrementalOutputHeuristic<uint16_t>>{});
    case HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF:
        return f(HeuristicTag<MaxMaxMultiOutputHeuristic>{});
    }
    throw std::runtime_error("invalid HeuristicType");
}

/*
 * The incremental heuristics provide every optional heuristic member (see
 * heuristic.hpp). A member whose name or signature no longer matches the
 * engine's requires check silently drops out of the expansion: the results
 * stay the same, only the search gets slower. These asserts make that a
 * compile error.
 */
template <typename H>
constexpr bool uses_all_optional_members = SearchImpl<H>::HAS_CHILD_BOUND
    && SearchImpl<H>::HAS_LEAF_BOX && SearchImpl<H>::HAS_EXPAND_PARTIAL;
static_assert(uses_all_optional_members<MaxIncrementalOutputHeuristic<uint8_t>>);
static_assert(uses_all_optional_members<MaxIncrementalOutputHeuristic<uint16_t>>);
static_assert(uses_all_optional_members<MinIncrementalOutputHeuristic<uint8_t>>);
static_assert(uses_all_optional_members<MinIncrementalOutputHeuristic<uint16_t>>);

} // anonymous namespace

Config::Config(HeuristicType h)
    : heuristic(h)
    , ignore_state_when_worse_than(0.0)
    , stop_when_atleast_bound_better_than(0.0)
    , multi_ignore_state_when_class0_worse_than(0.0) {

    visit_heuristic(heuristic, [this](auto tag) {
        config_set_defaults<typename decltype(tag)::type>(*this);
    });
}

std::shared_ptr<Search>
Config::get_search(const AddTree& at, const FlatBox& prune_box) const {
    return get_search(at, prune_box, {});
}

std::shared_ptr<Search>
Config::get_search(const AddTree& at, const FlatBox& prune_box,
                   const std::vector<DerivedFeature>& derived) const {
    return visit_heuristic(heuristic, [this, &at, &prune_box, &derived](auto tag)
            -> std::shared_ptr<Search> {
        using H = typename decltype(tag)::type;
        auto h = H::create(*this, at);
        return std::make_shared<SearchImpl<H>>(*this, std::move(h), at,
                                               prune_box, derived);
    }, &at);
}

// Search constructor
Search::Search(const Config& config, const AddTree& at, const FlatBox& prune_box,
               const std::vector<DerivedFeature>& derived)
    : config{config}
    , stats{}
    , at_{at.neutralize_negative_leaf_values()}
    , atfp_{1, AddTreeType::REGR} // placeholder, replaced in constructor
    , fpmap_{}
    , start_time_{time_clock::now()}
    , store_{config.memory_min_block_size}
    , prune_box_{}
    , derived_{}
    , prune_box_infeasible_{false}
{
    if (config.max_memory < store_.get_mem_size())
        throw std::runtime_error("max_memory too low: "
                + std::to_string(config.max_memory) + " < "
                + std::to_string(store_.get_mem_size()) + " bytes");
    if (!(config.focal_delta >= 0.0))
        throw std::runtime_error("focal_delta must be >= 0");
    check_finite(at, "the ensemble");
    for (const DerivedFeature& d : derived)
        check_finite(d.at, "a derived feature");

    // One rank space for the main ensemble, the derived features' ensembles
    // and the prune box: the main ensemble's splits on a derived feature and
    // the bounds of its ensemble are compared in it.
    fpmap_.add(at_);
    for (const DerivedFeature& d : derived)
        fpmap_.add(d.at);
    fpmap_.add(prune_box);
    fpmap_.finalize();
    atfp_ = fpmap_.transform(at_);

    // Convert prune_box to fixed precision
    int feat_id = 0;
    for (const Interval& ival : prune_box) {
        prune_box_.push_back(fpmap_.transform(feat_id++, ival));
    }

    // The root's box is empty and the prune box applies to every state, so
    // the derived-feature bounds of the root are propagated into the prune
    // box.
    derived_ = DerivedFeatures(derived, fpmap_);
    if (!derived_.empty()) {
        if (prune_box_.size() < derived_.num_features())
            prune_box_.resize(derived_.num_features(), IntervalFp());
        prune_box_infeasible_ = !derived_.propagate_all(prune_box_);
    }
}


// Helper methods in abstract class Search
double Search::time_since_start() const {
    time_point now = time_clock::now();
    auto cnt = std::chrono::duration_cast<std::chrono::microseconds>(
            now-start_time_).count();
    return static_cast<double>(cnt) * 1e-6;
}

size_t Search::get_used_memory() const {
    return store_.get_used_mem_size();
}

const AddTree&
Search::get_addtree() const {
    return at_;
}

std::ostream& operator<<(std::ostream& s, const Bounds& bounds) {
    return s << "Bounds("
        << "atleast=" << bounds.atleast
        << ", best=" << bounds.best
        << ", top=" << bounds.top_of_open << ')';
}

std::ostream& operator<<(std::ostream& s, const Solution& sol) {
    BoxRef box{sol.box.begin(), sol.box.end()};
    return s << "Solution(" << box << ", output=" << sol.output << ')';
}

} // namespace veritas
