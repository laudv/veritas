#include "addtree.hpp"
#include "basics.hpp"
#include "box.hpp"
#include "search.hpp"
#include "interval.hpp"
#include "json_io.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

using namespace veritas;

static AddTree get_simple_addtree1() {
    AddTree at(1, AddTreeType::REGR);
    at.base_score(0) = 2;
    {
        Tree& t = at.add_tree();
        t.split(t[""], {1, 5.0});
        t.leaf_value(t["l"], 0) = 0.0;
        t.leaf_value(t["r"], 0) = 2.0;
    }
    {
        Tree& t = at.add_tree();
        t.split(t[""], {1, 3.0});
        t.leaf_value(t["l"], 0) = 10.0;
        t.leaf_value(t["r"], 0) = -10.0;
    }
    return at;
}

static AddTree read_old_addtree(const char *x) {
    std::string fname("tests/models/xgb-img-");
    fname.append(x);
    fname.append(".json");
    std::ifstream f(fname);
    if (!f) { // from build/temp.linux... folder
        std::string fname2("../");
        fname2.append(fname);
        std::cout << "second try from " << fname2 << std::endl;
        f = std::ifstream(fname2);
    }
    if (!f) {
        throw std::runtime_error(fname);
    }
    AddTree at = addtree_from_oldjson(f);
    return at;
}

AddTree read_addtree(const char *x) {
    std::string fname("tests/models/");
    fname.append(x);
    std::ifstream f(fname);
    if (!f) { // from build/temp.linux... folder
        std::string fname2("../");
        fname2.append(fname);
        std::cout << "second try from " << fname2 << std::endl;
        f = std::ifstream(fname2);
    }
    if (!f) {
        throw std::runtime_error(fname);
    }
    AddTree at = addtree_from_json<AddTree>(f);
    return at;
}

int test_simple1_1() {
    AddTree at = get_simple_addtree1();

    std::cout << at[0] << std::endl;
    std::cout << at[1] << std::endl;

    Config config(HeuristicType::MAX_OUTPUT);
    FlatBox prune_box;
    auto s = config.get_search(at, prune_box);
    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->step()) {
        std::cout << s->current_bounds() << std::endl;
        std::cout << ">> StopReason " << r << ", nsteps " << s->stats.num_steps << "\n";
        std::cout << std::endl;
    }
    std::cout << "final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << std::endl;

    for (size_t i = 0; i < s->num_solutions(); ++i)
        std::cout << " - " << s->get_solution(i) << '\n';

    bool result = s->num_solutions() == 3
        && s->get_solution(0).output == 12.0
        && s->get_solution(1).output == -6
        && s->get_solution(2).output == -8
        && s->get_solution(0).box.at(0) == IntervalPair(1, Interval::from_hi(3.0))
        && s->get_solution(1).box.at(0) == IntervalPair(1, Interval::from_lo(5.0))
        && s->get_solution(2).box.at(0) == IntervalPair(1, {3, 5})
        && s->get_solution(0).box.size() == 1
        && s->get_solution(1).box.size() == 1
        && s->get_solution(2).box.size() == 1
        ;


    std::cout << "test_simple1_1 " << result << std::endl;
    return result;
}

int test_simple1_2() {
    AddTree at = get_simple_addtree1();

    // with prune_box
    Config config(HeuristicType::MAX_OUTPUT);
    FlatBox prune_box {{}, {-1.0, 5.0}};
    auto s = config.get_search(at, prune_box);
    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->step()) {
        std::cout << s->current_bounds() << std::endl;
        std::cout << ">> StopReason " << r << ", nsteps " << s->stats.num_steps << "\n";
        std::cout << std::endl;
    }
    std::cout << "final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << std::endl;

    for (size_t i = 0; i < s->num_solutions(); ++i)
        std::cout << " - " << s->get_solution(i) << '\n';

    bool result = s->num_solutions() == 2
        && s->get_solution(0).output == 12.0
        && s->get_solution(1).output == -8
        && s->get_solution(0).box.at(0) == IntervalPair(1, {-1, 3})
        && s->get_solution(1).box.at(0) == IntervalPair(1, {3, 5})
        && s->get_solution(0).box.size() == 1
        && s->get_solution(1).box.size() == 1
        ;


    std::cout << "test_simple1_2 " << result << std::endl;
    return result;
}

int test_simple1_3() {
    AddTree at = get_simple_addtree1();

    std::cout << at << std::endl;

    // no prune box, but we set a config value
    Config config(HeuristicType::MAX_OUTPUT);
    config.ignore_state_when_worse_than = 0.0;
    FlatBox prune_box;
    auto s = config.get_search(at, prune_box);

    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->step()) {
        std::cout << s->current_bounds() << std::endl;
        std::cout << ">> StopReason " << r << ", nsteps " << s->stats.num_steps << "\n";
        std::cout << std::endl;
    }
    std::cout << "final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << std::endl;

    for (size_t i = 0; i < s->num_solutions(); ++i)
        std::cout << " - " << s->get_solution(i) << '\n';

    bool result = s->num_solutions() == 1
        && s->get_solution(0).output == 12.0
        && s->get_solution(0).box.at(0) == IntervalPair(1, Interval::from_hi(3.0))
        && s->get_solution(0).box.size() == 1
        ;


    std::cout << "test_simple1_3 " << result << std::endl;
    return result;
}

int test_old_at_easy() {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_old_addtree("easy");

    // neutralize leaf values here so that we can do equality tests on the
    // solution outputs
    at = at.neutralize_negative_leaf_values();

    // no prune box, but we set a config value
    Config config(HeuristicType::MAX_OUTPUT);
    config.stop_when_optimal = false;
    auto s = config.get_search(at, {});

    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->steps(100)) {}

    std::cout << "final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << ", #steps " << s->stats.num_steps
        << ", #sols " << s->num_solutions()
        << std::endl;

    int result = 1;

    std::vector<FloatT> example = {0.0, 0.0};
    for (size_t i = 0; i < s->num_solutions(); ++i) {
        auto sol = s->get_solution(i);
        for (auto&& [fid, ival] : sol.box)
            example[fid] = ival.lo;

        std::vector<FloatT> out { 0.0 };
        data<FloatT> outdata(out);
        at.eval(data<FloatT>(example), outdata);
        result = result && (outdata[0] == sol.output);
    }

    std::cout << "test_old_at_easy " << result << std::endl;
    return result;
}

int do_test_coverage(const AddTree& at, HeuristicType h) {
    Config config(h);
    config.stop_when_optimal = false;
    config.focal_eps = 0.5;
    auto s = config.get_search(at, {});

    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->steps(100)) {}

    std::cout << "  final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << ", #steps " << s->stats.num_steps
        << ", #sols " << s->num_solutions()
        << std::endl;

    int result = 1;
    size_t sol_index = 0;

    std::vector<int> raw_coverage(100*100);
    data<int> coverage(raw_coverage.data(), 100, 100, 100, 1);

    for (; sol_index < s->num_solutions(); ++sol_index) {
        Solution sol = s->get_solution(sol_index);
        FlatBox box { Interval(0, 100), Interval(0, 100) };
        for (const auto& ip : sol.box)
            box[ip.feat_id] = box[ip.feat_id].intersect(ip.interval);

        //std::cout << sol_index << " " << sol.output << ':';
        //for (const auto& i : box)
        //    std::cout << " " << i;
        //std::cout << "|";
        //for (const auto& k : s->get_solution_nodes(sol_index))
        //    std::cout << " " << k;
        //std::cout << "\n";

        int ilo = static_cast<int>(box[0].lo);
        int ihi = static_cast<int>(box[0].hi);
        int jlo = static_cast<int>(box[1].lo);
        int jhi = static_cast<int>(box[1].hi);

        for (int i = ilo; i < ihi; ++i) {
            for (int j = jlo; j < jhi; ++j) {
                if (coverage.get_elem(i, j) != 0) {
                    std::cout << "  VIOLATION\n";
                    goto done;
                }
                coverage.get_elem(i, j) += 1;
            }
        }
    }

done:

    //std::cout << "---------------------------------------------------"
    //          << "-------------------------------------------------\n";
    for (int i = 0; i < 100; ++i) {
        for (int j = 0; j < 100; ++j) {
            //if (coverage.get_elem(i, j) == 0)
            //    std::cout << '.';
            //else
            //    std::cout << coverage.get_elem(i, j);

            // Everything should be 1
            result &= coverage.get_elem(i, j) == 1;
        }
        //std::cout << "\n";
    }
    //std::cout << "---------------------------------------------------"
    //          << "-------------------------------------------------\n\n";

    std::cout << "  result: " << result << std::endl;
    return result;
}

int test_coverage(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    int result = 1;

    AddTree at_mult = read_addtree(filename);

    for (int c = 0; c < 4; ++c) {
        std::cout << "\n=== MAX_OUTPUT ============ " << filename
                  << " class " << c << "\n";
        AddTree at = at_mult.make_singleclass(c);
        result &= do_test_coverage(at, HeuristicType::MAX_OUTPUT);
    }

    std::cout << "\n=== MULTI_MAX_MAX ========= " << filename << "\n";
    result &= do_test_coverage(at_mult, HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF);

    std::cout << "test_coverage " << result << std::endl;
    return result;
}


int test_multiclass(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename);
    at.swap_class(3);

    Config c(HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF);
    c.stop_when_optimal = false;
    c.ignore_state_when_worse_than = 0.0;

    FlatBox prune_box { Interval(10, 30), Interval(10, 30) };
    auto s = c.get_search(at, prune_box);

    int result = 1;

    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->steps(100)) {}

    std::cout << "final StopReason " << r
        << ", time " << s->time_since_start()
        << ", #ignored " << s->stats.num_states_ignored
        << ", #steps " << s->stats.num_steps
        << ", #sols " << s->num_solutions()
        << std::endl;


    std::vector<FloatT> rout(4);
    data<FloatT> out(rout);

    for (size_t i = 0; i < s->num_solutions(); ++i) {
        Solution sol = s->get_solution(i);

        std::vector<FloatT> rdata { sol.box[0].interval.lo, sol.box[1].interval.lo };
        data<FloatT> d{rdata};
        at.eval(d, out);

        FloatT expected = out[0] - std::max({out[1], out[2], out[3]});

        std::cout << "sol out=" << sol.output
                  << ", exp=" << expected
                  << ", diff=" << (sol.output-expected) << "\n";

        result &= std::abs(sol.output-expected) < 1e-10;
    }

    std::cout << "test_multiclass " << result
        << filename << " " << result << std::endl;
    return result;
}

static void run_to_completion(Search& s) {
    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s.steps(1000)) {}
}

/**
 * IncrementalOutputHeuristic should find the exact same solutions as the
 * from-scratch BasicOutputHeuristic. Both are run with stop_when_optimal =
 * false until the open list is empty, so every reachable leaf combination is
 * enumerated and the sorted solution list does not depend on hscore. This
 * checks gscore correctness and completeness only; see compare_optimum for a
 * check that depends on hscore.
 *
 * With `partial`, the incremental search uses partial expansion: its residual
 * states must not lose or duplicate solutions. If `ignore_worse_than` is not
 * NaN, both searches ignore the states worse than it.
 */
static int compare_all_solutions(const AddTree& at, HeuristicType basic_h,
                                 HeuristicType incremental_h, const char *label,
                                 bool partial = false,
                                 FloatT ignore_worse_than
                                     = std::numeric_limits<FloatT>::quiet_NaN()) {
    Config basic_cfg(basic_h);
    basic_cfg.stop_when_optimal = false;
    if (!std::isnan(ignore_worse_than))
        basic_cfg.ignore_state_when_worse_than = ignore_worse_than;
    auto basic = basic_cfg.get_search(at, {});
    run_to_completion(*basic);

    Config incremental_cfg(incremental_h);
    incremental_cfg.stop_when_optimal = false;
    incremental_cfg.partial_expansion = partial;
    if (!std::isnan(ignore_worse_than))
        incremental_cfg.ignore_state_when_worse_than = ignore_worse_than;
    auto incremental = incremental_cfg.get_search(at, {});
    run_to_completion(*incremental);

    std::cout << "  " << label << (partial ? " partial" : "")
        << ": basic sols=" << basic->num_solutions()
        << ", incremental sols=" << incremental->num_solutions()
        << ", steps " << basic->stats.num_steps
        << " vs " << incremental->stats.num_steps << std::endl;

    bool result = basic->num_solutions() == incremental->num_solutions();
    if (!result) {
        size_t n = std::min(basic->num_solutions(), incremental->num_solutions());
        size_t i = 0;
        for (; i < n; ++i)
            if (std::abs(basic->get_solution(i).output
                         - incremental->get_solution(i).output) >= 1e-6)
                break;
        std::cout << std::setprecision(17) << "  first difference at solution "
            << i << ": " << basic->get_solution(i).output << " (basic)";
        if (i < incremental->num_solutions())
            std::cout << " vs " << incremental->get_solution(i).output << " (incremental)";
        std::cout << ", threshold " << ignore_worse_than
            << std::setprecision(6) << std::endl;
    }
    for (size_t i = 0; result && i < basic->num_solutions(); ++i) {
        FloatT a = basic->get_solution(i).output;
        FloatT b = incremental->get_solution(i).output;
        if (std::abs(a - b) >= 1e-6) {
            std::cout << "  MISMATCH at solution " << i << ": "
                << a << " (basic) vs " << b << " (incremental)" << std::endl;
            result = false;
        }
    }

    std::cout << "  " << label << " " << result << std::endl;
    return result;
}

static void run_until_stop(Search& s) {
    StopReason r = StopReason::NONE;
    while (r == StopReason::NONE)
        r = s.steps(1000);
}

/**
 * Run both heuristics with stop_when_optimal = true and compare the optimum.
 * is_optimal() trusts hscore, so an hscore that is too tight (inadmissible)
 * would make the incremental search stop early on a worse solution.
 */
static int compare_optimum(const AddTree& at, HeuristicType basic_h,
                           HeuristicType incremental_h, FloatT focal_eps,
                           const char *label, bool partial = false) {
    Config basic_cfg(basic_h);
    basic_cfg.focal_eps = focal_eps;
    auto basic = basic_cfg.get_search(at, {});
    run_until_stop(*basic);

    Config incremental_cfg(incremental_h);
    incremental_cfg.focal_eps = focal_eps;
    incremental_cfg.partial_expansion = partial;
    auto incremental = incremental_cfg.get_search(at, {});
    run_until_stop(*incremental);

    bool result = basic->is_optimal() && incremental->is_optimal();
    if (result) {
        FloatT a = basic->get_solution(0).output;
        FloatT b = incremental->get_solution(0).output;
        result = std::abs(a - b) < 1e-6;
        std::cout << "  " << label << (partial ? " partial" : "")
            << " (eps=" << focal_eps << "): optimum "
            << a << " (basic) vs " << b << " (incremental), steps "
            << basic->stats.num_steps << " vs " << incremental->stats.num_steps
            << std::endl;
    }

    std::cout << "  " << label << " optimum " << result << std::endl;
    return result;
}

static int compare_incremental(const AddTree& at, const char *label) {
    std::string lmax = std::string(label) + " max incremental";
    std::string lmin = std::string(label) + " min incremental";
    int result = 1;
    for (bool partial : {false, true}) {
        result = result
            && compare_all_solutions(at, HeuristicType::MAX_OUTPUT,
                    HeuristicType::MAX_INCREMENTAL_OUTPUT, lmax.c_str(), partial)
            && compare_all_solutions(at, HeuristicType::MIN_OUTPUT,
                    HeuristicType::MIN_INCREMENTAL_OUTPUT, lmin.c_str(), partial)
            ;
        for (FloatT eps : {0.8, 1.0}) {
            result = result
                && compare_optimum(at, HeuristicType::MAX_OUTPUT,
                        HeuristicType::MAX_INCREMENTAL_OUTPUT, eps, lmax.c_str(),
                        partial)
                && compare_optimum(at, HeuristicType::MIN_OUTPUT,
                        HeuristicType::MIN_INCREMENTAL_OUTPUT, eps, lmin.c_str(),
                        partial)
                ;
        }
    }

    // Partial expansion with a threshold: the residual states are ignored
    // too, but no solution better than the threshold may be lost. The
    // threshold lies halfway between the median solution output of the basic
    // search and the next distinct one: the incremental search sums gscore in
    // a different order, so a threshold equal to a solution's output could
    // ignore that solution in one search but not in the other.
    for (HeuristicType h : {HeuristicType::MAX_OUTPUT, HeuristicType::MIN_OUTPUT}) {
        HeuristicType ph = h == HeuristicType::MAX_OUTPUT
            ? HeuristicType::MAX_INCREMENTAL_OUTPUT
            : HeuristicType::MIN_INCREMENTAL_OUTPUT;
        Config cfg(h);
        cfg.stop_when_optimal = false;
        auto s = cfg.get_search(at, {});
        run_to_completion(*s);
        size_t i = s->num_solutions() / 2;
        FloatT median = s->get_solution(i).output;
        while (i + 1 < s->num_solutions()
                && std::abs(s->get_solution(i+1).output - median) < 1e-6)
            ++i;
        if (i + 1 == s->num_solutions())
            throw std::runtime_error("compare_incremental: no threshold");
        FloatT threshold = 0.5 * (median + s->get_solution(i+1).output);
        result = result && compare_all_solutions(at, h, ph,
                h == HeuristicType::MAX_OUTPUT ? lmax.c_str() : lmin.c_str(),
                true, threshold);
    }
    return result;
}

int test_incremental_simple() {
    AddTree at = get_simple_addtree1();
    int result = compare_incremental(at, "simple");
    std::cout << "test_incremental_simple " << result << std::endl;
    return result;
}

int test_incremental_consistency(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at_mult = read_addtree(filename);
    AddTree at = at_mult.make_singleclass(0);

    int result = compare_incremental(at, "real model");

    std::cout << "test_incremental_consistency " << filename << " " << result << std::endl;
    return result;
}

/** a is worse than b for the MAX_OUTPUT/MIN_OUTPUT heuristic `h` */
static bool heuristic_isworse(HeuristicType h, FloatT a, FloatT b) {
    return h == HeuristicType::MAX_OUTPUT ? a < b : a > b;
}

/** a == b, or within relative tolerance `tol` */
static bool close(FloatT a, FloatT b, FloatT tol) {
    return a == b || std::abs(a - b)
        <= tol * std::max({FloatT(1), std::abs(a), std::abs(b)});
}

/**
 * IncrementalOutputHeuristic computes the same bounds as
 * BasicOutputHeuristic, so the searches must visit the same states: step them
 * side by side and compare after every step. The incremental heuristic sums
 * its scores in a different order (gscore in resolution order, hscore
 * incrementally), hence the tolerance `tol`.
 *
 * States whose bounds are exactly equal in one search can differ in the last
 * bits in the other, so the two may pop the states of such a tie group in a
 * different order. The bound of the state popped next (top_of_open) must
 * match after every step; the counts (solutions, ignored, failed), the best
 * solution and the stop reason must match whenever neither search is inside
 * a tie group, that is, when the bound of the next state differs from the
 * bound of the state just popped: both have then popped the same states.
 * A search that stops inside a tie group (the solution limit) waits for the
 * other one.
 *
 * If `ignore_worse_than` is not NaN, both searches ignore the states worse
 * than it, and they must ignore the same states: the incremental heuristic
 * skips them before they are constructed (early cutoff), the basic heuristic
 * after.
 */
static int compare_lockstep(const AddTree& at, HeuristicType basic_h,
                            HeuristicType other_h, const FlatBox& prune_box,
                            FloatT focal_eps, FloatT tol, const char *label,
                            FloatT ignore_worse_than
                                = std::numeric_limits<FloatT>::quiet_NaN()) {
    auto get_search = [&](HeuristicType h) {
        Config cfg(h);
        cfg.focal_eps = focal_eps;
        cfg.stop_when_optimal = false;
        cfg.stop_when_num_solutions_exceeds = 50;
        if (!std::isnan(ignore_worse_than))
            cfg.ignore_state_when_worse_than = ignore_worse_than;
        return cfg.get_search(at, prune_box);
    };
    auto basic = get_search(basic_h);
    auto other = get_search(other_h);

    int result = 1;
    StopReason ra = StopReason::NONE, rb = StopReason::NONE;
    size_t steps = 0, num_ties = 0;
    while ((ra == StopReason::NONE || rb == StopReason::NONE) && steps < 20000) {
        Bounds a0 = basic->current_bounds();
        Bounds b0 = other->current_bounds();
        bool both_running = ra == StopReason::NONE && rb == StopReason::NONE;
        if (ra == StopReason::NONE)
            ra = basic->step();
        if (rb == StopReason::NONE)
            rb = other->step();
        ++steps;
        // Sort only one of the two solution lists now and then, so the lazy
        // sorting in SearchImpl is exercised with a partially sorted list.
        if (steps % 7 == 0 && other->num_solutions() > 0)
            other->get_solution(0);
        Bounds a = basic->current_bounds();
        Bounds b = other->current_bounds();
        const Statistics& sa = basic->stats;
        const Statistics& sb = other->stats;

        bool in_tie = (ra == StopReason::NONE
                       && close(a.top_of_open, a0.top_of_open, tol))
            || (rb == StopReason::NONE
                && close(b.top_of_open, b0.top_of_open, tol));
        num_ties += in_tie
            && (basic->num_solutions() != other->num_solutions()
                || ra != rb || !close(a.atleast, b.atleast, tol));
        bool same_popped = !both_running
            || close(a0.top_of_open, b0.top_of_open, tol);
        bool same_counts = in_tie || (ra == rb
            && close(a.atleast, b.atleast, tol)
            && basic->num_solutions() == other->num_solutions()
            && sa.num_states_ignored == sb.num_states_ignored
            && sa.num_update_scores_fails == sb.num_update_scores_fails);
        if (!same_popped || !same_counts) {
            std::cout << "  " << label << " DIVERGED at step " << steps
                << ": popped " << a0.top_of_open << " vs " << b0.top_of_open
                << ", top_of_open " << a.top_of_open << " vs " << b.top_of_open
                << ", atleast " << a.atleast << " vs " << b.atleast
                << ", sols " << basic->num_solutions()
                << " vs " << other->num_solutions()
                << ", ignored " << sa.num_states_ignored
                << " vs " << sb.num_states_ignored
                << ", fails " << sa.num_update_scores_fails
                << " vs " << sb.num_update_scores_fails << std::endl;
            result = 0;
            break;
        }
    }
    if (result && (ra != rb
            || basic->num_solutions() != other->num_solutions())) {
        std::cout << "  " << label << " stopped differently" << std::endl;
        result = 0;
    }
    for (size_t i = 0; result && i < basic->num_solutions(); ++i) {
        FloatT a = basic->get_solution(i).output;
        FloatT b = other->get_solution(i).output;
        bool sorted = i == 0 || !heuristic_isworse(basic_h,
                basic->get_solution(i-1).output, a);
        if (!close(a, b, tol) || !sorted) {
            std::cout << "  " << label << " solution " << i << ": " << a
                << " vs " << b << ", sorted " << sorted << std::endl;
            result = 0;
        }
    }
    if (result && basic->num_solutions() > 0)
        result = basic->get_solution(0).output == basic->current_bounds().atleast;

    std::cout << "  " << label << " (eps=" << focal_eps << ", "
        << steps << " steps, " << basic->num_solutions() << " sols, "
        << other->stats.num_states_ignored << " ignored, "
        << num_ties << " tie steps) lockstep "
        << result << std::endl;
    return result;
}

static int compare_lockstep_all(const AddTree& at, const FlatBox& prune_box,
                                const char *label) {
    int result = 1;
    for (FloatT eps : {0.8, 1.0}) {
        std::string lmax = std::string(label) + " max incremental";
        std::string lmin = std::string(label) + " min incremental";
        result = result
            && compare_lockstep(at, HeuristicType::MAX_OUTPUT,
                    HeuristicType::MAX_INCREMENTAL_OUTPUT, prune_box, eps, 1e-9,
                    lmax.c_str())
            && compare_lockstep(at, HeuristicType::MIN_OUTPUT,
                    HeuristicType::MIN_INCREMENTAL_OUTPUT, prune_box, eps, 1e-9,
                    lmin.c_str())
            ;
    }
    return result;
}

/**
 * A complete tree of the given depth, splitting on feature `level` at each
 * level, so that no leaf is unreachable. Deterministic thresholds and leaf
 * values.
 */
static void add_complete_tree(AddTree& at, int depth) {
    Tree& t = at.add_tree();
    std::vector<std::pair<NodeId, int>> stack{{t.root(), 0}};
    int counter = 0;
    while (!stack.empty()) {
        auto [n, level] = stack.back();
        stack.pop_back();
        ++counter;
        if (level == depth) {
            t.leaf_value(n, 0) = static_cast<FloatT>((counter * 7919) % 1000) / 1000.0 - 0.5;
        } else {
            t.split(n, {level, static_cast<FloatT>(10 + (counter * 37) % 230)});
            stack.push_back({t.right(n), level + 1});
            stack.push_back({t.left(n), level + 1});
        }
    }
}

/**
 * All trees of the test models have at most 255 leaves, so they use 8-bit
 * leaf ranks. Add a tree with 512 leaves to force 16-bit leaf ranks.
 */
int test_incremental_wide(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename).make_singleclass(0);
    add_complete_tree(at, 9);
    if (at[at.size()-1].num_leaves() <= 255)
        throw std::runtime_error("test_incremental_wide: tree too small");

    int result = 1;
    for (FloatT eps : {0.8, 1.0}) {
        result = result
            && compare_lockstep(at, HeuristicType::MAX_OUTPUT,
                    HeuristicType::MAX_INCREMENTAL_OUTPUT, {}, eps, 1e-9, "max incremental 16-bit")
            && compare_lockstep(at, HeuristicType::MIN_OUTPUT,
                    HeuristicType::MIN_INCREMENTAL_OUTPUT, {}, eps, 1e-9, "min incremental 16-bit")
            && compare_optimum(at, HeuristicType::MAX_OUTPUT,
                    HeuristicType::MAX_INCREMENTAL_OUTPUT, eps, "max incremental 16-bit", true)
            && compare_optimum(at, HeuristicType::MIN_OUTPUT,
                    HeuristicType::MIN_INCREMENTAL_OUTPUT, eps, "min incremental 16-bit", true)
            ;
    }
    std::cout << "test_incremental_wide " << filename << " " << result << std::endl;
    return result;
}

int test_incremental_lockstep(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename).make_singleclass(0);

    // A prune box built from the splits of the first tree, so that the root
    // state already has refined masks.
    FlatBox prune_box;
    const Tree& t = at[0];
    NodeId n = t.root();
    for (int depth = 0; depth < 3 && t.is_internal(n); ++depth) {
        const LtSplit& s = t.get_split(n);
        if (prune_box.size() <= static_cast<size_t>(s.feat_id))
            prune_box.resize(static_cast<size_t>(s.feat_id) + 1);
        Interval& ival = prune_box[static_cast<size_t>(s.feat_id)];
        if (depth % 2 == 0) {
            ival = ival.intersect(Interval(Limits<FloatT>::min, s.split_value));
            n = t.left(n);
        } else {
            ival = ival.intersect(Interval(s.split_value, Limits<FloatT>::max));
            n = t.right(n);
        }
    }

    int result = 1
        && compare_lockstep_all(at, {}, "no prune box")
        && compare_lockstep_all(at, prune_box, "prune box")
        ;
    std::cout << "test_incremental_lockstep " << filename << " " << result << std::endl;
    return result;
}

/**
 * Early cutoff (the incremental heuristic's child_bound): with
 * ignore_state_when_worse_than set, the incremental search must still ignore
 * the same states as the basic search (compare_lockstep). The threshold is
 * placed on the worse side of the optimum, at a fraction of the root bound's
 * distance to it, so that states are ignored, but solutions are still found.
 *
 * The cutoff must actually happen: the incremental search ignores some
 * children before scoring them (stats.num_states_cut_off), the basic search,
 * which has no child_bound, none.
 */
int test_incremental_cutoff(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename).make_singleclass(0);

    int result = 1;
    for (HeuristicType h : {HeuristicType::MAX_OUTPUT, HeuristicType::MIN_OUTPUT}) {
        HeuristicType ph = h == HeuristicType::MAX_OUTPUT
            ? HeuristicType::MAX_INCREMENTAL_OUTPUT
            : HeuristicType::MIN_INCREMENTAL_OUTPUT;

        Config cfg(h);
        auto s = cfg.get_search(at, {});
        FloatT root = s->current_bounds().top_of_open;
        run_until_stop(*s);
        if (!s->is_optimal())
            throw std::runtime_error("test_incremental_cutoff: no optimum");
        FloatT opt = s->get_solution(0).output;

        for (FloatT frac : {0.1, 0.5}) {
            FloatT threshold = opt - frac * (root - opt);
            for (FloatT eps : {0.8, 1.0}) {
                std::string label = std::string(h == HeuristicType::MAX_OUTPUT
                        ? "max" : "min") + " cutoff " + std::to_string(threshold);
                result = result && compare_lockstep(at, h, ph, {}, eps, 1e-9,
                        label.c_str(), threshold);
            }
        }

        // The cutoff must actually happen.
        auto run = [&](HeuristicType ht) {
            Config c(ht);
            c.stop_when_optimal = false;
            c.ignore_state_when_worse_than = opt - 0.1 * (root - opt);
            auto s = c.get_search(at, {});
            s->steps(1000);
            return s->stats;
        };
        Statistics sb = run(h), sp = run(ph);
        std::cout << "  cut off / ignored: basic " << sb.num_states_cut_off
            << " / " << sb.num_states_ignored << ", incremental "
            << sp.num_states_cut_off << " / " << sp.num_states_ignored
            << std::endl;
        result = result && sb.num_states_cut_off == 0
            && sp.num_states_cut_off > 0
            && sp.num_states_cut_off <= sp.num_states_ignored;
    }

    std::cout << "test_incremental_cutoff " << filename << " " << result << std::endl;
    return result;
}

/**
 * Config::max_focal_size bounds the number of states visited per step to
 * build the focal list. With a wide band (low focal_eps) and a small cap,
 * steps must visit at most, and some exactly, max_focal_size states.
 */
int test_focal_visits(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename).make_singleclass(0);

    int result = 1;
    for (HeuristicType h : {HeuristicType::MAX_INCREMENTAL_OUTPUT,
                            HeuristicType::MIN_INCREMENTAL_OUTPUT,
                            HeuristicType::MAX_OUTPUT}) {
        Config c(h);
        c.focal_eps = 0.5;
        c.max_focal_size = 50;
        c.stop_when_optimal = false;
        auto s = c.get_search(at, {});

        size_t max_visits = 0, num_at_cap = 0, prev = 0;
        StopReason r = StopReason::NONE;
        for (size_t i = 0; i < 2000 && r == StopReason::NONE; ++i) {
            r = s->step();
            size_t visits = s->stats.num_focal_visits - prev;
            prev = s->stats.num_focal_visits;
            max_visits = std::max(max_visits, visits);
            num_at_cap += visits == c.max_focal_size;
        }
        std::cout << "  " << s->stats.num_steps << " steps, "
            << s->stats.num_focal_visits << " visits, max per step "
            << max_visits << ", steps at cap " << num_at_cap << std::endl;
        result = result && max_visits == c.max_focal_size && num_at_cap > 0;
    }

    std::cout << "test_focal_visits " << filename << " " << result << std::endl;
    return result;
}

/**
 * Config::focal_delta: an additive band. A state is popped only if its bound
 * is within focal_delta of the best bound, which is at least as good as the
 * optimum, so the first solution found is within focal_delta of the optimum.
 * The deltas are fractions of the gap between the root bound and the optimum
 * (or of 1% of the optimum when the root bound is exact), so that the band is
 * active but excludes part of open.
 */
int test_focal_delta(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename).make_singleclass(0);

    int result = 1;
    for (HeuristicType h : {HeuristicType::MAX_INCREMENTAL_OUTPUT,
                            HeuristicType::MIN_INCREMENTAL_OUTPUT,
                            HeuristicType::MAX_OUTPUT}) {
        bool is_max = h != HeuristicType::MIN_INCREMENTAL_OUTPUT;

        Config best_first(h);
        best_first.focal_eps = 1.0;
        auto s = best_first.get_search(at, {});
        FloatT root = s->current_bounds().top_of_open;
        run_until_stop(*s);
        if (!s->is_optimal())
            throw std::runtime_error("test_focal_delta: no optimum");
        FloatT opt = s->get_solution(0).output;
        result = result && s->stats.num_focal_visits == 0;
        FloatT gap = root != opt ? std::abs(root - opt) : 0.01 * std::abs(opt);

        for (FloatT frac : {0.1, 0.5, 2.0}) {
            Config c(h);
            c.focal_eps = 0.5; // not used when focal_delta > 0
            c.focal_delta = frac * gap;
            c.stop_when_optimal = false;
            auto f = c.get_search(at, {});
            while (f->num_solutions() == 0
                    && f->step() == StopReason::NONE) {}
            FloatT first = f->get_solution(0).output;
            FloatT loss = is_max ? opt - first : first - opt;
            bool ok = loss <= c.focal_delta + 1e-9
                && f->stats.num_focal_visits > f->stats.num_steps;
            std::cout << "  delta " << c.focal_delta << ": first solution "
                << first << " (optimum " << opt << ", root " << root
                << ") after " << f->stats.num_steps << " steps, "
                << f->stats.num_focal_visits << " visits " << ok << std::endl;
            result = result && ok;
        }
    }

    Config c(HeuristicType::MAX_OUTPUT);
    c.focal_delta = -1.0;
    bool thrown = false;
    try {
        c.get_search(at, {});
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    result = result && thrown;

    std::cout << "test_focal_delta " << filename << " " << result << std::endl;
    return result;
}

/** Only the incremental heuristics support Config::partial_expansion. */
int test_partial_expansion_unsupported() {
    AddTree at = get_simple_addtree1();
    int result = 1;
    for (HeuristicType h : {HeuristicType::MAX_OUTPUT,
                            HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF}) {
        Config c(h);
        c.partial_expansion = true;
        bool thrown = false;
        try {
            c.get_search(at, {});
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        result = result && thrown;
    }
    std::cout << "test_partial_expansion_unsupported " << result << std::endl;
    return result;
}

int test_heuristic_consistency(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at = read_addtree(filename);
    at.swap_class(2);

    Config c(HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF);
    c.stop_when_optimal = false;
    //c.ignore_state_when_worse_than = 0.0;
    c.stop_when_num_solutions_exceeds = 1;
    c.focal_eps = 1.0;

    auto s = c.get_search(at, {});

    int result = 1;

    FloatT prev_top_of_open = s->current_bounds().top_of_open;
    StopReason r = StopReason::NONE;
    for (; r != StopReason::NO_MORE_OPEN; r = s->step()) {
        Bounds bounds = s->current_bounds();
        bool violation = (prev_top_of_open - bounds.top_of_open) < -1e-14;
        if (violation) {
            std::cout << "VIOLATION " << prev_top_of_open
                << " < " << bounds.top_of_open
                << " -> " << (prev_top_of_open-bounds.top_of_open)
                << "\n";
        }

        result &= !violation;
        prev_top_of_open = bounds.top_of_open;
    }

    std::cout << "test_heuristic_consistency "
        << filename << " " << result << std::endl;
    return result;
}

/**
 * Focal search finds solutions out of order. The solution list is sorted
 * lazily (see SearchImpl::solutions_): reading solution 0 now and then forces
 * merges of a partially sorted list. The best solution must always match the
 * `atleast` bound, and the final list must be sorted best first.
 */
static int check_solution_order(const AddTree& at, HeuristicType h,
                                const char *label) {
    Config c(h);
    c.focal_eps = 0.8;
    c.stop_when_optimal = false;
    c.stop_when_num_solutions_exceeds = 2000;
    auto s = c.get_search(at, {});

    auto isworse = [h](FloatT a, FloatT b) {
        return h == HeuristicType::MAX_OUTPUT ? a < b : a > b;
    };

    int result = 1;
    size_t num_improvements = 0;
    FloatT prev_best = 0.0;
    StopReason r = StopReason::NONE;
    for (size_t step = 0; r == StopReason::NONE; ++step) {
        r = s->step();
        if (s->num_solutions() == 0)
            continue;
        FloatT atleast = s->current_bounds().atleast;
        if (s->num_solutions() > 1 && isworse(prev_best, atleast))
            ++num_improvements;
        prev_best = atleast;
        if (step % 7 == 0 && s->get_solution(0).output != atleast) {
            std::cout << "  " << label << " step " << step << ": best "
                << s->get_solution(0).output << " != atleast " << atleast
                << std::endl;
            result = 0;
        }
    }

    for (size_t i = 1; result && i < s->num_solutions(); ++i) {
        if (isworse(s->get_solution(i-1).output, s->get_solution(i).output)) {
            std::cout << "  " << label << " not sorted at " << i << std::endl;
            result = 0;
        }
    }
    if (result)
        result = s->get_solution(0).output == s->current_bounds().atleast;

    // Otherwise, every solution is appended in order and the lazy sorting is
    // not tested.
    result = result && num_improvements > 0;

    std::cout << "  " << label << ": " << s->num_solutions() << " sols, "
        << num_improvements << " improvements of the best, ok " << result
        << std::endl;
    return result;
}

int test_solution_order(const char *filename) {
    AddTree at = read_addtree(filename).make_singleclass(0);
    int result = 1
        && check_solution_order(at, HeuristicType::MAX_OUTPUT, "max")
        && check_solution_order(at, HeuristicType::MIN_OUTPUT, "min")
        ;
    std::cout << "test_solution_order " << filename << " " << result << std::endl;
    return result;
}

int main_search() {
    int result = 1
        && test_simple1_1()
        && test_simple1_2()
        && test_simple1_3()
        && test_old_at_easy()
        && test_coverage("xgb-img-multiclass.json")
        && test_coverage("rf-img-multiclass.json")
        && test_multiclass("xgb-img-multiclass.json")
        && test_multiclass("rf-img-multiclass.json")
        && test_heuristic_consistency("xgb-img-multiclass.json")
        && test_heuristic_consistency("rf-img-multiclass.json")
        && test_incremental_simple()
        && test_incremental_consistency("xgb-img-multiclass.json")
        && test_incremental_consistency("rf-img-multiclass.json")
        && test_solution_order("xgb-img-multiclass.json")
        && test_solution_order("rf-img-multiclass.json")
        && test_incremental_lockstep("xgb-img-multiclass.json")
        && test_incremental_lockstep("rf-img-multiclass.json")
        && test_incremental_wide("xgb-img-multiclass.json")
        && test_incremental_cutoff("xgb-img-multiclass.json")
        && test_incremental_cutoff("rf-img-multiclass.json")
        && test_partial_expansion_unsupported()
        && test_focal_visits("xgb-img-multiclass.json")
        && test_focal_visits("rf-img-multiclass.json")
        && test_focal_delta("xgb-img-multiclass.json")
        && test_focal_delta("rf-img-multiclass.json")
        ;
    return !result;
}
