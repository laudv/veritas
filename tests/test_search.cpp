#include "addtree.hpp"
#include "basics.hpp"
#include "box.hpp"
#include "fp_search.hpp"
#include "interval.hpp"
#include "json_io.hpp"
#include <fstream>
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

int test_simple_counting() {
    AddTree at = get_simple_addtree1();

    std::cout << at[0] << std::endl;
    std::cout << at[1] << std::endl;

    //auto s = Search::max_output(at);
    Config config = Config(HeuristicType::MAX_COUNTING_OUTPUT);
    config.stop_when_optimal = false;
    auto s = config.get_search(at, {});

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


    // TODO test this somehow
    auto s2 = config.reuse_heuristic(*s, {});
    StopReason r2 = StopReason::NONE;
    for (; r2 != StopReason::NO_MORE_OPEN; r2 = s2->step()) {
        std::cout << s2->current_bounds() << std::endl;
        std::cout << ">> StopReason " << r2 << ", nsteps " << s2->stats.num_steps << "\n";
        std::cout << std::endl;
    }

    int result = 1;


    std::cout << "test_simple_counting " << result << std::endl;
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
 * IncrementalOutputHeuristic (frontier-caching) should find the exact same
 * solutions as the from-scratch BasicOutputHeuristic it mirrors. Both are run
 * with stop_when_optimal = false until the open list is empty, so every
 * reachable leaf combination is enumerated and the sorted solution list does
 * not depend on hscore. This checks gscore correctness and completeness only;
 * see compare_optimum for a check that depends on hscore.
 */
static int compare_basic_vs_incremental(const AddTree& at, HeuristicType basic_h,
                                        HeuristicType incremental_h,
                                        const char *label) {
    Config basic_cfg(basic_h);
    basic_cfg.stop_when_optimal = false;
    auto basic = basic_cfg.get_search(at, {});
    run_to_completion(*basic);

    Config incr_cfg(incremental_h);
    incr_cfg.stop_when_optimal = false;
    auto incr = incr_cfg.get_search(at, {});
    run_to_completion(*incr);

    std::cout << "  " << label << ": basic sols=" << basic->num_solutions()
        << ", incremental sols=" << incr->num_solutions() << std::endl;

    bool result = basic->num_solutions() == incr->num_solutions();
    for (size_t i = 0; result && i < basic->num_solutions(); ++i) {
        FloatT a = basic->get_solution(i).output;
        FloatT b = incr->get_solution(i).output;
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
 * Step counts are printed, not asserted: the incremental heuristic's cached
 * bounds can be looser, which also changes next_tree selection, so neither
 * heuristic is guaranteed to need fewer steps.
 */
static int compare_optimum(const AddTree& at, HeuristicType basic_h,
                           HeuristicType incremental_h, FloatT focal_eps,
                           const char *label) {
    Config basic_cfg(basic_h);
    basic_cfg.focal_eps = focal_eps;
    auto basic = basic_cfg.get_search(at, {});
    run_until_stop(*basic);

    Config incr_cfg(incremental_h);
    incr_cfg.focal_eps = focal_eps;
    auto incr = incr_cfg.get_search(at, {});
    run_until_stop(*incr);

    bool result = basic->is_optimal() && incr->is_optimal();
    if (result) {
        FloatT a = basic->get_solution(0).output;
        FloatT b = incr->get_solution(0).output;
        result = std::abs(a - b) < 1e-6;
        std::cout << "  " << label << " (eps=" << focal_eps << "): optimum "
            << a << " (basic) vs " << b << " (incremental), steps "
            << basic->stats.num_steps << " vs " << incr->stats.num_steps
            << std::endl;
    }

    std::cout << "  " << label << " optimum " << result << std::endl;
    return result;
}

// Heuristics compared against MAX_OUTPUT/MIN_OUTPUT by the tests below.
struct IncrementalVariant {
    HeuristicType max_h;
    HeuristicType min_h;
    const char *name;
};

static const IncrementalVariant incremental_variants[] = {
    {HeuristicType::MAX_INCREMENTAL_OUTPUT,
     HeuristicType::MIN_INCREMENTAL_OUTPUT, "incremental"},
    {HeuristicType::MAX_EXPAND_CACHED_OUTPUT,
     HeuristicType::MIN_EXPAND_CACHED_OUTPUT, "expand-cached"},
};

static int compare_incremental_variants(const AddTree& at, const char *label) {
    int result = 1;
    for (const auto& v : incremental_variants) {
        std::string lmax = std::string(label) + " max " + v.name;
        std::string lmin = std::string(label) + " min " + v.name;
        result = result
            && compare_basic_vs_incremental(at, HeuristicType::MAX_OUTPUT,
                    v.max_h, lmax.c_str())
            && compare_basic_vs_incremental(at, HeuristicType::MIN_OUTPUT,
                    v.min_h, lmin.c_str())
            ;
        for (FloatT eps : {0.8, 1.0}) {
            result = result
                && compare_optimum(at, HeuristicType::MAX_OUTPUT,
                        v.max_h, eps, lmax.c_str())
                && compare_optimum(at, HeuristicType::MIN_OUTPUT,
                        v.min_h, eps, lmin.c_str())
                ;
        }
    }
    return result;
}

int test_incremental_simple() {
    AddTree at = get_simple_addtree1();
    int result = compare_incremental_variants(at, "simple");
    std::cout << "test_incremental_simple " << result << std::endl;
    return result;
}

int test_incremental_consistency(const char *filename) {
    std::cout << "\n\n===========================\n\n";
    AddTree at_mult = read_addtree(filename);
    AddTree at = at_mult.make_singleclass(0);

    int result = compare_incremental_variants(at, "real model");

    std::cout << "test_incremental_consistency " << filename << " " << result << std::endl;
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
        && test_simple_counting()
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
        ;
    return !result;
}
