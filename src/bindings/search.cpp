#include "bindings.h"
#include "search.hpp"

namespace py = pybind11;
using namespace veritas;

void init_search(py::module &m) {
    py::enum_<StopReason>(m, "StopReason", R"pbdoc(
            Why `Search.step`, `steps` or `step_for` returned.
        )pbdoc")
        .value("NONE", StopReason::NONE,
               "No stop condition was met: the steps ran out.")
        .value("NO_MORE_OPEN", StopReason::NO_MORE_OPEN,
               "Every state was expanded: the search is complete.")
        .value("NUM_SOLUTIONS_EXCEEDED", StopReason::NUM_SOLUTIONS_EXCEEDED,
               "Config.stop_when_num_solutions_exceeds solutions were found.")
        .value("NUM_NEW_SOLUTIONS_EXCEEDED",
               StopReason::NUM_NEW_SOLUTIONS_EXCEEDED,
               "Config.stop_when_num_new_solutions_exceeds solutions were "
               "found in this call.")
        .value("OPTIMAL", StopReason::OPTIMAL,
               "The best solution is optimal (with "
               "Config.stop_when_optimal).")
        .value("ATLEAST_BOUND_BETTER_THAN",
               StopReason::ATLEAST_BOUND_BETTER_THAN,
               "A solution better than "
               "Config.stop_when_atleast_bound_better_than was found.")
        .value("OUT_OF_TIME", StopReason::OUT_OF_TIME,
               "The time given to step_for ran out.")
        .value("OUT_OF_MEMORY", StopReason::OUT_OF_MEMORY,
               "The search used Config.max_memory; it cannot "
               "continue.")
        ; // StopReason

    py::enum_<HeuristicType>(m, "HeuristicType", R"pbdoc(
            What a search optimizes, and how it bounds the states.
        )pbdoc")
        .value("MAX_OUTPUT", HeuristicType::MAX_OUTPUT,
               "Maximize the output. Recomputes the bound of every tree "
               "for every state.")
        .value("MIN_OUTPUT", HeuristicType::MIN_OUTPUT,
               "Minimize the output, as MAX_OUTPUT.")
        .value("MAX_INCREMENTAL_OUTPUT", HeuristicType::MAX_INCREMENTAL_OUTPUT,
               "Maximize the output, with the bounds of MAX_OUTPUT updated "
               "from the parent state for only the trees that changed. "
               "Faster; supports Config.partial_expansion. States whose "
               "bounds tie may be expanded in another order than with "
               "MAX_OUTPUT.")
        .value("MIN_INCREMENTAL_OUTPUT", HeuristicType::MIN_INCREMENTAL_OUTPUT,
               "Minimize the output, as MAX_INCREMENTAL_OUTPUT.")
        .value("MULTI_MAX_MAX_OUTPUT_DIFF",
               HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF,
               "Multiclass: maximize the margin "
               "f_0(x) - max_{c >= 1} f_c(x). For queries that decompose "
               "per class, use veritas.contrast_searches.")
        ; // HeuristicType

    py::class_<Bounds>(m, "Bounds", R"pbdoc(
            Bounds on the optimum, see `Search.current_bounds`. For a
            minimizing search, read "better" as "lower".
        )pbdoc")
        .def_readonly("atleast", &Bounds::atleast,
                      "The output of the best solution found so far: the "
                      "optimum is at least as good.")
        .def_readonly("best", &Bounds::best,
                      "The optimum is at most this good.")
        .def_readonly("top_of_open", &Bounds::top_of_open,
                      "The bound of the best state not yet expanded.")
        ; // Bounds

    py::class_<Statistics>(m, "Statistics", R"pbdoc(
            Counters of a search, see `Search.stats`.
        )pbdoc")
        .def_readonly("num_steps", &Statistics::num_steps,
                      "Steps taken: states popped, each expanded or kept as "
                      "a solution.")
        .def_readonly("num_states_ignored", &Statistics::num_states_ignored,
                      "States dropped because their bound was worse than "
                      "Config.ignore_state_when_worse_than.")
        .def_readonly("num_states_cut_off", &Statistics::num_states_cut_off,
                      "The ignored states that MAX/MIN_INCREMENTAL_OUTPUT "
                      "dropped before scoring them. Included in "
                      "num_states_ignored.")
        .def_readonly("num_heuristic_rejects",
                      &Statistics::num_heuristic_rejects,
                      "States the heuristic rejected while scoring them, "
                      "e.g. for "
                      "Config.multi_ignore_state_when_class0_worse_than.")
        .def_readonly("num_focal_visits", &Statistics::num_focal_visits,
                      "States visited in focal lists, summed over all steps.")
        .def_readonly("num_derived_infeasible",
                      &Statistics::num_derived_infeasible,
                      "States dropped because the bound of a derived feature "
                      "lies outside its interval.")
        ; // Statistics

    py::class_<DerivedFeature>(m, "DerivedFeature", R"pbdoc(
            A derived feature: feature `feat_id` is defined as `at.eval(x)`,
            the raw output of `at`. The main ensemble of a search may split
            on it, and the prune box may constrain it, see
            `Config.get_search`.
        )pbdoc")
        .def(py::init<AddTree, FeatId>(), py::arg("at"), py::arg("feat_id"))
        .def_readonly("at", &DerivedFeature::at)
        .def_readonly("feat_id", &DerivedFeature::feat_id)
        ; // DerivedFeature

    py::class_<Solution>(m, "Solution", R"pbdoc(
            A solution: a box of the input space in which every tree
            reaches a single leaf, so every input in it has the same
            output.
        )pbdoc")
        .def_readonly("time", &Solution::time,
                      "Seconds since the start of the search when the "
                      "solution was found.")
        .def_readonly("output", &Solution::output,
                      "The output of the ensemble for the inputs in the box.")
        .def("box", [](const Solution& s) {
            py::dict d;
            for (auto&& [feat_id, ival] : s.box)
                d[py::int_(feat_id)] = ival;
            return d;
        }, "The box as a dict from feature id to Interval. A feature "
           "that is missing can take any value.")
        .def("__str__", [](const Solution& s) { return tostr(s); })
        ; // Solution

    py::class_<Search, std::shared_ptr<Search>>(m, "Search", R"pbdoc(
            A search for the optimum of an ensemble, see
            `Config.get_search`. Each step expands one state: a box of the
            input space with a bound on the output in it. A state in
            which every tree reaches a single leaf is a solution.
        )pbdoc")
        .def("step", &Search::step, "Take one step. Returns a StopReason.")
        .def("steps", &Search::steps, py::arg("num_steps"),
             "Take at most `num_steps` steps; return early when a stop "
             "condition of the Config is met. Returns a StopReason.")
        .def("step_for", &Search::step_for, py::arg("num_seconds"),
             py::arg("num_steps"),
             "Take batches of `num_steps` steps until `num_seconds` passed "
             "or a stop condition is met. Returns a StopReason.")
        .def("num_solutions", &Search::num_solutions,
             "The number of solutions found.")
        .def("num_open", &Search::num_open,
             "The number of states not yet expanded.")
        .def("get_used_memory", &Search::get_used_memory,
             "The memory in bytes used by the states.")
        .def("time_since_start", &Search::time_since_start,
             "Seconds since the search was created.")
        .def("current_bounds", &Search::current_bounds,
             "The current Bounds on the optimum.")
        .def("get_solution", &Search::get_solution,
             py::arg("solution_index"),
             "Solution `solution_index`; 0 is the best.")
        .def("get_solution_nodes", &Search::get_solution_nodes,
             py::arg("solution_index"),
             "The leaf of every tree that solution `solution_index` "
             "reaches: a node id per tree of the AddTree.")
        .def("is_optimal", &Search::is_optimal,
             "Whether the best solution is the optimum.")
        .def_readonly("stats", &Search::stats, "The Statistics.")
        .def_readonly("config", &Search::config, "The Config.")
        ; // Search

    py::enum_<ExpansionTreeChoice>(m, "ExpansionTreeChoice", R"pbdoc(
            How a search chooses the tree to expand a state on
            (Config.expansion_tree_choice): the tree with the largest score,
            computed from its leaves that are reachable in the state's box.
        )pbdoc")
        .value("GAP_TIMES_MEAN", ExpansionTreeChoice::GAP_TIMES_MEAN,
               "The gap between the best and the second best leaf value, "
               "times the mean distance from the best to all leaf values.")
        .value("GAP", ExpansionTreeChoice::GAP,
               "The gap between the best and the second best leaf value. "
               "Cheaper per step, with more slow outliers.")
        .value("BEST_LEAF", ExpansionTreeChoice::BEST_LEAF,
               "The best leaf value, the choice of v0.3.1.");

    py::class_<Config>(m, "Config", R"pbdoc(
            The settings of a search. Set the fields, then call
            `get_search`.
        )pbdoc")
        .def(py::init<HeuristicType>(), py::arg("heuristic"))
        .def_readwrite("max_memory", &Config::max_memory,
                       "Memory limit in bytes (default 4 GiB): the search "
                       "stops with OUT_OF_MEMORY.")
        .def_readwrite("focal_eps", &Config::focal_eps,
                       "Relative slack of focal search (default 0.8): each "
                       "step expands a state whose bound is within "
                       "|b| * (1 - focal_eps) of the best bound b, the one "
                       "that is closest to a solution. 1 means best-first "
                       "search. Needs an output with a meaningful zero; see "
                       "focal_delta otherwise.")
        .def_readwrite("focal_delta", &Config::focal_delta,
                       "Additive slack of focal search, in output units: "
                       "when > 0, used instead of focal_eps. For log-odds "
                       "outputs, ln(r) is a tolerance r on the odds.")
        .def_readwrite("max_focal_size", &Config::max_focal_size,
                       "The number of states focal search visits per step "
                       "(default 1000).")
        .def_readwrite("partial_expansion", &Config::partial_expansion,
                       "MAX/MIN_INCREMENTAL_OUTPUT only: expand a state into "
                       "the children of its best leaves only, and put it "
                       "back on open for the rest (default False).")
        .def_readwrite("expansion_tree_choice",
                       &Config::expansion_tree_choice,
                       "MAX/MIN_INCREMENTAL_OUTPUT only: how the tree to "
                       "expand a state on is chosen (default "
                       "GAP_TIMES_MEAN). Changes the number of steps, not "
                       "the optimum.")
        .def_readwrite("stop_when_num_solutions_exceeds",
                       &Config::stop_when_num_solutions_exceeds,
                       "Stop when this many solutions were found.")
        .def_readwrite("stop_when_num_new_solutions_exceeds",
                       &Config::stop_when_num_new_solutions_exceeds,
                       "Stop when this many solutions were found in one "
                       "call of steps or step_for.")
        .def_readwrite("stop_when_optimal", &Config::stop_when_optimal,
                       "Stop when the best solution is optimal (default "
                       "True). Disable to keep finding worse solutions.")
        .def_readwrite("ignore_state_when_worse_than",
                       &Config::ignore_state_when_worse_than,
                       "Drop the states whose bound is worse than this: "
                       "only solutions better than it are found. Default: "
                       "no threshold.")
        .def_readwrite("stop_when_atleast_bound_better_than",
                       &Config::stop_when_atleast_bound_better_than,
                       "Stop when a solution better than this is found. "
                       "Default: never.")
        .def_readwrite("multi_ignore_state_when_class0_worse_than",
                       &Config::multi_ignore_state_when_class0_worse_than,
                       "MULTI_MAX_MAX_OUTPUT_DIFF only: drop the states whose "
                       "bound on the output of class 0 is worse than this.")
        .def("get_search", [](const Config &conf, const AddTree &at,
                              const py::object &pybox,
                              const std::vector<DerivedFeature>& derived) {
            auto buf = tobox(pybox);
            auto fbox = BoxRef(buf).to_flatbox();
            return conf.get_search(at, fbox, derived);
        }, py::arg("at"), py::arg("prune_box") = py::list(),
           py::arg("derived_features") = std::vector<DerivedFeature>{},
        R"pbdoc(
            Search for the optimum of `at` on the inputs in `prune_box`.

            `prune_box` is a list of `(feat_id, Interval)` pairs, a dict
            from feature id to `Interval`, or a list with an `Interval` for
            each feature 0, 1, ...
            With `derived_features`, feature `d.feat_id` of every input is
            `d.at.eval(x)`: the search optimizes `at(x, E_1(x), ...)`, and
            the prune box may constrain the derived features.
        )pbdoc")
        ; // Config
}
