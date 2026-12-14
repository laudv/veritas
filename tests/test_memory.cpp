#include "box.hpp"
#include "addtree.hpp"
#include "search.hpp"
#include <cstring>
#include <stdexcept>

using namespace veritas;

/* test_search.cpp */
AddTree read_addtree(const char *x);

int test_memory1() {
    AddTree at = read_addtree("rf-img-multiclass.json");

    Config config(HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF);
    config.max_memory = 128 * 1024;
    config.memory_min_block_size = 16 * 1024;
    config.stop_when_optimal = false;
    auto search = config.get_search(at, {});

    bool result = false;

    StopReason done = StopReason::NONE;
    while (done != StopReason::NO_MORE_OPEN) {
        try {
            // This should return OUT_OF_MEMORY once, and throw an exception on
            // the next run
            done = search->steps(2000);
        } catch (const std::runtime_error& err) {
            result = strcmp(err.what(), "Cannot continue, previous StopReason "
                                        "was OUT_OF_MEMORY.") == 0;
            std::cout << "Caught OOM\n";
            break;
        }
        std::cout << "StopReason " << done << " memory "
            << search->get_used_memory() / 1024
            << "/" 
            << config.max_memory / 1024
            << std::endl;
    }

    // 1. last valid StopReason should be OUT_OF_MEMORY
    // 2. Veritas should have used all the available memory
    result = result
        && done == StopReason::OUT_OF_MEMORY
        && (search->get_used_memory() / 1024) == (config.max_memory / 1024)
        ;

    std::cout << "test_memory1 " << result << std::endl;
    return result;
}

/**
 * The incremental heuristic's per-state payload shares the max_memory budget
 * with the boxes, and get_used_memory() counts both. The basic and
 * incremental searches visit the same states and store the same boxes, so
 * after the same number of steps, the incremental search must report more
 * memory than the basic search (its payload), and at OUT_OF_MEMORY, boxes and
 * payload together must fit in max_memory.
 */
int test_memory_incremental() {
    AddTree at = read_addtree("rf-img-multiclass.json").make_singleclass(0);

    auto get_search = [&](HeuristicType h) {
        Config config(h);
        config.max_memory = 256 * 1024;
        config.memory_min_block_size = 16 * 1024;
        config.stop_when_optimal = false;
        return config.get_search(at, {});
    };

    auto incremental = get_search(HeuristicType::MAX_INCREMENTAL_OUTPUT);
    StopReason done = StopReason::NONE;
    while (done != StopReason::NO_MORE_OPEN && done != StopReason::OUT_OF_MEMORY)
        done = incremental->steps(100);

    // The basic search for the same number of steps, i.e. the same states.
    auto basic = get_search(HeuristicType::MAX_OUTPUT);
    basic->steps(incremental->stats.num_steps);

    std::cout << "  after " << incremental->stats.num_steps << " steps: incremental "
        << done << ", memory " << incremental->get_used_memory() / 1024
        << "/" << incremental->config.max_memory / 1024 << ", basic memory "
        << basic->get_used_memory() / 1024 << std::endl;

    bool result = done == StopReason::OUT_OF_MEMORY
        && basic->stats.num_steps == incremental->stats.num_steps
        && incremental->get_used_memory() > basic->get_used_memory()
        && incremental->get_used_memory() <= incremental->config.max_memory
        ;

    std::cout << "test_memory_incremental " << result << std::endl;
    return result;
}

/**
 * A residual state of partial expansion reuses its parent's stored box and
 * payload. Run to completion without a threshold, every state is expanded
 * fully, so partial expansion generates the same children as full
 * expansion (a residual keeps its expansion tree): the stores must hold
 * exactly the same amount of data.
 */
int test_memory_partial() {
    AddTree at = read_addtree("xgb-img-multiclass.json").make_singleclass(0);

    auto run = [&](bool partial) {
        Config config(HeuristicType::MAX_INCREMENTAL_OUTPUT);
        config.stop_when_optimal = false;
        config.partial_expansion = partial;
        auto search = config.get_search(at, {});
        StopReason r = StopReason::NONE;
        while (r != StopReason::NO_MORE_OPEN)
            r = search->steps(1000);
        return search;
    };

    auto full = run(false);
    auto partial = run(true);
    std::cout << "  full: " << full->stats.num_steps << " steps, memory "
        << full->get_used_memory() << ", partial: "
        << partial->stats.num_steps << " steps, memory "
        << partial->get_used_memory() << std::endl;

    bool result = partial->stats.num_steps > full->stats.num_steps
        && partial->num_solutions() == full->num_solutions()
        && partial->get_used_memory() == full->get_used_memory();

    std::cout << "test_memory_partial " << result << std::endl;
    return result;
}

/**
 * step_for returns OUT_OF_MEMORY even when its time is also up: with a time
 * limit of 0, every call runs one batch of steps and its time is up after
 * it.
 */
int test_memory_step_for() {
    AddTree at = read_addtree("rf-img-multiclass.json");

    Config config(HeuristicType::MULTI_MAX_MAX_OUTPUT_DIFF);
    config.max_memory = 128 * 1024;
    config.memory_min_block_size = 16 * 1024;
    config.stop_when_optimal = false;
    auto search = config.get_search(at, {});

    StopReason done = StopReason::OUT_OF_TIME;
    bool threw = false;
    try {
        while (done == StopReason::OUT_OF_TIME)
            done = search->step_for(0.0, 100);
    } catch (const std::runtime_error&) {
        threw = true; // a hidden OUT_OF_MEMORY, then a step after it
    }

    std::cout << "  step_for: " << done << (threw ? ", threw" : "") << std::endl;
    bool result = !threw && done == StopReason::OUT_OF_MEMORY;
    std::cout << "test_memory_step_for " << result << std::endl;
    return result;
}

int main_memory() {
    int result = 1
        && test_memory1()
        && test_memory_step_for()
        && test_memory_incremental()
        && test_memory_partial()
        ;
    return !result;
}
