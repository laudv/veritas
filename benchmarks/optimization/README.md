# Optimization benchmark

The largest (or smallest) output of a regression ensemble within a box,
proven optimal: for an example x, max f(x′) or min f(x′) over |x′ − x|∞ <
delta, run without a threshold until the best solution is proven optimal,
the search runs out of memory, or the time runs out. Besides the time to
optimality, it measures how fast good solutions appear: the anytime
behaviour that focal search is for.

The other benchmarks ask yes/no questions (stop at the first solution,
drop everything worse than a threshold); this one covers optimization,
regression models and the MIN heuristics. It replaces
`bench_time_to_optimal.py` (time to optimality, basic vs incremental) and
`bench_find.py` (time to good solutions with focal search).

## Files

| File | Purpose |
|---|---|
| `run.py` | the queries of one model and direction, for the Veritas in `VERITAS_PKG`; `load_results` reads its result files |
| `make_commands.py` | the `run.py` invocations for GNU parallel: directions x configurations x models x chunks of examples |
| `compare.py` | per model and run: optimality within each checkpoint, time to optimality, time to the first solution and to a solution within a tolerance of the best known output, and wrong optima |

Shared with the other benchmarks, in `benchmarks/`: `models.py` (the
models), `common.py`, `build_version.sh`, `experiment.sh` and `remote.sh`;
see the robustness benchmark's README.

## What a result records

One line per query: the answer (optimal, oom, timeout), time, steps,
memory, the number of solutions, the best output and the final bound, the
bound at each checkpoint that passed before the answer, and
`improvements`: the (time, output) pairs at which the best solution so far
improved. From these, `compare.py` derives

- the time to the first solution;
- the time to a solution within `--tol` (default 1%) of the reference, the
  best output any run found for the query (no separate reference run);
- wrong: a run that claims an optimum when another run found a better
  solution.

## Models, examples and delta

The 8 regression models of `benchmarks/models.py`: a random forest (100 and
500 trees of depth 8) and an XGBoost regressor (200 and 1000 rounds of depth
6) on CpuAct (8 192 rows, 21 features) and California housing (prada's
`Houses`, 20 640 rows, 8 features). A forest's output is the sum of its
trees (the AddTree's units). The examples are the first 50 test rows (from
prada at run time).

delta is fixed per dataset, chosen in a pilot where the largest XGBoost
model is at its transition (MAX_INCREMENTAL_OUTPUT, best-first, 10 s):
cpuact 0.005 (4 of 10 queries optimal), houses 0.02 (9 of 10). With the
incremental heuristic, the random forests are proven optimal in at most a
few hundred steps at every delta tried; with MAX_OUTPUT they are harder.

## Configurations

v0.3.1 and v1 with the basic heuristic (MAX_OUTPUT, MIN_OUTPUT), and v1 with
the incremental one, each with best-first search (focal_eps 1) and focal
search (focal_eps 0.99, max_focal_size 32). The focal band is 1% of the best
bound, the tolerance of `compare.py`. The regression outputs are large
compared to their spread within a box (houses: a log price around 12), so
focal_eps 0.8, the default elsewhere, admits nearly every open state: in a
smoke test, its focal searches did not reach a solution within 1% of the
optimum that best-first search proved in 0.04 s.

## Running

```sh
export PINAC_SCRATCH=<fast local disk>
python benchmarks/models.py                  # once: the models
benchmarks/build_version.sh v031 v0.3.1
benchmarks/build_version.sh v1 HEAD
benchmarks/experiment.sh optimization main
```

A smoke test, and a comparison of one direction:

```sh
benchmarks/experiment.sh optimization smoke --jobs 2 -- \
    --models cpuact-xgb-200x6,houses-xgb-200x6 --examples 0:3 --chunk 3 --checkpoints 1,5
R=$PINAC_SCRATCH/optimization/results/max
python benchmarks/optimization/compare.py v031="$R/v031-best-*.jsonl" \
    v1inc="$R/v1inc-best-*.jsonl" v1inc-focal="$R/v1inc-focal-*.jsonl"
```

Or in Python, one row per query:

```python
import sys

sys.path.insert(0, "benchmarks/optimization")
import run

results = run.load_results("results/max/v1inc-best-*.jsonl")
```
